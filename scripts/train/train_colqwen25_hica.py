#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import torch
if not hasattr(torch._C, '_has_xpu'):
    try:
        setattr(torch._C, '_has_xpu', False)
    except Exception:
        pass
import torch.nn as nn
import torch.multiprocessing as mp
from datasets import Dataset, load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModel, AutoProcessor
from transformers.utils.import_utils import is_flash_attn_2_available

if hasattr(torch, 'compiler') and not hasattr(torch.compiler, 'is_compiling'):
    torch.compiler.is_compiling = lambda: False  # type: ignore[attr-defined]

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from colpali_engine.data.dataset import ColPaliEngineDataset
from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
from colpali_engine.trainer import QASGCCTorchTraining, QASGCCTorchTrainingConfig

DEFAULT_MODEL_PATH = os.environ.get('HICA_MODEL_PATH', 'vidore/colqwen2.5-v0.2')
DEFAULT_TRAIN_DATASET_PATH = os.environ.get('HICA_TRAIN_DATASET_PATH', './data/train')


def discover_lora_target_modules(model: torch.nn.Module, target_suffixes: Sequence[str]) -> List[str]:
    suffixes = tuple(target_suffixes)
    if not suffixes:
        raise ValueError('At least one LoRA target suffix is required.')
    supported_suffixes = {
        'q_proj',
        'k_proj',
        'v_proj',
        'o_proj',
        'up_proj',
        'down_proj',
        'gate_proj',
        'custom_text_proj',
        'embedding_proj_layer',
    }
    unsupported = sorted(set(suffixes) - supported_suffixes)
    if unsupported:
        raise ValueError(f'Unsupported LoRA target suffixes: {unsupported}')

    target_modules: List[str] = []
    for name, module in model.named_modules():
        if not name:
            continue
        if 'visual' in name.split('.'):
            continue
        if not isinstance(module, nn.Linear):
            continue
        if name.endswith(suffixes):
            target_modules.append(name)
    if not target_modules:
        raise RuntimeError('Failed to discover any LoRA target modules on the text tower.')
    return sorted(set(target_modules))


def cast_lora_parameters_to_dtype(model: torch.nn.Module, dtype: torch.dtype) -> List[str]:
    converted: List[str] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or not parameter.is_floating_point():
            continue
        if 'lora_' not in name:
            continue
        if parameter.dtype != dtype:
            parameter.data = parameter.data.to(dtype=dtype)
        converted.append(name)
    return converted


def enable_full_train_modules(model: torch.nn.Module, target_module_names: Sequence[str]) -> List[str]:
    enabled: List[str] = []
    target_prefixes = tuple(target_module_names)
    for name, parameter in model.named_parameters():
        if any(name == prefix or name.startswith(f'{prefix}.') for prefix in target_prefixes):
            parameter.requires_grad = True
            enabled.append(name)
    if not enabled:
        raise RuntimeError(f'Failed to enable any full-train parameters for modules: {list(target_module_names)}')
    return enabled


def cast_named_parameters_to_dtype(model: torch.nn.Module, parameter_names: Sequence[str], dtype: torch.dtype) -> List[str]:
    converted: List[str] = []
    target_names = set(parameter_names)
    for name, parameter in model.named_parameters():
        if name not in target_names or not parameter.is_floating_point():
            continue
        if parameter.dtype != dtype:
            parameter.data = parameter.data.to(dtype=dtype)
        converted.append(name)
    return converted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='HiCA QAS-GCC training entrypoint for ColQwen2.5')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--model-path', default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        '--pretrained-peft-model-path',
        default=None,
        help='Optional LoRA adapter checkpoint to load as trainable weights before continuing training.',
    )
    parser.add_argument('--train-dataset-path', default=DEFAULT_TRAIN_DATASET_PATH)
    parser.add_argument('--train-split', default='train')
    parser.add_argument('--max-train-samples', type=int, default=None)
    parser.add_argument('--train-parquet-start-index', type=int, default=None)
    parser.add_argument(
        '--train-parquet-end-index',
        type=int,
        default=None,
        help='Exclusive parquet shard end index. For example, 0~80 selects shards [0, 80).',
    )
    parser.add_argument('--max-visual-tokens', type=int, default=768)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--query-column-name', default='query')
    parser.add_argument('--pos-target-column-name', default='image')
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--warmup-steps', type=int, default=20)
    parser.add_argument('--lr-scheduler-type', choices=['constant', 'linear', 'cosine'], default='constant')
    parser.add_argument('--per-device-micro-batch-size', type=int, default=1)
    parser.add_argument('--global-batch-size', type=int, default=128)
    parser.add_argument('--num-train-epochs', type=int, default=1)
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--max-length', type=int, default=2048)
    parser.add_argument('--dataloader-num-workers', type=int, default=4)
    parser.add_argument('--bf16', action='store_true', default=True)
    parser.add_argument('--no-bf16', dest='bf16', action='store_false')
    parser.add_argument('--gradient-checkpointing', action='store_true', default=True)
    parser.add_argument('--no-gradient-checkpointing', dest='gradient_checkpointing', action='store_false')
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--num-clusters', type=int, default=128)
    parser.add_argument('--assignment-tau', type=float, default=0.2)
    parser.add_argument('--center-method', choices=['gmm'], default='gmm')
    parser.add_argument('--kmeans-num-iters', type=int, default=10)
    parser.add_argument('--kmeans-init', choices=['kmeans++'], default='kmeans++')
    parser.add_argument('--kmeans-eps', type=float, default=1e-6)
    parser.add_argument('--retrieval-tau', type=float, default=0.5)
    parser.add_argument('--lambda-retrieval', type=float, default=0.5)
    parser.add_argument('--lambda-retrieval-distill', type=float, default=0.0)
    parser.add_argument('--retrieval-loss-mode', choices=['colpali_ce', 'symmetric_ce'], default='colpali_ce')
    parser.add_argument('--retrieval-score-normalization', choices=['query_length', 'none'], default='none')
    parser.add_argument(
        '--retrieval-distill-teacher-score-mode',
        choices=['compressed', 'full_page'],
        default='full_page',
    )
    parser.add_argument('--retrieval-distill-temperature', type=float, default=2.0)
    parser.add_argument('--retrieval-distill-topk', type=int, default=15)
    parser.add_argument('--lambda-hit', type=float, default=0.15)
    parser.add_argument(
        '--hit-loss-mode',
        choices=['absolute', 'contrastive', 'absolute_contrastive'],
        default='absolute',
    )
    parser.add_argument('--hit-entropy-margin', type=float, default=0.2)
    parser.add_argument('--lambda-preserve', type=float, default=0.2)
    parser.add_argument('--preserve-loss-mode', choices=['mse', 'kl', 'symmetric_kl', 'bidirectional_kl'], default='bidirectional_kl')
    parser.add_argument('--preserve-teacher-score-mode', choices=['compressed', 'full_page'], default='compressed')
    parser.add_argument('--preserve-tau', type=float, default=0.5)
    parser.add_argument(
        '--teacher-score-doc-chunk-size',
        type=int,
        default=16,
        help='Doc chunk size used when computing full-page teacher score matrices for preserve/distill losses.',
    )
    parser.add_argument('--gmm-num-workers', type=int, default=1)
    parser.add_argument('--log-every-steps', type=int, default=1)
    parser.add_argument('--acceptance-only', action='store_true')
    parser.add_argument('--acceptance-windows', type=int, default=2)
    parser.add_argument('--save-after-run', action='store_true')
    parser.add_argument(
        '--save-every-n-parquets',
        type=int,
        default=0,
        help='Save cumulative intermediate checkpoints every N parquet shards during one continuous run.',
    )
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--lora-alpha', type=int, default=32)
    parser.add_argument('--lora-dropout', type=float, default=0.05)
    parser.add_argument(
        '--lora-fp32',
        action='store_true',
        help='Keep LoRA trainable parameters in float32 even when the base model runs in bf16.',
    )
    parser.add_argument(
        '--lora-target-suffixes',
        nargs='+',
        default=['q_proj', 'v_proj', 'o_proj'],
        help='Linear-module suffixes to receive LoRA adapters.',
    )
    parser.add_argument(
        '--full-train-target-suffixes',
        nargs='+',
        default=[],
        help='Linear-module suffixes to fully unfreeze after LoRA wrapping.',
    )
    parser.add_argument(
        '--full-train-module-lr',
        type=float,
        default=None,
        help='Optional learning rate override for fully trainable modules selected by --full-train-target-suffixes.',
    )
    parser.add_argument(
        '--full-train-fp32',
        action='store_true',
        help='Keep fully trainable module parameters in float32.',
    )
    parser.add_argument('--nproc-per-node', type=int, default=1)
    parser.add_argument('--master-addr', default='127.0.0.1')
    parser.add_argument('--master-port', type=int, default=29521)
    return parser.parse_args()


def set_process_seed(seed: int, local_rank: int) -> None:
    process_seed = int(seed) + int(local_rank)
    random.seed(process_seed)
    try:
        import numpy as np

        np.random.seed(process_seed)
    except Exception:
        pass
    torch.manual_seed(process_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.benchmark = False


def load_model_and_processor(model_path: str, max_visual_tokens: int):
    attn_impl = 'flash_attention_2' if is_flash_attn_2_available() else None
    try:
        model = ColQwen2_5.from_pretrained(
            pretrained_model_name_or_path=model_path,
            torch_dtype=torch.bfloat16,
            use_cache=False,
            attn_implementation=attn_impl,
        )
    except Exception as exc:
        print(f'[model] ColQwen2.5 from_pretrained failed, fallback to AutoModel: {exc}')
        model = AutoModel.from_pretrained(
            pretrained_model_name_or_path=model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
        )

    try:
        processor = ColQwen2_5_Processor.from_pretrained(
            pretrained_model_name_or_path=model_path,
            max_num_visual_tokens=max_visual_tokens,
            use_fast=False,
            local_files_only=Path(model_path).exists(),
        )
    except Exception as exc:
        print(f'[processor] ColQwen2.5 processor failed, fallback to AutoProcessor: {exc}')
        processor = AutoProcessor.from_pretrained(
            pretrained_model_name_or_path=model_path,
            trust_remote_code=True,
            use_fast=False,
            max_num_visual_tokens=max_visual_tokens,
            local_files_only=Path(model_path).exists(),
        )

    return model, processor


def select_train_parquet_files(args: argparse.Namespace) -> List[Path]:
    dataset_root = Path(args.train_dataset_path)
    parquet_pattern = f'{args.train_split}-*.parquet'
    parquet_files = sorted((dataset_root / 'data').glob(parquet_pattern))
    if not parquet_files:
        return []

    selected_files = parquet_files
    if args.train_parquet_start_index is not None or args.train_parquet_end_index is not None:
        start_index = 0 if args.train_parquet_start_index is None else args.train_parquet_start_index
        end_index = len(parquet_files) if args.train_parquet_end_index is None else args.train_parquet_end_index
        if start_index < 0 or end_index <= start_index:
            raise ValueError(
                f'Invalid parquet shard range: start={start_index}, exclusive_end={end_index}'
            )
        selected_files = parquet_files[start_index:end_index]
        if not selected_files:
            raise ValueError(
                f'No parquet shards selected from range start={start_index}, exclusive_end={end_index}'
            )

    if args.max_train_samples is not None:
        import pyarrow.parquet as pq

        rows_needed = args.max_train_samples
        sample_limited_files = []
        for parquet_path in selected_files:
            sample_limited_files.append(parquet_path)
            rows_needed -= pq.ParquetFile(parquet_path).metadata.num_rows
            if rows_needed <= 0:
                break
        selected_files = sample_limited_files

    return selected_files


def build_train_dataset(args: argparse.Namespace) -> Tuple[ColPaliEngineDataset, List[Path]]:
    selected_files = select_train_parquet_files(args)
    if selected_files:
        dataset_root = Path(args.train_dataset_path)
        cache_dir = dataset_root / '.hf_cache_qas_gcc' / args.train_split
        cache_dir.mkdir(parents=True, exist_ok=True)
        dataset = Dataset.from_parquet(
            [str(path) for path in selected_files],
            cache_dir=str(cache_dir),
            keep_in_memory=args.max_train_samples is not None,
        )
    else:
        dataset = load_dataset(args.train_dataset_path, split=args.train_split)

    train_dataset = ColPaliEngineDataset(
        dataset,
        query_column_name=args.query_column_name,
        pos_target_column_name=args.pos_target_column_name,
    )
    if args.max_train_samples is not None:
        train_dataset = train_dataset.take(args.max_train_samples)
    return train_dataset, selected_files


def compute_continuous_checkpoint_plan(
    args: argparse.Namespace,
    selected_files: Sequence[Path],
    global_batch_size: int,
) -> Tuple[List[int], List[str]]:
    if args.save_every_n_parquets <= 0 or not selected_files:
        return [], []

    import pyarrow.parquet as pq

    start_index = 0 if args.train_parquet_start_index is None else args.train_parquet_start_index
    final_end_index = start_index + len(selected_files)
    cumulative_rows: List[int] = []
    running_rows = 0
    for path in selected_files:
        running_rows += pq.ParquetFile(path).metadata.num_rows
        cumulative_rows.append(running_rows)

    checkpoint_steps: List[int] = []
    checkpoint_dirs: List[str] = []
    seen_steps = set()
    for absolute_end_index in range(start_index + args.save_every_n_parquets, final_end_index, args.save_every_n_parquets):
        if absolute_end_index >= final_end_index:
            break
        relative_end_index = absolute_end_index - start_index
        step = cumulative_rows[relative_end_index - 1] // global_batch_size
        if step <= 0 or step in seen_steps:
            continue
        seen_steps.add(step)
        checkpoint_steps.append(step)
        checkpoint_dirs.append(str(Path(args.output_dir) / f'{start_index}~{absolute_end_index}'))
    return checkpoint_steps, checkpoint_dirs


def run_worker(local_rank: int, args: argparse.Namespace) -> None:
    if args.nproc_per_node > 1 and 'LOCAL_RANK' not in os.environ:
        os.environ['MASTER_ADDR'] = args.master_addr
        os.environ['MASTER_PORT'] = str(args.master_port)
        os.environ['WORLD_SIZE'] = str(args.nproc_per_node)
        os.environ['RANK'] = str(local_rank)
        os.environ['LOCAL_RANK'] = str(local_rank)

    if args.seed is not None:
        set_process_seed(args.seed, local_rank)

    model, processor = load_model_and_processor(args.model_path, args.max_visual_tokens)
    lora_suffix_overlap = sorted(set(args.lora_target_suffixes) & set(args.full_train_target_suffixes))
    if lora_suffix_overlap:
        raise ValueError(
            'LoRA target suffixes and fully trainable target suffixes must be disjoint, '
            f'got overlap={lora_suffix_overlap}'
        )
    if args.pretrained_peft_model_path:
        model = PeftModel.from_pretrained(
            model,
            args.pretrained_peft_model_path,
            is_trainable=True,
        )
        if int(os.environ.get('LOCAL_RANK', '0')) == 0:
            print({
                'pretrained_peft_model_path': args.pretrained_peft_model_path,
                'lora_resume_mode': 'trainable_adapter',
            })
    else:
        lora_target_modules = discover_lora_target_modules(model, args.lora_target_suffixes)
        if int(os.environ.get('LOCAL_RANK', '0')) == 0:
            print({
                'lora_target_module_count': len(lora_target_modules),
                'lora_target_module_preview': lora_target_modules[:12],
                'lora_target_suffixes': args.lora_target_suffixes,
            })
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            init_lora_weights='gaussian',
            bias='none',
            task_type='FEATURE_EXTRACTION',
            target_modules=lora_target_modules,
        )
        model = get_peft_model(model, peft_config)
    converted_lora_params: List[str] = []
    if args.lora_fp32:
        converted_lora_params = cast_lora_parameters_to_dtype(model, torch.float32)
    full_train_modules: List[str] = []
    full_train_param_names: List[str] = []
    converted_full_train_params: List[str] = []
    if args.full_train_target_suffixes:
        full_train_modules = discover_lora_target_modules(model, args.full_train_target_suffixes)
        full_train_param_names = enable_full_train_modules(model, full_train_modules)
        if args.full_train_fp32:
            converted_full_train_params = cast_named_parameters_to_dtype(
                model,
                full_train_param_names,
                torch.float32,
            )
    if int(os.environ.get('LOCAL_RANK', '0')) == 0:
        model.print_trainable_parameters()
        if args.lora_fp32:
            print({
                'lora_fp32_enabled': True,
                'lora_fp32_param_count': len(converted_lora_params),
                'lora_fp32_param_preview': converted_lora_params[:12],
            })
        if args.full_train_target_suffixes:
            print({
                'full_train_target_module_count': len(full_train_modules),
                'full_train_target_module_preview': full_train_modules[:12],
                'full_train_param_count': len(full_train_param_names),
                'full_train_param_preview': full_train_param_names[:12],
                'full_train_module_lr': args.full_train_module_lr,
                'full_train_fp32': args.full_train_fp32,
                'full_train_fp32_param_count': len(converted_full_train_params),
            })

    train_dataset, selected_files = build_train_dataset(args)
    intermediate_checkpoint_steps, intermediate_checkpoint_dirs = compute_continuous_checkpoint_plan(
        args=args,
        selected_files=selected_files,
        global_batch_size=args.global_batch_size,
    )

    config = QASGCCTorchTrainingConfig(
        model=model,
        processor=processor,
        train_dataset=train_dataset,
        output_dir=args.output_dir,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        per_device_micro_batch_size=args.per_device_micro_batch_size,
        global_batch_size=args.global_batch_size,
        max_length=args.max_length,
        dataloader_num_workers=args.dataloader_num_workers,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        max_grad_norm=args.max_grad_norm,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        acceptance_only=args.acceptance_only,
        acceptance_windows=args.acceptance_windows,
        num_clusters=args.num_clusters,
        assignment_tau=args.assignment_tau,
        center_method=args.center_method,
        kmeans_num_iters=args.kmeans_num_iters,
        kmeans_init=args.kmeans_init,
        kmeans_eps=args.kmeans_eps,
        retrieval_tau=args.retrieval_tau,
        lambda_retrieval=args.lambda_retrieval,
        lambda_retrieval_distill=args.lambda_retrieval_distill,
        retrieval_loss_mode=args.retrieval_loss_mode,
        retrieval_score_normalization=args.retrieval_score_normalization,
        retrieval_distill_teacher_score_mode=args.retrieval_distill_teacher_score_mode,
        retrieval_distill_temperature=args.retrieval_distill_temperature,
        retrieval_distill_topk=args.retrieval_distill_topk,
        lambda_hit=args.lambda_hit,
        hit_loss_mode=args.hit_loss_mode,
        hit_entropy_margin=args.hit_entropy_margin,
        lambda_preserve=args.lambda_preserve,
        preserve_loss_mode=args.preserve_loss_mode,
        preserve_teacher_score_mode=args.preserve_teacher_score_mode,
        preserve_tau=args.preserve_tau,
        teacher_score_doc_chunk_size=args.teacher_score_doc_chunk_size,
        gmm_num_workers=args.gmm_num_workers,
        log_every_steps=args.log_every_steps,
        seed=args.seed,
        full_train_module_param_names=full_train_param_names,
        full_train_module_learning_rate=args.full_train_module_lr,
        intermediate_checkpoint_steps=intermediate_checkpoint_steps,
        intermediate_checkpoint_dirs=intermediate_checkpoint_dirs,
    )

    output_dir = Path(args.output_dir)
    if int(os.environ.get('LOCAL_RANK', '0')) == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(__file__), output_dir / Path(__file__).name)
        print({
            'training_config': {
                'lr': args.lr,
                'warmup_steps': args.warmup_steps,
                'lr_scheduler_type': args.lr_scheduler_type,
                'assignment_tau': args.assignment_tau,
                'center_method': args.center_method,
                'kmeans_num_iters': args.kmeans_num_iters,
                'kmeans_init': args.kmeans_init,
                'kmeans_eps': args.kmeans_eps,
                'retrieval_tau': args.retrieval_tau,
                'lambda_retrieval': args.lambda_retrieval,
                'lambda_retrieval_distill': args.lambda_retrieval_distill,
                'retrieval_loss_mode': args.retrieval_loss_mode,
                'retrieval_score_normalization': args.retrieval_score_normalization,
                'retrieval_distill_teacher_score_mode': args.retrieval_distill_teacher_score_mode,
                'retrieval_distill_temperature': args.retrieval_distill_temperature,
                'retrieval_distill_topk': args.retrieval_distill_topk,
                'lambda_hit': args.lambda_hit,
                'hit_loss_mode': args.hit_loss_mode,
                'hit_entropy_margin': args.hit_entropy_margin,
                'lambda_preserve': args.lambda_preserve,
                'preserve_loss_mode': args.preserve_loss_mode,
                'preserve_teacher_score_mode': args.preserve_teacher_score_mode,
                'preserve_tau': args.preserve_tau,
                'teacher_score_doc_chunk_size': args.teacher_score_doc_chunk_size,
                'global_batch_size': args.global_batch_size,
                'max_visual_tokens': args.max_visual_tokens,
                'seed': args.seed,
                'lora_r': args.lora_r,
                'lora_alpha': args.lora_alpha,
                'lora_dropout': args.lora_dropout,
                'lora_fp32': args.lora_fp32,
                'lora_target_suffixes': args.lora_target_suffixes,
                'pretrained_peft_model_path': args.pretrained_peft_model_path,
                'full_train_target_suffixes': args.full_train_target_suffixes,
                'full_train_module_lr': args.full_train_module_lr,
                'full_train_fp32': args.full_train_fp32,
                'save_every_n_parquets': args.save_every_n_parquets,
                'intermediate_checkpoint_steps': intermediate_checkpoint_steps,
                'intermediate_checkpoint_dirs': intermediate_checkpoint_dirs,
            }
        })

    trainer = QASGCCTorchTraining(config)
    try:
        final_stats = trainer.train()
        if trainer._is_rank0():
            print({'final_stats': final_stats, 'acceptance_only': args.acceptance_only})
            if args.save_after_run and not args.acceptance_only:
                trainer.save()
    finally:
        trainer.shutdown()


def main() -> None:
    args = parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if args.nproc_per_node > 1 and 'LOCAL_RANK' not in os.environ:
        mp.spawn(run_worker, nprocs=args.nproc_per_node, args=(args,))
    else:
        run_worker(int(os.environ.get('LOCAL_RANK', '0')), args)


if __name__ == '__main__':
    main()
