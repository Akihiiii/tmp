#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

try:
    import yaml
except ImportError as exc:  # pragma: no cover - this is an environment guard.
    raise SystemExit('PyYAML is required: pip install pyyaml') from exc


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]


TRAIN_ARG_MAP: Dict[str, str] = {
    'output_dir': '--output-dir',
    'model_path': '--model-path',
    'pretrained_peft_model_path': '--pretrained-peft-model-path',
    'train_dataset_path': '--train-dataset-path',
    'train_split': '--train-split',
    'max_train_samples': '--max-train-samples',
    'train_parquet_start_index': '--train-parquet-start-index',
    'train_parquet_end_index': '--train-parquet-end-index',
    'max_visual_tokens': '--max-visual-tokens',
    'seed': '--seed',
    'query_column_name': '--query-column-name',
    'pos_target_column_name': '--pos-target-column-name',
    'lr': '--lr',
    'weight_decay': '--weight-decay',
    'warmup_steps': '--warmup-steps',
    'lr_scheduler_type': '--lr-scheduler-type',
    'per_device_micro_batch_size': '--per-device-micro-batch-size',
    'global_batch_size': '--global-batch-size',
    'num_train_epochs': '--num-train-epochs',
    'max_steps': '--max-steps',
    'max_length': '--max-length',
    'dataloader_num_workers': '--dataloader-num-workers',
    'max_grad_norm': '--max-grad-norm',
    'num_clusters': '--num-clusters',
    'assignment_tau': '--assignment-tau',
    'center_method': '--center-method',
    'retrieval_tau': '--retrieval-tau',
    'lambda_retrieval': '--lambda-retrieval',
    'lambda_retrieval_distill': '--lambda-retrieval-distill',
    'retrieval_loss_mode': '--retrieval-loss-mode',
    'retrieval_score_normalization': '--retrieval-score-normalization',
    'retrieval_distill_teacher_score_mode': '--retrieval-distill-teacher-score-mode',
    'retrieval_distill_temperature': '--retrieval-distill-temperature',
    'retrieval_distill_topk': '--retrieval-distill-topk',
    'lambda_hit': '--lambda-hit',
    'hit_loss_mode': '--hit-loss-mode',
    'hit_entropy_margin': '--hit-entropy-margin',
    'lambda_preserve': '--lambda-preserve',
    'preserve_loss_mode': '--preserve-loss-mode',
    'preserve_teacher_score_mode': '--preserve-teacher-score-mode',
    'preserve_tau': '--preserve-tau',
    'teacher_score_doc_chunk_size': '--teacher-score-doc-chunk-size',
    'gmm_num_workers': '--gmm-num-workers',
    'log_every_steps': '--log-every-steps',
    'acceptance_windows': '--acceptance-windows',
    'save_every_n_parquets': '--save-every-n-parquets',
    'lora_r': '--lora-r',
    'lora_alpha': '--lora-alpha',
    'lora_dropout': '--lora-dropout',
    'lora_target_suffixes': '--lora-target-suffixes',
    'full_train_target_suffixes': '--full-train-target-suffixes',
    'full_train_module_lr': '--full-train-module-lr',
    'nproc_per_node': '--nproc-per-node',
    'master_addr': '--master-addr',
    'master_port': '--master-port',
}

EVAL_ARG_MAP: Dict[str, str] = {
    'model_family': '--model-family',
    'base_model_path': '--base-model-path',
    'num_workers': '--num-workers',
    'gmm_num_workers': '--gmm-num-workers',
    'compressed_tokens': '--compressed-tokens',
    'max_visual_tokens': '--max-visual-tokens',
    'assignment_method': '--assignment-method',
    'gmm_cosine_soft_temperature': '--gmm-cosine-soft-temperature',
    'gmm_cosine_soft_weight_mode': '--gmm-cosine-soft-weight-mode',
    'gmm_cosine_soft_alpha': '--gmm-cosine-soft-alpha',
    'spherical_alpha': '--spherical-alpha',
    'spherical_center_init': '--spherical-center-init',
    'spherical_num_iters': '--spherical-num-iters',
    'spherical_weight_mode': '--spherical-weight-mode',
    'spherical_lambda_w': '--spherical-lambda-w',
    'spherical_eps': '--spherical-eps',
    'naive_weight_mode': '--naive-weight-mode',
    'naive_lambda_w': '--naive-lambda-w',
    'v1_root': '--v1-root',
    'v2_root': '--v2-root',
    'v3_root': '--v3-root',
    'split': '--split',
    'batch_query': '--batch-query',
    'batch_passage': '--batch-passage',
    'batch_score': '--batch-score',
    'fallback_passage_batches': '--fallback-passage-batches',
    'max_datasets': '--max-datasets',
}

TRAIN_TRUE_FLAGS = {
    'acceptance_only': '--acceptance-only',
    'save_after_run': '--save-after-run',
    'lora_fp32': '--lora-fp32',
    'full_train_fp32': '--full-train-fp32',
}

TRAIN_BOOL_PAIR_FLAGS = {
    'bf16': ('--bf16', '--no-bf16'),
    'gradient_checkpointing': ('--gradient-checkpointing', '--no-gradient-checkpointing'),
}

EVAL_TRUE_FLAGS = {
    'spherical_use_prior': '--spherical-use-prior',
}


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data: str) -> None:
        for file_obj in self.files:
            file_obj.write(data)
            file_obj.flush()

    def flush(self) -> None:
        for file_obj in self.files:
            file_obj.flush()


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def format_value(value: Any, variables: Mapping[str, Any]) -> Any:
    if isinstance(value, str):
        return value.format(**variables)
    if isinstance(value, list):
        return [format_value(item, variables) for item in value]
    if isinstance(value, dict):
        return {key: format_value(item, variables) for key, item in value.items()}
    return value


def append_args(command: List[str], values: Mapping[str, Any], arg_map: Mapping[str, str]) -> None:
    for key, flag in arg_map.items():
        value = values.get(key)
        if value is None or value == []:
            continue
        if isinstance(value, bool):
            if value:
                command.append(flag)
            continue
        command.append(flag)
        if isinstance(value, (list, tuple)):
            command.extend(str(item) for item in value)
        else:
            command.append(str(value))


def append_bool_pair_args(command: List[str], values: Mapping[str, Any]) -> None:
    for key, (true_flag, false_flag) in TRAIN_BOOL_PAIR_FLAGS.items():
        if key not in values or values[key] is None:
            continue
        command.append(true_flag if bool(values[key]) else false_flag)


def append_true_flags(command: List[str], values: Mapping[str, Any], flag_map: Mapping[str, str]) -> None:
    for key, flag in flag_map.items():
        if bool(values.get(key, False)):
            command.append(flag)


def run_streamed(command: Sequence[str], log_file: Path, cwd: Path, env: Mapping[str, str]) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open('a', encoding='utf-8') as file_obj:
        tee = Tee(sys.stdout, file_obj)
        tee.write(f"[cmd] {' '.join(command)}\n")
        process = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            tee.write(line)
        status = process.wait()
        if status != 0:
            raise SystemExit(status)


def require_adapter(path: Path) -> None:
    if not (path / 'adapter_config.json').exists():
        raise FileNotFoundError(f'Missing adapter_config.json under {path}')
    if not (path / 'adapter_model.safetensors').exists() and not (path / 'adapter_model.bin').exists():
        raise FileNotFoundError(f'Missing adapter weights under {path}')


def free_gpus(memory_limit_mib: int, util_limit_percent: int) -> List[str]:
    output = subprocess.check_output(
        [
            'nvidia-smi',
            '--query-gpu=index,memory.used,utilization.gpu',
            '--format=csv,noheader,nounits',
        ],
        text=True,
    )
    selected = []
    for line in output.splitlines():
        index, memory_used, util = [part.strip() for part in line.split(',')]
        if int(memory_used) < memory_limit_mib and int(util) < util_limit_percent:
            selected.append(index)
    return selected


def merge_suite_json(suite: str, out_dir: Path) -> Dict[str, Any]:
    all_metrics: Dict[str, Any] = {}
    all_stats: Dict[str, Any] = {}
    for path in sorted(glob.glob(str(out_dir / 'job_*.json'))):
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        all_metrics.update(payload.get('metrics', {}).get(suite, {}))
        all_stats.update(payload.get('compression_stats', {}).get(suite, {}))
    ndcgs = [
        value.get('ndcg_at_5')
        for value in all_metrics.values()
        if isinstance(value, dict) and value.get('ndcg_at_5') is not None
    ]
    summary = {
        'suite': suite,
        'num_datasets': len(all_metrics),
        'num_valid_ndcg5': len(ndcgs),
        'avg_ndcg_at_5': (sum(ndcgs) / len(ndcgs)) if ndcgs else None,
        'datasets': all_metrics,
    }
    output = {
        'suites': [suite],
        'metrics': {suite: all_metrics},
        'summary': summary,
        'compression_stats': {suite: all_stats},
    }
    (out_dir / 'all.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def datasets_for_suite(eval_config: Mapping[str, Any], suite: str) -> List[str]:
    datasets_by_suite = eval_config.get('datasets_by_suite') or {}
    if suite in datasets_by_suite:
        return list(datasets_by_suite[suite])
    if eval_config.get('dataset_names'):
        return list(eval_config['dataset_names'])
    raise ValueError(f'YAML eval.datasets_by_suite.{suite} must list datasets for scheduled eval.')


def run_eval(
    config: Mapping[str, Any],
    model_path: Path,
    result_root: Path,
    project_root: Path,
    python_bin: str,
    env: Mapping[str, str],
    experiment_log: Path,
) -> None:
    eval_config = config.get('eval') or {}
    if not eval_config.get('enabled', True):
        return

    script_py = Path(eval_config.get('script_path', project_root / 'soft clustering/run_vidore_benchmark_colqwen3_gmm_local.py'))
    suites = list(eval_config.get('suites', ['v2']))
    memory_limit = int(eval_config.get('free_gpu_memory_limit_mib', 4096))
    util_limit = int(eval_config.get('free_gpu_util_limit_percent', 10))
    poll_seconds = int(eval_config.get('poll_seconds', 10))
    result_root.mkdir(parents=True, exist_ok=True)

    with experiment_log.open('a', encoding='utf-8') as log_obj:
        log_obj.write(f'[{time.strftime("%F %T")}] Starting evaluation for suites={suites}; model={model_path}\n')

    for suite in suites:
        out_dir = result_root / suite
        out_dir.mkdir(parents=True, exist_ok=True)
        queue = datasets_for_suite(eval_config, suite)
        available_gpus = free_gpus(memory_limit, util_limit)
        if not available_gpus:
            raise RuntimeError(f'No free GPU with memory.used < {memory_limit} MiB and utilization < {util_limit}%.')

        active: List[Dict[str, Any]] = []
        job_counter = 0
        while queue or active:
            while queue and available_gpus:
                dataset = queue.pop(0)
                gpu = available_gpus.pop(0)
                out_json = out_dir / f'job_{job_counter:03d}_gpu{gpu}_{dataset.replace("/", "_")}.json'
                job_counter += 1

                command = [
                    python_bin,
                    str(script_py),
                    '--model-path',
                    str(model_path),
                    '--device',
                    'cuda:0',
                    '--suites',
                    suite,
                    '--dataset-names',
                    dataset,
                    '--output-json',
                    str(out_json),
                ]
                append_args(command, eval_config, EVAL_ARG_MAP)
                append_true_flags(command, eval_config, EVAL_TRUE_FLAGS)
                job_env = dict(env)
                job_env['CUDA_VISIBLE_DEVICES'] = str(gpu)
                log_handle = experiment_log.open('a', encoding='utf-8')
                log_handle.write(f'[{time.strftime("%F %T")}] Launch suite={suite} gpu={gpu} dataset={dataset}\n')
                process = subprocess.Popen(
                    command,
                    cwd=str(project_root),
                    env=job_env,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                active.append({'process': process, 'gpu': gpu, 'dataset': dataset, 'out_json': out_json, 'log': log_handle})

            time.sleep(poll_seconds)
            still_active = []
            for job in active:
                status = job['process'].poll()
                if status is None:
                    still_active.append(job)
                    continue
                job['log'].close()
                available_gpus.append(job['gpu'])
                with experiment_log.open('a', encoding='utf-8') as log_obj:
                    if status == 0 and job['out_json'].exists():
                        log_obj.write(f'[{time.strftime("%F %T")}] Finish suite={suite} gpu={job["gpu"]} dataset={job["dataset"]} status=ok\n')
                    else:
                        log_obj.write(f'[{time.strftime("%F %T")}] Finish suite={suite} gpu={job["gpu"]} dataset={job["dataset"]} status=fail code={status}\n')
                        raise SystemExit(status or 1)
            active = still_active

        summary = merge_suite_json(suite, out_dir)
        with experiment_log.open('a', encoding='utf-8') as log_obj:
            log_obj.write(f'[{time.strftime("%F %T")}] Merged suite={suite} summary={json.dumps(summary, ensure_ascii=False)}\n')


def run_pipeline(config: Mapping[str, Any]) -> None:
    variables: Dict[str, Any] = {'project_root': str(PROJECT_ROOT)}
    variables.update(config.get('variables') or {})
    project_root = Path(str(variables.get('project_root', PROJECT_ROOT)))
    python_bin = str(format_value(config.get('python_bin', '$HOME/anaconda3/envs/colpali_xfx/bin/python'), variables))
    if python_bin.startswith('$HOME'):
        python_bin = python_bin.replace('$HOME', str(Path.home()), 1)
    train_script = Path(str(format_value(config.get('train_script', project_root / 'scripts/configs/qwen3/train_colqwen3_qas_gcc.py'), variables)))
    experiment_log = Path(str(format_value(config.get('experiment_log', project_root / 'results/yaml_experiment.log'), variables)))

    env = os.environ.copy()
    env.setdefault('HF_HUB_OFFLINE', '1')
    env.setdefault('HF_DATASETS_OFFLINE', '1')
    env.setdefault('TRANSFORMERS_OFFLINE', '1')
    env.setdefault('OMP_NUM_THREADS', '1')
    env.setdefault('PYTHONUNBUFFERED', '1')
    env['PYTHONPATH'] = f'{project_root}{os.pathsep}{env["PYTHONPATH"]}' if env.get('PYTHONPATH') else str(project_root)
    for key, value in (config.get('env') or {}).items():
        env[key] = str(format_value(value, variables))

    train_defaults = config.get('train_defaults') or {}
    stages = config.get('train_stages') or [{'name': 'single', **(config.get('train') or {})}]
    last_output_dir: Optional[Path] = None

    for stage_index, raw_stage in enumerate(stages):
        stage_variables = dict(variables)
        if last_output_dir is not None:
            stage_variables['previous_output_dir'] = str(last_output_dir)
        stage_variables['stage_index'] = stage_index
        stage = format_value(raw_stage, stage_variables)
        train_config = format_value(deep_merge(train_defaults, stage), stage_variables)
        output_dir = Path(str(train_config['output_dir']))
        train_config['output_dir'] = str(output_dir)
        if train_config.get('skip_existing_adapter', False) and (output_dir / 'adapter_config.json').exists():
            require_adapter(output_dir)
            last_output_dir = output_dir
            continue

        command = [python_bin, '-u', str(train_script)]
        append_args(command, train_config, TRAIN_ARG_MAP)
        append_bool_pair_args(command, train_config)
        append_true_flags(command, train_config, TRAIN_TRUE_FLAGS)

        output_dir.mkdir(parents=True, exist_ok=True)
        run_streamed(command, output_dir / 'train.log', project_root, env)
        if train_config.get('save_after_run', False) and not train_config.get('acceptance_only', False):
            require_adapter(output_dir)
        last_output_dir = output_dir

    if last_output_dir is None:
        raise RuntimeError('No training stage produced an output_dir.')

    eval_variables = dict(variables)
    eval_variables['last_output_dir'] = str(last_output_dir)
    eval_config = format_value(config.get('eval') or {}, eval_variables)
    result_root = Path(str(eval_config.get('result_root', project_root / 'results/yaml_eval')))
    run_eval({'eval': eval_config}, last_output_dir, result_root, project_root, python_bin, env, experiment_log)

    with experiment_log.open('a', encoding='utf-8') as log_obj:
        log_obj.write(f'[{time.strftime("%F %T")}] Experiment finished\n')


def main() -> None:
    parser = argparse.ArgumentParser(description='Run QAS-GCC train/eval from editable YAML.')
    parser.add_argument('yaml_path')
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.yaml_path).read_text(encoding='utf-8'))
    if not isinstance(config, Mapping):
        raise TypeError('Top-level YAML must be a mapping.')
    run_pipeline(config)


if __name__ == '__main__':
    main()
