from __future__ import annotations

import os
import time
import math
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import PeftModel
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from tqdm.auto import tqdm

from colpali_engine.collators import VisualRetrieverCollator
from colpali_engine.compression.token_pooling.qas_gcc_token_pooling import (
    QASGCCCompressor,
    compute_hard_hit_attribution,
    hit_contrastive_entropy_loss,
    hit_entropy_loss,
)
from colpali_engine.data.dataset import ColPaliEngineDataset
from colpali_engine.models import ColQwen2_5, ColQwen3
from colpali_engine.utils.processing_utils import BaseVisualRetrieverProcessor


@dataclass
class QASGCCTorchTrainingConfig:
    model: Union[torch.nn.Module, PeftModel]
    processor: BaseVisualRetrieverProcessor
    train_dataset: ColPaliEngineDataset
    output_dir: str
    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    warmup_steps: int = 0
    lr_scheduler_type: str = 'constant'
    per_device_micro_batch_size: int = 1
    global_batch_size: int = 64
    max_length: int = 2048
    dataloader_num_workers: int = 4
    bf16: bool = True
    gradient_checkpointing: bool = True
    gradient_checkpointing_kwargs: Dict[str, Any] = field(default_factory=lambda: {'use_reentrant': False})
    max_grad_norm: float = 1.0
    num_train_epochs: int = 1
    max_steps: Optional[int] = None
    acceptance_only: bool = False
    acceptance_windows: int = 2
    num_clusters: int = 128
    assignment_tau: float = 0.07
    center_method: str = 'gmm'
    kmeans_num_iters: int = 10
    kmeans_init: str = 'kmeans++'
    kmeans_eps: float = 1e-6
    retrieval_tau: float = 0.02
    lambda_retrieval: float = 1.0
    lambda_retrieval_distill: float = 0.0
    retrieval_loss_mode: str = 'colpali_ce'
    retrieval_score_normalization: str = 'query_length'
    retrieval_distill_teacher_score_mode: str = 'full_page'
    retrieval_distill_temperature: float = 2.0
    retrieval_distill_topk: int = 15
    lambda_hit: float = 0.02
    hit_loss_mode: str = 'absolute'
    hit_entropy_margin: float = 0.2
    lambda_preserve: float = 0.0
    preserve_loss_mode: str = 'mse'
    preserve_teacher_score_mode: str = 'compressed'
    preserve_tau: float = 0.02
    teacher_score_doc_chunk_size: Optional[int] = 16
    gmm_num_workers: int = 1
    log_every_steps: int = 1
    seed: Optional[int] = None
    full_train_module_param_names: Sequence[str] = field(default_factory=list)
    full_train_module_learning_rate: Optional[float] = None
    intermediate_checkpoint_steps: Sequence[int] = field(default_factory=list)
    intermediate_checkpoint_dirs: Sequence[str] = field(default_factory=list)


class QASGCCTorchTraining:
    def __init__(self, config: QASGCCTorchTrainingConfig) -> None:
        self.config = config
        self.current_git_hash = os.popen('git rev-parse HEAD').read().strip()
        self.collator = VisualRetrieverCollator(processor=self.config.processor, max_length=self.config.max_length)
        self.train_dataset = self.config.train_dataset

        should_init_dist = (
            dist.is_available()
            and not dist.is_initialized()
            and int(os.environ.get('WORLD_SIZE', '1')) > 1
        )
        if should_init_dist:
            backend = 'nccl' if torch.cuda.is_available() else 'gloo'
            dist.init_process_group(backend=backend, init_method='env://')

        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        self.device = torch.device(f'cuda:{self.local_rank}' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            torch.cuda.set_device(self.device)

        if self.config.per_device_micro_batch_size != 1:
            raise ValueError('This trainer currently requires per_device_micro_batch_size=1 for replay correctness.')
        if self.config.hit_loss_mode not in {'absolute', 'contrastive', 'absolute_contrastive'}:
            raise ValueError(f'Unsupported hit_loss_mode: {self.config.hit_loss_mode}')
        if self.config.retrieval_loss_mode not in {'colpali_ce', 'symmetric_ce'}:
            raise ValueError(f'Unsupported retrieval_loss_mode: {self.config.retrieval_loss_mode}')
        if self.config.center_method != 'gmm':
            raise ValueError(f'Unsupported center_method: {self.config.center_method}')
        if self.config.retrieval_score_normalization not in {'query_length', 'none'}:
            raise ValueError(
                f'Unsupported retrieval_score_normalization: {self.config.retrieval_score_normalization}'
            )
        if self.config.preserve_loss_mode not in {'mse', 'kl', 'symmetric_kl', 'bidirectional_kl'}:
            raise ValueError(f'Unsupported preserve_loss_mode: {self.config.preserve_loss_mode}')
        if self.config.preserve_teacher_score_mode not in {'compressed', 'full_page'}:
            raise ValueError(f'Unsupported preserve_teacher_score_mode: {self.config.preserve_teacher_score_mode}')
        if self.config.retrieval_distill_teacher_score_mode not in {'compressed', 'full_page'}:
            raise ValueError(
                'Unsupported retrieval_distill_teacher_score_mode: '
                f'{self.config.retrieval_distill_teacher_score_mode}'
            )
        if self.config.lr_scheduler_type not in {'constant', 'linear', 'cosine'}:
            raise ValueError(f'Unsupported lr_scheduler_type: {self.config.lr_scheduler_type}')
        if self.config.preserve_tau <= 0:
            raise ValueError(f'preserve_tau must be > 0, got {self.config.preserve_tau}')
        if (
            self.config.teacher_score_doc_chunk_size is not None
            and self.config.teacher_score_doc_chunk_size <= 0
        ):
            raise ValueError(
                'teacher_score_doc_chunk_size must be > 0 or None, '
                f'got {self.config.teacher_score_doc_chunk_size}'
            )
        if self.config.retrieval_distill_temperature <= 0:
            raise ValueError(
                'retrieval_distill_temperature must be > 0, '
                f'got {self.config.retrieval_distill_temperature}'
            )
        if self.config.retrieval_distill_topk < 0:
            raise ValueError(f'retrieval_distill_topk must be >= 0, got {self.config.retrieval_distill_topk}')
        if self.config.full_train_module_param_names and self.config.full_train_module_learning_rate is None:
            raise ValueError(
                'full_train_module_learning_rate must be set when full_train_module_param_names is not empty.'
            )
        if len(self.config.intermediate_checkpoint_steps) != len(self.config.intermediate_checkpoint_dirs):
            raise ValueError(
                'intermediate_checkpoint_steps and intermediate_checkpoint_dirs must have identical lengths.'
            )

        self.samples_per_window_step = self.config.per_device_micro_batch_size * self.world_size
        if self.config.global_batch_size % self.samples_per_window_step != 0:
            raise ValueError(
                f'global_batch_size={self.config.global_batch_size} must be divisible by '
                f'per_device_micro_batch_size*world_size={self.samples_per_window_step}'
            )
        self.window_steps = self.config.global_batch_size // self.samples_per_window_step

        model = self.config.model
        model.to(self.device)
        if hasattr(model, 'mask_non_image_embeddings'):
            model.mask_non_image_embeddings = False
        if self.config.gradient_checkpointing:
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=self.config.gradient_checkpointing_kwargs
                )
            except Exception:
                pass

        self.model = model
        self.ddp_model = (
            DistributedDataParallel(model, device_ids=[self.local_rank], output_device=self.local_rank)
            if dist.is_initialized() and self.device.type == 'cuda'
            else model
        )
        self.model.train()
        if isinstance(self.ddp_model, DistributedDataParallel):
            self.ddp_model.train()

        self.compressor = QASGCCCompressor(
            num_clusters=self.config.num_clusters,
            assignment_tau=self.config.assignment_tau,
            center_method=self.config.center_method,
            kmeans_num_iters=self.config.kmeans_num_iters,
            kmeans_init=self.config.kmeans_init,
            kmeans_eps=self.config.kmeans_eps,
        ).to(self.device)
        self.compressor.train()

    def _is_rank0(self) -> bool:
        return self.rank == 0

    def _needs_teacher_forward(self) -> bool:
        return self.config.lambda_preserve > 0 or self.config.lambda_retrieval_distill > 0

    def _needs_full_page_teacher_scores(self) -> bool:
        return (
            (self.config.lambda_preserve > 0 and self.config.preserve_teacher_score_mode == 'full_page')
            or (
                self.config.lambda_retrieval_distill > 0
                and self.config.retrieval_distill_teacher_score_mode == 'full_page'
            )
        )

    def _model_unpads_pixel_values(self) -> bool:
        stack = [self.model]
        visited = set()
        while stack:
            candidate = stack.pop()
            if candidate is None or id(candidate) in visited:
                continue
            visited.add(id(candidate))
            if isinstance(candidate, (ColQwen3, ColQwen2_5)):
                return True
            for attr in ('base_model', 'model', 'module'):
                child = getattr(candidate, attr, None)
                if child is not None and child is not candidate:
                    stack.append(child)
        return False

    def _prepare_model_inputs(self, batch_inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self._model_unpads_pixel_values():
            return batch_inputs
        if 'pixel_values' not in batch_inputs:
            return batch_inputs

        pixel_values = batch_inputs['pixel_values']
        if not isinstance(pixel_values, torch.Tensor) or pixel_values.dim() != 3:
            return batch_inputs

        offsets = batch_inputs['image_grid_thw'].prod(dim=1).tolist()
        model_inputs = dict(batch_inputs)
        model_inputs['pixel_values'] = torch.cat(
            [pixel_sequence[:offset] for pixel_sequence, offset in zip(pixel_values, offsets)],
            dim=0,
        )
        return model_inputs

    def _save_intermediate_checkpoint(self, output_dir: str, step: int) -> None:
        if dist.is_initialized():
            dist.barrier()
        if self._is_rank0():
            print({'intermediate_checkpoint_step': step, 'intermediate_checkpoint_dir': output_dir}, flush=True)
            self.save(output_dir)
        if dist.is_initialized():
            dist.barrier()

    def _extract_embeddings(self, model_output) -> torch.Tensor:
        if isinstance(model_output, torch.Tensor):
            return model_output
        if hasattr(model_output, 'embeddings') and isinstance(model_output.embeddings, torch.Tensor):
            return model_output.embeddings
        if hasattr(model_output, 'last_hidden_state') and isinstance(model_output.last_hidden_state, torch.Tensor):
            return model_output.last_hidden_state
        if isinstance(model_output, dict):
            for key in ('embeddings', 'last_hidden_state', 'logits'):
                value = model_output.get(key)
                if isinstance(value, torch.Tensor):
                    return value
        if isinstance(model_output, (list, tuple)) and model_output and isinstance(model_output[0], torch.Tensor):
            return model_output[0]
        raise TypeError(f'Unsupported model output type for embeddings: {type(model_output)}')

    def _get_image_mask(self, batch_doc: Dict[str, torch.Tensor], embeddings_doc: torch.Tensor) -> torch.Tensor:
        image_token_id = getattr(self.config.processor, 'image_token_id', None)
        if image_token_id is None:
            raise AttributeError('Processor does not expose image_token_id')

        image_mask = batch_doc['input_ids'] == image_token_id
        if image_mask.shape[:2] != embeddings_doc.shape[:2]:
            raise ValueError(
                f'Image mask shape {tuple(image_mask.shape)} does not match embeddings {tuple(embeddings_doc.shape)}'
            )
        return image_mask

    def _extract_passage_tokens(self, batch_doc: Dict[str, torch.Tensor], embeddings_doc: torch.Tensor) -> List[torch.Tensor]:
        image_mask = self._get_image_mask(batch_doc, embeddings_doc)
        attention_mask = batch_doc.get('attention_mask')
        tokens: List[torch.Tensor] = []
        for index in range(embeddings_doc.shape[0]):
            token_mask = image_mask[index]
            if not token_mask.any():
                if attention_mask is None:
                    raise ValueError('Unable to identify active passage tokens')
                token_mask = attention_mask[index].bool()
            page_tokens = embeddings_doc[index][token_mask]
            if page_tokens.numel() == 0:
                raise ValueError(f'Encountered an empty passage embedding at batch index {index}')
            tokens.append(page_tokens)
        return tokens

    def _split_prefixed_inputs(self, batch: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
        prefix_len = len(prefix)
        return {key[prefix_len:]: value for key, value in batch.items() if key.startswith(prefix)}

    def _move_batch_to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {key: value.to(self.device, non_blocking=True) for key, value in batch.items()}

    def _trim_query_embeddings(self, query_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> List[torch.Tensor]:
        trimmed: List[torch.Tensor] = []
        for index in range(query_embeddings.shape[0]):
            mask = attention_mask[index].bool()
            if not mask.any():
                mask = torch.ones_like(mask, dtype=torch.bool)
            trimmed.append(query_embeddings[index][mask])
        return trimmed

    def _forward_microbatch(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        query_inputs = self._prepare_model_inputs(self._split_prefixed_inputs(batch, self.collator.query_prefix))
        doc_inputs = self._prepare_model_inputs(self._split_prefixed_inputs(batch, self.collator.pos_doc_prefix))

        query_outputs = self._extract_embeddings(self.ddp_model(**query_inputs))
        doc_outputs = self._extract_embeddings(self.ddp_model(**doc_inputs))

        query_tokens = self._trim_query_embeddings(query_outputs, query_inputs['attention_mask'])[0]
        page_tokens = self._extract_passage_tokens(doc_inputs, doc_outputs)[0]
        compressed, aux = self.compressor(page_tokens, return_aux=True)
        return query_tokens, page_tokens, compressed, aux

    def _forward_base_microbatch(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        was_model_training = self.model.training
        was_ddp_training = self.ddp_model.training
        self.model.eval()
        self.ddp_model.eval()
        disable_adapter = self.model.disable_adapter if hasattr(self.model, 'disable_adapter') else None
        try:
            with (disable_adapter() if disable_adapter is not None else nullcontext()):
                query_tokens, page_tokens, compressed, _ = self._forward_microbatch(batch)
        finally:
            if was_model_training:
                self.model.train()
            if was_ddp_training:
                self.ddp_model.train()
        return query_tokens, page_tokens, compressed

    def _make_cpu_record(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        cpu_rng_state = torch.get_rng_state().clone()
        cuda_rng_state = torch.cuda.get_rng_state(self.device).clone() if self.device.type == 'cuda' else None
        batch_device = self._move_batch_to_device(batch)
        autocast_enabled = self.config.bf16 and self.device.type == 'cuda'
        with torch.no_grad():
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=autocast_enabled):
                query_tokens, page_tokens, compressed, aux = self._forward_microbatch(batch_device)
                if self._needs_teacher_forward():
                    base_query_tokens, base_page_tokens, base_compressed = self._forward_base_microbatch(batch_device)
                else:
                    base_query_tokens, base_compressed = query_tokens, compressed
                    base_page_tokens = page_tokens

        return {
            'query': query_tokens.detach().cpu(),
            'page': page_tokens.detach().cpu(),
            'compressed': compressed.detach().cpu(),
            'base_query': base_query_tokens.detach().cpu(),
            'base_page': base_page_tokens.detach().cpu(),
            'base_compressed': base_compressed.detach().cpu(),
            'norm_entropy': aux['norm_entropy'].detach().cpu(),
            'pmax': aux['pmax'].detach().cpu(),
            'valid_mask': aux['valid_mask'].detach().cpu(),
            'batch': {key: value.detach().cpu() for key, value in batch.items()},
            'cpu_rng_state': cpu_rng_state,
            'cuda_rng_state': cuda_rng_state,
        }

    def _gather_window_payload(self, local_cache: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        payload = [
            {
                'rank': self.rank,
                'local_index': index,
                'query': record['query'],
                'compressed': record['compressed'],
                'base_query': record['base_query'],
                'base_page': (
                    record['base_page']
                    if self._needs_full_page_teacher_scores()
                    else None
                ),
                'base_compressed': record['base_compressed'],
            }
            for index, record in enumerate(local_cache)
        ]
        if not dist.is_initialized():
            return payload

        gathered: List[Optional[List[Dict[str, Any]]]] = [None for _ in range(self.world_size)]
        dist.all_gather_object(gathered, payload)
        global_payload: List[Dict[str, Any]] = []
        for rank_payload in gathered:
            assert rank_payload is not None
            global_payload.extend(rank_payload)
        return global_payload

    def _compute_retrieval_scores(
        self,
        queries: Sequence[torch.Tensor],
        docs: Sequence[torch.Tensor],
        score_normalization: Optional[str] = None,
        doc_chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        query_list = list(queries)
        doc_list = list(docs)
        if not query_list or not doc_list:
            raise ValueError('queries and docs must be non-empty when computing retrieval scores.')

        q_pad = torch.nn.utils.rnn.pad_sequence(query_list, batch_first=True, padding_value=0.0)

        query_lengths = torch.tensor(
            [query.shape[0] for query in query_list],
            device=self.device,
            dtype=torch.float32,
        ).clamp_min(1)

        def score_doc_chunk(doc_chunk: Sequence[torch.Tensor]) -> torch.Tensor:
            d_pad = torch.nn.utils.rnn.pad_sequence(list(doc_chunk), batch_first=True, padding_value=0.0)
            doc_lengths = torch.tensor(
                [doc.shape[0] for doc in doc_chunk],
                device=self.device,
                dtype=torch.long,
            ).clamp_min(1)
            doc_positions = torch.arange(d_pad.shape[1], device=self.device).unsqueeze(0)
            doc_mask = doc_positions < doc_lengths.unsqueeze(1)

            scores_raw = torch.einsum('bnd,csd->bcns', q_pad, d_pad)
            scores_raw = scores_raw.masked_fill(
                ~doc_mask.unsqueeze(0).unsqueeze(2),
                torch.finfo(scores_raw.dtype).min,
            )
            return scores_raw.amax(dim=3).sum(dim=2)

        if doc_chunk_size is None or doc_chunk_size >= len(doc_list):
            scores = score_doc_chunk(doc_list)
        else:
            scores = torch.cat(
                [
                    score_doc_chunk(doc_list[start:start + doc_chunk_size])
                    for start in range(0, len(doc_list), doc_chunk_size)
                ],
                dim=1,
            )

        normalization = score_normalization or self.config.retrieval_score_normalization
        if normalization == 'query_length':
            return scores / query_lengths.unsqueeze(1)
        if normalization == 'none':
            return scores
        raise ValueError(f'Unsupported score_normalization: {normalization}')

    def _window_stats(self, local_cache: Sequence[Dict[str, Any]]) -> Dict[str, float]:
        hit_entropy_values: List[float] = []
        nonhit_entropy_values: List[float] = []
        hit_pmax_values: List[float] = []
        nonhit_pmax_values: List[float] = []
        empty_clusters: List[float] = []
        valid_clusters: List[float] = []
        entropy_values: List[float] = []
        pmax_values: List[float] = []

        for record in local_cache:
            attribution = compute_hard_hit_attribution(record['query'], record['page'])
            entropy = record['norm_entropy']
            pmax = record['pmax']
            hit_mask = attribution > 0
            nonhit_mask = ~hit_mask
            if hit_mask.any():
                hit_entropy_values.append(float(entropy[hit_mask].mean().item()))
                hit_pmax_values.append(float(pmax[hit_mask].mean().item()))
            if nonhit_mask.any():
                nonhit_entropy_values.append(float(entropy[nonhit_mask].mean().item()))
                nonhit_pmax_values.append(float(pmax[nonhit_mask].mean().item()))
            empty_clusters.append(float((~record['valid_mask']).sum().item()))
            valid_clusters.append(float(record['valid_mask'].sum().item()))
            entropy_values.append(float(entropy.mean().item()))
            pmax_values.append(float(pmax.mean().item()))

        stats = {
            'assign_entropy_mean': sum(entropy_values) / len(entropy_values),
            'assign_pmax_mean': sum(pmax_values) / len(pmax_values),
            'assign_hit_entropy_mean': sum(hit_entropy_values) / len(hit_entropy_values) if hit_entropy_values else 0.0,
            'assign_nonhit_entropy_mean': sum(nonhit_entropy_values) / len(nonhit_entropy_values) if nonhit_entropy_values else 0.0,
            'assign_hit_pmax_mean': sum(hit_pmax_values) / len(hit_pmax_values) if hit_pmax_values else 0.0,
            'assign_nonhit_pmax_mean': sum(nonhit_pmax_values) / len(nonhit_pmax_values) if nonhit_pmax_values else 0.0,
            'cluster_empty': sum(empty_clusters) / len(empty_clusters),
            'cluster_valid': sum(valid_clusters) / len(valid_clusters),
        }
        stats['assign_hit_entropy_gap'] = stats['assign_hit_entropy_mean'] - stats['assign_nonhit_entropy_mean']
        stats['assign_hit_pmax_gap'] = stats['assign_hit_pmax_mean'] - stats['assign_nonhit_pmax_mean']
        if dist.is_initialized():
            for key, value in list(stats.items()):
                tensor = torch.tensor(value, dtype=torch.float32, device=self.device)
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                stats[key] = float((tensor / self.world_size).item())
        return stats

    def _compute_hit_loss(self, norm_entropy: torch.Tensor, attribution: torch.Tensor) -> torch.Tensor:
        if self.config.hit_loss_mode == 'absolute':
            return hit_entropy_loss(norm_entropy, attribution, margin=self.config.hit_entropy_margin)
        if self.config.hit_loss_mode == 'contrastive':
            return hit_contrastive_entropy_loss(norm_entropy, attribution, margin=self.config.hit_entropy_margin)
        return 0.5 * (
            hit_entropy_loss(norm_entropy, attribution, margin=self.config.hit_entropy_margin)
            + hit_contrastive_entropy_loss(norm_entropy, attribution, margin=self.config.hit_entropy_margin)
        )

    def _compute_preserve_loss(self, scores: torch.Tensor, teacher_scores: torch.Tensor) -> torch.Tensor:
        if self.config.lambda_preserve <= 0:
            return torch.zeros((), dtype=scores.dtype, device=scores.device)
        teacher_scores = teacher_scores.to(device=scores.device, dtype=scores.dtype).detach()
        if self.config.preserve_loss_mode == 'mse':
            return F.mse_loss(scores, teacher_scores)

        tau = self.config.preserve_tau
        teacher_probs = F.softmax(teacher_scores / tau, dim=-1)
        student_log_probs = F.log_softmax(scores / tau, dim=-1)
        forward_kl = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')
        if self.config.preserve_loss_mode == 'kl':
            return forward_kl

        if self.config.preserve_loss_mode == 'bidirectional_kl':
            teacher_col_probs = F.softmax(teacher_scores.transpose(0, 1) / tau, dim=-1)
            student_col_log_probs = F.log_softmax(scores.transpose(0, 1) / tau, dim=-1)
            column_kl = F.kl_div(student_col_log_probs, teacher_col_probs, reduction='batchmean')
            return 0.5 * (forward_kl + column_kl)

        student_probs = F.softmax(scores / tau, dim=-1)
        teacher_log_probs = F.log_softmax(teacher_scores / tau, dim=-1)
        reverse_kl = F.kl_div(teacher_log_probs, student_probs, reduction='batchmean')
        return 0.5 * (forward_kl + reverse_kl)

    def _compute_retrieval_loss(self, scores: torch.Tensor) -> torch.Tensor:
        labels = torch.arange(scores.shape[0], device=scores.device)
        query_to_doc = F.cross_entropy(scores / self.config.retrieval_tau, labels)
        if self.config.retrieval_loss_mode == 'colpali_ce':
            return query_to_doc
        doc_to_query = F.cross_entropy(scores.transpose(0, 1) / self.config.retrieval_tau, labels)
        return 0.5 * (query_to_doc + doc_to_query)

    def _compute_retrieval_distill_loss(self, scores: torch.Tensor, teacher_scores: torch.Tensor) -> torch.Tensor:
        if self.config.lambda_retrieval_distill <= 0:
            return torch.zeros((), dtype=scores.dtype, device=scores.device)

        teacher_scores = teacher_scores.to(device=scores.device, dtype=scores.dtype).detach()
        num_docs = teacher_scores.shape[1]
        if num_docs == 0:
            return torch.zeros((), dtype=scores.dtype, device=scores.device)

        diagonal = torch.arange(num_docs, device=scores.device)
        if num_docs == 1 or self.config.retrieval_distill_topk == 0:
            candidate_indices = diagonal.unsqueeze(1)
        else:
            teacher_negatives = teacher_scores.clone()
            teacher_negatives[diagonal, diagonal] = torch.finfo(teacher_negatives.dtype).min
            topk = min(self.config.retrieval_distill_topk, num_docs - 1)
            topk_indices = torch.topk(teacher_negatives, k=topk, dim=1).indices
            candidate_indices = torch.cat([diagonal.unsqueeze(1), topk_indices], dim=1)

        student_selected = scores.gather(1, candidate_indices)
        teacher_selected = teacher_scores.gather(1, candidate_indices)
        temperature = self.config.retrieval_distill_temperature
        student_log_probs = F.log_softmax(student_selected / temperature, dim=1)
        teacher_probs = F.softmax(teacher_selected / temperature, dim=1)
        return F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')

    def _score_stats(self, scores: torch.Tensor, prefix: str) -> Dict[str, float]:
        with torch.no_grad():
            detached = scores.detach().to(torch.float32)
            diag = torch.diagonal(detached)
            if detached.numel() > diag.numel():
                offdiag_mask = ~torch.eye(
                    detached.shape[0],
                    detached.shape[1],
                    dtype=torch.bool,
                    device=detached.device,
                )
                negatives = detached[offdiag_mask]
            else:
                negatives = detached.new_empty((0,))

            neg_mean = float(negatives.mean().item()) if negatives.numel() else 0.0
            neg_max = float(negatives.max().item()) if negatives.numel() else 0.0
            pos_mean = float(diag.mean().item()) if diag.numel() else 0.0
            return {
                f'{prefix}_pos_mean': pos_mean,
                f'{prefix}_neg_mean': neg_mean,
                f'{prefix}_neg_max': neg_max,
                f'{prefix}_pos_minus_neg_mean': pos_mean - neg_mean,
                f'{prefix}_std': float(detached.std(unbiased=False).item()) if detached.numel() else 0.0,
            }

    def _compute_window_loss(self, local_cache: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, torch.Tensor]], Dict[str, float]]:
        global_payload = self._gather_window_payload(local_cache)
        global_queries: List[torch.Tensor] = []
        global_docs: List[torch.Tensor] = []
        global_base_queries: List[torch.Tensor] = []
        global_base_pages: List[torch.Tensor] = []
        global_base_docs: List[torch.Tensor] = []
        local_slots: List[Dict[str, Any]] = []

        for record in global_payload:
            is_local = record['rank'] == self.rank
            query_leaf = record['query'].to(self.device, dtype=torch.float32).detach()
            doc_leaf = record['compressed'].to(self.device, dtype=torch.float32).detach()
            if is_local:
                query_leaf.requires_grad_(True)
                doc_leaf.requires_grad_(True)
                entropy_leaf = local_cache[record['local_index']]['norm_entropy'].to(self.device, dtype=torch.float32).detach()
                entropy_leaf.requires_grad_(True)
                local_slots.append(
                    {
                        'local_index': record['local_index'],
                        'query_leaf': query_leaf,
                        'doc_leaf': doc_leaf,
                        'entropy_leaf': entropy_leaf,
                        'cache': local_cache[record['local_index']],
                    }
                )
            global_queries.append(query_leaf)
            global_docs.append(doc_leaf)
            global_base_queries.append(record['base_query'].to(self.device, dtype=torch.float32).detach())
            if self._needs_full_page_teacher_scores():
                if record.get('base_page') is None:
                    raise ValueError('base_page is required when a teacher score mode requests full_page')
                global_base_pages.append(record['base_page'].to(self.device, dtype=torch.float32).detach())
            global_base_docs.append(record['base_compressed'].to(self.device, dtype=torch.float32).detach())

        scores = self._compute_retrieval_scores(global_queries, global_docs)
        with torch.no_grad():
            preserve_teacher_scores: Optional[torch.Tensor] = None
            distill_teacher_scores: Optional[torch.Tensor] = None
            if self.config.lambda_preserve > 0:
                preserve_teacher_docs = (
                    global_base_pages
                    if self.config.preserve_teacher_score_mode == 'full_page'
                    else global_base_docs
                )
                preserve_teacher_scores = self._compute_retrieval_scores(
                    global_base_queries,
                    preserve_teacher_docs,
                    doc_chunk_size=(
                        self.config.teacher_score_doc_chunk_size
                        if self.config.preserve_teacher_score_mode == 'full_page'
                        else None
                    ),
                )
            if self.config.lambda_retrieval_distill > 0:
                if (
                    preserve_teacher_scores is not None
                    and self.config.retrieval_distill_teacher_score_mode == self.config.preserve_teacher_score_mode
                ):
                    distill_teacher_scores = preserve_teacher_scores
                else:
                    distill_teacher_docs = (
                        global_base_pages
                        if self.config.retrieval_distill_teacher_score_mode == 'full_page'
                        else global_base_docs
                    )
                    distill_teacher_scores = self._compute_retrieval_scores(
                        global_base_queries,
                        distill_teacher_docs,
                        doc_chunk_size=(
                            self.config.teacher_score_doc_chunk_size
                            if self.config.retrieval_distill_teacher_score_mode == 'full_page'
                            else None
                        ),
                    )
            if preserve_teacher_scores is None:
                preserve_teacher_scores = distill_teacher_scores if distill_teacher_scores is not None else scores.detach()
            if distill_teacher_scores is None:
                distill_teacher_scores = preserve_teacher_scores
        loss_ret_anchor = self._compute_retrieval_loss(scores)
        loss_ret_distill = self._compute_retrieval_distill_loss(scores, distill_teacher_scores)
        loss_preserve = self._compute_preserve_loss(scores, preserve_teacher_scores)

        hit_losses: List[torch.Tensor] = []
        for slot in local_slots:
            attribution = compute_hard_hit_attribution(
                slot['cache']['query'].to(self.device, dtype=torch.float32),
                slot['cache']['page'].to(self.device, dtype=torch.float32),
            )
            hit_losses.append(self._compute_hit_loss(slot['entropy_leaf'], attribution))
        loss_hit = torch.stack(hit_losses).mean() if hit_losses else torch.zeros((), device=self.device)
        loss_total = (
            self.config.lambda_retrieval * loss_ret_anchor
            + self.config.lambda_retrieval_distill * loss_ret_distill
            + self.config.lambda_hit * loss_hit
            + self.config.lambda_preserve * loss_preserve
        )
        retrieval_scale = float(self.world_size) if dist.is_initialized() else 1.0
        backward_loss = (
            (
                self.config.lambda_retrieval * loss_ret_anchor
                + self.config.lambda_retrieval_distill * loss_ret_distill
                + self.config.lambda_preserve * loss_preserve
            ) * retrieval_scale
            + (self.config.lambda_hit * loss_hit)
        )
        backward_loss.backward()

        grad_map: Dict[str, Dict[str, torch.Tensor]] = {}
        for slot in local_slots:
            local_index = str(slot['local_index'])
            grad_map[local_index] = {
                'query': slot['query_leaf'].grad.detach().cpu(),
                'doc': slot['doc_leaf'].grad.detach().cpu(),
                'entropy': (
                    slot['entropy_leaf'].grad.detach().cpu()
                    if slot['entropy_leaf'].grad is not None
                    else torch.zeros_like(slot['entropy_leaf']).cpu()
                ),
            }

        stats = self._window_stats(local_cache)
        stats.update(
            {
                'loss_total': float(loss_total.detach().item()),
                'loss_ret': float((loss_ret_anchor + loss_ret_distill).detach().item()),
                'loss_ret_weighted': float(
                    (
                        self.config.lambda_retrieval * loss_ret_anchor
                        + self.config.lambda_retrieval_distill * loss_ret_distill
                    ).detach().item()
                ),
                'loss_ret_anchor': float(loss_ret_anchor.detach().item()),
                'loss_ret_anchor_weighted': float((self.config.lambda_retrieval * loss_ret_anchor).detach().item()),
                'loss_ret_distill': float(loss_ret_distill.detach().item()),
                'loss_ret_distill_weighted': float(
                    (self.config.lambda_retrieval_distill * loss_ret_distill).detach().item()
                ),
                'loss_hit': float(loss_hit.detach().item()),
                'loss_hit_weighted': float((self.config.lambda_hit * loss_hit).detach().item()),
                'loss_preserve': float(loss_preserve.detach().item()),
                'loss_preserve_weighted': float((self.config.lambda_preserve * loss_preserve).detach().item()),
                'train_global_batch_size': float(self.config.global_batch_size),
                'train_window_steps': float(self.window_steps),
                'train_retrieval_pool_size': float(scores.shape[0]),
                'train_lambda_retrieval': float(self.config.lambda_retrieval),
                'train_lambda_retrieval_distill': float(self.config.lambda_retrieval_distill),
                'train_lambda_hit': float(self.config.lambda_hit),
                'train_lambda_preserve': float(self.config.lambda_preserve),
                'train_center_method': self.config.center_method,
                'train_retrieval_loss_mode': self.config.retrieval_loss_mode,
                'train_score_normalization': self.config.retrieval_score_normalization,
                'train_teacher_score_mode': self.config.preserve_teacher_score_mode,
                'train_teacher_score_doc_chunk_size': (
                    float(self.config.teacher_score_doc_chunk_size)
                    if self.config.teacher_score_doc_chunk_size is not None
                    else 0.0
                ),
                'train_distill_teacher_score_mode': self.config.retrieval_distill_teacher_score_mode,
                'train_distill_topk': float(self.config.retrieval_distill_topk),
                'train_distill_temperature': float(self.config.retrieval_distill_temperature),
            }
        )
        stats.update(self._score_stats(scores, prefix='score/student'))
        stats.update(self._score_stats(preserve_teacher_scores, prefix='score/teacher'))
        stats.update(self._score_stats(distill_teacher_scores, prefix='score/distill_teacher'))
        return grad_map, stats

    def _replay_and_step(
        self,
        local_cache: Sequence[Dict[str, Any]],
        grad_map: Dict[str, Dict[str, torch.Tensor]],
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LambdaLR],
    ) -> float:
        optimizer.zero_grad(set_to_none=True)
        autocast_enabled = self.config.bf16 and self.device.type == 'cuda'

        for index, record in enumerate(local_cache):
            torch.set_rng_state(record['cpu_rng_state'])
            if self.device.type == 'cuda' and record['cuda_rng_state'] is not None:
                torch.cuda.set_rng_state(record['cuda_rng_state'], self.device)

            batch_device = self._move_batch_to_device(record['batch'])
            use_no_sync = isinstance(self.ddp_model, DistributedDataParallel) and index < (len(local_cache) - 1)
            sync_context = self.ddp_model.no_sync() if use_no_sync else nullcontext()

            with sync_context:
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=autocast_enabled):
                    query_tokens, _, compressed, aux = self._forward_microbatch(batch_device)
                    sample_grad = grad_map[str(index)]
                    surrogate = (
                        (query_tokens.to(torch.float32) * sample_grad['query'].to(self.device)).sum()
                        + (compressed.to(torch.float32) * sample_grad['doc'].to(self.device)).sum()
                        + (aux['norm_entropy'].to(torch.float32) * sample_grad['entropy'].to(self.device)).sum()
                    )
                surrogate.backward()

        params = [param for param in self.model.parameters() if param.requires_grad]
        if self.config.max_grad_norm is not None and self.config.max_grad_norm > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, max_norm=self.config.max_grad_norm).item())
        else:
            grad_norm_sq = 0.0
            for param in params:
                if param.grad is None:
                    continue
                grad_norm_sq += float(param.grad.detach().to(torch.float32).pow(2).sum().item())
            grad_norm = grad_norm_sq ** 0.5
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        return grad_norm

    def _build_scheduler(self, optimizer: torch.optim.Optimizer, total_steps: Optional[int]):
        if self.config.warmup_steps <= 0 and self.config.lr_scheduler_type == 'constant':
            return None
        if self.config.lr_scheduler_type in {'linear', 'cosine'} and (total_steps is None or total_steps <= 0):
            raise ValueError(f'{self.config.lr_scheduler_type} scheduler requires a positive total step count.')

        def lr_lambda(current_step: int) -> float:
            if current_step < self.config.warmup_steps:
                return float(current_step + 1) / float(max(1, self.config.warmup_steps))
            if self.config.lr_scheduler_type == 'constant':
                return 1.0
            assert total_steps is not None
            decay_steps = max(1, total_steps - self.config.warmup_steps)
            decay_progress = min(1.0, max(0.0, (current_step - self.config.warmup_steps) / decay_steps))
            if self.config.lr_scheduler_type == 'linear':
                return max(0.0, 1.0 - decay_progress)
            return 0.5 * (1.0 + math.cos(math.pi * decay_progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def train(self) -> Dict[str, float]:
        sampler = (
            DistributedSampler(
                self.train_dataset,
                drop_last=True,
                shuffle=True,
                seed=int(self.config.seed) if self.config.seed is not None else 0,
            )
            if dist.is_initialized()
            else None
        )
        generator = None
        if self.config.seed is not None:
            generator = torch.Generator()
            generator.manual_seed(int(self.config.seed))
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.per_device_micro_batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            collate_fn=self.collator,
            num_workers=self.config.dataloader_num_workers,
            pin_memory=True,
            drop_last=True,
            generator=generator,
        )
        target_steps = self.config.acceptance_windows if self.config.acceptance_only else self.config.max_steps
        global_step = 0
        last_stats: Dict[str, float] = {}
        windows_per_epoch = len(train_loader) // self.window_steps
        total_planned_steps = target_steps if target_steps is not None else (windows_per_epoch * self.config.num_train_epochs)
        full_train_param_names = set(self.config.full_train_module_param_names)
        named_trainable_params = [
            (name, param)
            for name, param in self.model.named_parameters()
            if param.requires_grad
        ]
        default_params = [
            param
            for name, param in named_trainable_params
            if name not in full_train_param_names
        ]
        full_train_params = [
            param
            for name, param in named_trainable_params
            if name in full_train_param_names
        ]
        optimizer_param_groups = []
        if default_params:
            optimizer_param_groups.append({
                'params': default_params,
                'lr': self.config.learning_rate,
                'weight_decay': self.config.weight_decay,
            })
        if full_train_params:
            optimizer_param_groups.append({
                'params': full_train_params,
                'lr': float(self.config.full_train_module_learning_rate),
                'weight_decay': self.config.weight_decay,
            })
        if self._is_rank0():
            print({
                'optimizer_group_summary': {
                    'default_param_count': len(default_params),
                    'default_lr': self.config.learning_rate,
                    'full_train_param_count': len(full_train_params),
                    'full_train_lr': self.config.full_train_module_learning_rate,
                }
            })
        optimizer = torch.optim.AdamW(optimizer_param_groups)
        scheduler = self._build_scheduler(optimizer, total_planned_steps)
        progress = tqdm(disable=not self._is_rank0(), desc='QAS-GCC train', total=total_planned_steps if total_planned_steps > 0 else None)
        intermediate_checkpoint_map: Dict[int, List[str]] = {}
        for step, output_dir in zip(self.config.intermediate_checkpoint_steps, self.config.intermediate_checkpoint_dirs):
            intermediate_checkpoint_map.setdefault(int(step), []).append(str(output_dir))

        for epoch in range(self.config.num_train_epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            iterator = iter(train_loader)

            while True:
                local_cache: List[Dict[str, Any]] = []
                for _ in range(self.window_steps):
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        batch = None
                    if batch is None:
                        break
                    local_cache.append(self._make_cpu_record(batch))

                if len(local_cache) != self.window_steps:
                    if self._is_rank0():
                        print('Stopping because there are not enough samples to fill a full retrieval window.')
                    progress.close()
                    return last_stats

                window_start_time = time.perf_counter()
                grad_map, last_stats = self._compute_window_loss(local_cache)
                grad_norm = self._replay_and_step(local_cache, grad_map, optimizer, scheduler)
                window_time_sec = time.perf_counter() - window_start_time
                global_step += 1

                current_lr = float(optimizer.param_groups[0]['lr'])
                last_stats.update({
                    'grad_norm': grad_norm,
                    'lr': current_lr,
                    'full_train_module_lr': (
                        float(optimizer.param_groups[1]['lr'])
                        if len(optimizer.param_groups) > 1
                        else current_lr
                    ),
                    'window_time_sec': window_time_sec,
                    'samples_seen': float(global_step * self.config.global_batch_size),
                    'epoch': float(epoch + 1),
                    'epoch_step': float((global_step - 1) % max(windows_per_epoch, 1) + 1),
                    'epoch_total_steps': float(max(windows_per_epoch, 1)),
                    'global_total_steps': float(total_planned_steps) if total_planned_steps is not None else -1.0,
                })

                if self._is_rank0() and global_step % self.config.log_every_steps == 0:
                    print(
                        {
                            'epoch': int(last_stats['epoch']),
                            'step': global_step,
                            'epoch_step': int(last_stats['epoch_step']),
                            'epoch_total_steps': int(last_stats['epoch_total_steps']),
                            'global_total_steps': int(last_stats['global_total_steps']) if last_stats['global_total_steps'] > 0 else None,
                            'samples_seen': int(last_stats['samples_seen']),
                            'loss/total': last_stats['loss_total'],
                            'loss/ret': last_stats['loss_ret'],
                            'loss/ret_weighted': last_stats['loss_ret_weighted'],
                            'loss/ret_anchor': last_stats['loss_ret_anchor'],
                            'loss/ret_anchor_weighted': last_stats['loss_ret_anchor_weighted'],
                            'loss/ret_distill': last_stats['loss_ret_distill'],
                            'loss/ret_distill_weighted': last_stats['loss_ret_distill_weighted'],
                            'loss/hit': last_stats['loss_hit'],
                            'loss/hit_weighted': last_stats['loss_hit_weighted'],
                            'loss/preserve': last_stats['loss_preserve'],
                            'loss/preserve_weighted': last_stats['loss_preserve_weighted'],
                            'optim/lr': last_stats['lr'],
                            'optim/grad_norm': last_stats['grad_norm'],
                            'perf/window_time_sec': last_stats['window_time_sec'],
                            'assign/entropy_mean': last_stats['assign_entropy_mean'],
                            'assign/hit_entropy_mean': last_stats['assign_hit_entropy_mean'],
                            'assign/nonhit_entropy_mean': last_stats['assign_nonhit_entropy_mean'],
                            'assign/hit_entropy_gap': last_stats['assign_hit_entropy_gap'],
                            'assign/pmax_mean': last_stats['assign_pmax_mean'],
                            'assign/hit_pmax_mean': last_stats['assign_hit_pmax_mean'],
                            'assign/nonhit_pmax_mean': last_stats['assign_nonhit_pmax_mean'],
                            'assign/hit_pmax_gap': last_stats['assign_hit_pmax_gap'],
                            'cluster/num_valid_clusters': last_stats['cluster_valid'],
                            'cluster/empty_clusters': last_stats['cluster_empty'],
                            'train/global_batch_size': last_stats['train_global_batch_size'],
                            'train/window_steps': last_stats['train_window_steps'],
                            'train/retrieval_pool_size': last_stats['train_retrieval_pool_size'],
                            'train/lambda_retrieval': last_stats['train_lambda_retrieval'],
                            'train/lambda_retrieval_distill': last_stats['train_lambda_retrieval_distill'],
                            'train/lambda_hit': last_stats['train_lambda_hit'],
                            'train/lambda_preserve': last_stats['train_lambda_preserve'],
                            'train/retrieval_loss_mode': last_stats['train_retrieval_loss_mode'],
                            'train/score_normalization': last_stats['train_score_normalization'],
                            'train/teacher_score_mode': last_stats['train_teacher_score_mode'],
                            'train/distill_teacher_score_mode': last_stats['train_distill_teacher_score_mode'],
                            'train/distill_topk': last_stats['train_distill_topk'],
                            'train/distill_temperature': last_stats['train_distill_temperature'],
                            'score/student_pos_mean': last_stats['score/student_pos_mean'],
                            'score/student_neg_mean': last_stats['score/student_neg_mean'],
                            'score/student_neg_max': last_stats['score/student_neg_max'],
                            'score/student_pos_minus_neg_mean': last_stats['score/student_pos_minus_neg_mean'],
                            'score/student_std': last_stats['score/student_std'],
                            'score/teacher_pos_mean': last_stats['score/teacher_pos_mean'],
                            'score/teacher_neg_mean': last_stats['score/teacher_neg_mean'],
                            'score/teacher_neg_max': last_stats['score/teacher_neg_max'],
                            'score/teacher_pos_minus_neg_mean': last_stats['score/teacher_pos_minus_neg_mean'],
                            'score/teacher_std': last_stats['score/teacher_std'],
                            'score/distill_teacher_pos_mean': last_stats['score/distill_teacher_pos_mean'],
                            'score/distill_teacher_neg_mean': last_stats['score/distill_teacher_neg_mean'],
                            'score/distill_teacher_neg_max': last_stats['score/distill_teacher_neg_max'],
                            'score/distill_teacher_pos_minus_neg_mean': last_stats['score/distill_teacher_pos_minus_neg_mean'],
                            'score/distill_teacher_std': last_stats['score/distill_teacher_std'],
                        },
                        flush=True,
                    )
                    progress.update(1)

                if global_step in intermediate_checkpoint_map:
                    for output_dir in intermediate_checkpoint_map[global_step]:
                        self._save_intermediate_checkpoint(output_dir, global_step)

                if target_steps is not None and global_step >= target_steps:
                    progress.close()
                    return last_stats

        progress.close()
        return last_stats

    def save(self, output_dir: Optional[str] = None) -> None:
        target_dir = output_dir or self.config.output_dir
        os.makedirs(target_dir, exist_ok=True)
        self.model.save_pretrained(target_dir)
        self.config.processor.save_pretrained(target_dir)
        with open(f'{target_dir}/git_hash.txt', 'w', encoding='utf-8') as file_obj:
            file_obj.write(self.current_git_hash)

    def shutdown(self) -> None:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
