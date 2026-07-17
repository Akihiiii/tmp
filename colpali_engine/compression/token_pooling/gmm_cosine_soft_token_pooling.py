from concurrent.futures import ThreadPoolExecutor
import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture

from colpali_engine.compression.token_pooling.base_token_pooling import BaseTokenPooler, ClusterMap, StatsDict
from colpali_engine.compression.token_pooling.gmm_token_pooling import _build_cluster_id_to_indices, _normalize_rows


def _compute_token_weights(
    P: torch.Tensor,
    aggregation_weight_mode: str,
    aggregation_alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    pmax = P.max(dim=-1).values
    if aggregation_weight_mode == 'pmax':
        weights = pmax
    elif aggregation_weight_mode == 'alpha_pmax':
        weights = aggregation_alpha + (1.0 - aggregation_alpha) * pmax
    else:
        raise ValueError(f'Unsupported aggregation_weight_mode: {aggregation_weight_mode}')
    return weights, pmax


def _compute_assignment_stats(
    P: torch.Tensor,
    hard_assign: torch.Tensor,
    K: int,
    temperature: float,
    eps: float,
    aggregation_weight_mode: str,
    aggregation_alpha: float,
) -> StatsDict:
    weights, pmax = _compute_token_weights(P, aggregation_weight_mode=aggregation_weight_mode, aggregation_alpha=aggregation_alpha)
    counts = torch.bincount(hard_assign, minlength=K).to(torch.float32)
    empty_ratio = (counts == 0).to(torch.float32).mean().item() if K > 0 else 0.0

    probs = P.clamp_min(eps)
    entropy = -(probs * probs.log()).sum(dim=-1)
    entropy_norm = math.log(max(K, 2)) if K > 1 else 1.0

    return {
        'assignment_method': 'gmm_cosine_soft',
        'gmm_cosine_soft_temperature': float(temperature),
        'gmm_cosine_soft_weight_mode': aggregation_weight_mode,
        'gmm_cosine_soft_alpha': float(aggregation_alpha),
        'mean_pmax': float(pmax.mean().item()),
        'min_pmax': float(pmax.min().item()),
        'max_pmax': float(pmax.max().item()),
        'mean_entropy': float((entropy / entropy_norm).mean().item()) if K > 1 else 0.0,
        'empty_cluster_ratio': float(empty_ratio),
        'cluster_size_min': float(counts.min().item()) if counts.numel() > 0 else 0.0,
        'cluster_size_max': float(counts.max().item()) if counts.numel() > 0 else 0.0,
        'cluster_size_mean': float(counts.mean().item()) if counts.numel() > 0 else 0.0,
        'mean_weight': float(weights.mean().item()),
        'min_weight': float(weights.min().item()),
        'max_weight': float(weights.max().item()),
    }


class GMMCosineSoftTokenPooler(BaseTokenPooler):
    """GMM clustering with cosine-similarity soft assignment and configurable aggregation weights."""

    def _pool_embeddings_impl(
        self,
        embeddings: List[torch.Tensor],
        n_components: int = 128,
        covariance_type: str = 'diag',
        random_state: int = 0,
        reg_covar: float = 1e-6,
        max_iter: int = 100,
        init_params: str = 'kmeans',
        soft_temperature: float = 0.2,
        eps: float = 1e-6,
        aggregation_weight_mode: str = 'pmax',
        aggregation_alpha: float = 0.0,
        num_workers: Optional[int] = None,
    ) -> Tuple[List[torch.Tensor], List[ClusterMap], List[StatsDict]]:
        kwargs = {
            'n_components': n_components,
            'covariance_type': covariance_type,
            'random_state': random_state,
            'reg_covar': reg_covar,
            'max_iter': max_iter,
            'init_params': init_params,
            'soft_temperature': soft_temperature,
            'eps': eps,
            'aggregation_weight_mode': aggregation_weight_mode,
            'aggregation_alpha': aggregation_alpha,
        }

        if num_workers and num_workers > 1:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                results = list(executor.map(lambda emb: self._pool_single_embedding(emb, **kwargs), embeddings))
        else:
            results = [self._pool_single_embedding(embedding, **kwargs) for embedding in embeddings]

        pooled_embeddings = [result[0] for result in results]
        cluster_id_to_indices = [result[1] for result in results]
        stats = [result[2] for result in results]
        return pooled_embeddings, cluster_id_to_indices, stats

    def _pool_single_embedding(
        self,
        embedding: torch.Tensor,
        n_components: int,
        covariance_type: str,
        random_state: int,
        reg_covar: float,
        max_iter: int,
        init_params: str,
        soft_temperature: float,
        eps: float,
        aggregation_weight_mode: str,
        aggregation_alpha: float,
    ) -> Tuple[torch.Tensor, ClusterMap, StatsDict]:
        if embedding.dim() != 2:
            raise ValueError('Expected a 2D token embedding tensor')
        if embedding.shape[0] == 0:
            raise ValueError('Cannot pool an empty token sequence')
        if soft_temperature <= 0.0:
            raise ValueError(f'soft_temperature must be > 0, got {soft_temperature}')

        K = min(int(n_components), int(embedding.shape[0]))
        if K < 1:
            raise ValueError(f'n_components must be >= 1, got {n_components}')

        x = embedding.to(device='cpu', dtype=torch.float32)
        if K == 1:
            pooled = _normalize_rows(x.mean(dim=0, keepdim=True), eps=eps).to(device=embedding.device, dtype=embedding.dtype)
            cluster_map = {0: (torch.arange(embedding.shape[0], dtype=torch.long, device=embedding.device),)}
            P = torch.ones((embedding.shape[0], 1), dtype=torch.float32)
            hard_assign = torch.zeros((embedding.shape[0],), dtype=torch.long)
            stats = _compute_assignment_stats(
                P=P,
                hard_assign=hard_assign,
                K=1,
                temperature=soft_temperature,
                eps=eps,
                aggregation_weight_mode=aggregation_weight_mode,
                aggregation_alpha=aggregation_alpha,
            )
            return pooled, cluster_map, stats

        gmm = GaussianMixture(
            n_components=K,
            covariance_type=covariance_type,
            random_state=random_state,
            reg_covar=reg_covar,
            max_iter=max_iter,
            init_params=init_params,
        )
        gmm.fit(x.numpy())
        centers = torch.from_numpy(np.asarray(gmm.means_, dtype=np.float32))
        x_norm = _normalize_rows(x, eps=eps)
        centers_norm = _normalize_rows(centers, eps=eps)

        logits = torch.matmul(x_norm, centers_norm.transpose(0, 1)) / float(soft_temperature)
        P = F.softmax(logits, dim=-1)
        hard_assign = P.argmax(dim=-1)
        weights, _ = _compute_token_weights(
            P,
            aggregation_weight_mode=aggregation_weight_mode,
            aggregation_alpha=aggregation_alpha,
        )

        one_hot = F.one_hot(hard_assign, num_classes=K).to(dtype=x.dtype)
        weighted = one_hot * weights.unsqueeze(-1)
        denom = weighted.sum(dim=0)
        pooled = torch.matmul(weighted.transpose(0, 1), x)

        non_empty = one_hot.sum(dim=0) > 0
        if non_empty.any():
            pooled[non_empty] = pooled[non_empty] / denom[non_empty].unsqueeze(-1).clamp_min(eps)

        empty = ~non_empty
        if empty.any():
            fallback_indices = P.argmax(dim=0)
            pooled[empty] = x.index_select(0, fallback_indices[empty])

        pooled = _normalize_rows(pooled, eps=eps).to(device=embedding.device, dtype=embedding.dtype)
        cluster_map = _build_cluster_id_to_indices(hard_assign.to(device=embedding.device), K=K, device=embedding.device)
        stats = _compute_assignment_stats(
            P=P,
            hard_assign=hard_assign,
            K=K,
            temperature=soft_temperature,
            eps=eps,
            aggregation_weight_mode=aggregation_weight_mode,
            aggregation_alpha=aggregation_alpha,
        )
        stats['center_method'] = 'gmm'
        return pooled, cluster_map, stats
