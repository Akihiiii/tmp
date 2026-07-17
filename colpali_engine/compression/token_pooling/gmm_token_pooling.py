from concurrent.futures import ThreadPoolExecutor
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture

from colpali_engine.compression.token_pooling.base_token_pooling import BaseTokenPooler, ClusterMap, StatsDict


def _normalize_rows(tensor: torch.Tensor, eps: float) -> torch.Tensor:
    return F.normalize(tensor, p=2, dim=-1, eps=eps)


def _compute_token_weights(
    P: torch.Tensor,
    weight_mode: str = "uniform",
    lambda_w: float = 0.8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    pmax = P.max(dim=-1).values
    if weight_mode == "uniform":
        weights = torch.ones_like(pmax)
    elif weight_mode == "pmax":
        weights = pmax
    elif weight_mode == "residual_pmax":
        weights = (1.0 - lambda_w) + lambda_w * pmax
    else:
        raise ValueError(f"Unsupported weight_mode: {weight_mode}")
    return weights, pmax


def _build_cluster_id_to_indices(hard_assign: torch.Tensor, K: int, device: torch.device) -> ClusterMap:
    cluster_id_to_indices: ClusterMap = {}
    for cluster_id in range(K):
        indices = torch.nonzero(hard_assign == cluster_id, as_tuple=False).flatten().to(device=device)
        cluster_id_to_indices[cluster_id] = (indices,)
    return cluster_id_to_indices


def _compute_assignment_stats(
    P: torch.Tensor,
    hard_assign: torch.Tensor,
    K: int,
    assignment_method: str,
    weight_mode: str,
    lambda_w: float,
    alpha: float,
    num_iters: int,
    eps: float,
) -> StatsDict:
    weights, pmax = _compute_token_weights(P, weight_mode=weight_mode, lambda_w=lambda_w)
    counts = torch.bincount(hard_assign, minlength=K).to(torch.float32)
    empty_ratio = (counts == 0).to(torch.float32).mean().item() if K > 0 else 0.0

    probs = P.clamp_min(eps)
    entropy = -(probs * probs.log()).sum(dim=-1)
    entropy_norm = math.log(max(K, 2)) if K > 1 else 1.0

    return {
        "assignment_method": assignment_method,
        "spherical_alpha": float(alpha),
        "spherical_weight_mode": weight_mode,
        "spherical_lambda_w": float(lambda_w),
        "spherical_num_iters": float(num_iters),
        "mean_pmax": float(pmax.mean().item()),
        "mean_entropy": float((entropy / entropy_norm).mean().item()) if K > 1 else 0.0,
        "empty_cluster_ratio": float(empty_ratio),
        "cluster_size_min": float(counts.min().item()) if counts.numel() > 0 else 0.0,
        "cluster_size_max": float(counts.max().item()) if counts.numel() > 0 else 0.0,
        "cluster_size_mean": float(counts.mean().item()) if counts.numel() > 0 else 0.0,
        "mean_weight": float(weights.mean().item()),
        "min_weight": float(weights.min().item()),
        "max_weight": float(weights.max().item()),
    }


def init_spherical_centers(
    z: torch.Tensor,
    K: int,
    method: str = "farthest_point",
    eps: float = 1e-6,
) -> torch.Tensor:
    if z.dim() != 2:
        raise ValueError("Expected a 2D tensor for spherical center initialization")

    num_tokens, dim = z.shape
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    if num_tokens == 0:
        return z.new_zeros((K, dim))

    if method == "random":
        indices = torch.randint(0, num_tokens, (K,), device=z.device)
        return _normalize_rows(z.index_select(0, indices), eps=eps)

    mean_direction = _normalize_rows(z.mean(dim=0, keepdim=True), eps=eps).squeeze(0)
    first_idx = torch.argmax(torch.matmul(z, mean_direction)).item()

    if method == "farthest_point":
        centers = [z[first_idx]]
        max_sim = torch.matmul(z, centers[0])
        for _ in range(1, K):
            next_idx = torch.argmin(max_sim).item()
            next_center = z[next_idx]
            centers.append(next_center)
            max_sim = torch.maximum(max_sim, torch.matmul(z, next_center))
        return _normalize_rows(torch.stack(centers, dim=0), eps=eps)

    if method == "kmeanspp":
        centers = [z[first_idx]]
        min_dist = (1.0 - torch.matmul(z, centers[0])).clamp_min(0.0)
        for _ in range(1, K):
            total = min_dist.sum()
            if total <= eps:
                next_idx = first_idx
            else:
                probs = min_dist / total
                next_idx = int(torch.multinomial(probs, 1).item())
            next_center = z[next_idx]
            centers.append(next_center)
            min_dist = torch.minimum(min_dist, (1.0 - torch.matmul(z, next_center)).clamp_min(0.0))
        return _normalize_rows(torch.stack(centers, dim=0), eps=eps)

    raise ValueError(f"Unsupported spherical_center_init: {method}")


def spherical_kmeans_refine(
    z: torch.Tensor,
    centers: torch.Tensor,
    num_iters: int = 5,
    eps: float = 1e-6,
) -> torch.Tensor:
    if num_iters <= 0 or z.numel() == 0 or centers.numel() == 0:
        return _normalize_rows(centers, eps=eps)

    refined = _normalize_rows(centers, eps=eps)
    for _ in range(num_iters):
        sim = torch.matmul(z, refined.transpose(0, 1))
        assign = sim.argmax(dim=-1)
        counts = torch.bincount(assign, minlength=refined.shape[0])
        max_sim = sim.max(dim=-1).values
        farthest_indices = torch.argsort(max_sim, descending=False)
        refill_ptr = 0

        next_centers = refined.clone()
        for cluster_id in range(refined.shape[0]):
            mask = assign == cluster_id
            if mask.any():
                next_centers[cluster_id] = _normalize_rows(z[mask].mean(dim=0, keepdim=True), eps=eps).squeeze(0)
            else:
                next_centers[cluster_id] = z[farthest_indices[min(refill_ptr, farthest_indices.numel() - 1)]]
                refill_ptr += 1

        refined = _normalize_rows(next_centers, eps=eps)
    return refined


def compute_spherical_gmm_posterior(
    x: torch.Tensor,
    K: int,
    alpha: float = 20.0,
    center_init: str = "farthest_point",
    num_iters: int = 5,
    use_prior: bool = False,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.dim() != 2:
        raise ValueError("x must be a 2D tensor")

    x_float = x.to(dtype=torch.float32)
    z = _normalize_rows(x_float, eps=eps)
    centers = init_spherical_centers(z, K=K, method=center_init, eps=eps)
    centers = spherical_kmeans_refine(z, centers, num_iters=num_iters, eps=eps)

    sim = torch.matmul(z, centers.transpose(0, 1))
    logits = alpha * sim
    if use_prior:
        refine_assign = sim.argmax(dim=-1)
        counts = torch.bincount(refine_assign, minlength=K).to(dtype=torch.float32)
        pi = counts / counts.sum().clamp_min(1.0)
        logits = logits + torch.log(pi.clamp_min(eps)).unsqueeze(0)

    P = F.softmax(logits, dim=-1)
    hard_assign = P.argmax(dim=-1)
    return P, centers, hard_assign


def aggregate_by_assignment(
    x: torch.Tensor,
    P: torch.Tensor,
    hard_assign: torch.Tensor,
    K: int,
    weight_mode: str = "uniform",
    lambda_w: float = 0.8,
    eps: float = 1e-6,
) -> torch.Tensor:
    if x.dim() != 2:
        raise ValueError("x must be a 2D tensor")

    x_float = x.to(dtype=torch.float32)
    weights, _ = _compute_token_weights(P, weight_mode=weight_mode, lambda_w=lambda_w)

    assign_one_hot = F.one_hot(hard_assign, num_classes=K).to(dtype=x_float.dtype)
    weighted_assign = assign_one_hot * weights.unsqueeze(-1)
    denom = weighted_assign.sum(dim=0)
    pooled = torch.matmul(weighted_assign.transpose(0, 1), x_float)

    non_empty = assign_one_hot.sum(dim=0) > 0
    if non_empty.any():
        pooled[non_empty] = pooled[non_empty] / denom[non_empty].unsqueeze(-1).clamp_min(eps)

    empty = ~non_empty
    if empty.any():
        fallback_indices = P.argmax(dim=0)
        pooled[empty] = x_float.index_select(0, fallback_indices[empty])

    pooled = _normalize_rows(pooled, eps=eps)
    return pooled.to(device=x.device, dtype=x.dtype)


class GMMTokenPooler(BaseTokenPooler):
    """
    Pool multi-vector embeddings with either:
    - naive_gmm: sklearn GaussianMixture + hard argmax posterior assignment
    - spherical_gmm / vmf_gmm: cosine-based spherical assignment with optional refinement
    """

    def _pool_embeddings_impl(
        self,
        embeddings: List[torch.Tensor],
        n_components: int = 128,
        covariance_type: str = "diag",
        random_state: int = 0,
        reg_covar: float = 1e-6,
        max_iter: int = 100,
        init_params: str = "kmeans",
        assignment_method: str = "naive_gmm",
        spherical_alpha: float = 20.0,
        spherical_center_init: str = "farthest_point",
        spherical_num_iters: int = 5,
        spherical_use_prior: bool = False,
        spherical_weight_mode: str = "residual_pmax",
        spherical_lambda_w: float = 0.8,
        spherical_eps: float = 1e-6,
        naive_weight_mode: str = "pmax",
        naive_lambda_w: float = 0.8,
        num_workers: Optional[int] = None,
    ) -> Tuple[List[torch.Tensor], List[ClusterMap], List[StatsDict]]:
        kwargs = {
            "n_components": n_components,
            "covariance_type": covariance_type,
            "random_state": random_state,
            "reg_covar": reg_covar,
            "max_iter": max_iter,
            "init_params": init_params,
            "assignment_method": assignment_method,
            "spherical_alpha": spherical_alpha,
            "spherical_center_init": spherical_center_init,
            "spherical_num_iters": spherical_num_iters,
            "spherical_use_prior": spherical_use_prior,
            "spherical_weight_mode": spherical_weight_mode,
            "spherical_lambda_w": spherical_lambda_w,
            "spherical_eps": spherical_eps,
            "naive_weight_mode": naive_weight_mode,
            "naive_lambda_w": naive_lambda_w,
        }

        if num_workers and num_workers > 1:
            with ThreadPoolExecutor(num_workers) as executor:
                results = list(executor.map(lambda embedding: self._pool_single_embedding(embedding=embedding, **kwargs), embeddings))
        elif num_workers is None or num_workers == 1:
            results = [self._pool_single_embedding(embedding=embedding, **kwargs) for embedding in embeddings]
        else:
            raise ValueError(f"Invalid number of workers: {num_workers}")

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
        assignment_method: str,
        spherical_alpha: float,
        spherical_center_init: str,
        spherical_num_iters: int,
        spherical_use_prior: bool,
        spherical_weight_mode: str,
        spherical_lambda_w: float,
        spherical_eps: float,
        naive_weight_mode: str,
        naive_lambda_w: float,
    ) -> Tuple[torch.Tensor, ClusterMap, StatsDict]:
        if assignment_method == "naive_gmm":
            return self._pool_single_embedding_naive(
                embedding=embedding,
                n_components=n_components,
                covariance_type=covariance_type,
                random_state=random_state,
                reg_covar=reg_covar,
                max_iter=max_iter,
                init_params=init_params,
                weight_mode=naive_weight_mode,
                lambda_w=naive_lambda_w,
            )
        if assignment_method in {"spherical_gmm", "vmf_gmm"}:
            return self._pool_single_embedding_spherical(
                embedding=embedding,
                n_components=n_components,
                assignment_method=assignment_method,
                spherical_alpha=spherical_alpha,
                spherical_center_init=spherical_center_init,
                spherical_num_iters=spherical_num_iters,
                spherical_use_prior=spherical_use_prior,
                spherical_weight_mode=spherical_weight_mode,
                spherical_lambda_w=spherical_lambda_w,
                spherical_eps=spherical_eps,
            )
        raise ValueError(f"Unsupported assignment_method: {assignment_method}")

    def _pool_single_embedding_naive(
        self,
        embedding: torch.Tensor,
        n_components: int,
        covariance_type: str,
        random_state: int,
        reg_covar: float,
        max_iter: int,
        init_params: str,
        weight_mode: str,
        lambda_w: float,
    ) -> Tuple[torch.Tensor, ClusterMap, StatsDict]:
        if embedding.dim() != 2:
            raise ValueError("The input tensor must be a 2D tensor.")

        token_length, embedding_dim = embedding.shape
        dtype = embedding.dtype
        device = embedding.device

        if token_length == 0:
            empty = embedding.new_zeros((0, embedding_dim))
            return empty, {}, {"assignment_method": "naive_gmm"}

        if token_length == 1:
            pooled = _normalize_rows(embedding, eps=1e-6)
            cluster_id_to_indices = {0: (torch.tensor([0], dtype=torch.long, device=device),)}
            return pooled.to(device=device, dtype=dtype), cluster_id_to_indices, {"assignment_method": "naive_gmm"}

        num_components = min(n_components, token_length)
        embedding_cpu = embedding.detach().to(dtype=torch.float32, device="cpu")
        embedding_np = embedding_cpu.numpy()

        gmm = GaussianMixture(
            n_components=num_components,
            covariance_type=covariance_type,
            random_state=random_state,
            reg_covar=reg_covar,
            max_iter=max_iter,
            init_params=init_params,
        )
        gmm.fit(embedding_np)

        responsibilities = gmm.predict_proba(embedding_np)
        assigned_clusters = responsibilities.argmax(axis=1)

        P = torch.from_numpy(responsibilities).to(torch.float32)
        hard_assign = torch.from_numpy(assigned_clusters.astype(np.int64)).to(torch.long)
        weights, _ = _compute_token_weights(P, weight_mode=weight_mode, lambda_w=lambda_w)

        pooled_vectors: List[torch.Tensor] = []
        cluster_id_to_indices: ClusterMap = {}

        for cluster_id in range(num_components):
            member_indices = np.flatnonzero(assigned_clusters == cluster_id)
            if member_indices.size == 0:
                continue

            cluster_indices = torch.from_numpy(member_indices.astype(np.int64))
            cluster_id_to_indices[cluster_id] = (cluster_indices.to(device=device),)

            cluster_weights = weights.index_select(0, cluster_indices).to(torch.float32)
            cluster_tokens = embedding_cpu.index_select(0, cluster_indices)
            pooled = (cluster_tokens * cluster_weights.unsqueeze(-1)).sum(dim=0) / cluster_weights.sum().clamp_min(1e-12)
            pooled = _normalize_rows(pooled.unsqueeze(0), eps=1e-6).squeeze(0)
            pooled_vectors.append(pooled)

        if not pooled_vectors:
            pooled_embeddings = _normalize_rows(embedding_cpu, eps=1e-6)
            cluster_id_to_indices = {idx: (torch.tensor([idx], dtype=torch.long, device=device),) for idx in range(token_length)}
        else:
            pooled_embeddings = torch.stack(pooled_vectors, dim=0)

        pooled_embeddings = pooled_embeddings.to(device=device, dtype=dtype)
        stats = _compute_assignment_stats(
            P=P,
            hard_assign=hard_assign,
            K=num_components,
            assignment_method="naive_gmm",
            weight_mode=weight_mode,
            lambda_w=lambda_w,
            alpha=0.0,
            num_iters=0,
            eps=1e-6,
        )
        stats["naive_weight_mode"] = weight_mode
        stats["naive_lambda_w"] = float(lambda_w)
        return pooled_embeddings, cluster_id_to_indices, stats

    def _pool_single_embedding_spherical(
        self,
        embedding: torch.Tensor,
        n_components: int,
        assignment_method: str,
        spherical_alpha: float,
        spherical_center_init: str,
        spherical_num_iters: int,
        spherical_use_prior: bool,
        spherical_weight_mode: str,
        spherical_lambda_w: float,
        spherical_eps: float,
        naive_weight_mode: str,
        naive_lambda_w: float,
    ) -> Tuple[torch.Tensor, ClusterMap, StatsDict]:
        if embedding.dim() != 2:
            raise ValueError("The input tensor must be a 2D tensor.")

        token_length, embedding_dim = embedding.shape
        device = embedding.device
        dtype = embedding.dtype

        if token_length == 0:
            empty = embedding.new_zeros((0, embedding_dim))
            stats = {
                "assignment_method": assignment_method,
                "spherical_alpha": float(spherical_alpha),
                "spherical_weight_mode": spherical_weight_mode,
                "spherical_lambda_w": float(spherical_lambda_w),
                "spherical_num_iters": float(spherical_num_iters),
                "mean_pmax": 0.0,
                "mean_entropy": 0.0,
                "empty_cluster_ratio": 0.0,
                "cluster_size_min": 0.0,
                "cluster_size_max": 0.0,
                "cluster_size_mean": 0.0,
                "mean_weight": 0.0,
                "min_weight": 0.0,
                "max_weight": 0.0,
            }
            return empty, {}, stats

        K = max(int(n_components), 1)
        P, _, hard_assign = compute_spherical_gmm_posterior(
            embedding,
            K=K,
            alpha=spherical_alpha,
            center_init=spherical_center_init,
            num_iters=spherical_num_iters,
            use_prior=spherical_use_prior,
            eps=spherical_eps,
        )
        pooled_embeddings = aggregate_by_assignment(
            embedding,
            P=P,
            hard_assign=hard_assign,
            K=K,
            weight_mode=spherical_weight_mode,
            lambda_w=spherical_lambda_w,
            eps=spherical_eps,
        )
        cluster_id_to_indices = _build_cluster_id_to_indices(hard_assign, K=K, device=device)
        stats = _compute_assignment_stats(
            P=P,
            hard_assign=hard_assign,
            K=K,
            assignment_method=assignment_method,
            weight_mode=spherical_weight_mode,
            lambda_w=spherical_lambda_w,
            alpha=spherical_alpha,
            num_iters=spherical_num_iters,
            eps=spherical_eps,
        )
        return pooled_embeddings.to(device=device, dtype=dtype), cluster_id_to_indices, stats
