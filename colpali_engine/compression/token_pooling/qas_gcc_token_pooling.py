from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture
from torch import nn


QASGCCAux = Dict[str, torch.Tensor]


class QASGCCCompressor(nn.Module):
    """Differentiable QAS-GCC page compressor with detached fitted centers."""

    def __init__(
        self,
        num_clusters: int = 128,
        assignment_tau: float = 0.07,
        eps: float = 1e-8,
        covariance_type: str = 'diag',
        random_state: int = 0,
        reg_covar: float = 1e-6,
        max_iter: int = 100,
        init_params: str = 'kmeans',
        center_method: str = 'gmm',
        kmeans_num_iters: int = 10,
        kmeans_init: str = 'kmeans++',
        kmeans_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if num_clusters < 1:
            raise ValueError(f'num_clusters must be >= 1, got {num_clusters}')
        if assignment_tau <= 0:
            raise ValueError(f'assignment_tau must be > 0, got {assignment_tau}')
        if center_method != 'gmm':
            raise ValueError(f'Unsupported center_method: {center_method}')
        if kmeans_init != 'kmeans++':
            raise ValueError(f'Unsupported kmeans_init: {kmeans_init}')

        self.num_clusters = int(num_clusters)
        self.assignment_tau = float(assignment_tau)
        self.eps = float(eps)
        self.covariance_type = covariance_type
        self.random_state = int(random_state)
        self.reg_covar = float(reg_covar)
        self.max_iter = int(max_iter)
        self.init_params = init_params
        self.center_method = center_method
        self.kmeans_num_iters = int(kmeans_num_iters)
        self.kmeans_init = kmeans_init
        self.kmeans_eps = float(kmeans_eps)

    def forward(self, page_embeds: torch.Tensor, return_aux: bool = True):
        if page_embeds.dim() != 2:
            raise ValueError(f'page_embeds must be 2D, got shape={tuple(page_embeds.shape)}')
        if page_embeds.shape[0] == 0:
            raise ValueError('page_embeds must contain at least one token')

        num_tokens, dim = page_embeds.shape
        device = page_embeds.device
        dtype = page_embeds.dtype
        target_k = self.num_clusters
        effective_k = min(target_k, num_tokens)

        with torch.no_grad():
            centers_eff = fit_cluster_centers_torch_wrapper(
                page_embeds=page_embeds,
                num_clusters=effective_k,
                center_method=self.center_method,
                covariance_type=self.covariance_type,
                random_state=self.random_state,
                reg_covar=self.reg_covar,
                max_iter=self.max_iter,
                init_params=self.init_params,
                kmeans_num_iters=self.kmeans_num_iters,
                kmeans_init=self.kmeans_init,
                kmeans_eps=self.kmeans_eps,
            )

        centers_eff = centers_eff.to(device=device, dtype=torch.float32)
        x_float = page_embeds.to(torch.float32)
        x_norm = F.normalize(x_float, p=2, dim=-1, eps=self.eps)
        c_norm = F.normalize(centers_eff.detach(), p=2, dim=-1, eps=self.eps)

        logits_eff = torch.matmul(x_norm, c_norm.transpose(0, 1)) / self.assignment_tau
        P_eff = F.softmax(logits_eff, dim=-1)
        cluster_id = P_eff.detach().argmax(dim=-1)
        arange_idx = torch.arange(num_tokens, device=device)
        pmax = P_eff[arange_idx, cluster_id]

        entropy = -(P_eff * torch.log(P_eff.clamp_min(self.eps))).sum(dim=-1)
        entropy_denominator = math.log(max(effective_k, 2)) if effective_k > 1 else 1.0
        norm_entropy = entropy / entropy_denominator if effective_k > 1 else torch.zeros_like(entropy)

        sums = torch.zeros(target_k, dim, dtype=torch.float32, device=device)
        weights = torch.zeros(target_k, dtype=torch.float32, device=device)
        weighted_x = x_float * pmax.unsqueeze(-1)
        sums.index_add_(0, cluster_id, weighted_x)
        weights.index_add_(0, cluster_id, pmax)

        valid_eff = weights[:effective_k] > self.eps
        valid_mask = torch.zeros(target_k, dtype=torch.bool, device=device)
        valid_mask[:effective_k] = valid_eff

        compressed = torch.zeros(target_k, dim, dtype=torch.float32, device=device)
        if valid_eff.any():
            valid_indices = torch.nonzero(valid_eff, as_tuple=False).flatten()
            compressed.index_copy_(
                0,
                valid_indices,
                sums[:effective_k][valid_eff] / weights[:effective_k][valid_eff].unsqueeze(-1).clamp_min(self.eps),
            )

        fallback_centers = _build_fallback_centers(centers_eff, target_k=target_k, eps=self.eps)
        compressed[~valid_mask] = fallback_centers[~valid_mask]
        compressed = F.normalize(compressed, p=2, dim=-1, eps=self.eps).to(dtype=dtype)

        if not return_aux:
            return compressed

        P_full = torch.zeros(num_tokens, target_k, dtype=torch.float32, device=device)
        P_full[:, :effective_k] = P_eff
        centers_full = _build_fallback_centers(centers_eff, target_k=target_k, eps=self.eps)
        aux: QASGCCAux = {
            'P': P_full,
            'cluster_id': cluster_id,
            'pmax': pmax,
            'entropy': entropy,
            'norm_entropy': norm_entropy,
            'centers': centers_full.detach(),
            'valid_mask': valid_mask,
            'num_effective_clusters': torch.tensor(effective_k, dtype=torch.long, device=device),
        }
        return compressed, aux


def fit_cluster_centers_torch_wrapper(
    page_embeds: torch.Tensor,
    num_clusters: int,
    center_method: str = 'gmm',
    covariance_type: str = 'diag',
    random_state: int = 0,
    reg_covar: float = 1e-6,
    max_iter: int = 100,
    init_params: str = 'kmeans',
    kmeans_num_iters: int = 10,
    kmeans_init: str = 'kmeans++',
    kmeans_eps: float = 1e-6,
) -> torch.Tensor:
    if page_embeds.dim() != 2:
        raise ValueError('page_embeds must be a 2D tensor')
    if page_embeds.shape[0] == 0:
        raise ValueError('Cannot fit GMM centers on an empty tensor')

    x_cpu = page_embeds.detach().to(device='cpu', dtype=torch.float32)
    effective_k = min(max(int(num_clusters), 1), int(x_cpu.shape[0]))
    if effective_k == 1:
        return x_cpu.mean(dim=0, keepdim=True)

    if center_method == 'gmm':
        gmm = GaussianMixture(
            n_components=effective_k,
            covariance_type=covariance_type,
            random_state=random_state,
            reg_covar=reg_covar,
            max_iter=max_iter,
            init_params=init_params,
        )
        gmm.fit(x_cpu.numpy())
        return torch.from_numpy(np.asarray(gmm.means_, dtype=np.float32))

    raise ValueError(f'Unsupported center_method: {center_method}')


fit_gmm_centers_torch_wrapper = fit_cluster_centers_torch_wrapper


def compute_hard_hit_attribution(query_embeds: torch.Tensor, page_embeds: torch.Tensor) -> torch.Tensor:
    if query_embeds.dim() != 2 or page_embeds.dim() != 2:
        raise ValueError('query_embeds and page_embeds must both be 2D tensors')
    if query_embeds.shape[-1] != page_embeds.shape[-1]:
        raise ValueError('query_embeds and page_embeds must share the same embedding dimension')
    if page_embeds.shape[0] == 0:
        raise ValueError('page_embeds must contain at least one token')

    sim = torch.matmul(query_embeds.to(torch.float32), page_embeds.to(torch.float32).transpose(0, 1))
    hit_idx = sim.argmax(dim=-1)
    attribution = torch.zeros(page_embeds.shape[0], dtype=torch.float32, device=page_embeds.device)
    attribution[hit_idx] = 1.0
    return attribution


def hit_entropy_loss(
    norm_entropy: torch.Tensor,
    attribution: torch.Tensor,
    margin: float = 0.2,
    eps: float = 1e-8,
) -> torch.Tensor:
    if norm_entropy.dim() != 1 or attribution.dim() != 1:
        raise ValueError('norm_entropy and attribution must both be 1D tensors')
    if norm_entropy.shape[0] != attribution.shape[0]:
        raise ValueError('norm_entropy and attribution must have the same length')

    loss_vec = F.relu(norm_entropy - margin) ** 2
    return (attribution * loss_vec).sum() / attribution.sum().clamp_min(eps)


def hit_contrastive_entropy_loss(
    norm_entropy: torch.Tensor,
    attribution: torch.Tensor,
    margin: float = 0.03,
    eps: float = 1e-8,
) -> torch.Tensor:
    if norm_entropy.dim() != 1 or attribution.dim() != 1:
        raise ValueError('norm_entropy and attribution must both be 1D tensors')
    if norm_entropy.shape[0] != attribution.shape[0]:
        raise ValueError('norm_entropy and attribution must have the same length')

    hit_weight = attribution.to(dtype=norm_entropy.dtype)
    hit_mass = hit_weight.sum()
    nonhit_mask = attribution <= 0
    if float(hit_mass.detach().item()) <= eps or not bool(nonhit_mask.any()):
        return torch.zeros((), dtype=norm_entropy.dtype, device=norm_entropy.device)

    hit_entropy = (hit_weight * norm_entropy).sum() / hit_mass.clamp_min(eps)
    nonhit_entropy = norm_entropy[nonhit_mask].mean()
    return F.relu(hit_entropy - nonhit_entropy + margin) ** 2


def _build_fallback_centers(centers_eff: torch.Tensor, target_k: int, eps: float) -> torch.Tensor:
    centers_norm = F.normalize(centers_eff.detach().to(torch.float32), p=2, dim=-1, eps=eps)
    effective_k, dim = centers_norm.shape
    if effective_k == target_k:
        return centers_norm

    fallback = torch.zeros(target_k, dim, dtype=torch.float32, device=centers_norm.device)
    fallback[:effective_k] = centers_norm
    repeat_idx = torch.arange(target_k - effective_k, device=centers_norm.device) % effective_k
    fallback[effective_k:] = centers_norm.index_select(0, repeat_idx)
    return fallback


def _normalize_rows(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.normalize(x, p=2, dim=-1, eps=eps)


