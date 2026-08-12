"""Training-free cross-layer token compression."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from colpali_engine.compression.token_pooling.base_token_pooling import (
    BaseTokenPooler,
    ClusterMap,
    StatsDict,
)
from colpali_engine.compression.token_pooling.cross_layer_routing import (
    CrossLayerRoutingSpace,
    extract_token_positions,
)
from colpali_engine.compression.token_pooling.gmm_token_pooling import (
    _build_cluster_id_to_indices,
    _normalize_rows,
)
from colpali_engine.compression.token_pooling.multi_start_gmm import (
    MultiStartGMMClusterer,
    MultiStartClusteringResult,
    compute_self_consistent_confidence,
)


@dataclass
class CrossLayerPoolingOutput:
    """Output from cross-layer token pooling."""

    pooled_embeddings: List[torch.Tensor]
    cluster_id_to_indices: List[ClusterMap]
    stats: List[StatsDict]


class CrossLayerTokenPooler(BaseTokenPooler):
    """
    Training-free cross-layer token compression.

    Pipeline:
        1. Build routing space: r_i = [λ_x * x̂_i; λ_s * ŝ_i; λ_p * φ(u_i, v_i)]
        2. Multi-start GMM clustering
        3. Compute self-consistent confidence: p̃_i = p_i^α · s_i^β · m_i^γ
        4. Aggregate in retrieval space: z_k = L2Norm( Σ_{i:h_i=k} p̃_i · x_i / Σ p̃_i )
    """

    def __init__(
        self,
        # Routing space config
        lambda_x: float = 1.0,
        lambda_s: float = 1.0,
        lambda_p: float = 0.5,
        position_dim: int = 64,
        use_position: bool = True,
        # Multi-start GMM config
        num_starts: int = 5,
        # Confidence config
        confidence_alpha: float = 1.0,
        confidence_beta: float = 1.0,
        confidence_gamma: float = 1.0,
        # GMM config
        soft_temperature: float = 0.2,
        covariance_type: str = 'diag',
        reg_covar: float = 1e-6,
        max_iter: int = 100,
        init_params: str = 'kmeans',
        # Top-level ablation switches
        routing_features: str = "cross_layer",  # "final_only" | "cross_layer"
        confidence_mode: str = "full",          # "pmax" | "p" | "p_s" | "full"
        warm_start: bool = False,
        project_dim: Optional[int] = None,      # PCA-proj routing space for GMM
        aggregation_mode: str = "hard",         # "hard" | "soft" | "medoid"
        init_mode: str = "kmeans",              # "kmeans" | "position_spread"
        saliency_weight: bool = False,          # weight tokens by L2 norm in aggregation
    ):
        """
        Args:
            lambda_x: Weight for final layer features
            lambda_s: Weight for middle layer features
            lambda_p: Weight for positional encoding
            position_dim: Dimension of positional encoding
            use_position: Whether to include positional encoding
            num_starts: Number of GMM runs
            confidence_alpha: Exponent for assignment confidence
            confidence_beta: Exponent for stability
            confidence_gamma: Exponent for routing margin
            soft_temperature: Temperature for softmax
            covariance_type: GMM covariance type
            reg_covar: Regularization for covariance
            max_iter: Maximum iterations for GMM
            init_params: Initialization method for GMM
            routing_features: "final_only" routes only on final-layer features;
                "cross_layer" adds middle-layer + positional features.
            confidence_mode: "pmax" -> (a,b,g)=(1,0,0); "p" -> (1,1,0);
                "p_s" -> (1,1,0); "full" -> (1,1,1).
            warm_start: Reuse previous run's centers for later GMM runs (faster,
                but runs are no longer independent; paper semantics = False).
            aggregation_mode: "hard" = confidence-weighted mean; "soft" = soft
                assignment weighted mean; "medoid" = pick the most representative
                real token per cluster (closest to the confidence-weighted mean).
        """
        self.routing_space = CrossLayerRoutingSpace(
            lambda_x=lambda_x,
            lambda_s=lambda_s,
            lambda_p=lambda_p,
            position_dim=position_dim,
        )
        self.use_position = use_position
        self.num_starts = num_starts
        self.soft_temperature = soft_temperature
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.max_iter = max_iter
        self.init_params = init_params

        # Resolve top-level ablation switches
        self.routing_features = routing_features
        self.confidence_mode = confidence_mode
        if confidence_mode == "pmax":
            confidence_alpha, confidence_beta, confidence_gamma = 1.0, 0.0, 0.0
        elif confidence_mode == "p":  # assignment conf x stability
            confidence_alpha, confidence_beta, confidence_gamma = 1.0, 1.0, 0.0
        elif confidence_mode == "p_s":
            confidence_alpha, confidence_beta, confidence_gamma = 1.0, 1.0, 0.0
        elif confidence_mode == "full":
            confidence_alpha, confidence_beta, confidence_gamma = 1.0, 1.0, 1.0
        else:
            raise ValueError(f"Unknown confidence_mode: {confidence_mode}")
        self.confidence_alpha = confidence_alpha
        self.confidence_beta = confidence_beta
        self.confidence_gamma = confidence_gamma
        self.warm_start = warm_start
        self.aggregation_mode = aggregation_mode
        self.init_mode = init_mode
        self.saliency_weight = saliency_weight

        self.clusterer = MultiStartGMMClusterer(
            num_starts=num_starts,
            covariance_type=covariance_type,
            reg_covar=reg_covar,
            max_iter=max_iter,
            init_params=init_params,
            warm_start=warm_start,
            project_dim=project_dim,
            init_mode=init_mode,
        )

    def _pool_embeddings_impl(
        self,
        embeddings: List[Dict[str, torch.Tensor]],
        n_components: int = 128,
        num_workers: Optional[int] = None,
        **kwargs,
    ) -> Tuple[List[torch.Tensor], List[ClusterMap], List[StatsDict]]:
        """
        Pool embeddings using cross-layer compression.

        Args:
            embeddings: List of dicts, each dict contains:
                - 'final_layer': Tensor (N, dim) - Final layer features
                - 'middle_layer': Tensor (N, dim) - Middle layer features (optional)
                - 'positions': Tensor (N, 2) - 2D coordinates (optional)
            n_components: Number of clusters (K)
            num_workers: Number of workers for parallel pooling (thread-based)

        Returns:
            pooled_embeddings: List of (K, dim) tensors
            cluster_id_to_indices: List of cluster maps
            stats: List of stats dicts
        """
        if num_workers and num_workers > 1:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                results = list(
                    executor.map(
                        lambda feats: self._pool_single_page(feats, n_components),
                        embeddings,
                    )
                )
        else:
            results = [
                self._pool_single_page(page_features, n_components)
                for page_features in embeddings
            ]

        pooled = [r[0] for r in results]
        cluster_maps = [r[1] for r in results]
        stats = [r[2] for r in results]

        return pooled, cluster_maps, stats

    def _pool_single_page(
        self,
        features: Dict[str, torch.Tensor],
        n_clusters: int,
    ) -> Tuple[torch.Tensor, ClusterMap, StatsDict]:
        """
        Pool a single page.

        Args:
            features: Dict with 'final_layer', 'middle_layer', 'positions'
            n_clusters: Number of clusters (K)

        Returns:
            pooled: (K, dim) tensor
            cluster_map: ClusterMap
            stats: StatsDict
        """
        final_features = features['final_layer']
        middle_features = features.get('middle_layer', None)
        positions = features.get('positions', None)
        positions_for_init = positions  # kept aside for position_spread init

        # Top-level ablation switch: final_only routing ignores middle + position
        if self.routing_features == "final_only":
            middle_features = None
            positions = None
        # Handle position encoding
        if not self.use_position:
            positions = None

        # Step 1: Build routing space
        routing_features = self.routing_space.build_routing_features(
            final_layer_features=final_features,
            middle_layer_features=middle_features,
            positions=positions,
        )

        # Step 2: Multi-start GMM clustering
        clustering_result = self.clusterer.cluster(
            routing_features,
            n_clusters,
            soft_temperature=self.soft_temperature,
            positions=positions_for_init,
        )

        # Step 3: Compute self-consistent confidence
        confidence = compute_self_consistent_confidence(
            soft_probs=clustering_result.soft_probs,
            stability=clustering_result.stability,
            alpha=self.confidence_alpha,
            beta=self.confidence_beta,
            gamma=self.confidence_gamma,
        )

        # Step 4: Aggregate in retrieval space
        pooled = self._aggregate_with_confidence(
            features=final_features,
            assignment=clustering_result.final_assignment,
            confidence=confidence,
            n_clusters=n_clusters,
            soft_probs=clustering_result.soft_probs,
        )

        # Build cluster map
        cluster_map = _build_cluster_id_to_indices(
            clustering_result.final_assignment,
            K=n_clusters,
            device=final_features.device,
        )

        # Build stats
        stats = self._build_stats(
            clustering_result=clustering_result,
            confidence=confidence,
            final_features=final_features,
        )

        return pooled, cluster_map, stats

    def _aggregate_with_confidence(
        self,
        features: torch.Tensor,
        assignment: torch.Tensor,
        confidence: torch.Tensor,
        n_clusters: int,
        soft_probs: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Aggregate features with confidence weights in retrieval space.

        hard mode: z_k = L2Norm( Σ_{i:h_i=k} p̃_i · x_i / Σ p̃_i )
        soft mode: z_k = L2Norm( Σ_i P_ik · p̃_i · x_i / Σ_i P_ik · p̃_i )
        medoid mode: z_k = L2Norm( x_{i_k} ), where i_k is the real token in
            cluster k closest (in cosine) to the cluster's confidence-weighted
            mean. Keeps true token statistics (no averaging artifact).

        Args:
            features: (N, dim) final layer features
            assignment: (N,) hard cluster assignments
            confidence: (N,) confidence weights
            n_clusters: Number of clusters (K)
            soft_probs: List of (N, K) soft assignment probs per GMM run
                (used only when aggregation_mode == "soft")

        Returns:
            pooled: (K, dim) normalized pooled features
        """
        N, dim = features.shape
        K = min(n_clusters, N)

        # Ensure same dtype
        dtype = features.dtype
        assignment = assignment.to(dtype=torch.long)
        confidence = confidence.to(dtype=dtype)

        # Saliency weighting: up-weight high-norm (information-dense) tokens
        if self.saliency_weight:
            saliency = features.norm(dim=-1).to(dtype=dtype).clamp_min(1e-6)
            # Softly re-weight: sqrt so high-norm tokens dominate but low ones not zeroed
            confidence = confidence * saliency.sqrt()

        if self.aggregation_mode == "soft" and soft_probs is not None:
            # Average soft assignment across runs, then weight by confidence
            weights_mat = torch.stack(soft_probs, dim=0).mean(dim=0).to(dtype=dtype)
            weights_mat = weights_mat * confidence.unsqueeze(-1)
        else:
            # One-hot hard assignment, weighted by confidence
            one_hot = F.one_hot(assignment, num_classes=K).to(dtype=dtype)
            weights_mat = one_hot * confidence.unsqueeze(-1)

        # Weighted sum
        denom = weights_mat.sum(dim=0)  # (K,)
        pooled = torch.matmul(weights_mat.transpose(0, 1), features)  # (K, dim)

        # Normalize by cluster weights
        non_empty = denom > 0
        if non_empty.any():
            pooled[non_empty] = pooled[non_empty] / denom[non_empty].unsqueeze(-1)
        empty = ~non_empty

        if self.aggregation_mode == "medoid":
            # Pick the real token per cluster closest (cosine) to the cluster mean.
            # Normalize both sides; medoid center = L2-normalized weighted mean.
            feat_norm = _normalize_rows(features, eps=1e-12)  # (N, dim)
            ref = _normalize_rows(pooled, eps=1e-12)  # (K, dim)
            # cos(i, k) for token i in cluster k only; others set to -inf
            sim = torch.matmul(feat_norm, ref.transpose(0, 1))  # (N, K)
            mask = one_hot > 0  # (N, K) True where token i assigned to cluster k
            sim = torch.where(mask, sim, torch.full_like(sim, -1e6))
            medoid_idx = sim.max(dim=0).indices  # (K,) token idx per cluster
            pooled = features[medoid_idx]
            # Fix empty clusters (no assigned token -> medoid_idx may be stale)
            if empty.any():
                fallback_idx = confidence.argmax()
                pooled[empty] = features[fallback_idx]
        else:
            # Handle empty clusters (mean modes)
            if empty.any():
                # Use highest confidence token as fallback
                fallback_idx = confidence.argmax()
                pooled[empty] = features[fallback_idx]

        # L2 normalize
        pooled = _normalize_rows(pooled, eps=1e-12)

        return pooled

    def _build_stats(
        self,
        clustering_result: MultiStartClusteringResult,
        confidence: torch.Tensor,
        final_features: torch.Tensor,
    ) -> StatsDict:
        """Build statistics dict."""
        stability = clustering_result.stability
        final_assign = clustering_result.final_assignment

        # Cluster sizes
        K = final_assign.max().item() + 1
        counts = torch.bincount(final_assign, minlength=K).to(torch.float32)

        return {
            'method': 'cross_layer_gmm',
            'num_starts': self.num_starts,
            'routing_features': self.routing_features,
            'confidence_mode': self.confidence_mode,
            'soft_temperature': self.soft_temperature,
            'lambda_x': self.routing_space.lambda_x,
            'lambda_s': self.routing_space.lambda_s,
            'lambda_p': self.routing_space.lambda_p,
            'confidence_alpha': self.confidence_alpha,
            'confidence_beta': self.confidence_beta,
            'confidence_gamma': self.confidence_gamma,
            'per_token_stability': stability.detach().cpu().numpy().tolist(),
            'mean_confidence': float(confidence.mean().item()),
            'min_confidence': float(confidence.min().item()),
            'max_confidence': float(confidence.max().item()),
            'mean_stability': float(stability.mean().item()),
            'min_stability': float(stability.min().item()),
            'max_stability': float(stability.max().item()),
            'empty_cluster_ratio': float((counts == 0).float().mean().item()),
            'cluster_size_min': float(counts.min().item()),
            'cluster_size_max': float(counts.max().item()),
            'cluster_size_mean': float(counts.mean().item()),
            'num_tokens': final_features.shape[0],
            'embedding_dim': final_features.shape[1],
        }

    def pool_embeddings(
        self,
        embeddings: List[Dict[str, torch.Tensor]],
        n_components: int = 128,
        return_dict: bool = True,
        **kwargs,
    ) -> CrossLayerPoolingOutput:
        """
        Pool embeddings.

        Args:
            embeddings: List of dicts with 'final_layer', 'middle_layer', 'positions'
            n_components: Number of clusters
            return_dict: Return as dict or tuple

        Returns:
            CrossLayerPoolingOutput or tuple
        """
        pooled, cluster_maps, stats = self._pool_embeddings_impl(
            embeddings=embeddings,
            n_components=n_components,
            **kwargs,
        )

        if return_dict:
            return CrossLayerPoolingOutput(
                pooled_embeddings=pooled,
                cluster_id_to_indices=cluster_maps,
                stats=stats,
            )
        else:
            return pooled, cluster_maps, stats
