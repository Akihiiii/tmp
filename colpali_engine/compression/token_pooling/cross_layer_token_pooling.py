"""Training-free cross-layer token compression."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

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
        aggregation_mode: str = "hard",         # "hard" | "soft" | "medoid" | "sparse_exemplar"
        init_mode: str = "kmeans",              # "kmeans" | "position_spread"
        saliency_weight: bool = False,          # weight tokens by L2 norm in aggregation
        clustering_mode: str = "gmm",           # "gmm" | "hierarchical" (scipy linkage, H-Pool-style)
        linkage_method: str = "average",        # hierarchical linkage: "average" | "ward" | "complete"
        # Sparse-exemplar config (aggregation_mode == "sparse_exemplar")
        exemplar_n_clusters: int = 96,          # K_c clusters to fit GMM with
        exemplar_budget: int = 128,             # total output tokens (K_c + n_exemplar)
        exemplar_extreme: str = "far_from_mean",# "far_from_mean" | "max_norm"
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
                real token per cluster (closest to the confidence-weighted mean);
                "sparse_exemplar" = per-cluster mean PLUS a real extreme token
                for the highest-variance clusters, so the total token count stays
                at exemplar_budget. Preserves extreme match candidates for MaxSim
                that pure averaging destroys (C2: mean + extreme).
            exemplar_n_clusters: Number of GMM clusters (K_c) to fit under
                sparse_exemplar. Lower than the budget so that some clusters can
                emit 2 tokens while the total stays at exemplar_budget.
            exemplar_budget: Total output tokens under sparse_exemplar.
            exemplar_extreme: How to pick the extreme real token per exemplar
                cluster: "far_from_mean" = token least cosine-similar to the
                cluster mean (covers the edge of the cluster); "max_norm" = token
                with the largest L2 norm (most salient).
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
        self.clustering_mode = clustering_mode
        self.linkage_method = linkage_method
        self.exemplar_n_clusters = exemplar_n_clusters
        self.exemplar_budget = exemplar_budget
        self.exemplar_extreme = exemplar_extreme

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

        # Step 2: Clustering.
        # sparse_exemplar fits fewer clusters (K_c) than the budget so that the
        # highest-variance clusters can each emit 2 tokens (mean + extreme).
        # hierarchical uses scipy agglomerative clustering (H-Pool-style greedy
        # nearest-pair merging) with uniform confidence -> pure mean pooling.
        use_exemplar = self.aggregation_mode == "sparse_exemplar"
        n_clusters_eff = self.exemplar_n_clusters if use_exemplar else n_clusters
        n_clusters_eff = min(n_clusters_eff, final_features.shape[0])

        if self.clustering_mode == "hierarchical":
            assignment = self._hierarchical_cluster(routing_features, n_clusters_eff)
            # float32: numpy() in stats does not support bfloat16
            confidence = torch.ones(
                final_features.shape[0], dtype=torch.float32, device=final_features.device
            )
            clustering_result = MultiStartClusteringResult(
                assignments=[assignment],
                soft_probs=[None],  # type: ignore[list-item]
                stability=confidence.clone(),
                final_assignment=assignment,
                centers_list=[None],  # type: ignore[list-item]
            )
        else:
            clustering_result = self.clusterer.cluster(
                routing_features,
                n_clusters_eff,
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
            n_clusters=n_clusters_eff,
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

    def _hierarchical_cluster(
        self,
        features: torch.Tensor,
        n_clusters: int,
    ) -> torch.Tensor:
        """
        Agglomerative clustering (scipy linkage, average-linkage + cosine).

        Greedy nearest-pair merging preserves local structure; this is the
        clustering family used by H-Pool. Returns (N,) int cluster assignment.

        Args:
            features: (N, D) routing features
            n_clusters: target cluster count K

        Returns:
            assignment: (N,) long tensor in [0, K)
        """
        feat_np = features.float().cpu().numpy().astype(np.float32)
        N = feat_np.shape[0]
        K = min(n_clusters, N)
        if N <= K:
            return torch.arange(N, dtype=torch.long, device=features.device)
        fn = feat_np / (np.linalg.norm(feat_np, axis=-1, keepdims=True) + 1e-12)
        if self.linkage_method == "ward":
            # ward uses Euclidean distance on normalized rows (approx cosine)
            d = pdist(fn, metric="euclidean")
        else:
            d = pdist(fn, metric="cosine")
        Z = linkage(d, method=self.linkage_method)
        labels = fcluster(Z, t=K, criterion="maxclust") - 1  # 0-indexed
        return torch.from_numpy(labels.astype(np.int64)).to(features.device)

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

        if self.aggregation_mode == "sparse_exemplar":
            return self._aggregate_sparse_exemplar(
                features=features,
                assignment=assignment,
                confidence=confidence,
                n_clusters=K,
            )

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

    def _aggregate_sparse_exemplar(
        self,
        features: torch.Tensor,
        assignment: torch.Tensor,
        confidence: torch.Tensor,
        n_clusters: int,
    ) -> torch.Tensor:
        """
        C2: mean + extreme sparse representatives.

        Each cluster contributes its confidence-weighted mean; the
        highest-variance clusters additionally contribute one real "extreme"
        token (the token least cosine-similar to the cluster mean by default,
        or the max-L2-norm token). Total output = n_clusters + n_exemplar
        = self.exemplar_budget. Preserves the extreme-value structure MaxSim
        relies on, which pure averaging destroys.

        Args:
            features: (N, dim) final layer features
            assignment: (N,) hard cluster assignments
            confidence: (N,) confidence weights (possibly saliency-weighted)
            n_clusters: Number of GMM clusters (K_c)

        Returns:
            pooled_out: (exemplar_budget, dim) normalized representatives
        """
        N, dim = features.shape
        K = min(n_clusters, N)
        dtype = features.dtype
        budget = self.exemplar_budget
        n_exemplar = max(0, min(K, budget - K))

        assignment = assignment.to(dtype=torch.long)
        confidence = confidence.to(dtype=dtype)

        # Confidence-weighted mean per cluster (hard mode)
        one_hot = F.one_hot(assignment, num_classes=K).to(dtype=dtype)
        weights_mat = one_hot * confidence.unsqueeze(-1)
        denom = weights_mat.sum(dim=0)  # (K,)
        pooled = torch.matmul(weights_mat.transpose(0, 1), features)  # (K, dim)
        non_empty = denom > 0
        if non_empty.any():
            pooled[non_empty] = pooled[non_empty] / denom[non_empty].unsqueeze(-1)
        empty = ~non_empty
        if empty.any():
            fallback_idx = confidence.argmax()
            pooled[empty] = features[fallback_idx]

        # Per-cluster variance = mean cosine dissimilarity of assigned tokens
        # to the cluster mean. Pure clusters -> ~0; heterogeneous -> large.
        feat_norm = _normalize_rows(features, eps=1e-12)
        mean_norm = _normalize_rows(pooled, eps=1e-12)
        cos = torch.matmul(feat_norm, mean_norm.transpose(0, 1))  # (N, K)
        valid = one_hot > 0  # (N, K)
        cos_valid = cos * valid.to(dtype)
        counts = one_hot.sum(dim=0).clamp_min(1e-9)
        cluster_cos = cos_valid.sum(dim=0) / counts  # mean cosine per cluster
        cluster_var = (1 - cluster_cos).clamp_min(0)
        cluster_var = cluster_var * non_empty.to(dtype)  # empty clusters -> 0

        # Highest-variance clusters each receive one extreme real token
        exemplar_idx = torch.full((K,), -1, dtype=torch.long)
        if n_exemplar > 0:
            top = torch.topk(cluster_var, n_exemplar)
            for c in top.indices.tolist():
                c = int(c)
                if self.exemplar_extreme == "far_from_mean":
                    # least cosine-similar assigned token to the cluster mean
                    d = cos[:, c].masked_fill(~valid[:, c], float("inf"))
                    idx = int(d.argmin())
                elif self.exemplar_extreme == "max_norm":
                    # largest L2-norm assigned token (most salient)
                    norms = features.norm(dim=-1)
                    d = norms.masked_fill(~valid[:, c], float("-inf"))
                    idx = int(d.argmax())
                else:
                    raise ValueError(f"Unknown exemplar_extreme: {self.exemplar_extreme}")
                exemplar_idx[c] = idx

        # Assemble: 1 mean per cluster + 1 extreme for exemplar clusters
        reps = []
        for c in range(K):
            reps.append(pooled[c])
            if exemplar_idx[c] >= 0:
                reps.append(features[exemplar_idx[c]])
        pooled_out = torch.stack(reps, dim=0)  # (K + n_exemplar, dim)
        pooled_out = _normalize_rows(pooled_out, eps=1e-12)

        return pooled_out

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
