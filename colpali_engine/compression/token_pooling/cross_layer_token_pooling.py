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
        aggregation_mode: str = "hard",         # "hard" | "soft" | "medoid" | "sparse_exemplar" | "trimmed" | "response_fit"
        trim_ratio: float = 0.2,                # trimmed-mean: drop fraction of farthest tokens per cluster
        response_probes: int = 32,              # response_fit: # of page-PCA probe directions
        response_lambda: float = 1.0,           # response_fit: ridge reg to mean (inf -> mean)
        init_mode: str = "kmeans",              # "kmeans" | "position_spread"
        seed_mode: str = "nearest_center",      # posspread bucket anchor: "nearest_center" | "max_norm"
        saliency_weight: bool = False,          # weight tokens by L2 norm in aggregation
        clustering_mode: str = "gmm",           # "gmm" | "hierarchical" (scipy linkage, H-Pool-style) | "fps" | "certmerge"
        eps_stop: Optional[float] = None,       # certmerge: stop when worst cluster radius <= eps
        linkage_method: str = "average",        # hierarchical linkage: "average" | "ward" | "complete"
        # Sparse-exemplar config (aggregation_mode == "sparse_exemplar")
        exemplar_n_clusters: int = 96,          # K_c clusters to fit GMM with
        exemplar_budget: int = 128,             # total output tokens (K_c + n_exemplar)
        exemplar_extreme: str = "far_from_mean",# "far_from_mean" | "max_norm"
        # Lexical coverage config (frozen LM-head guided aggregation; LexCA)
        lexical_lambda: float = 0.0,            # 0 = off; strength of lexical coverage re-weighting
        lexical_topm: int = 32,                 # top-M lexical activations kept per visual token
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
                that pure averaging destroys (C2: mean + extreme);
                "trimmed" = confidence-weighted mean that first drops the
                trim_ratio-farthest (to the cluster mean) tokens per cluster.
                Mirror of C2's negative result: adding extreme real tokens hurts
                (C2 PASS) -> removing outliers before averaging should help.
            trim_ratio: Fraction of farthest tokens dropped per cluster under
                aggregation_mode == "trimmed" (robust/trimmed mean).
            response_probes: Under aggregation_mode == "response_fit", number of
                page-level PCA principal directions used as frozen query probes
                (train-free; no external data). The representative per cluster is
                the closed-form ridge fit to the cluster's MaxSim response over
                those probes: z_k = mu_k + (1/(1+lambda)) V (y_k - V^T mu_k),
                where y_k[t] = max_{i in C_k} v_t^T x_i. Preserves each cluster's
                strongest per-direction response instead of averaging it away
                (max-aligned with MaxSim's max operator).
            response_lambda: Ridge regularizer pulling z_k toward the cluster
                mean mu_k. lambda -> inf recovers mean pooling; lambda -> 0 is
                pure max-response fitting.
            exemplar_n_clusters: Number of GMM clusters (K_c) to fit under
                sparse_exemplar. Lower than the budget so that some clusters can
                emit 2 tokens while the total stays at exemplar_budget.
            exemplar_budget: Total output tokens under sparse_exemplar.
            exemplar_extreme: How to pick the extreme real token per exemplar
                cluster: "far_from_mean" = token least cosine-similar to the
                cluster mean (covers the edge of the cluster); "max_norm" = token
                with the largest L2 norm (most salient).
            lexical_lambda: Strength of the lexical coverage re-weighting
                (LexCA). When > 0, each token's aggregation confidence is
                multiplied by a mean-preserving factor
                    f_i = (1 - lambda) + lambda * r_i / mean_{j in C_k} r_j
                where r_i is the token's marginal lexical coverage contribution
                (Version C): the amount of vocabulary evidence token i uniquely
                provides to its cluster,
                    r_i = sum_v [ w_iv - max_{j in C_k, j != i} w_jv ]_+,
                with w = log(1 + ReLU(lm_head logit)) restricted to the token's
                top-M lexical activations. r_i is large for tokens whose lexical
                evidence (e.g. "revenue", "2024") no other cluster member
                carries, so the cluster mean is pulled toward minority lexical
                evidence instead of being diluted by redundant tokens. Mean
                preserving: if all r are equal, f = 1 exactly (recovers the
                baseline). lambda = 0 disables the signal entirely.
                The lexical signatures must be supplied per page via
                features['lexical_values'] / ['lexical_ids'] / ['lexical_mask']
                (computed by the retriever from the frozen LM head; see
                CrossLayerColQwen3Retriever). Only applies to clustering paths
                that aggregate with confidence (gmm / hierarchical); fps and
                certmerge select real tokens and are unaffected.
            lexical_topm: Number of top lexical activations kept per visual
                token (informational here; the retriever computes signatures
                with its own topm setting — they should match).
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
        self.trim_ratio = trim_ratio
        self.response_probes = response_probes
        self.response_lambda = response_lambda
        self.init_mode = init_mode
        self.seed_mode = seed_mode
        self.saliency_weight = saliency_weight
        self.clustering_mode = clustering_mode
        self.eps_stop = eps_stop
        self.linkage_method = linkage_method
        self.exemplar_n_clusters = exemplar_n_clusters
        self.exemplar_budget = exemplar_budget
        self.exemplar_extreme = exemplar_extreme
        self.lexical_lambda = lexical_lambda
        self.lexical_topm = lexical_topm

        self.clusterer = MultiStartGMMClusterer(
            num_starts=num_starts,
            covariance_type=covariance_type,
            reg_covar=reg_covar,
            max_iter=max_iter,
            init_params=init_params,
            warm_start=warm_start,
            project_dim=project_dim,
            init_mode=init_mode,
            seed_mode=seed_mode,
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
        elif self.clustering_mode == "fps":
            # Farthest-point sampling (diversity selection): greedily pick the
            # token farthest from all already-picked tokens, so the K kept real
            # tokens span the semantic space maximally. Pure selection (no
            # averaging) — orthogonal to GMM/hierarchical pooling.
            pooled = self._fps_select(final_features, n_clusters_eff)
            # stats is a per-page dict (caller wraps into a list); empty here.
            return pooled, {}, {}
        elif self.clustering_mode == "certmerge":
            # CertMerge: hierarchical cover with a MaxSim error certificate.
            # Each cluster keeps a minimax medoid (real token minimizing the
            # worst-case distance to its members); repeatedly split the
            # worst-covered (largest-radius) cluster until K tokens or the
            # worst cluster radius <= eps_stop. By the cover argument:
            #   |S̄(Q,D) - S̄(Q,Z)| <= max_C r_C   (unit-norm query tokens)
            pooled, worst_radius = self._cert_merge(
                final_features, n_clusters_eff, eps_stop=self.eps_stop
            )
            stats = {"method": "certmerge", "worst_radius": float(worst_radius),
                     "num_clusters": int(pooled.shape[0])}
            return pooled, {}, stats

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

        # Step 3.5: Lexical coverage re-weighting (LexCA, train-free).
        # p_i stays "assignment reliability"; the lexical factor adds
        # "evidence preservation": tokens holding lexical evidence unique to
        # their cluster are up-weighted in the aggregation mean.
        lex_stats: Optional[Dict[str, Any]] = None
        lexical_values = features.get('lexical_values')
        if self.lexical_lambda > 0 and lexical_values is not None:
            lexical_factor, lex_stats = self._lexical_coverage_factor(
                assignment=clustering_result.final_assignment,
                lexical_values=lexical_values,
                lexical_ids=features.get('lexical_ids'),
                lexical_mask=features.get('lexical_mask'),
            )
            confidence = (confidence.to(lexical_factor.dtype) * lexical_factor).to(confidence.dtype)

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
        if lex_stats is not None:
            stats.update(lex_stats)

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

    def _fps_select(
        self,
        features: torch.Tensor,
        n_tokens: int,
    ) -> torch.Tensor:
        """
        Farthest-point sampling: greedily pick tokens farthest from the set of
        already-picked tokens (cosine distance on the normalized features).

        Returns the (K, dim) selected REAL tokens — no averaging. Diversity
        selection spans the semantic space; a pure-selection alternative to
        clustering + mean pooling.

        Args:
            features: (N, dim) retrieval-space features (L2-normalized rows)
            n_tokens: number of tokens to keep (K)

        Returns:
            selected: (K, dim) real tokens, L2-normalized rows
        """
        N, dim = features.shape
        K = min(n_tokens, N)
        dtype = features.dtype
        feat = _normalize_rows(features, eps=1e-12)  # (N, dim)

        # Greedy FPS: first token = the one with max L2 norm (most salient),
        # then repeatedly the token FARTHEST from the already-picked set.
        #
        # Distance of a token to a set = distance to its NEAREST picked member
        # (in cosine space: the LARGEST similarity to any picked token). The
        # farthest-from-set token is the one with the SMALLEST such similarity.
        norms = feat.norm(dim=-1)
        picked = [int(norms.argmax().item())]

        # sim_to_set[i] = cosine similarity of token i to its NEAREST picked
        # token (running max over picked). Farthest-from-set = argmin. Picked
        # tokens are masked to +1e9 so argmin never re-selects them.
        first = feat[picked[0]]  # (dim,)
        sim_to_set = torch.matmul(feat, first)  # (N,)
        sim_to_set[picked[0]] = 1e9

        while len(picked) < K:
            nxt = int(sim_to_set.argmin().item())
            picked.append(nxt)
            new_sim = torch.matmul(feat, feat[nxt])  # (N,) sim to the new pick
            sim_to_set = torch.maximum(sim_to_set, new_sim)  # nearest-picked sim
            sim_to_set[nxt] = 1e9  # don't re-pick

        return feat[picked].to(dtype=dtype)

    def _cert_merge(
        self,
        features: torch.Tensor,
        n_tokens: int,
        eps_stop: Optional[float] = None,
    ) -> tuple:
        """
        CertMerge: hierarchical cover with a MaxSim error certificate.

        Core idea (query-agnostic, train-free, deterministic):
          Represent the document by K REAL tokens (minimax medoids) such that
          every original token is within distance r_C of its cluster medoid.
          By the cover argument, for any unit-norm query token q:
              | max_x q^T x - max_z q^T z | <= max_C r_C  (= epsilon)
          so the average MaxSim score over a query loses at most epsilon,
          independent of the query.

        Algorithm:
          1. Start with one cluster = the whole page.
          2. Each cluster's representative = minimax medoid
             (real token minimizing the worst-case L2 distance to members).
          3. Find the cluster with the largest radius r_C = max_x ||x - z_C||.
          4. Split it into two (via the medoid and the farthest-from-medoid
             token as seeds, then nearest-assignment).
          5. Repeat until K clusters, or max radius <= eps_stop.

        Args:
            features: (N, dim) retrieval-space features (L2-normalized rows)
            n_tokens: target number of medoids (K)
            eps_stop: optional early-stop; stop when worst radius <= eps_stop.

        Returns:
            (medoids, worst_radius): (K, dim) real medoid tokens (normalized),
            and the final worst-case cluster radius (= certificate epsilon).
        """
        N, dim = features.shape
        K = min(n_tokens, N)
        dtype = features.dtype
        feat = _normalize_rows(features, eps=1e-12)  # (N, dim), float32-able
        feat32 = feat.to(torch.float32)

        def _cluster_radius(center_idx: int, members: torch.Tensor) -> torch.Tensor:
            """Max L2 distance from members to the given center token."""
            center = feat32[center_idx]  # (dim,)
            d = (feat32[members] - center).norm(dim=-1)
            return d.max()

        def _minimax_medoid(members: torch.Tensor) -> tuple:
            """Return (medoid_index, radius) of the minimax medoid over members.

            Minimax medoid = real token minimizing the worst-case distance to
            its cluster members: z* = argmin_z max_x ||x - z||.
            """
            sub = feat32[members]  # (C, dim)
            # pairwise squared distances (C, C) via ||a-b||^2 = ||a||^2+||b||^2-2ab
            a2 = sub.pow(2).sum(dim=-1, keepdim=True)          # (C,1)
            b2 = sub.pow(2).sum(dim=-1).unsqueeze(0)           # (1,C)
            ab = sub @ sub.t()                                  # (C,C)
            d2 = a2 + b2 - 2.0 * ab
            d2 = d2.clamp_min(0.0)
            # worst-case distance for each candidate center
            worst = d2.max(dim=1).values  # (C,)
            local_best = int(worst.argmin().item())
            return int(members[local_best].item()), worst[local_best].sqrt()

        # Start with one cluster = all tokens.
        members_list = [torch.arange(N, device=features.device)]
        medoid_idx: List[int] = []
        radii: List[float] = []
        for members in members_list:
            m, r = _minimax_medoid(members)
            medoid_idx.append(m)
            radii.append(float(r))

        while len(members_list) < K:
            # Find the worst-covered cluster.
            worst_pos = int(max(range(len(radii)), key=lambda i: radii[i]))
            members = members_list[worst_pos]
            m_cur = medoid_idx[worst_pos]

            # Split seed 1 = current medoid; seed 2 = farthest member from it.
            sub = feat32[members]
            d_to_med = (sub - feat32[m_cur]).norm(dim=-1)  # (C,)
            far_local = int(d_to_med.argmax().item())
            m_far = int(members[far_local].item())

            if m_far == m_cur or members.numel() < 2:
                break  # degenerate cluster; cannot split further

            # Nearest-assignment split into two groups.
            d_m = (sub - feat32[m_cur]).norm(dim=-1)
            d_f = (sub - feat32[m_far]).norm(dim=-1)
            group_b = members[d_f < d_m]   # closer to the far seed
            group_a = members[d_f >= d_m]  # closer to the medoid seed

            if group_a.numel() == 0 or group_b.numel() == 0:
                break

            # Replace worst cluster with group_a, append group_b.
            members_list[worst_pos] = group_a
            members_list.append(group_b)

            m_a, r_a = _minimax_medoid(group_a)
            m_b, r_b = _minimax_medoid(group_b)
            medoid_idx[worst_pos] = m_a
            radii[worst_pos] = float(r_a)
            medoid_idx.append(m_b)
            radii.append(float(r_b))

            if eps_stop is not None and max(radii) <= eps_stop:
                break

        # Drop any clusters that could not be split further (keep medoids).
        # (members_list, medoid_idx, radii stay aligned because we only ever
        # replace/appended in lockstep.)
        kept = list(zip(medoid_idx, radii))
        worst_radius = max(r for _, r in kept)
        medoids = feat[[m for m, _ in kept]].to(dtype=dtype)
        return medoids, worst_radius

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

        if self.aggregation_mode == "response_fit":
            return self._aggregate_response_fit(
                features=features,
                assignment=assignment,
                confidence=confidence,
                n_clusters=K,
            )

        # One-hot hard assignment, weighted by confidence
        one_hot = F.one_hot(assignment, num_classes=K).to(dtype=dtype)
        weights_mat = one_hot * confidence.unsqueeze(-1)

        if self.aggregation_mode == "trimmed":
            # Robust (trimmed) mean: drop the trim_ratio-farthest tokens of each
            # cluster before averaging. C2 showed ADDING extreme real tokens hurts
            # (PASS); removing outliers before the confidence-weighted mean is the
            # mirror move. Reference center = confidence-weighted cluster mean.
            denom_ref = weights_mat.sum(dim=0).clamp_min(1e-6)  # (K,)
            ref = torch.matmul(weights_mat.transpose(0, 1), features) / denom_ref.unsqueeze(-1)
            ref = _normalize_rows(ref, eps=1e-12)  # (K, dim)
            feat_norm = _normalize_rows(features, eps=1e-12)  # (N, dim)
            cos_to_own = torch.matmul(feat_norm, ref.transpose(0, 1))  # (N, K)
            # Only tokens assigned to cluster k are candidates; others -> -inf
            cos_to_own = torch.where(one_hot > 0, cos_to_own, torch.full_like(cos_to_own, -1e6))
            counts = one_hot.sum(dim=0).to(dtype=torch.long)  # (K,)
            keep_min = torch.tensor(1, device=features.device, dtype=torch.long)
            n_drop = (counts.to(dtype=dtype) * self.trim_ratio).floor().to(dtype=torch.long)
            n_drop = torch.minimum(torch.maximum(n_drop, torch.zeros_like(n_drop)),
                                   torch.maximum(counts - keep_min, torch.zeros_like(counts)))
            for k in range(int(K)):
                d_k = int(n_drop[k].item())
                if d_k <= 0:
                    continue
                cluster_tokens = torch.nonzero(one_hot[:, k] > 0).squeeze(-1)  # (n_k,)
                sims = cos_to_own[cluster_tokens, k]  # (n_k,)
                # Farthest (least similar) first; drop the bottom d_k
                drop_ids = cluster_tokens[sims.argsort()[:d_k]]
                weights_mat[drop_ids, k] = 0.0
            # Rebuild one_hot mirror for empty-cluster bookkeeping below
            one_hot = (weights_mat > 0).to(dtype=dtype)

        elif self.aggregation_mode == "soft" and soft_probs is not None:
            # Average soft assignment across runs, then weight by confidence
            weights_mat = torch.stack(soft_probs, dim=0).mean(dim=0).to(dtype=dtype)
            weights_mat = weights_mat * confidence.unsqueeze(-1)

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

    def _aggregate_response_fit(
        self,
        features: torch.Tensor,
        assignment: torch.Tensor,
        confidence: torch.Tensor,
        n_clusters: int,
    ) -> torch.Tensor:
        """
        MaxSim-response-fitting representative (closed form, fully train-free).

        Probes = this page's own PCA principal directions (frozen, computed from
        the page itself — no external query data, no training). For each cluster
        k and probe t the cluster's MaxSim response is:
            y_k[t] = max_{i in C_k} (v_t^T x_i)
        and the representative is the ridge least-squares fit that reproduces
        that response while staying near the cluster mean:
            z_k = argmin_z  sum_t (v_t^T z - y_k[t])^2  +  lambda ||z - mu_k||^2
        Closed form (V = (dim, M) orthonormal principal directions):
            z_k = mu_k + (1/(1+lambda)) V (y_k - V^T mu_k)
        Unlike mean pooling, this keeps each cluster's strongest per-direction
        response — aligned with MaxSim's max operator instead of averaging it
        away. lambda -> inf recovers the confidence-weighted mean.

        Args:
            features: (N, dim) final-layer features
            assignment: (N,) hard cluster assignments
            confidence: (N,) confidence weights
            n_clusters: Number of clusters (K)

        Returns:
            pooled: (K, dim) L2-normalized representatives
        """
        N, dim = features.shape
        K = min(n_clusters, N)
        M = min(self.response_probes, N - 1, dim)
        lam = self.response_lambda

        # SVD needs float32 (bfloat16 unsupported); keep original dtype for out
        dtype = features.dtype
        feat = features.float()
        conf = confidence.float()

        # 1) Confidence-weighted cluster means mu_k (the mean-mode baseline)
        one_hot = F.one_hot(assignment.to(dtype=torch.long), num_classes=K).to(dtype=torch.float32)
        weights = one_hot * conf.unsqueeze(-1)
        denom = weights.sum(dim=0).clamp_min(1e-6)
        mu = torch.matmul(weights.transpose(0, 1), feat) / denom.unsqueeze(-1)  # (K, dim)

        # 2) Page-level frozen probes: top-M PCA principal directions of the page
        Xc = feat - feat.mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)  # Vh: (k, dim), k = min(N, dim)
        V = Vh[:M].transpose(0, 1).contiguous()  # (dim, M) orthonormal probe directions

        # 3) MaxSim response per cluster: y_k[t] = max_{i in C_k} (v_t^T x_i)
        proj = feat @ V  # (N, M) response of each token to each probe
        # Expand to (N, K, M), mask non-members to -inf, max over tokens
        proj_exp = proj.unsqueeze(1).expand(N, K, M)
        mask = (one_hot > 0).unsqueeze(-1).expand(N, K, M)
        proj_masked = torch.where(mask, proj_exp, torch.full_like(proj_exp, -1e9))
        y = proj_masked.max(dim=0).values  # (K, M) cluster MaxSim responses

        # 4) Closed-form ridge fit: z_k = mu_k + (1/(1+lam)) V (y_k - V^T mu_k)
        delta = y - torch.matmul(mu, V)  # (K, M)
        z = mu + (1.0 / (1.0 + lam)) * torch.matmul(delta, V.transpose(0, 1))  # (K, dim)

        # 5) Empty-cluster fallback (highest-confidence token), then L2 norm
        empty = ~(denom > 0)
        if empty.any():
            fallback_idx = conf.argmax()
            z[empty] = features[fallback_idx].float()
        pooled = _normalize_rows(z, eps=1e-12).to(dtype=dtype)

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

    def _lexical_coverage_factor(
        self,
        assignment: torch.Tensor,
        lexical_values: torch.Tensor,
        lexical_ids: Optional[torch.Tensor] = None,
        lexical_mask: Optional[torch.Tensor] = None,
    ) -> tuple:
        """
        Lexical Coverage Contribution (LexCA Version C, train-free).

        For each cluster C_k, a token's marginal lexical coverage is the amount
        of vocabulary evidence it uniquely provides to the cluster:

            r_i = sum_v [ w_iv - max_{j in C_k, j != i} w_jv ]_+

        where w_iv = log(1 + ReLU(lm_head logit)) restricted to each token's
        top-M activations. Computed per cluster via a sparse (n_members, U)
        matrix over the union U of member vocab ids: the column max holder
        receives [w - second_max]_+, everyone else gets 0 (their rival includes
        the max holder, so their margin is <= 0).

        The factor applied to the aggregation confidence is mean-preserving so
        the signal only REDISTRIBUTES weight within a cluster and never changes
        its total:

            f_i = (1 - lambda) + lambda * r_i / mean_{j in C_k} r_j

        Uniform r -> f = 1 (exact baseline recovery). Tokens without a lexical
        signature (non-visual tokens) keep f = 1. Clusters with no lexical
        support (e.g. all-zero activations) are left untouched.

        Args:
            assignment: (N,) hard cluster assignments
            lexical_values: (N, M) top-M lexical weights w (log1p-ReLU logits)
            lexical_ids: (N, M) vocab ids of the top-M activations
            lexical_mask: (N,) bool; False = no lexical signature (factor = 1)

        Returns:
            (factor, stats): (N,) float32 multiplicative factor, stats dict
        """
        N, M = lexical_values.shape
        lam = float(self.lexical_lambda)
        device = lexical_values.device
        factor = torch.ones(N, dtype=torch.float32, device=device)

        stats = {
            'lexical_lambda': lam,
            'lexical_topm': int(M),
            'lexical_num_tokens': 0,
            'lexical_mean_r': 0.0,
            'lexical_mean_factor': 1.0,
        }
        if lexical_ids is None or lam <= 0:
            return factor, stats

        assignment = assignment.to(dtype=torch.long)
        values32 = lexical_values.to(dtype=torch.float32)

        all_r = []
        all_factor = []
        for k in torch.unique(assignment).tolist():
            mem_all = torch.nonzero(assignment == k).squeeze(-1)
            if lexical_mask is not None:
                mem = mem_all[lexical_mask[mem_all]]
            else:
                mem = mem_all
            n_mem = int(mem.numel())
            if n_mem == 0:
                continue

            vals = values32[mem]                       # (n, M)
            ids = lexical_ids[mem].to(dtype=torch.long)  # (n, M)
            n, m = vals.shape

            # Dense (n, U) matrix over the union of member vocab ids.
            flat_ids = ids.reshape(-1)
            flat_vals = vals.reshape(-1)
            uniq, local = torch.unique(flat_ids, return_inverse=True)
            W = torch.zeros(n, int(uniq.numel()), dtype=torch.float32, device=device)
            rows = torch.arange(flat_ids.numel(), device=device) // m
            W[rows, local] = flat_vals  # topk ids per token are distinct -> no collisions

            # Per-column max and second-max over members.
            k2 = min(2, n)
            top2 = torch.topk(W, k=k2, dim=0).values      # (k2, U)
            max1 = top2[0]
            max2 = top2[1] if k2 == 2 else torch.zeros_like(max1)
            col_argmax = W.argmax(dim=0)                  # (U,)
            is_owner = col_argmax.unsqueeze(0) == torch.arange(n, device=device).unsqueeze(1)
            rival = torch.where(is_owner, max2.unsqueeze(0), max1.unsqueeze(0))  # max_{j != i}

            # Marginal coverage: exclusive evidence per token.
            r = (W - rival).clamp_min(0.0).sum(dim=1)     # (n,)

            mean_r = r.mean()
            if float(mean_r.item()) > 0.0:
                rhat = r / mean_r.clamp_min(1e-12)
                factor[mem] = (1.0 - lam) + lam * rhat
            # else: all-zero lexical support -> leave f = 1 (neutral)

            all_r.append(r)
            all_factor.append(factor[mem])

        if all_r:
            r_cat = torch.cat(all_r)
            f_cat = torch.cat(all_factor)
            stats['lexical_num_tokens'] = int(r_cat.numel())
            stats['lexical_mean_r'] = float(r_cat.mean().item())
            stats['lexical_mean_factor'] = float(f_cat.mean().item())

        return factor, stats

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
