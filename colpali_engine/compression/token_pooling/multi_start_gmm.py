"""Multi-start GMM clustering with stability computation."""
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


@dataclass
class MultiStartClusteringResult:
    """Result from multi-start GMM clustering."""

    assignments: List[torch.Tensor]  # Hard assignments from each run
    soft_probs: List[torch.Tensor]   # Soft probabilities from each run
    stability: torch.Tensor          # (N,) stability score for each token
    final_assignment: torch.Tensor   # (N,) final aligned assignment
    centers_list: List[torch.Tensor] # Centers from each run


class MultiStartGMMClusterer:
    """
    Multi-start GMM clustering with Hungarian alignment and stability computation.

    Runs GMM T times with different random seeds, aligns cluster labels via
    Hungarian matching, and computes stability scores.
    """

    def __init__(
        self,
        num_starts: int = 5,
        seed_start: int = 0,
        covariance_type: str = 'diag',
        reg_covar: float = 1e-6,
        max_iter: int = 100,
        init_params: str = 'kmeans',
        warm_start: bool = False,
        project_dim: Optional[int] = None,
        init_mode: str = 'kmeans',
        seed_mode: str = 'nearest_center',
    ):
        """
        Args:
            num_starts: Number of GMM runs (T)
            seed_start: Starting random seed
            covariance_type: GMM covariance type
            reg_covar: Regularization for covariance
            max_iter: Maximum iterations for GMM
            init_params: Initialization method for GMM
            warm_start: If True, run t>0 is initialized from the previous run's
                fitted centers (means_init + sklearn warm_start) instead of an
                independent k-means init. This is a production speed-up only:
                it makes runs non-independent, so the stability signal loses its
                "robustness to initialization" semantics. Paper default = False.
            project_dim: If set (and < feature dim), PCA-project the routing
                features to this many dims before GMM fitting. GMM is the
                compute bottleneck (high-dim diag-cov EM is slow and unstable);
                the fitted centers are inverse-transformed back to the original
                space for cosine-soft assignment, so the assignment interface is
                unchanged. Per-page PCA, no cross-page leakage.
            init_mode: "kmeans" (sklearn default k-means++ via init_params) or
                "position_spread" — pick K seed tokens whose (u,v) grid positions
                tile the page space evenly and use their feature vectors as
                means_init. Uses token grid position to cover the page uniformly;
                requires cluster() to receive `positions` (N,2) in [0,1]^2.
            seed_mode: how to pick the anchor token inside each spatial bucket
                when init_mode == "position_spread":
                "nearest_center" = token closest to the bucket cell center
                (pure spatial coverage);
                "max_norm" = token with the largest L2 norm in the bucket
                (spatial coverage + content saliency: keeps the most
                information-dense token per page region).
        """
        self.num_starts = num_starts
        self.seed_start = seed_start
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.max_iter = max_iter
        self.init_params = init_params
        self.warm_start = warm_start
        self.project_dim = project_dim
        self.init_mode = init_mode
        self.seed_mode = seed_mode

    def _position_spread_seeds(
        self,
        positions: torch.Tensor,
        features_np: np.ndarray,
        K: int,
    ) -> np.ndarray:
        """
        Pick K seed tokens whose grid positions tile the page space evenly.

        Uses the token (u,v) grid positions to select one "anchor" token per
        spatial bucket (rows x cols partition of [0,1]^2), taking the token
        nearest each bucket center. Returns their feature vectors as means_init.
        """
        if positions is None:
            raise ValueError("init_mode='position_spread' requires positions (N,2)")
        pos = positions.float().cpu().numpy()  # (N, 2) in [0,1]^2
        N = pos.shape[0]
        # Keep only valid grid tokens (sentinel -1 marks non-visual tokens)
        valid = (pos[:, 0] >= 0) & (pos[:, 1] >= 0)
        if not valid.all():
            idx_full = np.arange(N)
            idx_valid = idx_full[valid]
            pos = pos[valid]
            N = pos.shape[0]
        else:
            idx_valid = np.arange(N)
        # Content saliency per valid token (L2 norm), used by seed_mode="max_norm"
        valid_norms = np.linalg.norm(features_np[valid], axis=-1)  # (N_valid,)
        # Partition into ~K spatial buckets: choose grid cols = ceil(sqrt(K))
        cols = int(math.ceil(math.sqrt(K)))
        rows = int(math.ceil(K / cols))
        # Discretize positions
        u_idx = np.clip((pos[:, 0] * cols).astype(np.int64), 0, cols - 1)
        v_idx = np.clip((pos[:, 1] * rows).astype(np.int64), 0, rows - 1)
        bucket_id = u_idx * rows + v_idx
        # For each bucket, token nearest to bucket cell center
        seeds = []
        used = set()
        for c in range(cols):
            for r in range(rows):
                cell = c * rows + r
                mask = bucket_id == cell
                idxs = np.nonzero(mask)[0]
                if idxs.size == 0:
                    continue
                cu = (c + 0.5) / cols
                cv = (r + 0.5) / rows
                if self.seed_mode == "max_norm":
                    # spatial coverage + content saliency: most info-dense token
                    chosen = int(idxs[valid_norms[idxs].argmax()])
                else:
                    # pure spatial coverage: token nearest bucket cell center
                    dist2 = (pos[idxs, 0] - cu) ** 2 + (pos[idxs, 1] - cv) ** 2
                    chosen = int(idxs[dist2.argmin()])  # index in valid subset
                full_chosen = int(idx_valid[chosen])  # index in full token list
                if full_chosen not in used:
                    used.add(full_chosen)
                    seeds.append(features_np[full_chosen])
        # Fill up to K (if some buckets empty / dedup reduced count)
        if len(seeds) < K:
            remain = [int(i) for i in idx_valid if int(i) not in used]
            rng = np.random.default_rng(self.seed_start)
            rng.shuffle(remain)
            for i in remain[: K - len(seeds)]:
                seeds.append(features_np[i])
        seeds = seeds[:K]
        while len(seeds) < K:
            seeds.append(features_np[0])
        return np.asarray(seeds, dtype=np.float32)

    def cluster(
        self,
        features: torch.Tensor,
        n_clusters: int,
        soft_temperature: float = 1.0,
        positions: Optional[torch.Tensor] = None,
    ) -> MultiStartClusteringResult:
        """
        Run multi-start GMM clustering.

        Args:
            features: (N, D) routing features
            n_clusters: Number of clusters (K)
            soft_temperature: Temperature for softmax (for soft probabilities)
            positions: (N, 2) normalized grid positions in [0,1]^2, used only
                when init_mode == "position_spread".

        Returns:
            MultiStartClusteringResult
        """
        N, D = features.shape
        K = min(n_clusters, N)

        # Handle edge case: K=1
        if K == 1:
            assignment = torch.zeros(N, dtype=torch.long)
            soft_prob = torch.ones(N, 1, dtype=torch.float32)
            stability = torch.ones(N, dtype=torch.float32)
            center = features.mean(dim=0, keepdim=True)

            return MultiStartClusteringResult(
                assignments=[assignment] * self.num_starts,
                soft_probs=[soft_prob] * self.num_starts,
                stability=stability,
                final_assignment=assignment,
                centers_list=[center] * self.num_starts,
            )

        # Run GMM multiple times
        assignments = []
        soft_probs = []
        centers_list = []

        # Convert to float32 for numpy/sklearn compatibility
        features_float32 = features.float()  # BFloat16 -> Float32
        features_np = features_float32.cpu().numpy().astype(np.float32)

        # Optional per-page PCA projection to speed up / stabilize GMM fitting.
        # Centers are inverse-transformed back to the original space for the
        # cosine-soft assignment below (assignment space is unchanged).
        pca = None
        fit_features_np = features_np
        if self.project_dim is not None and self.project_dim < D:
            pca = PCA(n_components=self.project_dim, random_state=self.seed_start).fit(features_np)
            fit_features_np = pca.transform(features_np)

        prev_means = None
        for t in range(self.num_starts):
            seed = self.seed_start + t

            # Fit GMM
            gmm_kwargs = dict(
                n_components=K,
                covariance_type=self.covariance_type,
                random_state=seed,
                reg_covar=self.reg_covar,
                max_iter=self.max_iter,
            )
            # Position-spread initialization: seed centers from spatially spread tokens
            if self.init_mode == "position_spread" and t == 0:
                means_init = self._position_spread_seeds(positions, fit_features_np, K)
                if pca is not None:
                    # _position_spread_seeds works in the (possibly projected) fit space
                    pass  # seeds already in fit_features_np space
                gmm_kwargs.update(init_params="kmeans", means_init=means_init)
            # Warm-start: initialize run t>0 from the previous run's fitted centers
            elif self.warm_start and t > 0 and prev_means is not None:
                gmm_kwargs.update(
                    init_params="kmeans",
                    warm_start=True,
                    means_init=prev_means,
                )
            else:
                gmm_kwargs["init_params"] = self.init_params
            gmm = GaussianMixture(**gmm_kwargs)
            gmm.fit(fit_features_np)

            # Get centers (inverse-project back to original feature space)
            means_fit = np.asarray(gmm.means_, dtype=np.float32)
            if pca is not None:
                means_fit = pca.inverse_transform(means_fit).astype(np.float32)
            prev_means = means_fit.copy()
            centers = torch.from_numpy(prev_means)

            # Move centers to same device as features
            centers = centers.to(device=features.device, dtype=features.dtype)

            # Compute cosine similarity and soft assignment
            features_norm = F.normalize(features, dim=-1)
            centers_norm = F.normalize(centers, dim=-1)

            logits = torch.matmul(features_norm, centers_norm.T) / soft_temperature
            soft_prob = F.softmax(logits, dim=-1)

            # Hard assignment
            assignment = soft_prob.argmax(dim=-1)

            assignments.append(assignment)
            soft_probs.append(soft_prob)
            centers_list.append(centers)

        # Align cluster labels across runs
        aligned_assignments = self._align_clusters(assignments, K)

        # Compute stability
        stability = self._compute_stability(aligned_assignments)

        # Get final assignment (majority vote)
        stacked = torch.stack(aligned_assignments, dim=0)
        final_assignment = torch.mode(stacked, dim=0).values

        return MultiStartClusteringResult(
            assignments=assignments,
            soft_probs=soft_probs,
            stability=stability,
            final_assignment=final_assignment,
            centers_list=centers_list,
        )

    def _align_clusters(
        self,
        assignments: List[torch.Tensor],
        n_clusters: int,
    ) -> List[torch.Tensor]:
        """
        Align cluster labels across different GMM runs using Hungarian matching.

        Args:
            assignments: List of (N,) tensors, hard assignments from each run
            n_clusters: Number of clusters (K)

        Returns:
            aligned_assignments: List of (N,) tensors with aligned labels
        """
        if len(assignments) <= 1:
            return assignments

        # Use first run as reference
        reference = assignments[0]
        device = reference.device
        aligned = [reference]

        for assign in assignments[1:]:
            # Build confusion matrix
            conf_matrix = self._build_confusion_matrix(reference, assign, n_clusters)

            # Hungarian matching: find best permutation
            # We want to maximize agreement, so use negative confusion matrix
            row_ind, col_ind = linear_sum_assignment(-conf_matrix)

            # Build mapping from old cluster label to new cluster label
            mapping = {old: new for new, old in zip(row_ind, col_ind)}

            # Apply mapping
            aligned_assign = torch.tensor(
                [mapping.get(c.item(), c.item()) for c in assign],
                dtype=assign.dtype,
                device=device,
            )
            aligned.append(aligned_assign)

        return aligned

    def _build_confusion_matrix(
        self,
        ref_assign: torch.Tensor,
        target_assign: torch.Tensor,
        n_clusters: int,
    ) -> np.ndarray:
        """
        Build confusion matrix between two cluster assignments.

        Args:
            ref_assign: (N,) reference assignments
            target_assign: (N,) target assignments
            n_clusters: Number of clusters (K)

        Returns:
            conf_matrix: (K, K) confusion matrix
                conf_matrix[i, j] = number of tokens assigned to cluster i in ref
                                   and cluster j in target
        """
        K = n_clusters
        conf_matrix = np.zeros((K, K), dtype=np.int64)

        # Move to CPU before converting to numpy
        ref_np = ref_assign.cpu().numpy()
        target_np = target_assign.cpu().numpy()

        for i in range(len(ref_np)):
            ref_cluster = ref_np[i]
            target_cluster = target_np[i]
            conf_matrix[ref_cluster, target_cluster] += 1

        return conf_matrix

    def _compute_stability(
        self,
        aligned_assignments: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute stability score: s_i = (1/T) Σ 𝟙[h_i^(t) = h̄_i]

        Args:
            aligned_assignments: List of (N,) aligned assignments

        Returns:
            stability: (N,) stability scores
        """
        # Stack all assignments
        stacked = torch.stack(aligned_assignments, dim=0)  # (T, N)

        # Get mode (most common assignment for each token)
        mode_assignment = torch.mode(stacked, dim=0).values  # (N,)

        # Compute stability: fraction of runs that agree with mode
        agreement = (stacked == mode_assignment.unsqueeze(0)).float()
        stability = agreement.mean(dim=0)  # (N,)

        return stability


def compute_self_consistent_confidence(
    soft_probs: List[torch.Tensor],
    stability: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
) -> torch.Tensor:
    """
    Compute self-consistent confidence: p̃_i = p_i^α · s_i^β · m_i^γ

    Where:
        - p_i = max_k a_ik (assignment confidence)
        - s_i = clustering stability
        - m_i = a_i,(1) - a_i,(2) (routing margin)

    Args:
        soft_probs: List of (N, K) soft probabilities from each run
        stability: (N,) stability scores
        alpha: Exponent for assignment confidence
        beta: Exponent for stability
        gamma: Exponent for routing margin

    Returns:
        confidence: (N,) confidence scores
    """
    # Average soft probabilities across runs
    avg_probs = torch.stack(soft_probs, dim=0).mean(dim=0)  # (N, K)

    # Assignment confidence: p_i = max_k a_ik
    p_i = avg_probs.max(dim=-1).values

    # Routing margin: m_i = a_i,(1) - a_i,(2)
    top2 = avg_probs.topk(2, dim=-1).values
    m_i = top2[:, 0] - top2[:, 1]

    # Per-page min-max normalize the margin. Raw top-2 gaps collapse to ~1e-3
    # when K is large (e.g. K=128), which would push the product confidence to
    # ~1e-4 everywhere and effectively degrade aggregation to mean pooling.
    m_lo = m_i.min()
    m_hi = m_i.max()
    if m_hi - m_lo > 1e-8:
        m_hat = (m_i - m_lo) / (m_hi - m_lo)
    else:
        m_hat = torch.ones_like(m_i)

    # Compute confidence
    confidence = (p_i ** alpha) * (stability ** beta) * (m_hat ** gamma)

    return confidence
