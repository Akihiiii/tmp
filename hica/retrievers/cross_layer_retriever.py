"""Cross-layer compression retriever for ColQwen3."""
from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from peft import PeftConfig, PeftModel
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor
from transformers.utils.import_utils import is_flash_attn_2_available

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]
for path in (PROJECT_ROOT, CURRENT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

# Compact English function-word set for lexical candidate filtering
# (mirrors DocRetriever's stopword step; digits and content words are kept).
_LEXICAL_STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no
nor not now of off on once only or other our ours ourselves out over own same
she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when
where which while who whom why will with would you your yours yourself
yourselves
""".split())

from colpali_engine.compression import (
    CrossLayerTokenPooler,
    extract_token_positions,
)
from colpali_engine.models import ColQwen3, ColQwen3Processor
from colpali_engine.utils.torch_utils import get_torch_device
from vidore_benchmark.retrievers.base_vision_retriever import BaseVisionRetriever
from vidore_benchmark.utils.data_utils import ListDataset


class CrossLayerColQwen3Retriever(BaseVisionRetriever):
    """ColQwen3 retriever with training-free cross-layer compression."""

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        device: str = "auto",
        num_workers: int = 0,
        # Compression config
        compressed_tokens: int = 128,
        # Cross-layer config
        middle_layer_index: int = 15,
        lambda_x: float = 1.0,
        lambda_s: float = 1.0,
        lambda_p: float = 0.5,
        use_position: bool = True,
        position_dim: int = 64,
        # Multi-start GMM config
        num_starts: int = 5,
        # Confidence config
        confidence_alpha: float = 1.0,
        confidence_beta: float = 1.0,
        confidence_gamma: float = 1.0,
        # GMM config
        soft_temperature: float = 0.2,
        # Top-level ablation switches
        routing_features: str = "cross_layer",  # "final_only" | "cross_layer"
        confidence_mode: str = "full",          # "pmax" | "p" | "full"
        warm_start: bool = False,
        aggregation_mode: str = "hard",         # "hard" | "soft" | "medoid" | "sparse_exemplar" | "trimmed" | "response_fit"
        trim_ratio: float = 0.2,                # trimmed-mean: drop fraction of farthest tokens per cluster
        response_probes: int = 32,              # response_fit: # of page-PCA probe directions
        response_lambda: float = 1.0,           # response_fit: ridge reg to mean (inf -> mean)
        init_mode: str = "kmeans",              # "kmeans" | "position_spread"
        seed_mode: str = "nearest_center",      # posspread bucket anchor: "nearest_center" | "max_norm"
        saliency_weight: bool = False,          # weight tokens by L2 norm
        clustering_mode: str = "gmm",           # "gmm" | "hierarchical" | "fps" | "certmerge"
        eps_stop: Optional[float] = None,       # certmerge: stop when worst cluster radius <= eps
        linkage_method: str = "average",        # hierarchical linkage: "average" | "ward" | "complete"
        covariance_type: str = "diag",          # GMM covariance: "diag" | "spherical" | "full" | "tied"
        project_dim: Optional[int] = None,      # PCA-project routing space (stabilizes GMM in high dim)
        # Sparse-exemplar config (C2, aggregation_mode == "sparse_exemplar")
        exemplar_n_clusters: int = 96,
        exemplar_budget: int = 128,
        exemplar_extreme: str = "far_from_mean",
        # Lexical coverage config (LexCA: frozen LM head -> top-M lexical
        # signatures -> marginal coverage re-weighting in the pooler)
        lexical_lambda: float = 0.0,            # 0 = off
        lexical_topm: int = 32,                 # top-M lexical activations per visual token
        lexical_stopword_filter: bool = True,   # drop function words / punctuation from candidates
        lexical_chunk_tokens: int = 256,        # token-chunk size for the vocab matmul (memory)
        # Other config
        max_visual_tokens: int = 1280,
        query_length_norm: bool = False,
    ) -> None:
        super().__init__(use_visual_embedding=True)

        self.device = get_torch_device(device)
        self.num_workers = num_workers
        self.compressed_tokens = compressed_tokens
        self.middle_layer_index = middle_layer_index
        self.max_visual_tokens = max_visual_tokens
        self.query_length_norm = query_length_norm

        # Initialize pooler
        self.pooler = CrossLayerTokenPooler(
            lambda_x=lambda_x,
            lambda_s=lambda_s,
            lambda_p=lambda_p,
            position_dim=position_dim,
            use_position=use_position,
            num_starts=num_starts,
            confidence_alpha=confidence_alpha,
            confidence_beta=confidence_beta,
            confidence_gamma=confidence_gamma,
            soft_temperature=soft_temperature,
            routing_features=routing_features,
            confidence_mode=confidence_mode,
            warm_start=warm_start,
            aggregation_mode=aggregation_mode,
            trim_ratio=trim_ratio,
            response_probes=response_probes,
            response_lambda=response_lambda,
            init_mode=init_mode,
            seed_mode=seed_mode,
            saliency_weight=saliency_weight,
            clustering_mode=clustering_mode,
            eps_stop=eps_stop,
            linkage_method=linkage_method,
            covariance_type=covariance_type,
            project_dim=project_dim,
            exemplar_n_clusters=exemplar_n_clusters,
            exemplar_budget=exemplar_budget,
            exemplar_extreme=exemplar_extreme,
            lexical_lambda=lexical_lambda,
            lexical_topm=lexical_topm,
        )

        # Lexical signature state (lazily initialized)
        self.lexical_lambda = lexical_lambda
        self.lexical_topm = lexical_topm
        self.lexical_stopword_filter = lexical_stopword_filter
        self.lexical_chunk_tokens = lexical_chunk_tokens
        self._lexical_head_weight: Optional[torch.Tensor] = None
        self._lexical_vocab_mask: Optional[torch.Tensor] = None

        self.last_compression_stats: List[Dict[str, Any]] = []
        self.last_compression_summary: Optional[Dict[str, Any]] = None

        # Load model and processor
        self.model = self._load_model(pretrained_model_name_or_path)
        self.processor = self._load_processor(pretrained_model_name_or_path)

    def _load_model(self, pretrained_model_name_or_path: str):
        """Load ColQwen3 model."""
        attn_impl = "flash_attention_2" if is_flash_attn_2_available() else None
        model_path = Path(pretrained_model_name_or_path)

        # Check if PEFT adapter
        if (model_path / "adapter_config.json").exists():
            peft_config = PeftConfig.from_pretrained(str(model_path))
            base_model_path = peft_config.base_model_name_or_path
            print(f"[model] Loading PEFT adapter from {model_path} with base {base_model_path}")

            try:
                base_model = ColQwen3.from_pretrained(
                    base_model_path,
                    dtype=torch.bfloat16,
                    device_map=self.device,
                    attn_implementation=attn_impl,
                ).eval()
            except Exception as exc:
                print(f"[model] ColQwen3 base load failed, fallback to AutoModel: {exc}")
                base_model = AutoModel.from_pretrained(
                    base_model_path,
                    trust_remote_code=True,
                    dtype=torch.bfloat16,
                    device_map=self.device,
                    attn_implementation=attn_impl,
                ).eval()

            model = PeftModel.from_pretrained(base_model, str(model_path)).eval()

            # Disable mask_non_image_embeddings
            for candidate in (model, getattr(model, "base_model", None), getattr(model, "model", None)):
                if hasattr(candidate, "mask_non_image_embeddings"):
                    candidate.mask_non_image_embeddings = False
            return model

        # Load base model
        try:
            model = ColQwen3.from_pretrained(
                pretrained_model_name_or_path,
                dtype=torch.bfloat16,
                device_map=self.device,
                attn_implementation=attn_impl,
            ).eval()
        except Exception as exc:
            print(f"[model] ColQwen3.from_pretrained failed, fallback to AutoModel: {exc}")
            model = AutoModel.from_pretrained(
                pretrained_model_name_or_path,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                device_map=self.device,
                attn_implementation=attn_impl,
            ).eval()

        # Disable mask_non_image_embeddings
        if hasattr(model, "mask_non_image_embeddings"):
            model.mask_non_image_embeddings = False

        return model

    def _load_processor(self, pretrained_model_name_or_path: str):
        """Load processor."""
        return AutoProcessor.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=True,
            use_fast=False,
            max_num_visual_tokens=self.max_visual_tokens,
        )

    # ------------------------------------------------------------------
    # Lexical signatures (LexCA): frozen LM head -> top-M per-token lexical
    # activations. Query-free, train-free, indexing-time only.
    # ------------------------------------------------------------------

    def _resolve_lexical_head_weight(self) -> torch.Tensor:
        """
        Resolve the (vocab, hidden) LM head projection weight.

        ColQwen3 ties the LM head to the input embeddings
        (tie_word_embeddings=True), so get_output_embeddings() (or the input
        embedding matrix as fallback) provides the vocabulary projection.
        Cached on the retrieval device.
        """
        if self._lexical_head_weight is not None:
            return self._lexical_head_weight

        model = self.model
        head = None
        # PeftModel forwards attribute access to the wrapped model.
        for obj in (model, getattr(model, "vlm", None)):
            if obj is None:
                continue
            if head is None:
                try:
                    head = obj.get_output_embeddings()
                except Exception:
                    head = None
            if head is None:
                try:
                    head = obj.get_input_embeddings()
                except Exception:
                    head = None

        if head is None or not hasattr(head, "weight"):
            raise RuntimeError(
                "Could not resolve LM head / embedding weight for lexical signatures."
            )

        weight = head.weight.detach()  # (vocab, hidden)
        self._lexical_head_weight = weight.to(self.device)
        vocab, hidden = self._lexical_head_weight.shape
        print(f"[lexical] head weight resolved: vocab={vocab}, hidden={hidden}")
        return self._lexical_head_weight

    def _get_lexical_vocab_mask(self, vocab_size: int) -> torch.Tensor:
        """
        (vocab,) bool mask; True = keep as lexical candidate.

        Filters special tokens, purely non-alphanumeric pieces, and English
        function words. Numbers and content subwords are kept (they carry
        retrieval evidence, e.g. "2024", "revenue").
        """
        if self._lexical_vocab_mask is not None and self._lexical_vocab_mask.numel() == vocab_size:
            return self._lexical_vocab_mask

        if not self.lexical_stopword_filter:
            mask = torch.ones(vocab_size, dtype=torch.bool)
        else:
            tokenizer = getattr(self.processor, "tokenizer", None)
            if tokenizer is None:
                print("[lexical] no tokenizer available; skipping stopword filter")
                mask = torch.ones(vocab_size, dtype=torch.bool)
            else:
                pieces = tokenizer.convert_ids_to_tokens(list(range(vocab_size)))
                keep = []
                for piece in pieces:
                    # Strip BPE space markers (Qwen uses the unicode space piece)
                    text = piece.replace("▁", "").replace("Ġ", "").strip()
                    if not text:
                        keep.append(False)
                        continue
                    if text.startswith("<") and text.endswith(">"):
                        keep.append(False)  # special / reserved token
                        continue
                    if not any(ch.isalnum() for ch in text):
                        keep.append(False)  # punctuation / symbols only
                        continue
                    if text.lower() in _LEXICAL_STOPWORDS:
                        keep.append(False)
                        continue
                    keep.append(True)
                mask = torch.tensor(keep, dtype=torch.bool)
                print(
                    f"[lexical] vocab filter: kept {int(mask.sum().item())}/{vocab_size} "
                    f"candidates (stopwords/punctuation/specials dropped)"
                )

        self._lexical_vocab_mask = mask.to(self.device)
        return self._lexical_vocab_mask

    def _compute_lexical_signatures(
        self,
        final_hidden: torch.Tensor,
        attention_mask: torch.Tensor,
        input_ids: torch.Tensor,
        image_token_id: Optional[int],
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Per-page top-M lexical signatures from the frozen LM head.

        For each valid visual token i: chunked matmul against the (tied) LM
        head weight -> logits over the vocabulary, SPLADE-style weight
        w = log(1 + ReLU(logits)), keep top-M (values, ids). Non-visual tokens
        get zero values and mask=False (the pooler leaves their factor at 1).

        Args:
            final_hidden: (B, S, hidden) FINAL post-norm hidden states
                (hidden_states[-1]), i.e. the LM head input
            attention_mask: (B, S)
            input_ids: (B, S)
            image_token_id: visual token id; None = treat all valid tokens

        Returns:
            List (per page) of dicts with 'lexical_values' (N, M) float32,
            'lexical_ids' (N, M) long, 'lexical_mask' (N,) bool — rows aligned
            with the valid-token ordering used for the page features.
        """
        head_w = self._resolve_lexical_head_weight()  # (V, Hd), on device
        vocab_mask = self._get_lexical_vocab_mask(head_w.shape[0])  # (V,)

        M = self.lexical_topm
        chunk = max(1, self.lexical_chunk_tokens)
        signatures: List[Dict[str, torch.Tensor]] = []

        for i in range(final_hidden.shape[0]):
            valid = attention_mask[i].bool()
            hidden = final_hidden[i][valid]  # (N, Hd) — aligned with page features
            N = hidden.shape[0]

            is_visual = (
                (input_ids[i][valid] == image_token_id)
                if image_token_id is not None
                else torch.ones(N, dtype=torch.bool, device=self.device)
            )

            values = torch.zeros(N, M, dtype=torch.float32, device=self.device)
            ids = torch.zeros(N, M, dtype=torch.long, device=self.device)

            vis_rows = torch.nonzero(is_visual).squeeze(-1)
            if vis_rows.numel() > 0:
                h_vis = hidden[vis_rows].to(head_w.dtype)  # (Nv, Hd)
                for start in range(0, int(vis_rows.numel()), chunk):
                    rows = vis_rows[start:start + chunk]
                    logits = hidden[rows].to(head_w.dtype) @ head_w.t()  # (c, V)
                    logits = logits.float()
                    logits = logits.masked_fill(~vocab_mask.unsqueeze(0), float("-inf"))
                    # w = log(1 + ReLU(l)): monotone in l for l > 0, 0 otherwise,
                    # so topk(w) == topk(clamped logits).
                    w = torch.log1p(torch.relu(logits))
                    top_vals, top_ids = w.topk(M, dim=-1)
                    values[rows] = top_vals
                    ids[rows] = top_ids

            signatures.append(
                {
                    "lexical_values": values,
                    "lexical_ids": ids,
                    "lexical_mask": is_visual,
                }
            )

        return signatures

    def process_images(self, images: List[Image.Image]):
        """Process images."""
        return self.processor.process_images(images=images).to(self.device)

    def process_queries(self, queries: List[str]):
        """Process queries."""
        if hasattr(self.processor, "process_queries"):
            return self.processor.process_queries(queries=queries).to(self.device)
        if hasattr(self.processor, "process_texts"):
            return self.processor.process_texts(texts=queries).to(self.device)
        raise AttributeError("Processor does not implement process_queries/process_texts")

    def _extract_embeddings(self, model_output) -> torch.Tensor:
        """Extract embeddings from model output (backward compatible for queries)."""
        # Handle MultiLayerEmbeddings
        if hasattr(model_output, "get_final_layer"):
            return model_output.get_final_layer()

        # Handle standard tensor outputs
        if isinstance(model_output, torch.Tensor):
            return model_output
        if hasattr(model_output, "embeddings") and isinstance(model_output.embeddings, torch.Tensor):
            return model_output.embeddings
        if hasattr(model_output, "last_hidden_state") and isinstance(model_output.last_hidden_state, torch.Tensor):
            return model_output.last_hidden_state
        if isinstance(model_output, dict):
            for key in ("embeddings", "last_hidden_state", "logits"):
                value = model_output.get(key)
                if isinstance(value, torch.Tensor):
                    return value
        if isinstance(model_output, (list, tuple)) and model_output and isinstance(model_output[0], torch.Tensor):
            return model_output[0]

        raise TypeError(f"Unsupported model output type for embeddings: {type(model_output)}")

    def _extract_multi_layer_tokens_from_embeddings(
        self,
        batch_inputs: Dict[str, torch.Tensor],
        final_embeddings: torch.Tensor,
        middle_embeddings: torch.Tensor,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Extract multi-layer features from pre-computed embeddings.

        Args:
            batch_inputs: Batch inputs from processor
            final_embeddings: (batch, seq, dim) - Final layer embeddings
            middle_embeddings: (batch, seq, dim) - Middle layer embeddings

        Returns:
            List of dicts, each containing:
                - 'final_layer': Tensor (N, dim)
                - 'middle_layer': Tensor (N, dim)
                - 'positions': Tensor (N, 2)
        """
        # Extract position info
        image_grid_thw = batch_inputs.get("image_grid_thw", None)

        # Extract per-page tokens
        page_features_list = []

        batch_size = final_embeddings.shape[0]
        for i in range(batch_size):
            # Get attention mask for this page
            attention_mask = batch_inputs["attention_mask"][i]  # (seq,)
            valid_mask = attention_mask.bool()

            # Extract valid tokens
            final_tokens = final_embeddings[i][valid_mask]  # (N, dim)
            middle_tokens = middle_embeddings[i][valid_mask]  # (N, dim)

            # Extract positions for visual tokens. ColQwen3 merges patches
            # (spatial_merge_size>1), so the #visual tokens != h*w. We locate the
            # contiguous visual-token block via image_token_id and lay it out in
            # row-major order over the (h, w) grid, one token per merged patch
            # block. Non-visual tokens (text/special) get positions = None
            # (they are dropped from the routing space anyway).
            positions = None
            if image_grid_thw is not None and i < image_grid_thw.shape[0]:
                thw = image_grid_thw[i]
                h, w = thw[1].item(), thw[2].item()
                input_ids_i = batch_inputs["input_ids"][i]
                image_token_id = getattr(self.model.config, "image_token_id", None)
                if image_token_id is not None:
                    valid_ids = input_ids_i[valid_mask]
                    vis_mask = (valid_ids == image_token_id)
                    vis_idx = vis_mask.nonzero(as_tuple=False).flatten()
                    if vis_idx.numel() > 0:
                        # Visual tokens are contiguous; grid = (h, w), each token
                        # covers a merged patch block of size (h_g, w_g).
                        M = vis_idx.numel()
                        # Layout over grid: distribute M tokens over h rows / w cols
                        # assuming merge factor ~= ceil(sqrt(h*w / M))
                        merge = max(1, int(round((h * w) / M) ** 0.5))
                        gh = max(1, h // merge)
                        gw = max(1, w // merge)
                        # map each visual token (row-major) to block center
                        rows = torch.arange(M, dtype=torch.float32, device=self.device)
                        r_idx = rows // gw
                        c_idx = rows % gw
                        u = (r_idx + 0.5) / gh
                        v = (c_idx + 0.5) / gw
                        vis_pos = torch.stack([u, v], dim=1)
                        # positions for ALL valid tokens; visual tokens get grid pos,
                        # non-visual tokens get a sentinel (-1) that is unused.
                        positions = torch.full(
                            (final_tokens.shape[0], 2), -1.0, dtype=torch.float32, device=self.device
                        )
                        positions[vis_idx] = vis_pos

            page_features = {
                'final_layer': final_tokens,
                'middle_layer': middle_tokens,
                'positions': positions,
            }
            page_features_list.append(page_features)

        return page_features_list
        # Get embeddings
        final_embeddings = multi_layer_output.get_final_layer()  # (batch, seq, dim)
        middle_embeddings = multi_layer_output.get_middle_layer(0)  # (batch, seq, dim)

        # Extract position info
        image_grid_thw = batch_inputs.get("image_grid_thw", None)

        # Extract per-page tokens
        page_features_list = []

        batch_size = final_embeddings.shape[0]
        for i in range(batch_size):
            # Get attention mask for this page
            attention_mask = batch_inputs["attention_mask"][i]  # (seq,)
            valid_mask = attention_mask.bool()

            # Extract valid tokens
            final_tokens = final_embeddings[i][valid_mask]  # (N, dim)
            middle_tokens = middle_embeddings[i][valid_mask]  # (N, dim)

            # Extract positions if available
            positions = None
            if image_grid_thw is not None and i < image_grid_thw.shape[0]:
                thw = image_grid_thw[i]
                h, w = thw[1].item(), thw[2].item()
                expected_tokens = h * w

                # Check if token count matches
                if final_tokens.shape[0] == expected_tokens:
                    # Generate normalized grid coordinates
                    u_coords = torch.arange(h, dtype=torch.float32, device=self.device) / max(h - 1, 1)
                    v_coords = torch.arange(w, dtype=torch.float32, device=self.device) / max(w - 1, 1)
                    u_grid, v_grid = torch.meshgrid(u_coords, v_coords, indexing='ij')
                    positions = torch.stack([u_grid.flatten(), v_grid.flatten()], dim=1)

            page_features = {
                'final_layer': final_tokens,
                'middle_layer': middle_tokens,
                'positions': positions,
            }
            page_features_list.append(page_features)

        return page_features_list

    def forward_queries(self, queries: List[str], batch_size: int, **kwargs) -> List[torch.Tensor]:
        """Forward queries (single layer only)."""
        dataloader = DataLoader(
            dataset=ListDataset[str](queries),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self.process_queries,
            num_workers=self.num_workers,
        )

        query_embeddings: List[torch.Tensor] = []
        with torch.no_grad():
            for batch_query in tqdm(dataloader, desc="Forward queries", leave=False):
                model_inputs = self._prepare_model_inputs(batch_query)
                # Queries only need final layer
                embeddings_query = self._extract_embeddings(self.model(**model_inputs))
                query_embeddings.extend(self._extract_query_tokens(batch_query, embeddings_query))

        return query_embeddings

    def forward_passages(self, passages: List[Image.Image], batch_size: int, **kwargs) -> List[torch.Tensor]:
        """Forward passages with cross-layer compression."""
        dataloader = DataLoader(
            dataset=ListDataset[Image.Image](passages),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self.process_images,
            num_workers=self.num_workers,
        )

        passage_embeddings: List[torch.Tensor] = []
        all_stats: List[Dict[str, Any]] = []

        # Timing accumulators (wall-clock, per batch)
        feat_time_s = 0.0
        compress_time_s = 0.0

        with torch.no_grad():
            for batch_doc in tqdm(dataloader, desc="Forward passages", leave=False):
                model_inputs = self._prepare_model_inputs(batch_doc)

                # Extract multi-layer features
                # Use output_hidden_states=True to get all layers
                _t0 = time.perf_counter()
                outputs = self.model(
                    **model_inputs,
                    output_hidden_states=True,
                )

                # Extract hidden states
                # outputs is ColQwen3ForRetrievalOutput with 'embeddings' and 'hidden_states'
                hidden_states = None
                if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                    hidden_states = outputs.hidden_states  # Tuple of (batch, seq, hidden)

                    # Get final and middle layer
                    final_embeddings = outputs.embeddings  # Already projected and normalized
                    num_layers = len(hidden_states)

                    # Normalize middle_layer_index
                    middle_idx = self.middle_layer_index
                    if middle_idx < 0:
                        middle_idx = num_layers + middle_idx

                    if middle_idx >= num_layers:
                        print(f"Warning: middle_layer_index {middle_idx} out of range, using layer {num_layers // 2}")
                        middle_idx = num_layers // 2

                    # Project middle layer
                    middle_hidden = hidden_states[middle_idx]
                    proj_dtype = self.model.embedding_proj_layer.weight.dtype
                    middle_embeddings = self.model.embedding_proj_layer(middle_hidden.to(proj_dtype))
                    middle_embeddings = middle_embeddings / middle_embeddings.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    if "attention_mask" in model_inputs:
                        middle_embeddings = middle_embeddings * model_inputs["attention_mask"].unsqueeze(-1)
                else:
                    # Fallback: use same embeddings for both
                    final_embeddings = outputs.embeddings
                    middle_embeddings = outputs.embeddings

                feat_time_s += time.perf_counter() - _t0

                # Extract per-page features
                page_features_list = self._extract_multi_layer_tokens_from_embeddings(
                    batch_doc,
                    final_embeddings,
                    middle_embeddings,
                )

                # Cross-layer compression (skip when compressed_tokens <= 0 => no-compression upper bound)
                _t1 = time.perf_counter()
                if self.compressed_tokens > 0:
                    # Lexical signatures (LexCA): frozen LM head over the FINAL
                    # post-norm hidden states (the LM head input), visual tokens
                    # only. Attached to the page features consumed by the pooler.
                    if self.lexical_lambda > 0 and hidden_states is not None:
                        image_token_id = getattr(self.model.config, "image_token_id", None)
                        lexical_sigs = self._compute_lexical_signatures(
                            final_hidden=hidden_states[-1],
                            attention_mask=model_inputs["attention_mask"],
                            input_ids=model_inputs["input_ids"],
                            image_token_id=image_token_id,
                        )
                        for page_features, sig in zip(page_features_list, lexical_sigs):
                            page_features.update(sig)
                    elif self.lexical_lambda > 0:
                        print("[lexical] WARNING: hidden_states unavailable from model "
                              "output; running WITHOUT lexical re-weighting")

                    pooled_output = self.pooler.pool_embeddings(
                        page_features_list,
                        n_components=self.compressed_tokens,
                        num_workers=self.num_workers,
                    )
                    pooled_embeddings = pooled_output.pooled_embeddings
                    batch_stats = pooled_output.stats if isinstance(pooled_output.stats, list) else []
                else:
                    # No compression: return raw final-layer tokens (max_visual_tokens per page)
                    pooled_embeddings = [page["final_layer"] for page in page_features_list]
                    batch_stats = []
                compress_time_s += time.perf_counter() - _t1

                if isinstance(pooled_embeddings, torch.Tensor):
                    batch_embeddings = list(torch.unbind(pooled_embeddings))
                else:
                    batch_embeddings = pooled_embeddings

                all_stats.extend(batch_stats)
                passage_embeddings.extend([emb.to("cpu") for emb in batch_embeddings])

        self.last_compression_stats = all_stats
        self.last_compression_summary = self._summarize_compression_stats(all_stats)
        if self.last_compression_summary:
            num_pages = self.last_compression_summary.get("num_pages", 0)
            self.last_compression_summary["compress_time_per_page_ms"] = (
                (compress_time_s / num_pages * 1000.0) if num_pages else None
            )
            self.last_compression_summary["feature_time_per_page_ms"] = (
                (feat_time_s / num_pages * 1000.0) if num_pages else None
            )
            self.last_compression_summary["total_compress_time_s"] = compress_time_s
            self.last_compression_summary["total_feature_time_s"] = feat_time_s
            # Storage: K compressed tokens x dim x dtype bytes per page
            dim = 0
            if passage_embeddings:
                dim = passage_embeddings[0].shape[-1]
            dtype_bytes = torch.empty(0, dtype=passage_embeddings[0].dtype).element_size() if passage_embeddings else 0
            self.last_compression_summary["compressed_storage_bytes_per_page"] = (
                self.compressed_tokens * dim * dtype_bytes if dim and dtype_bytes else None
            )

        return passage_embeddings

    def _prepare_model_inputs(self, batch_inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Prepare model inputs."""
        if "pixel_values" not in batch_inputs:
            return batch_inputs

        pixel_values = batch_inputs["pixel_values"]
        if not isinstance(pixel_values, torch.Tensor) or pixel_values.dim() != 3:
            return batch_inputs

        # Handle pixel_values concatenation for ColQwen3
        offsets = batch_inputs["image_grid_thw"].prod(dim=1).tolist()
        model_inputs = dict(batch_inputs)
        model_inputs["pixel_values"] = torch.cat(
            [pixel_sequence[:offset] for pixel_sequence, offset in zip(pixel_values, offsets)],
            dim=0,
        )
        return model_inputs

    def _extract_query_tokens(
        self,
        batch_query: Dict[str, torch.Tensor],
        embeddings: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Extract query tokens."""
        query_embeddings = []
        attention_mask = batch_query["attention_mask"]

        for i in range(embeddings.shape[0]):
            mask = attention_mask[i].bool()
            query_embeddings.append(embeddings[i][mask].cpu())

        return query_embeddings

    def _summarize_compression_stats(self, stats: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Summarize compression stats."""
        if not stats:
            return {}

        summary = {
            'num_pages': len(stats),
            'mean_confidence': sum(s.get('mean_confidence', 0) for s in stats) / len(stats),
            'mean_stability': sum(s.get('mean_stability', 0) for s in stats) / len(stats),
            'mean_empty_cluster_ratio': sum(s.get('empty_cluster_ratio', 0) for s in stats) / len(stats),
        }
        return summary

    def get_last_compression_summary(self) -> Optional[Dict[str, Any]]:
        """Get the last compression summary."""
        return self.last_compression_summary

    def reset_last_compression_stats(self) -> None:
        """Reset compression stats."""
        self.last_compression_stats = []
        self.last_compression_summary = None

    def get_scores(
        self,
        query_embeddings: Union[torch.Tensor, List[torch.Tensor]],
        passage_embeddings: Union[torch.Tensor, List[torch.Tensor]],
        batch_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute MaxSim scores."""
        if isinstance(query_embeddings, torch.Tensor):
            query_embeddings = list(torch.unbind(query_embeddings))
        if isinstance(passage_embeddings, torch.Tensor):
            passage_embeddings = list(torch.unbind(passage_embeddings))

        scores = []

        for query_emb in query_embeddings:
            if isinstance(query_emb, np.ndarray):
                query_emb = torch.from_numpy(query_emb)
            query_emb = query_emb.to(self.device)

            if self.query_length_norm:
                query_emb = query_emb / query_emb.shape[0]

            query_scores = []
            for passage_emb in passage_embeddings:
                if isinstance(passage_emb, np.ndarray):
                    passage_emb = torch.from_numpy(passage_emb)
                passage_emb = passage_emb.to(self.device)

                # MaxSim
                sim_matrix = torch.matmul(query_emb, passage_emb.T)
                max_sim_scores, _ = sim_matrix.max(dim=1)
                score = max_sim_scores.sum()
                query_scores.append(score)

            scores.append(torch.stack(query_scores))

        return torch.stack(scores)
