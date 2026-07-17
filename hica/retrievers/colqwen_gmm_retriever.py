from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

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

from colpali_engine.compression import GMMCosineSoftTokenPooler
from colpali_engine.models import ColQwen3, ColQwen3Processor
from colpali_engine.utils.torch_utils import get_torch_device
from vidore_benchmark.retrievers.base_vision_retriever import BaseVisionRetriever
from vidore_benchmark.utils.data_utils import ListDataset


class GMMColQwen3Retriever(BaseVisionRetriever):
    """ColQwen3 retriever with configurable GMM token compression for single-page passages."""

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        device: str = "auto",
        num_workers: int = 0,
        compressed_tokens: int = 128,
        gmm_num_workers: Optional[int] = None,
        gmm_cosine_soft_temperature: float = 0.2,
        gmm_cosine_soft_weight_mode: str = 'pmax',
        gmm_cosine_soft_alpha: float = 0.0,
        max_visual_tokens: int = 1280,
        query_length_norm: bool = False,
    ) -> None:
        super().__init__(use_visual_embedding=True)
        self.device = get_torch_device(device)
        self.num_workers = num_workers
        self.compressed_tokens = compressed_tokens
        self.gmm_num_workers = gmm_num_workers
        self.gmm_cosine_soft_temperature = gmm_cosine_soft_temperature
        self.gmm_cosine_soft_weight_mode = gmm_cosine_soft_weight_mode
        self.gmm_cosine_soft_alpha = gmm_cosine_soft_alpha
        self.max_visual_tokens = max_visual_tokens
        self.query_length_norm = query_length_norm
        self.gmm_cosine_soft_pooler = GMMCosineSoftTokenPooler()
        self.last_compression_stats: List[Dict[str, Any]] = []
        self.last_compression_summary: Optional[Dict[str, Any]] = None

        self.model = self._load_model(pretrained_model_name_or_path)
        self.processor = self._load_processor(pretrained_model_name_or_path)

    def _load_model(self, pretrained_model_name_or_path: str):
        attn_impl = "flash_attention_2" if is_flash_attn_2_available() else None
        model_path = Path(pretrained_model_name_or_path)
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
            for candidate in (model, getattr(model, "base_model", None), getattr(model, "model", None)):
                if hasattr(candidate, "mask_non_image_embeddings"):
                    candidate.mask_non_image_embeddings = False
            return model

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

        if hasattr(model, "mask_non_image_embeddings"):
            model.mask_non_image_embeddings = False
        return model

    def _load_processor(self, pretrained_model_name_or_path: str):
        try:
            return ColQwen3Processor.from_pretrained(
                pretrained_model_name_or_path,
                max_num_visual_tokens=self.max_visual_tokens,
            )
        except Exception as exc:
            print(f"[processor] ColQwen3Processor failed, fallback to AutoProcessor: {exc}")
            return AutoProcessor.from_pretrained(
                pretrained_model_name_or_path,
                trust_remote_code=True,
                use_fast=False,
                max_num_visual_tokens=self.max_visual_tokens,
            )

    def _extract_embeddings(self, model_output) -> torch.Tensor:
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

    def process_images(self, images: List[Image.Image]):
        return self.processor.process_images(images=images).to(self.device)

    def process_queries(self, queries: List[str]):
        if hasattr(self.processor, "process_queries"):
            return self.processor.process_queries(queries=queries).to(self.device)
        if hasattr(self.processor, "process_texts"):
            return self.processor.process_texts(texts=queries).to(self.device)
        raise AttributeError("Processor does not implement process_queries/process_texts")

    def _prepare_model_inputs(self, batch_inputs):
        if isinstance(self.model, ColQwen3):
            return batch_inputs
        if "pixel_values" not in batch_inputs:
            return batch_inputs

        pixel_values = batch_inputs["pixel_values"]
        if not isinstance(pixel_values, torch.Tensor) or pixel_values.dim() != 3:
            return batch_inputs

        offsets = batch_inputs["image_grid_thw"].prod(dim=1).tolist()
        model_inputs = dict(batch_inputs)
        model_inputs["pixel_values"] = torch.cat(
            [pixel_sequence[:offset] for pixel_sequence, offset in zip(pixel_values, offsets)],
            dim=0,
        )
        return model_inputs

    def _get_image_mask(self, batch_doc, embeddings_doc: torch.Tensor) -> torch.Tensor:
        if hasattr(self.processor, "get_image_mask"):
            image_mask = self.processor.get_image_mask(batch_doc)
        else:
            image_token_id = getattr(self.processor, "image_token_id", None)
            if image_token_id is None:
                raise AttributeError("Processor does not expose get_image_mask/image_token_id")
            image_mask = batch_doc["input_ids"] == image_token_id

        if not isinstance(image_mask, torch.Tensor):
            raise TypeError("Image mask must be a tensor")
        if image_mask.shape[:2] != embeddings_doc.shape[:2]:
            raise ValueError(
                f"Image mask shape {tuple(image_mask.shape)} does not match embeddings {tuple(embeddings_doc.shape)}"
            )
        return image_mask

    def _extract_passage_tokens(self, batch_doc, embeddings_doc: torch.Tensor) -> List[torch.Tensor]:
        image_mask = self._get_image_mask(batch_doc, embeddings_doc)
        attention_mask = batch_doc.get("attention_mask")
        passage_tokens: List[torch.Tensor] = []

        for index in range(embeddings_doc.shape[0]):
            token_mask = image_mask[index]
            if not token_mask.any():
                if attention_mask is None:
                    raise ValueError("Unable to identify active passage tokens")
                token_mask = attention_mask[index].bool()

            tokens = embeddings_doc[index][token_mask].to("cpu")
            if tokens.numel() == 0:
                raise ValueError(f"Encountered an empty passage embedding at batch index {index}")
            passage_tokens.append(tokens)

        return passage_tokens

    def _extract_query_tokens(self, batch_query, embeddings_query: torch.Tensor) -> List[torch.Tensor]:
        attention_mask = batch_query.get("attention_mask")
        if attention_mask is None:
            return [query.to("cpu") for query in torch.unbind(embeddings_query)]
        if attention_mask.shape[:2] != embeddings_query.shape[:2]:
            raise ValueError(
                f"Query attention mask shape {tuple(attention_mask.shape)} does not match embeddings "
                f"{tuple(embeddings_query.shape)}"
            )

        query_tokens: List[torch.Tensor] = []
        for index in range(embeddings_query.shape[0]):
            token_mask = attention_mask[index].bool()
            if not token_mask.any():
                token_mask = torch.ones_like(token_mask, dtype=torch.bool)
            tokens = embeddings_query[index][token_mask].to("cpu")
            if tokens.numel() == 0:
                raise ValueError(f"Encountered an empty query embedding at batch index {index}")
            query_tokens.append(tokens)
        return query_tokens

    def reset_last_compression_stats(self) -> None:
        self.last_compression_stats = []
        self.last_compression_summary = None

    def get_last_compression_summary(self) -> Optional[Dict[str, Any]]:
        return self.last_compression_summary

    def _summarize_compression_stats(self, stats_list: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not stats_list:
            return None

        summary: Dict[str, Any] = {"num_passages": len(stats_list)}
        keys = sorted({key for stats in stats_list for key in stats.keys()})
        for key in keys:
            values = [stats[key] for stats in stats_list if key in stats]
            if values and all(isinstance(value, (int, float)) for value in values):
                summary[key] = sum(float(value) for value in values) / len(values)
            elif values:
                summary[key] = values[0]
        return summary

    def forward_queries(self, queries: List[str], batch_size: int, **kwargs) -> List[torch.Tensor]:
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
                embeddings_query = self._extract_embeddings(self.model(**model_inputs))
                query_embeddings.extend(self._extract_query_tokens(batch_query, embeddings_query))
        return query_embeddings

    def forward_passages(self, passages: List[Image.Image], batch_size: int, **kwargs) -> List[torch.Tensor]:
        dataloader = DataLoader(
            dataset=ListDataset[Image.Image](passages),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self.process_images,
            num_workers=self.num_workers,
        )

        passage_embeddings: List[torch.Tensor] = []
        all_stats: List[Dict[str, Any]] = []
        passage_offset = 0
        with torch.no_grad():
            for batch_doc in tqdm(dataloader, desc="Forward passages", leave=False):
                model_inputs = self._prepare_model_inputs(batch_doc)
                embeddings_doc = self._extract_embeddings(self.model(**model_inputs))
                page_tokens = self._extract_passage_tokens(batch_doc, embeddings_doc)
                pooled_output = self.gmm_cosine_soft_pooler.pool_embeddings(
                    page_tokens,
                    n_components=self.compressed_tokens,
                    return_dict=True,
                    num_workers=self.gmm_num_workers,
                    soft_temperature=self.gmm_cosine_soft_temperature,
                    aggregation_weight_mode=self.gmm_cosine_soft_weight_mode,
                    aggregation_alpha=self.gmm_cosine_soft_alpha,
                )
                pooled_embeddings = pooled_output.pooled_embeddings
                if isinstance(pooled_embeddings, torch.Tensor):
                    batch_embeddings = list(torch.unbind(pooled_embeddings))
                else:
                    batch_embeddings = pooled_embeddings
                batch_stats = pooled_output.stats if isinstance(pooled_output.stats, list) else []

                passage_offset += len(page_tokens)
                all_stats.extend(batch_stats)
                passage_embeddings.extend([embedding.to("cpu") for embedding in batch_embeddings])

        self.last_compression_stats = all_stats
        self.last_compression_summary = self._summarize_compression_stats(all_stats)
        return passage_embeddings

    def get_scores(
        self,
        query_embeddings: Union[torch.Tensor, List[torch.Tensor]],
        passage_embeddings: Union[torch.Tensor, List[torch.Tensor]],
        batch_size: Optional[int] = 128,
    ) -> torch.Tensor:
        if batch_size is None:
            raise ValueError("`batch_size` must be provided for ColQwen3 scoring")
        if hasattr(self.processor, "score"):
            scores = self.processor.score(
                query_embeddings,
                passage_embeddings,
                batch_size=batch_size,
                device="cpu",
            )
        elif hasattr(self.processor, "score_multi_vector"):
            scores = self.processor.score_multi_vector(
                qs=query_embeddings,
                ps=passage_embeddings,
                batch_size=batch_size,
                device="cpu",
            )
        elif hasattr(self.processor, "score_retrieval"):
            scores = self.processor.score_retrieval(
                qs=query_embeddings,
                ps=passage_embeddings,
                score_batch_size=batch_size,
                device="cpu",
            )
        else:
            raise AttributeError("Processor does not implement score/score_multi_vector/score_retrieval")

        if not self.query_length_norm:
            return scores
        if isinstance(query_embeddings, torch.Tensor):
            query_lengths = torch.full(
                (query_embeddings.shape[0],),
                query_embeddings.shape[1],
                dtype=torch.float32,
                device=scores.device,
            )
        else:
            query_lengths = torch.tensor(
                [query.shape[0] for query in query_embeddings],
                dtype=torch.float32,
                device=scores.device,
            )
        return scores / query_lengths.clamp_min(1).unsqueeze(1)

