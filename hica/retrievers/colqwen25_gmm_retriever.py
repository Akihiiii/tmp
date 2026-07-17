from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModel, AutoProcessor
from transformers.utils.import_utils import is_flash_attn_2_available

from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
from .colqwen_gmm_retriever import GMMColQwen3Retriever


class GMMColQwen25Retriever(GMMColQwen3Retriever):
    """ColQwen2.5 retriever using the same GMM compression path as ColQwen3."""

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        *args,
        base_model_path: Optional[str] = None,
        processor_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        self.base_model_path = base_model_path
        self.processor_path = processor_path
        super().__init__(pretrained_model_name_or_path, *args, **kwargs)

    def _resolve_adapter_base(self, adapter_path: Path) -> str:
        peft_config = PeftConfig.from_pretrained(str(adapter_path))
        return self.base_model_path or peft_config.base_model_name_or_path

    def _load_model(self, pretrained_model_name_or_path: str):
        attn_impl = "flash_attention_2" if is_flash_attn_2_available() else None
        model_path = Path(pretrained_model_name_or_path)

        if (model_path / "adapter_config.json").exists():
            base_model_path = self._resolve_adapter_base(model_path)
            print(f"[model] Loading ColQwen2.5 PEFT adapter from {model_path} with base {base_model_path}")
            try:
                base_model = ColQwen2_5.from_pretrained(
                    base_model_path,
                    dtype=torch.bfloat16,
                    device_map=self.device,
                    attn_implementation=attn_impl,
                ).eval()
            except Exception as exc:
                print(f"[model] ColQwen2_5 base load failed, fallback to AutoModel: {exc}")
                base_model = AutoModel.from_pretrained(
                    base_model_path,
                    trust_remote_code=True,
                    dtype=torch.bfloat16,
                    device_map=self.device,
                    attn_implementation=attn_impl,
                ).eval()
            model = PeftModel.from_pretrained(base_model, str(model_path)).eval()
        else:
            try:
                model = ColQwen2_5.from_pretrained(
                    pretrained_model_name_or_path,
                    dtype=torch.bfloat16,
                    device_map=self.device,
                    attn_implementation=attn_impl,
                ).eval()
            except Exception as exc:
                print(f"[model] ColQwen2_5.from_pretrained failed, fallback to AutoModel: {exc}")
                model = AutoModel.from_pretrained(
                    pretrained_model_name_or_path,
                    trust_remote_code=True,
                    dtype=torch.bfloat16,
                    device_map=self.device,
                    attn_implementation=attn_impl,
                ).eval()

        for candidate in (model, getattr(model, "base_model", None), getattr(model, "model", None)):
            if hasattr(candidate, "mask_non_image_embeddings"):
                candidate.mask_non_image_embeddings = False
        return model

    def _load_processor(self, pretrained_model_name_or_path: str):
        model_path = Path(pretrained_model_name_or_path)
        candidates = []
        if self.processor_path:
            candidates.append(self.processor_path)
        candidates.append(pretrained_model_name_or_path)
        if (model_path / "adapter_config.json").exists():
            candidates.append(self._resolve_adapter_base(model_path))

        last_error: Optional[Exception] = None
        for candidate in candidates:
            try:
                processor_kwargs = {"max_num_visual_tokens": self.max_visual_tokens, "use_fast": False}
                if Path(candidate).exists():
                    processor_kwargs["local_files_only"] = True
                return ColQwen2_5_Processor.from_pretrained(candidate, **processor_kwargs)
            except Exception as exc:
                last_error = exc
                print(f"[processor] ColQwen2_5_Processor failed for {candidate}: {exc}")

        processor_source = self.processor_path or pretrained_model_name_or_path
        print(f"[processor] fallback to AutoProcessor from {processor_source}; last error: {last_error}")
        return AutoProcessor.from_pretrained(
            processor_source,
            trust_remote_code=True,
            use_fast=False,
            max_num_visual_tokens=self.max_visual_tokens,
        )

    def _prepare_model_inputs(self, batch_inputs):
        # ColQwen2_5.forward already unpads processor-padded pixel_values.
        return batch_inputs
