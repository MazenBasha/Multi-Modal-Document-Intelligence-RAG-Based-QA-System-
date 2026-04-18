from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .utils import getenv_str


@dataclass(frozen=True)
class ColVisionConfig:
    model_name: str
    model_family: str
    device: str
    dtype: str  # "bf16" | "fp16" | "fp32"


def infer_model_family(model_name: str) -> str:
    name = model_name.lower()

    if "colpali" in name:
        return "colpali"
    if "colsmol" in name:
        # ColSmol checkpoints use the Idefics3 backbone in colpali-engine.
        return "colidefics3"
    if "colqwen2.5" in name or "colqwen2_5" in name:
        return "colqwen2_5"
    if "colqwen3.5" in name or "colqwen3_5" in name:
        return "colqwen3_5"
    if "colqwen3" in name:
        return "colqwen3"
    if "colqwen2" in name:
        return "colqwen2"

    # Default to the class shown in the colpali-engine quick start.
    return "colqwen2"


class ColVisionEmbedder:
    """Thin wrapper around `colpali-engine` models + processors.

    Returns *multi-vector* embeddings (a 2D tensor per image/query).
    """

    def __init__(
        self,
        model_name: str,
        *,
        model_family: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
    ):
        self.model_name = model_name
        self.model_family = model_family or infer_model_family(model_name)
        self.device = device or getenv_str("COLPALI_DEVICE", "auto") or "auto"
        self.dtype = dtype or getenv_str("COLPALI_DTYPE")

        self._model = None
        self._processor = None
        self._config: Optional[ColVisionConfig] = None

    @property
    def config(self) -> ColVisionConfig:
        self._ensure_loaded()
        assert self._config is not None
        return self._config

    @property
    def model(self):
        self._ensure_loaded()
        assert self._model is not None
        return self._model

    @property
    def processor(self):
        self._ensure_loaded()
        assert self._processor is not None
        return self._processor

    def _select_device_and_dtype(self) -> Tuple[str, str]:
        import torch

        device = self.device
        if device == "auto" or device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        dtype = self.dtype
        if dtype is None:
            if device.startswith("cuda"):
                is_bf16_supported = getattr(torch.cuda, "is_bf16_supported", None)
                if callable(is_bf16_supported) and is_bf16_supported():
                    dtype = "bf16"
                else:
                    dtype = "fp16"
            else:
                dtype = "fp32"

        if dtype not in {"bf16", "fp16", "fp32"}:
            raise ValueError("COLPALI_DTYPE must be one of: bf16, fp16, fp32")

        return device, dtype

    def _load_classes(self, family: str):
        from colpali_engine import models as col_models

        if family == "colpali":
            return col_models.ColPali, col_models.ColPaliProcessor
        if family == "colidefics3":
            return col_models.ColIdefics3, col_models.ColIdefics3Processor
        if family == "colqwen2":
            return col_models.ColQwen2, col_models.ColQwen2Processor
        if family == "colqwen2_5":
            return col_models.ColQwen2_5, col_models.ColQwen2_5_Processor
        if family == "colqwen3":
            return col_models.ColQwen3, col_models.ColQwen3Processor
        if family == "colqwen3_5":
            return col_models.ColQwen3_5, col_models.ColQwen3_5Processor

        raise ValueError(
            "Unsupported model_family '{family}'. Supported: colpali, colidefics3, colqwen2, colqwen2_5, colqwen3, colqwen3_5".format(
                family=family
            )
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        import torch
        from transformers.utils.import_utils import is_flash_attn_2_available

        device, dtype_str = self._select_device_and_dtype()

        torch_dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }[dtype_str]

        ModelClass, ProcessorClass = self._load_classes(self.model_family)

        model_kwargs = {"torch_dtype": torch_dtype}
        if device.startswith("cuda") and is_flash_attn_2_available():
            model_kwargs["attn_implementation"] = "flash_attention_2"

        try:
            model = ModelClass.from_pretrained(self.model_name, **model_kwargs)
        except TypeError:
            # Some backbones may not accept attn_implementation.
            model_kwargs.pop("attn_implementation", None)
            model = ModelClass.from_pretrained(self.model_name, **model_kwargs)

        model = model.to(device).eval()

        try:
            processor = ProcessorClass.from_pretrained(self.model_name, device_map=device)
        except TypeError:
            processor = ProcessorClass.from_pretrained(self.model_name)

        self._model = model
        self._processor = processor
        self._config = ColVisionConfig(
            model_name=self.model_name,
            model_family=self.model_family,
            device=str(device),
            dtype=dtype_str,
        )

    def embed_images(self, images, *, batch_size: int = 4) -> List["torch.Tensor"]:
        """Embed a list of PIL images into per-image multi-vector tensors."""

        import torch

        model = self.model
        processor = self.processor

        outputs: List[torch.Tensor] = []
        for start in range(0, len(images), batch_size):
            batch_images = list(images[start : start + batch_size])
            batch = processor.process_images(batch_images)
            batch = batch.to(model.device)

            attn_mask = batch["attention_mask"].detach().to("cpu")

            with torch.no_grad():
                emb = model(**batch)

            emb = emb.detach().to("cpu")
            for i in range(emb.shape[0]):
                mask = attn_mask[i].bool()
                outputs.append(emb[i][mask].to(torch.float32))

        return outputs

    def embed_queries(self, queries: Sequence[str], *, batch_size: int = 16) -> List["torch.Tensor"]:
        """Embed a list of text queries into per-query multi-vector tensors."""

        import torch

        model = self.model
        processor = self.processor

        outputs: List[torch.Tensor] = []
        for start in range(0, len(queries), batch_size):
            batch_queries = list(queries[start : start + batch_size])
            batch = processor.process_queries(queries=batch_queries)
            batch = batch.to(model.device)

            attn_mask = batch["attention_mask"].detach().to("cpu")

            with torch.no_grad():
                emb = model(**batch)

            emb = emb.detach().to("cpu")
            for i in range(emb.shape[0]):
                mask = attn_mask[i].bool()
                outputs.append(emb[i][mask].to(torch.float32))

        return outputs

    def score_multi_vector(
        self,
        query_embeddings: Sequence["torch.Tensor"],
        page_embeddings: Sequence["torch.Tensor"],
        *,
        batch_size: int = 128,
    ):
        """Compute ColBERT-like MaxSim scores for multi-vector embeddings."""

        processor = self.processor
        return processor.score_multi_vector(
            query_embeddings,
            page_embeddings,
            batch_size=batch_size,
            device=self.model.device,
        )
