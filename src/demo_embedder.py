"""Demo embedder that returns fake embeddings (no model download)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Sequence


class DemoEmbedder:
    """Mock embedder for testing UI without GPU."""

    def __init__(self, model_name: str = "demo", model_family: str = "demo"):
        self.model_name = model_name
        self.model_family = model_family
        self.device = "cpu"
        self.dtype = "fp32"

    @property
    def config(self):
        class Config:
            model_name = self.model_name
            model_family = self.model_family
            device = self.device
            dtype = self.dtype

        return Config()

    def embed_images(self, images, *, batch_size: int = 4) -> List:
        """Return random embeddings matching number of images."""
        import torch

        # Fake 128-dim embeddings (ColPali uses 128 dims)
        return [torch.randn(8, 128) for _ in images]

    def embed_queries(self, queries: Sequence[str], *, batch_size: int = 16) -> List:
        """Return random embeddings for queries."""
        import torch

        return [torch.randn(8, 128) for _ in queries]

    def score_multi_vector(self, query_embeddings, page_embeddings, *, batch_size: int = 128):
        """Return fake similarity scores (random, but top-k ordered)."""
        import torch

        n_queries = len(query_embeddings)
        n_pages = len(page_embeddings)

        scores = torch.zeros(n_queries, n_pages)
        for q in range(n_queries):
            # Fake MaxSim with some structure: monotonically decreasing with noise
            base_scores = torch.linspace(10.0, 0.1, n_pages)
            noise = torch.randn(n_pages) * 0.5
            scores[q] = base_scores + noise

        return scores
