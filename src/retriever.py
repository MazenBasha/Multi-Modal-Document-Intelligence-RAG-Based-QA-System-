from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .embedder import ColVisionEmbedder
from .indexer import RagIndex


@dataclass(frozen=True)
class RetrievedPage:
    doc_id: str
    page_number: int
    score: float
    text: str
    image_path: str


def retrieve(
    *,
    query: str,
    rag_index: RagIndex,
    embedder: ColVisionEmbedder,
    top_k: int = 3,
) -> List[RetrievedPage]:
    import torch

    if top_k <= 0:
        return []

    query_embs = embedder.embed_queries([query])

    scores = embedder.score_multi_vector(query_embs, rag_index.embeddings)
    if scores.ndim != 2 or scores.shape[0] != 1:
        raise RuntimeError(f"Unexpected score shape: {tuple(scores.shape)}")

    row = scores[0]
    k = min(top_k, row.shape[0])

    values, indices = torch.topk(row, k=k)

    results: List[RetrievedPage] = []
    for score, idx in zip(values.tolist(), indices.tolist()):
        page = rag_index.pages[int(idx)]
        results.append(
            RetrievedPage(
                doc_id=page.doc_id,
                page_number=page.page_number,
                score=float(score),
                text=page.text,
                image_path=str(page.image_path),
            )
        )

    return results
