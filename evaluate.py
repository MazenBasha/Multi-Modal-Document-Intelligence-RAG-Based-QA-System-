from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from src.utils import getenv_str, load_dotenv_if_available, resolve_path

load_dotenv_if_available()

from src.embedder import ColVisionEmbedder, infer_model_family
from src.indexer import build_or_load_index
from src.retriever import retrieve


def _iter_queries(path: Path) -> Iterable[Dict[str, Any]]:
    """Read JSONL queries.

    Expected formats per line:
      - {"query": "...", "expected_page": 3}
      - {"query": "...", "expected_pages": [3, 4]}
    """

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            yield json.loads(line)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ColPali retrieval on a PDF index.")
    parser.add_argument("--pdf", default="data/report.pdf", help="Path to the PDF")
    parser.add_argument("--index-dir", default="index", help="Directory to store/load the index")

    parser.add_argument(
        "--model",
        default=None,
        help="HF model id (e.g. vidore/colqwen2-v1.0). If omitted, uses COLPALI_MODEL_NAME or a default.",
    )
    parser.add_argument(
        "--family",
        default=None,
        help="Model family: colpali, colidefics3, colqwen2, colqwen2_5, colqwen3, colqwen3_5. If omitted, inferred from model name.",
    )

    parser.add_argument("--dpi", type=int, default=150, help="Render DPI for PDF pages")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for page embedding")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K pages to retrieve")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild index")

    parser.add_argument(
        "--queries",
        type=str,
        required=True,
        help="Path to JSONL file with queries and (optional) expected pages",
    )

    args = parser.parse_args()

    model_name = args.model or getenv_str("COLPALI_MODEL_NAME")
    if not model_name:
        try:
            import torch

            model_name = "vidore/colqwen2-v1.0" if torch.cuda.is_available() else "vidore/colSmol-256M"
        except Exception:
            model_name = "vidore/colqwen2-v1.0"

    family = args.family or getenv_str("COLPALI_MODEL_FAMILY") or infer_model_family(model_name)

    embedder = ColVisionEmbedder(model_name=model_name, model_family=family)

    rag_index = build_or_load_index(
        pdf_path=resolve_path(args.pdf),
        index_dir=resolve_path(args.index_dir),
        embedder=embedder,
        image_dpi=args.dpi,
        batch_size=args.batch_size,
        rebuild=args.rebuild,
    )

    queries_path = resolve_path(args.queries)

    total = 0
    hits_at_k = 0
    rr_sum = 0.0

    for item in _iter_queries(queries_path):
        query = (item.get("query") or "").strip()
        if not query:
            continue

        expected_pages: List[int] = []
        if "expected_pages" in item and isinstance(item["expected_pages"], list):
            expected_pages = [int(x) for x in item["expected_pages"]]
        elif "expected_page" in item and item["expected_page"] is not None:
            expected_pages = [int(item["expected_page"]) ]

        results = retrieve(query=query, rag_index=rag_index, embedder=embedder, top_k=args.top_k)
        predicted = [r.page_number for r in results]

        total += 1

        if expected_pages:
            hit = any(p in predicted for p in expected_pages)
            if hit:
                hits_at_k += 1

            rr = 0.0
            for rank, p in enumerate(predicted, start=1):
                if p in expected_pages:
                    rr = 1.0 / rank
                    break
            rr_sum += rr

        print(json.dumps({"query": query, "predicted_pages": predicted, "expected_pages": expected_pages}))

    if total == 0:
        print("No queries processed.")
        return 2

    if hits_at_k > 0 or rr_sum > 0:
        print(
            json.dumps(
                {
                    "n": total,
                    f"hit@{args.top_k}": hits_at_k / total,
                    "mrr": rr_sum / total,
                },
                indent=2,
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
