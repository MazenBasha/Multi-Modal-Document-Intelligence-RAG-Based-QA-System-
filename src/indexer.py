from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .embedder import ColVisionEmbedder
from .ingestion import PageContent, ingest_pdf
from .utils import ensure_dir, now_utc_iso, read_json, resolve_path, sha256_file, write_json


@dataclass(frozen=True)
class IndexedPage:
    doc_id: str
    page_number: int
    text: str
    image_path: Path
    width: int
    height: int


@dataclass(frozen=True)
class RagIndex:
    index_dir: Path
    manifest: Dict[str, Any]
    pages: List[IndexedPage]
    embeddings: List[Any]  # torch.Tensor


MANIFEST_FILE = "manifest.json"
PAGES_FILE = "pages.json"
EMBEDDINGS_FILE = "embeddings.pt"
PAGE_IMAGES_DIRNAME = "page_images"


def _manifest_matches(
    manifest: Dict[str, Any],
    *,
    pdf_sha256: str,
    model_name: str,
    model_family: str,
    image_dpi: int,
) -> bool:
    return (
        manifest.get("pdf_sha256") == pdf_sha256
        and manifest.get("model_name") == model_name
        and manifest.get("model_family") == model_family
        and int(manifest.get("image_dpi", -1)) == int(image_dpi)
    )


def index_paths(index_dir: Path) -> Tuple[Path, Path, Path]:
    index_dir = Path(index_dir)
    return (
        index_dir / MANIFEST_FILE,
        index_dir / PAGES_FILE,
        index_dir / EMBEDDINGS_FILE,
    )


def load_index(index_dir: Path) -> RagIndex:
    import torch

    index_dir = Path(index_dir)
    manifest_path, pages_path, embeddings_path = index_paths(index_dir)

    manifest = read_json(manifest_path)

    pages_raw = read_json(pages_path)
    pages: List[IndexedPage] = []
    for item in pages_raw:
        pages.append(
            IndexedPage(
                doc_id=item["doc_id"],
                page_number=int(item["page_number"]),
                text=item.get("text", ""),
                image_path=(index_dir / item["image_path"]).resolve(),
                width=int(item.get("width", 0)),
                height=int(item.get("height", 0)),
            )
        )

    embeddings = torch.load(embeddings_path, map_location="cpu")

    return RagIndex(index_dir=index_dir, manifest=manifest, pages=pages, embeddings=embeddings)


def build_index(
    *,
    pdf_path: Path,
    index_dir: Path,
    embedder: ColVisionEmbedder,
    image_dpi: int = 150,
    batch_size: int = 4,
    force_rebuild: bool = False,
) -> RagIndex:
    import torch
    from PIL import Image

    pdf_path = resolve_path(pdf_path)
    index_dir = ensure_dir(resolve_path(index_dir))

    page_images_dir = ensure_dir(index_dir / PAGE_IMAGES_DIRNAME)

    pages_ingested: List[PageContent] = ingest_pdf(
        pdf_path,
        page_images_dir,
        dpi=image_dpi,
        force=force_rebuild,
    )

    # Embed page images in batches (avoid loading every page into RAM at once).
    embeddings: List[torch.Tensor] = []
    for start in range(0, len(pages_ingested), batch_size):
        batch_pages = pages_ingested[start : start + batch_size]
        images: List[Image.Image] = []
        for p in batch_pages:
            img = Image.open(p.image_path)
            images.append(img)

        try:
            batch_embeddings = embedder.embed_images(images, batch_size=len(images))
        finally:
            for img in images:
                try:
                    img.close()
                except Exception:
                    pass

        embeddings.extend(batch_embeddings)

    # Persist artifacts
    pdf_sha = sha256_file(pdf_path)

    pages_serialized: List[Dict[str, Any]] = []
    pages_indexed: List[IndexedPage] = []
    for p in pages_ingested:
        rel_image_path = p.image_path.relative_to(index_dir).as_posix()
        pages_serialized.append(
            {
                "doc_id": p.doc_id,
                "page_number": p.page_number,
                "text": p.text,
                "image_path": rel_image_path,
                "width": p.width,
                "height": p.height,
            }
        )
        pages_indexed.append(
            IndexedPage(
                doc_id=p.doc_id,
                page_number=p.page_number,
                text=p.text,
                image_path=p.image_path.resolve(),
                width=p.width,
                height=p.height,
            )
        )

    manifest: Dict[str, Any] = {
        "created_at": now_utc_iso(),
        "pdf_path": str(pdf_path),
        "pdf_sha256": pdf_sha,
        "num_pages": len(pages_ingested),
        "image_dpi": image_dpi,
        "model_name": embedder.config.model_name,
        "model_family": embedder.config.model_family,
        "device": embedder.config.device,
        "dtype": embedder.config.dtype,
    }

    manifest_path, pages_path, embeddings_path = index_paths(index_dir)
    write_json(manifest_path, manifest)
    write_json(pages_path, pages_serialized)
    torch.save(embeddings, embeddings_path)

    return RagIndex(index_dir=index_dir, manifest=manifest, pages=pages_indexed, embeddings=embeddings)


def build_or_load_index(
    *,
    pdf_path: Path,
    index_dir: Path,
    embedder: ColVisionEmbedder,
    image_dpi: int = 150,
    batch_size: int = 4,
    rebuild: bool = False,
) -> RagIndex:
    pdf_path = resolve_path(pdf_path)
    index_dir = resolve_path(index_dir)

    manifest_path, pages_path, embeddings_path = index_paths(index_dir)

    pdf_sha = sha256_file(pdf_path)

    if not rebuild and manifest_path.exists() and pages_path.exists() and embeddings_path.exists():
        manifest = read_json(manifest_path)
        if _manifest_matches(
            manifest,
            pdf_sha256=pdf_sha,
            model_name=embedder.config.model_name,
            model_family=embedder.config.model_family,
            image_dpi=image_dpi,
        ):
            return load_index(index_dir)

    return build_index(
        pdf_path=pdf_path,
        index_dir=index_dir,
        embedder=embedder,
        image_dpi=image_dpi,
        batch_size=batch_size,
        force_rebuild=rebuild,
    )
