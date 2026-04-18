from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from .utils import ensure_dir, sha256_file


@dataclass(frozen=True)
class PageContent:
    doc_id: str
    pdf_path: Path
    page_number: int  # 1-indexed
    text: str
    image_path: Path
    width: int
    height: int


def ingest_pdf(
    pdf_path: Path,
    output_dir: Path,
    *,
    dpi: int = 150,
    force: bool = False,
) -> List[PageContent]:
    """Render a PDF into per-page PNG images + extract text.

    Uses PyMuPDF (fitz). The extracted `text` is whatever is embedded in the PDF
    (no OCR is performed).
    """

    import fitz  # PyMuPDF
    from PIL import Image

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    output_dir = ensure_dir(Path(output_dir))

    pdf_hash = sha256_file(pdf_path)[:10]
    doc_id = f"{pdf_path.stem}-{pdf_hash}"

    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    doc = fitz.open(pdf_path)
    pages: List[PageContent] = []

    for page_index in range(doc.page_count):
        page_number = page_index + 1
        page = doc.load_page(page_index)

        image_path = output_dir / f"{doc_id}_page_{page_number:04d}.png"

        if force or not image_path.exists():
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            pix.save(str(image_path))
            width, height = pix.width, pix.height
        else:
            with Image.open(image_path) as img:
                width, height = img.size

        text = page.get_text("text") or ""

        pages.append(
            PageContent(
                doc_id=doc_id,
                pdf_path=pdf_path,
                page_number=page_number,
                text=text,
                image_path=image_path,
                width=width,
                height=height,
            )
        )

    return pages
