#!/usr/bin/env python
"""Lightweight smoke test: validates pipeline structure without heavy models.

This test only does PDF ingestion (rendering + text extraction).
Heavy model loading is skipped to avoid laptop crashes.

On a GPU machine with 16+ GB RAM, run the full pipeline:
  streamlit run app.py
Or:
  python evaluate.py --queries queries.jsonl
"""

import traceback
import sys
from pathlib import Path

try:
    print("=" * 60)
    print("SMOKE TEST: PDF Ingestion (lightweight, no models)")
    print("=" * 60 + "\n")
    
    from src.ingestion import ingest_pdf
    from src.utils import resolve_path, ensure_dir
    
    pdf_path = resolve_path("data/report.pdf")
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    print(f"✓ PDF found: {pdf_path}")
    print(f"  Size: {pdf_path.stat().st_size / (1024*1024):.1f} MB\n")
    
    output_dir = ensure_dir(resolve_path("index/test_pages"))
    print(f"→ Ingesting PDF (render DPI=100 for speed)...")
    
    pages = ingest_pdf(pdf_path, output_dir, dpi=100, force=False)
    print(f"✓ Successfully ingested {len(pages)} pages\n")
    
    for i, page in enumerate(pages[:3]):
        print(f"  Page {page.page_number}:")
        print(f"    Image: {page.image_path.name}")
        print(f"    Size: {page.width}×{page.height} px")
        text_preview = (page.text or "").strip()[:100].replace("\n", " ")
        print(f"    Text: {text_preview}...\n")
    
    if len(pages) > 3:
        print(f"  ... and {len(pages) - 3} more pages\n")
    
    print("=" * 60)
    print("✓ SMOKE TEST PASSED")
    print("=" * 60)
    print("\nWhen you have a better machine (GPU + 16+ GB RAM):")
    print("  1. pip install -r requirements.txt")
    print("  2. streamlit run app.py")
    print("  3. Or: python evaluate.py --queries queries.jsonl")
    
except Exception as e:
    print(f"\n✗ ERROR: {e}")
    traceback.print_exc()
    sys.exit(1)
