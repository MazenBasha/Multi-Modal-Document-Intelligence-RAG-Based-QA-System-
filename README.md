# Multimodal RAG (ColPali)

A minimal multimodal RAG pipeline over PDFs using **ColPali / ColVision** (via `colpali-engine`) for page retrieval.

## What’s inside

- PDF ingestion: render each page to an image + extract embedded text
- Embedding + retrieval: ColBERT-style multi-vector embeddings (late interaction / MaxSim)
- Generation: optional OpenAI answer generation (falls back to extractive snippets if no API key)
- Streamlit UI for interactive Q&A

## Setup

```bash
pip install -r requirements.txt
```

(Optional) copy `.env.example` to `.env` and fill in values.

If you’re on Windows and your `C:` drive is low on space, set `HF_HOME` (and optionally `TRANSFORMERS_CACHE`) to a drive with free space (see `.env.example`).
If `huggingface.co` is blocked on your network, set `HF_ENDPOINT=https://hf-mirror.com`.

## Run the app

From the `multimodal_rag/` folder:

```bash
streamlit run app.py
```

By default the app uses `data/report.pdf` and writes the index to `index/`.

## Build / Index format

Index artifacts live under `index/`:

- `manifest.json` — source PDF hash + model info
- `pages.json` — per-page metadata (text + rendered image path)
- `embeddings.pt` — list of per-page multi-vector embeddings
- `page_images/` — rendered page PNGs

## Evaluation

`evaluate.py` runs retrieval for a set of queries.

Create a JSONL file like:

```jsonl
{"query": "What is the main topic?", "expected_page": 1}
{"query": "Which figure shows the results?", "expected_pages": [3, 4]}
```

Then run:

```bash
python evaluate.py --queries queries.jsonl --top-k 5
```

## Notes

- ColVision models can be large; GPU is strongly recommended for reasonable latency.
- For CPU-only runs, try a smaller checkpoint like `vidore/colSmol-256M` with `COLPALI_MODEL_FAMILY=colidefics3`.
- Text extraction is **not OCR**; it only reads embedded PDF text. If the PDF is scanned images, you’ll want to add OCR.
