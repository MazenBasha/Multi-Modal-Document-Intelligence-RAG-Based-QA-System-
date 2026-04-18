"""
Multi-Modal RAG System - Streamlit UI
Uses ColPali / ColVision models for document retrieval.
"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from src.utils import getenv_str, load_dotenv_if_available, resolve_path

# Load environment variables
load_dotenv_if_available()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="Multimodal RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Constants
DEFAULT_PDF = "data/report.pdf"
DEFAULT_INDEX_DIR = "index"
DEMO_MODE_ENABLED = getenv_str("COLPALI_DEMO_MODE", "false").lower() in {"1", "true", "yes"}

# ============================================================================
# INITIALIZATION
# ============================================================================

st.title("Multimodal RAG System")
st.markdown("Ask questions about PDFs using vision-language models for intelligent retrieval.")

# Initialize session state
if "demo_mode" not in st.session_state:
    st.session_state.demo_mode = DEMO_MODE_ENABLED
if "embedder" not in st.session_state:
    st.session_state.embedder = None
if "rag_index" not in st.session_state:
    st.session_state.rag_index = None


# ============================================================================
# SIDEBAR CONFIG
# ============================================================================

with st.sidebar:
    st.header("Configuration")
    
    with st.expander("Document Settings", expanded=True):
        pdf_path_str = st.text_input(
            "PDF file path",
            value=DEFAULT_PDF,
            help="Path to the PDF document (relative to project root)",
        )
        index_dir_str = st.text_input(
            "Index directory",
            value=DEFAULT_INDEX_DIR,
            help="Where to store/load the index",
        )
        rebuild = st.checkbox(
            "Rebuild index",
            value=False,
            help="Force rebuild even if index exists",
        )

    with st.expander("Model Settings", expanded=True):
        # Default model selection
        _model_from_env = getenv_str("COLPALI_MODEL_NAME")
        if _model_from_env:
            _default_model = _model_from_env
        else:
            try:
                import torch
                _default_model = "vidore/colqwen2-v1.0" if torch.cuda.is_available() else "demo"
            except Exception:
                _default_model = "demo"

        model_name = st.selectbox(
            "Model",
            options=[
                "demo",
                "vidore/colSmol-256M",
                "vidore/colqwen2-v1.0",
                "vidore/colqwen2-v0.1",
            ],
            index=0 if _default_model == "demo" else 1,
            help="Vision-language model for embedding",
        )
        
        if model_name != "demo":
            model_family = st.selectbox(
                "Model family",
                options=["colidefics3", "colqwen2", "colqwen2_5", "colpali"],
                index=1,
            )
        else:
            model_family = "demo"

    with st.expander("Retrieval Settings", expanded=True):
        image_dpi = st.slider(
            "PDF render DPI",
            min_value=72,
            max_value=200,
            value=100,
            step=10,
            help="Higher DPI = better quality but slower",
        )
        top_k = st.slider(
            "Top-K pages to retrieve",
            min_value=1,
            max_value=10,
            value=3,
            help="Number of most relevant pages",
        )

    # Status
    st.divider()
    st.subheader("Status")
    if st.session_state.demo_mode:
        st.warning("DEMO MODE: Using randomized embeddings (CPU-safe)")
    else:
        st.info("Using real model (GPU recommended)")


# ============================================================================
# MAIN QUERY INTERFACE
# ============================================================================

st.divider()
col1, col2 = st.columns([4, 1])

with col1:
    query = st.text_input(
        "Ask a question about the document:",
        placeholder="e.g., What are the main findings?",
        label_visibility="collapsed",
    )

with col2:
    run = st.button(
        "Search",
        type="primary",
        disabled=not query.strip(),
        use_container_width=True,
    )


# ============================================================================
# QUERY EXECUTION
# ============================================================================

def safe_load_embedder():
    """Load or get cached embedder with error handling."""
    try:
        if model_name == "demo":
            from src.demo_embedder import DemoEmbedder
            return DemoEmbedder()
        else:
            from src.embedder import ColVisionEmbedder, infer_model_family
            family = model_family or infer_model_family(model_name)
            embedder = ColVisionEmbedder(model_name=model_name, model_family=family)
            _ = embedder.config  # Trigger load early
            return embedder
    except Exception as e:
        logger.error(f"Embedder load failed: {e}")
        st.session_state.demo_mode = True
        from src.demo_embedder import DemoEmbedder
        return DemoEmbedder()


def safe_load_index():
    """Load or build index with error handling."""
    from src.indexer import build_or_load_index
    pdf_path = resolve_path(pdf_path_str)
    
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    embedder = st.session_state.embedder
    index = build_or_load_index(
        pdf_path=pdf_path,
        index_dir=resolve_path(index_dir_str),
        embedder=embedder,
        image_dpi=int(image_dpi),
        batch_size=2,
        rebuild=rebuild,
    )
    return index


if run:
    st.divider()
    
    # Step 1: Validate PDF
    try:
        logger.info(f"Query: {query}")
        pdf_path = Path(pdf_path_str)
        if not pdf_path.exists():
            st.error(f"PDF not found: `{pdf_path.absolute()}`")
            st.stop()
        st.success(f"PDF found: `{pdf_path.name}` ({pdf_path.stat().st_size / (1024*1024):.1f} MB)")
    except Exception as e:
        st.error(f"PDF error: {e}")
        st.stop()

    # Step 2: Load embedder
    step2 = st.container()
    try:
        with step2.status("Loading embedder...", expanded=False) as status:
            st.session_state.embedder = safe_load_embedder()
            is_demo = st.session_state.embedder.__class__.__name__ == "DemoEmbedder"
            st.session_state.demo_mode = is_demo
            
            if is_demo:
                status.warning("Using DEMO MODE (randomized embeddings)")
            else:
                status.success("Embedder loaded")
    except Exception as e:
        st.error(f"Embedder failed: {e}")
        logger.exception(e)
        st.stop()

    # Step 3: Build/load index
    step3 = st.container()
    try:
        with step3.status("Building/loading index...", expanded=False) as status:
            st.session_state.rag_index = safe_load_index()
            n_pages = len(st.session_state.rag_index.pages)
            status.success(f"Index ready: {n_pages} pages")
    except Exception as e:
        st.error(f"Index error: {e}")
        logger.exception(e)
        st.stop()

    # Step 4: Retrieve
    step4 = st.container()
    try:
        from src.retriever import retrieve
        
        with step4.status("Searching...", expanded=False) as status:
            hits = retrieve(
                query=query,
                rag_index=st.session_state.rag_index,
                embedder=st.session_state.embedder,
                top_k=int(top_k),
            )
            status.success(f"Found {len(hits)} relevant pages")
    except Exception as e:
        st.error(f"Retrieval failed: {e}")
        logger.exception(e)
        st.stop()

    # Step 5: Generate answer
    step5 = st.container()
    try:
        from src.generator import generate_answer
        
        with step5.status("Generating answer...", expanded=False) as status:
            answer = generate_answer(query=query, retrieved_pages=hits)
            status.success("Answer generated")
    except Exception as e:
        st.error(f"Generation failed: {e}")
        logger.exception(e)
        st.stop()

    # Display results
    st.divider()
    
    # Answer
    st.subheader("Answer")
    st.write(answer.answer)
    
    # Citations
    if answer.cited_pages:
        st.caption(f"Source pages: {', '.join(map(str, answer.cited_pages))}")

    # Retrieved pages
    st.subheader("Retrieved Pages")
    
    if not hits:
        st.info("No pages retrieved.")
    else:
        for i, hit in enumerate(hits, start=1):
            with st.container(border=True):
                col1, col2 = st.columns([1, 3])
                
                with col1:
                    st.markdown(f"**#{i}**")
                    st.metric("Page", hit.page_number)
                    st.metric("Score", f"{hit.score:.3f}")
                
                with col2:
                    try:
                        st.image(hit.image_path, use_container_width=True)
                    except Exception as e:
                        st.warning(f"Could not load image: {e}")
                
                # Expandable text
                with st.expander("📄 Extracted text"):
                    text = (hit.text or "").strip()
                    if text:
                        st.text(text[:800] + ("..." if len(text) > 800 else ""))
                    else:
                        st.info("(No text extracted)")

    st.divider()
    st.success("✅ Done!")
