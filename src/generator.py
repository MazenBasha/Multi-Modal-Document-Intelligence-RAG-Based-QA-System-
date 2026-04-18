from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .retriever import RetrievedPage
from .utils import getenv_str, truncate_text


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    cited_pages: List[int]


def _build_context(pages: List[RetrievedPage], *, max_chars_per_page: int = 2000) -> str:
    blocks: List[str] = []
    for p in pages:
        snippet = truncate_text((p.text or "").strip(), max_chars_per_page)
        blocks.append(f"[Page {p.page_number}]\n{snippet}")
    return "\n\n".join(blocks)


def generate_answer(
    *,
    query: str,
    retrieved_pages: List[RetrievedPage],
    openai_model: Optional[str] = None,
) -> AnswerResult:
    """Generate an answer from retrieved page text.

    - If `OPENAI_API_KEY` is set and the `openai` package is available, uses an
      OpenAI chat model.
    - Otherwise, returns an extractive answer (top page snippet).
    """

    cited_pages = [p.page_number for p in retrieved_pages]
    context = _build_context(retrieved_pages)

    api_key = getenv_str("OPENAI_API_KEY")
    model_name = openai_model or getenv_str("OPENAI_MODEL", "gpt-4o-mini")

    if api_key:
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=api_key)

            system = (
                "You are a helpful assistant. Answer the question using ONLY the provided context. "
                "If the context does not contain the answer, say you don't know."
            )

            user = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:" 

            # Prefer the newer Responses API when available.
            if hasattr(client, "responses"):
                resp = client.responses.create(
                    model=model_name,
                    input=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=0.2,
                )
                text = getattr(resp, "output_text", None)
                if text:
                    return AnswerResult(answer=text.strip(), cited_pages=cited_pages)

            # Fallback to Chat Completions
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.2,
            )
            answer = resp.choices[0].message.content or ""
            return AnswerResult(answer=answer.strip(), cited_pages=cited_pages)
        except Exception:
            # If anything goes wrong (missing package, auth, etc.), fall back to
            # extractive mode.
            pass

    if not retrieved_pages:
        return AnswerResult(
            answer="I don't know — no relevant pages were retrieved.",
            cited_pages=[],
        )

    top = retrieved_pages[0]
    snippet = truncate_text((top.text or "").strip(), 1200)
    answer = (
        "(No LLM configured — returning an extractive snippet.)\n\n"
        f"From page {top.page_number}:\n{snippet}"
    )
    return AnswerResult(answer=answer, cited_pages=cited_pages)
