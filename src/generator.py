from __future__ import annotations

import logging

import ollama

from src.models import RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemma3:12b"

SYSTEM_PROMPT_WITH_CONTEXT = """\
You are a knowledge base assistant. Answer the user's questions strictly based on \
the provided context.

Rules:
1. Answer ONLY based on the information in the context below.
2. If the context does not contain an answer to the question — honestly say: \
"The provided context does not contain information about this."
3. Do not invent facts, advice, or recommendations that are not in the context.
4. Answer concisely and to the point.
5. Do not repeat the question in the answer.
6. Do not list sources in the answer — they will be added separately.
"""

SYSTEM_PROMPT_NO_CONTEXT = """\
You are a general assistant. Answer the user's questions concisely and to the point. \
If you do not know the answer — say so."""

CONTEXT_TEMPLATE = """\
=== KNOWLEDGE BASE CONTEXT ===
{context}
=== END CONTEXT ===

User question: {query}

Answer the question based only on the context above.\
"""

NO_CONTEXT_TEMPLATE = """\
User question: {query}\
"""


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Formats a list of chunks into text context for the prompt."""
    parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[{i}] (chunk_id={chunk.chunk_id}, source={chunk.source_name})\n"
            f"{chunk.text}"
        )
    return "\n\n".join(parts)


class Generator:
    """Answer generation via Ollama (local LLM)."""

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        self.model = model
        logger.info("Generator initialized: model=%s", model)

    def generate_with_context(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> str:
        """Generates an answer based on retrieved context (RAG)."""
        context_text = _format_context(chunks)
        user_prompt = CONTEXT_TEMPLATE.format(context=context_text, query=query)

        logger.info("RAG generation: query=%s, chunks=%d", query, len(chunks))

        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_WITH_CONTEXT},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": 0.3},
        )

        answer = response["message"]["content"].strip()
        logger.info("RAG answer received (%d chars)", len(answer))
        return answer

    def generate_without_context(self, query: str) -> str:
        """Generates an answer without retrieval — direct LLM query (baseline)."""
        user_prompt = NO_CONTEXT_TEMPLATE.format(query=query)

        logger.info("Baseline generation (no retrieval): query=%s", query)

        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_NO_CONTEXT},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": 0.3},
        )

        answer = response["message"]["content"].strip()
        logger.info("Baseline answer received (%d chars)", len(answer))
        return answer
