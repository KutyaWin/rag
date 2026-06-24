from __future__ import annotations

import logging

from src.generator import Generator
from src.heuristics import GOOD_OVERLAP, MIN_OVERLAP, best_overlap
from src.models import RAGAnswer, RetrievalQuality, RetrievedChunk
from src.retriever import GOOD_DISTANCE, MAX_DISTANCE, Retriever

logger = logging.getLogger(__name__)

EMPTY_ANSWER = "The provided context does not contain information about this."
WEAK_ANSWER = (
    "The knowledge base contains only fragmentary information on this topic. "
    "The information may be incomplete.\n\n"
)


class RAGPipeline:
    """Full RAG pipeline: query → retrieval → quality check → LLM answer."""

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        mode: str = "semantic",
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.mode = mode

    def _assess_quality(
        self,
        relevant: list[RetrievedChunk],
        overlap: float,
    ) -> RetrievalQuality:
        """Assesses retrieval quality by distance + keyword overlap.

        Two signals:
        - keyword overlap: fraction of query words found in chunks (primary, reliable)
        - distance: vector similarity (secondary, weak signal)

        GOOD: overlap>=0.30
        WEAK: overlap>=0.15
        EMPTY: overlap<0.15
        """
        if not relevant:
            return RetrievalQuality.EMPTY

        if overlap >= GOOD_OVERLAP:
            return RetrievalQuality.GOOD

        if overlap >= MIN_OVERLAP:
            return RetrievalQuality.WEAK

        return RetrievalQuality.EMPTY

    def answer(self, query: str) -> RAGAnswer:
        """Returns a RAG answer with sources and quality assessment."""
        all_chunks = self.retriever.search(query, mode=self.mode)
        relevant = Retriever.filter_relevant(all_chunks)
        overlap = best_overlap(query, all_chunks)

        quality = self._assess_quality(relevant, overlap)

        logger.info(
            "Quality: %s | chunks=%d→%d | overlap=%.2f",
            quality.value,
            len(all_chunks),
            len(relevant),
            overlap,
        )

        if quality == RetrievalQuality.EMPTY:
            logger.warning("Weak retrieval for query: %s", query)
            return RAGAnswer(
                query=query,
                answer=EMPTY_ANSWER,
                sources=[],
                context_used=False,
                quality=quality,
                all_chunks=all_chunks,
            )

        answer_text = self.generator.generate_with_context(query, relevant)

        if quality == RetrievalQuality.WEAK:
            answer_text = WEAK_ANSWER + answer_text

        return RAGAnswer(
            query=query,
            answer=answer_text,
            sources=relevant,
            context_used=True,
            quality=quality,
            all_chunks=all_chunks,
        )

    def answer_without_retrieval(self, query: str) -> str:
        """Baseline: direct LLM answer without retrieval."""
        return self.generator.generate_without_context(query)
