from __future__ import annotations

import logging
from typing import Any

from src.models import RetrievedChunk
from src.weaviate_store import COLLECTION_NAME, WeaviateStore

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 5
DEFAULT_HYBRID_ALPHA = 0.5

MAX_DISTANCE = 0.20
GOOD_DISTANCE = 0.15

_PROPS = ["chunk_id", "document_id", "source_name", "text"]


def _distance_to_score(distance: float | None) -> float:
    """Normalizes distance (0 = identical) to score (0..1, higher = more relevant)."""
    if distance is None:
        return 0.0
    return 1.0 / (1.0 + max(distance, 0.0))


def _parse_results(raw: list[dict[str, Any]]) -> list[RetrievedChunk]:
    """Parses raw GraphQL response into a list of RetrievedChunk.

    In hybrid search, Weaviate v1.22 returns distance=None and score as fusion score.
    In semantic search, it returns the actual distance.
    """
    chunks: list[RetrievedChunk] = []

    for obj in raw:
        additional = obj.get("_additional", {})
        distance = additional.get("distance")
        fusion_score = additional.get("score")

        if distance is not None:
            score = _distance_to_score(distance)
        elif fusion_score is not None:
            score = float(fusion_score)
            distance = (1.0 / score - 1.0) if score > 0 else 999.0
        else:
            distance = 999.0
            score = 0.0

        chunks.append(
            RetrievedChunk(
                chunk_id=obj.get("chunk_id", ""),
                document_id=obj.get("document_id", ""),
                source_name=obj.get("source_name", ""),
                text=obj.get("text", ""),
                distance=distance,
                score=score,
            )
        )

    return chunks


class Retriever:
    """Semantic and hybrid retrieval via Weaviate."""

    def __init__(self, store: WeaviateStore, top_k: int = DEFAULT_TOP_K) -> None:
        self.store = store
        self.top_k = top_k

    def search_semantic(self, query: str) -> list[RetrievedChunk]:
        """Semantic search via nearText — pure vector search."""
        logger.info("Semantic search: %s", query)

        result = (
            self.store.client.query.get(COLLECTION_NAME, _PROPS)
            .with_additional(["distance"])
            .with_near_text({"concepts": [query]})
            .with_limit(self.top_k)
            .do()
        )

        if result.get("errors"):
            logger.warning("Weaviate semantic error: %s", result["errors"])

        data = result.get("data") or {}
        get_data = data.get("Get") or {}
        raw = get_data.get(COLLECTION_NAME) or []
        chunks = _parse_results(raw)
        logger.info("Semantic: found %d chunks", len(chunks))
        return chunks

    def search_hybrid(
        self,
        query: str,
        alpha: float = DEFAULT_HYBRID_ALPHA,
    ) -> list[RetrievedChunk]:
        """Hybrid search — BM25 (keyword) + vector (semantic).

        alpha=0 → pure BM25, alpha=1 → pure vector.
        """
        logger.info("Hybrid search (alpha=%.2f): %s", alpha, query)

        result = (
            self.store.client.query.get(COLLECTION_NAME, _PROPS)
            .with_additional(["distance", "score"])
            .with_hybrid(query=query, alpha=alpha)
            .with_limit(self.top_k)
            .do()
        )

        data = result.get("data") or {}
        get_data = data.get("Get") or {}
        raw = get_data.get(COLLECTION_NAME) or []
        chunks = _parse_results(raw)
        logger.info("Hybrid: found %d chunks", len(chunks))
        return chunks

    def search(self, query: str, mode: str = "semantic") -> list[RetrievedChunk]:
        """Dispatcher: mode='semantic' or 'hybrid'.

        If semantic returns 0 chunks — falls back to hybrid
        (contextionary may not vectorize some queries well).
        """
        if mode == "hybrid":
            return self.search_hybrid(query)

        chunks = self.search_semantic(query)
        if not chunks:
            logger.info("Semantic returned 0 chunks, falling back to hybrid")
            chunks = self.search_hybrid(query)
        return chunks

    @staticmethod
    def filter_relevant(
        chunks: list[RetrievedChunk],
        max_distance: float = MAX_DISTANCE,
    ) -> list[RetrievedChunk]:
        """Filters out chunks with distance above the threshold — retrieval noise."""
        relevant = [c for c in chunks if c.distance <= max_distance]
        filtered_out = len(chunks) - len(relevant)
        if filtered_out:
            logger.info(
                "Filtered %d/%d chunks (distance > %.3f)",
                filtered_out,
                len(chunks),
                max_distance,
            )
        return relevant
