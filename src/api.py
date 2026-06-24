from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.generator import Generator
from src.models import RAGAnswer, RetrievalQuality
from src.pipeline import RAGPipeline
from src.retriever import Retriever
from src.weaviate_store import WeaviateStore

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")


class SourceOut(BaseModel):
    chunk_id: str
    document_id: str
    source_name: str
    text: str
    distance: float
    score: float


class AskResponse(BaseModel):
    query: str
    answer: str
    quality: str
    context_used: bool
    sources: list[SourceOut]


class HealthResponse(BaseModel):
    weaviate: str
    ollama: str
    status: str


def _rag_answer_to_response(rag: RAGAnswer) -> AskResponse:
    return AskResponse(
        query=rag.query,
        answer=rag.answer,
        quality=rag.quality.value,
        context_used=rag.context_used,
        sources=[
            SourceOut(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                source_name=c.source_name,
                text=c.text,
                distance=c.distance,
                score=c.score,
            )
            for c in rag.sources
        ],
    )


def create_app(
    store: WeaviateStore | None = None,
    pipeline: RAGPipeline | None = None,
) -> FastAPI:
    """Creates a FastAPI app.

    If store and pipeline are not provided — they are created with default parameters.
    In that case, the app manages the connection lifecycle.
    """
    app = FastAPI(
        title="RAG Mini-Product",
        description="RAG system on Weaviate + Ollama: question → retrieval → grounded answer",
        version="1.0.0",
    )

    _owns_store = store is None
    if store is None:
        store = WeaviateStore()
    if pipeline is None:
        retriever = Retriever(store, top_k=5)
        generator = Generator()
        pipeline = RAGPipeline(retriever, generator, mode="semantic")

    state: dict[str, Any] = {"store": store, "pipeline": pipeline}

    @app.on_event("startup")
    async def _startup() -> None:
        if _owns_store:
            store.connect()
            logger.info("FastAPI: Weaviate connected")

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        if _owns_store:
            store.close()
            logger.info("FastAPI: Weaviate disconnected")

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        s = state["store"]
        weaviate_status = "ok"
        try:
            s.client.is_ready()
        except Exception:
            weaviate_status = "unavailable"

        ollama_status = "ok"
        try:
            import ollama

            ollama.list()
        except Exception:
            ollama_status = "unavailable"

        overall = "ok" if weaviate_status == "ok" and ollama_status == "ok" else "degraded"
        return HealthResponse(
            weaviate=weaviate_status,
            ollama=ollama_status,
            status=overall,
        )

    @app.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest) -> AskResponse:
        try:
            rag = state["pipeline"].answer(req.query)
        except Exception as exc:
            logger.error("Error processing request: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))
        return _rag_answer_to_response(rag)

    return app
