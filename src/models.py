from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


@dataclass
class Document:
    """A single document from the knowledge base."""

    id: str
    filename: str
    title: str
    raw_text: str
    cleaned_text: str = ""
    char_count: int = field(default=0)

    def __post_init__(self) -> None:
        if not self.cleaned_text:
            self.cleaned_text = self.raw_text
        self.char_count = len(self.cleaned_text)


@dataclass
class Chunk:
    """A document chunk suitable for retrieval."""

    chunk_id: str
    document_id: str
    source_name: str
    text: str
    sentence_count: int = field(default=0)
    char_count: int = field(default=0)

    def __post_init__(self) -> None:
        self.char_count = len(self.text)


@dataclass
class RetrievedChunk:
    """A chunk found through retrieval, with a relevance metric."""

    chunk_id: str
    document_id: str
    source_name: str
    text: str
    distance: float = 0.0
    score: float = 0.0


class RetrievalQuality(str, Enum):
    """Quality of retrieval context."""

    GOOD = "good"
    WEAK = "weak"
    EMPTY = "empty"


@dataclass
class RAGAnswer:
    """LLM answer within the RAG pipeline."""

    query: str
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    context_used: bool = False
    quality: RetrievalQuality = RetrievalQuality.EMPTY
    all_chunks: list[RetrievedChunk] = field(default_factory=list)
