from __future__ import annotations

import logging

from src.models import Chunk, Document

logger = logging.getLogger(__name__)

CHUNK_SIZE = 500
OVERLAP = 100


def chunk_document(
    doc: Document,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[Chunk]:
    """Splits a document into fixed-size chunks by characters.

    Sliding window: each chunk is chunk_size characters,
    step = chunk_size - overlap.
    """
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be less than "
            f"chunk_size ({chunk_size})"
        )

    text = doc.cleaned_text
    if not text:
        logger.warning("Document %s is empty", doc.id)
        return []

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    idx = 0
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end]

        chunk = Chunk(
            chunk_id=f"{doc.id}_{idx:03d}",
            document_id=doc.id,
            source_name=doc.filename,
            text=chunk_text,
            sentence_count=0,
        )
        chunks.append(chunk)

        if end >= len(text):
            break

        start += step
        idx += 1

    logger.debug(
        "Document %s: %d characters → %d chunks",
        doc.id,
        len(text),
        len(chunks),
    )
    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[Chunk]:
    """Chunks a list of documents and returns all chunks."""
    all_chunks: list[Chunk] = []

    for doc in documents:
        chunks = chunk_document(doc, chunk_size, overlap)
        all_chunks.extend(chunks)

    logger.info(
        "Chunking complete: %d documents → %d chunks "
        "(chunk_size=%d, overlap=%d)",
        len(documents),
        len(all_chunks),
        chunk_size,
        overlap,
    )
    return all_chunks
