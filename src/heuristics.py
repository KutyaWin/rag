from __future__ import annotations

import re

from src.models import RetrievedChunk

_ENGLISH_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "once", "here", "there", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "can",
    "will", "just", "should", "now", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "must", "shall", "of",
    "this", "that", "these", "those", "i", "you", "he", "she", "it",
    "we", "they", "what", "which", "who", "how", "why", "where",
}

_TOKEN_RE = re.compile(r"[a-z]+", re.IGNORECASE)

MIN_OVERLAP = 0.15
GOOD_OVERLAP = 0.30


def tokenize(text: str) -> set[str]:
    """Splits text into tokens, removes stopwords."""
    tokens = {t.lower() for t in _TOKEN_RE.findall(text)}
    return tokens - _ENGLISH_STOPWORDS


def overlap_ratio(query: str, chunk_text: str) -> float:
    """Fraction of significant query words found in the chunk."""
    query_tokens = tokenize(query)
    if not query_tokens:
        return 0.0
    chunk_tokens = tokenize(chunk_text)
    matched = query_tokens & chunk_tokens
    return len(matched) / len(query_tokens)


def best_overlap(query: str, chunks: list[RetrievedChunk]) -> float:
    """Best overlap across all chunks."""
    if not chunks:
        return 0.0
    return max(overlap_ratio(query, c.text) for c in chunks)
