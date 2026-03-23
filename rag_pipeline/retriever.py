"""Chunk retrieval logic for the RAG pipeline."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from math import sqrt

from .ingest import Chunk

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "how",
    "in",
    "is",
    "of",
    "the",
    "to",
    "what",
    "which",
    "with",
}


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


def _tokenize(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [token for token in cleaned.split() if token and token not in STOPWORDS]


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    shared = left.keys() & right.keys()
    numerator = sum(left[key] * right[key] for key in shared)
    left_norm = sqrt(sum(value * value for value in left.values()))
    right_norm = sqrt(sum(value * value for value in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


class SimpleRetriever:
    """Sparse retriever for chunked documents."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.chunk_vectors = {chunk.chunk_id: Counter(_tokenize(chunk.text)) for chunk in chunks}

    def search(self, question: str, *, top_k: int = 3) -> list[RetrievedChunk]:
        query_terms = _tokenize(question)
        query_vector = Counter(query_terms)
        results: list[RetrievedChunk] = []
        for chunk in self.chunks:
            chunk_vector = self.chunk_vectors[chunk.chunk_id]
            cosine = _cosine(query_vector, chunk_vector)
            overlap = len(set(query_terms) & set(chunk_vector.keys())) / max(len(set(query_terms)), 1)
            score = (0.7 * cosine) + (0.3 * overlap)
            results.append(RetrievedChunk(chunk=chunk, score=round(score, 3)))
        return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]

