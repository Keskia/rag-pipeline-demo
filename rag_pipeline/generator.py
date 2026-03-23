"""Grounded answer generation for the RAG pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .retriever import RetrievedChunk


@dataclass(frozen=True)
class Answer:
    response: str
    citations: list[str]
    confidence: float


def _split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"#+\s*", "", text.strip())
    normalized = re.sub(r"\s*\n\s*", " ", normalized)
    parts = re.split(r"(?<=[.!?])\s+", normalized)
    return [part.strip() for part in parts if part.strip()]


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def answer_question(question: str, retrieved_chunks: list[RetrievedChunk]) -> Answer:
    if not retrieved_chunks:
        return Answer(response="I do not have enough context to answer this question.", citations=[], confidence=0.0)

    best_score = retrieved_chunks[0].score
    if best_score < 0.18:
        return Answer(
            response="I do not have enough grounded evidence in the knowledge base to answer confidently.",
            citations=[],
            confidence=best_score,
        )

    question_terms = _tokenize(question)
    candidate_sentences: list[tuple[float, str, str]] = []
    for retrieved in retrieved_chunks:
        for sentence in _split_sentences(retrieved.chunk.text):
            overlap = len(question_terms & _tokenize(sentence))
            if overlap == 0:
                continue
            candidate_sentences.append((overlap + retrieved.score, sentence, retrieved.chunk.chunk_id))

    if not candidate_sentences:
        fallback = retrieved_chunks[0]
        return Answer(
            response=fallback.chunk.text,
            citations=[fallback.chunk.chunk_id],
            confidence=fallback.score,
        )

    candidate_sentences.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[float, str, str]] = []
    seen_citations: set[str] = set()
    for candidate in candidate_sentences:
        citation = candidate[2]
        if citation in seen_citations:
            continue
        selected.append(candidate)
        seen_citations.add(citation)
        if len(selected) == 2:
            break
    response = " ".join(sentence for _, sentence, _ in selected)
    citations = list(dict.fromkeys(citation for _, _, citation in selected))
    return Answer(response=response, citations=citations, confidence=best_score)
