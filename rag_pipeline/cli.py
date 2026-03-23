"""CLI entry point for the RAG pipeline."""

from __future__ import annotations

import argparse
import json

from .generator import answer_question
from .ingest import build_chunks
from .retriever import SimpleRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ask grounded questions over a local knowledge base.")
    parser.add_argument("--kb", required=True, help="Knowledge base directory.")
    parser.add_argument("--question", required=True, help="Question to answer.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve.")
    parser.add_argument("--chunk-size", type=int, default=90, help="Chunk size in words.")
    parser.add_argument("--overlap", type=int, default=20, help="Chunk overlap in words.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    chunks = build_chunks(args.kb, chunk_size=args.chunk_size, overlap=args.overlap)
    retriever = SimpleRetriever(chunks)
    retrieved = retriever.search(args.question, top_k=args.top_k)
    answer = answer_question(args.question, retrieved)

    if args.json:
        payload = {
            "response": answer.response,
            "citations": answer.citations,
            "confidence": round(answer.confidence, 3),
            "retrieved_chunks": [
                {
                    "chunk_id": item.chunk.chunk_id,
                    "source_name": item.chunk.source_name,
                    "score": item.score,
                }
                for item in retrieved
            ],
        }
        print(json.dumps(payload, indent=2))
        return

    print(f"Question: {args.question}")
    print("=" * (len(args.question) + 10))
    print(f"Answer: {answer.response}")
    print(f"Confidence: {answer.confidence:.3f}")
    if answer.citations:
        print("Citations:")
        for citation in answer.citations:
            print(f"- {citation}")
    print("Retrieved chunks:")
    for item in retrieved:
        print(f"- {item.chunk.chunk_id} [{item.score:.3f}]")


if __name__ == "__main__":
    main()

