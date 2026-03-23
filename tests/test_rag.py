from __future__ import annotations

import unittest
from pathlib import Path

from rag_pipeline.generator import answer_question
from rag_pipeline.ingest import build_chunks
from rag_pipeline.retriever import SimpleRetriever


BASE_DIR = Path(__file__).resolve().parent.parent
KB_DIR = BASE_DIR / "knowledge_base"


class RagPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chunks = build_chunks(str(KB_DIR), chunk_size=45, overlap=10)
        cls.retriever = SimpleRetriever(cls.chunks)

    def test_build_chunks_returns_multiple_documents(self) -> None:
        self.assertGreaterEqual(len(self.chunks), 3)

    def test_question_about_sso_returns_pricing_citation(self) -> None:
        retrieved = self.retriever.search("Which plan includes SSO?", top_k=3)
        answer = answer_question("Which plan includes SSO?", retrieved)
        self.assertIn("Professional plan", answer.response)
        self.assertTrue(any("pricing.md" in citation for citation in answer.citations))


if __name__ == "__main__":
    unittest.main()
