# RAG Pipeline

A compact retrieval-augmented generation pipeline built for portfolio demos.

## What It Shows

- Knowledge base ingestion from Markdown and text files
- Chunking with overlap for better retrieval recall
- Lightweight retrieval with explainable scoring
- Grounded answer synthesis with citations
- Fallback behavior when the knowledge base does not support a confident answer

## Demo

```bash
python -m rag_pipeline.cli \
  --kb knowledge_base \
  --question "Which plan includes SSO?" \
  --top-k 3
```

## Example Questions

- `Which plan includes SSO?`
- `What tools does the platform integrate with?`
- `How should support agents handle urgent incidents?`

## Recruiter Angle

This project shows the key building blocks behind production RAG systems: ingestion, chunking, retrieval, grounding, and answer generation constraints.

