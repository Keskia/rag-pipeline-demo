"""Knowledge base ingestion and chunking."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_name: str
    text: str


def _read_document(path: Path) -> str:
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return json.dumps(payload, indent=2)
        return "\n".join(json.dumps(item) for item in payload)
    return path.read_text(encoding="utf-8")


def _chunk_words(text: str, *, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(chunk_size - overlap, 1)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        segment = words[start : start + chunk_size]
        if not segment:
            continue
        chunks.append(" ".join(segment))
        if start + chunk_size >= len(words):
            break
    return chunks


def build_chunks(directory: str, *, chunk_size: int = 90, overlap: int = 20) -> list[Chunk]:
    base_path = Path(directory)
    chunks: list[Chunk] = []
    for path in sorted(base_path.iterdir()):
        if path.suffix not in {".md", ".txt", ".json"}:
            continue
        content = _read_document(path)
        for index, chunk_text in enumerate(_chunk_words(content, chunk_size=chunk_size, overlap=overlap), start=1):
            chunks.append(
                Chunk(
                    chunk_id=f"{path.name}#chunk-{index}",
                    source_name=path.name,
                    text=chunk_text,
                )
            )
    return chunks

