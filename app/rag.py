"""Core RAG pipeline: chunking, local embeddings, and a cosine-similarity vector store."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
INDEX_DIR = Path(os.getenv("INDEX_DIR", "index"))


@dataclass
class Chunk:
    id: int
    source: str
    text: str


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph boundaries."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= size:
            current = f"{current}\n\n{para}".strip()
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{para}".strip()
        else:
            current = para
        # A single huge paragraph: hard-split it.
        while len(current) > size:
            chunks.append(current[:size])
            current = current[size - overlap:]
    if current:
        chunks.append(current)
    return chunks


class Embedder:
    """Thin wrapper around fastembed (ONNX, CPU-only, no GPU or torch needed)."""

    def __init__(self, model_name: str = EMBED_MODEL):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self.model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.clip(norms, 1e-12, None)


class RagIndex:
    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or Embedder()
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 1), dtype=np.float32)

    # ---- build / persist -------------------------------------------------
    def build(self, docs_dir: str | Path) -> None:
        self.chunks = []
        for path in sorted(Path(docs_dir).glob("**/*")):
            if path.suffix.lower() not in {".md", ".txt"}:
                continue
            for piece in chunk_text(path.read_text(encoding="utf-8")):
                self.chunks.append(Chunk(len(self.chunks), path.name, piece))
        if not self.chunks:
            raise RuntimeError(f"No .md/.txt documents found in {docs_dir}")
        self.vectors = self.embedder.encode([c.text for c in self.chunks])

    def save(self, directory: Path = INDEX_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks]), encoding="utf-8"
        )

    def load(self, directory: Path = INDEX_DIR) -> bool:
        vec_path, chunk_path = directory / "vectors.npy", directory / "chunks.json"
        if not (vec_path.exists() and chunk_path.exists()):
            return False
        self.vectors = np.load(vec_path)
        self.chunks = [Chunk(**c) for c in json.loads(chunk_path.read_text("utf-8"))]
        return True

    # ---- retrieval -------------------------------------------------------
    def search(self, query: str, k: int = 4) -> list[dict]:
        if not self.chunks:
            return []
        q = self.embedder.encode([query])[0]
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [
            {
                "id": int(i),
                "source": self.chunks[i].source,
                "text": self.chunks[i].text,
                "score": round(float(scores[i]), 4),
            }
            for i in top
        ]
