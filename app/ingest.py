"""Build the vector index from data/docs.  Usage: python -m app.ingest"""
import os
from pathlib import Path

from .rag import RagIndex

if __name__ == "__main__":
    docs = Path(os.getenv("DOCS_DIR", "data/docs"))
    index = RagIndex()
    index.build(docs)
    index.save()
    print(f"Indexed {len(index.chunks)} chunks from {docs}")
