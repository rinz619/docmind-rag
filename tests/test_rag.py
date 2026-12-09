import numpy as np
import pytest

from app.llm import build_user_message
from app.rag import RagIndex, chunk_text


class FakeEmbedder:
    """Deterministic bag-of-letters embedder so tests need no model download."""

    def encode(self, texts):
        out = np.zeros((len(texts), 26), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t.lower():
                if "a" <= ch <= "z":
                    out[i, ord(ch) - 97] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(norms, 1e-12, None)


def test_chunks_respect_size_and_cover_text():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    chunks = chunk_text(text, size=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 600 for c in chunks)  # size + overlap tail
    assert "Paragraph 9" in chunks[-1]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("hello", size=100, overlap=100)


def test_search_ranks_relevant_chunk_first(tmp_path):
    (tmp_path / "a.md").write_text("zzzz qqqq xxxx jjjj")
    (tmp_path / "b.md").write_text("apple banana orange fruit salad")
    index = RagIndex(embedder=FakeEmbedder())
    index.build(tmp_path)
    top = index.search("banana fruit", k=1)[0]
    assert top["source"] == "b.md"


def test_save_and_load_roundtrip(tmp_path):
    (tmp_path / "a.md").write_text("hello world")
    index = RagIndex(embedder=FakeEmbedder())
    index.build(tmp_path)
    index.save(tmp_path / "idx")
    other = RagIndex(embedder=FakeEmbedder())
    assert other.load(tmp_path / "idx")
    assert other.chunks[0].text == "hello world"


def test_prompt_contains_numbered_sources_and_question():
    msg = build_user_message("Why?", [{"source": "a.md", "text": "because"}])
    assert "[1] (source: a.md)" in msg and "Question: Why?" in msg
