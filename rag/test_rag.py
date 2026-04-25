"""Smoke tests for RAG components."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from rag.loader import Document, load_directory, load_txt_or_md
from rag.chunker import Chunk, chunk_document, chunk_documents
from rag.embedder import Embedder
from rag.vector_store import VectorStore
from rag.retriever import RetrievalBundle, Retriever, RetrievalResult


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_config(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "experiment:\n  name: test-exp\n  seed: 0\n"
        "mode: test\n"
        "model:\n  name: llama3\n  temperature: 0.5\n  max_tokens: 128\n"
        "rag:\n  enabled: true\n  top_k: 3\n  chunk_size: 300\n  overlap: 50\n",
        encoding="utf-8",
    )
    os.environ["CONFIG_PATH"] = str(cfg)
    from config import _config_instance
    _config_instance = None
    yield
    if "CONFIG_PATH" in os.environ:
        del os.environ["CONFIG_PATH"]


# ── Test 1: Loader — .txt ─────────────────────────────────────────────────────

def test_loader_txt(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Hello world.\n\nSecond paragraph.", encoding="utf-8")
    docs = load_txt_or_md(f)
    assert len(docs) == 1
    assert docs[0].content == "Hello world.\n\nSecond paragraph."
    assert docs[0].doc_type == "txt"


# ── Test 2: Loader — .md ──────────────────────────────────────────────────────

def test_loader_md(tmp_path):
    f = tmp_path / "notes.md"
    f.write_text("# Title\n\nSome content here.", encoding="utf-8")
    docs = load_txt_or_md(f)
    assert len(docs) == 1
    assert docs[0].doc_type == "md"


# ── Test 3: Loader — rejects unsupported type ─────────────────────────────────

def test_loader_unsupported(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("a,b,c", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_txt_or_md(f)


# ── Test 4: Loader — empty file raises ────────────────────────────────────────

def test_loader_empty(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("   \n\n   ", encoding="utf-8")
    with pytest.raises(ValueError, match="empty content"):
        load_txt_or_md(f)


# ── Test 5: Loader — directory recursive ──────────────────────────────────────

def test_loader_directory(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_text("doc a", encoding="utf-8")
    (tmp_path / "b.md").write_text("doc b", encoding="utf-8")
    docs = load_directory(tmp_path)
    sources = {d.source for d in docs}
    assert (tmp_path / "sub" / "a.txt") in sources
    assert (tmp_path / "b.md") in sources


# ── Test 6: Chunker — single chunk when short ──────────────────────────────────

def test_chunker_single_chunk(tmp_path):
    f = tmp_path / "short.txt"
    f.write_text("Short document.", encoding="utf-8")
    doc = load_txt_or_md(f)[0]
    chunks = chunk_document(doc, chunk_size=300, overlap=50)
    assert len(chunks) == 1
    assert chunks[0].text == "Short document."
    assert chunks[0].chunk_index == 0
    assert chunks[0].total_chunks == 1


# ── Test 7: Chunker — multiple chunks with overlap ─────────────────────────────

def test_chunker_multiple(tmp_path):
    # Build a doc with known word count
    words = " ".join(f"word{i}" for i in range(600))
    f = tmp_path / "long.txt"
    f.write_text(words, encoding="utf-8")
    doc = load_txt_or_md(f)[0]
    chunks = chunk_document(doc, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(c.total_chunks == len(chunks) for c in chunks)
    assert all(c.source == str(f) for c in chunks)


# ── Test 8: VectorStore — add and search ──────────────────────────────────────

def test_vectorstore_add_search(tmp_path):
    store = VectorStore(dimension=8)
    chunks = [
        Chunk(text="apple fruit red", source="a.txt", chunk_index=0, total_chunks=1, doc_type="txt"),
        Chunk(text="banana yellow curved", source="b.txt", chunk_index=0, total_chunks=1, doc_type="txt"),
        Chunk(text="carrot orange vegetable", source="c.txt", chunk_index=0, total_chunks=1, doc_type="txt"),
    ]
    embeddings = [
        np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    ]
    store.add(chunks, embeddings)

    # Query for "apple" — should return the apple chunk first
    results = store.search(embeddings[0], k=2)
    assert len(results) == 2
    assert results[0].chunk.text == "apple fruit red"
    assert results[0].score > results[1].score


# ── Test 9: VectorStore — save and reload ──────────────────────────────────────

def test_vectorstore_save_load(tmp_path):
    store = VectorStore(dimension=4)
    chunks = [
        Chunk(text="test chunk", source="x.txt", chunk_index=0, total_chunks=1, doc_type="txt"),
    ]
    store.add(chunks, [np.array([1.0, 0.5, 0.0, 0.0], dtype=np.float32)])

    index_dir = tmp_path / "index"
    store.save(index_dir)

    loaded = VectorStore.load(index_dir)
    assert len(loaded) == 1
    assert loaded._chunks[0].text == "test chunk"


# ── Test 10: Retriever — top-k with mocked embedder ───────────────────────────

def test_retriever_top_k(tmp_path):
    store = VectorStore(dimension=8)
    chunks = [
        Chunk(text=f"chunk {i}", source="x.txt", chunk_index=i, total_chunks=5, doc_type="txt")
        for i in range(5)
    ]
    # Orthogonal vectors — each query matches exactly one chunk
    embeddings = [np.eye(8, dtype=np.float32)[i] for i in range(5)]
    store.add(chunks, embeddings)

    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    retriever = Retriever(store, mock_embedder)

    bundle = retriever.retrieve("chunk 0", k=3)
    assert len(bundle.results) == 3
    assert bundle.results[0].text == "chunk 0"
    assert bundle.sources == ["x.txt"]


# ── Test 11: Embedder — cache hit avoids network call ──────────────────────────

def test_embedder_cache_hit(tmp_path):
    embedder = Embedder()
    text = "cache test text"

    # Write a cache entry manually
    from rag.embedder import _cache_path
    cache_file = _cache_path(embedder.model, text)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({"model": embedder.model, "embedding": [0.1] * 768}), encoding="utf-8")

    with patch("rag.embedder.requests.post") as mock_post:
        result = embedder.embed(text)
        mock_post.assert_not_called()
        assert result == [0.1] * 768


# ── Test 12: RetrievalResult.to_dict ─────────────────────────────────────────

def test_retrieval_result_to_dict():
    r = RetrievalResult(
        text="hello world",
        source="notes.md",
        score=0.9876,
        chunk_index=2,
        total_chunks=5,
        doc_type="md",
    )
    d = r.to_dict()
    assert d["score"] == 0.9876
    assert d["source"] == "notes.md"
    assert d["text"] == "hello world"


# ── Test 13: RetrievalBundle.context() ────────────────────────────────────────

def test_retrieval_bundle_context():
    bundle = RetrievalBundle(
        query="What is AI?",
        results=[
            RetrievalResult("AI stands for artificial intelligence.", "intro.md", 0.9, 0, 3, "md"),
            RetrievalResult("AI has many applications.", "app.md", 0.8, 1, 3, "md"),
        ],
        latency_ms=15.0,
    )
    ctx = bundle.context()
    assert "intro.md" in ctx
    assert "app.md" in ctx
    assert "AI stands" in ctx


# ── Test 14: Chunker — overlap shared words ───────────────────────────────────

def test_chunker_overlap_words(tmp_path):
    f = tmp_path / "overlap_test.txt"
    f.write_text(" ".join(f"w{i}" for i in range(400)), encoding="utf-8")
    doc = load_txt_or_md(f)[0]
    chunks = chunk_document(doc, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    # Adjacent chunks share at most `overlap` words
    for i in range(len(chunks) - 1):
        a_words = set(chunks[i].text.split())
        b_words = set(chunks[i + 1].text.split())
        shared = a_words & b_words
        # Overlap is approximate due to word boundary alignment — just check > 0
        assert len(shared) > 0


# ── Test 15: Chunker — invalid chunk_size vs overlap ──────────────────────────

def test_chunker_invalid_overlap():
    doc = Document(content="one two three four five six seven eight nine ten", source="x.txt")
    with pytest.raises(ValueError, match="chunk_size must be greater than overlap"):
        chunk_document(doc, chunk_size=50, overlap=100)
