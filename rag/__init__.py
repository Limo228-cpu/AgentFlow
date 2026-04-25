"""RAG — retrieval-augmented generation components."""
from rag.loader import Document, load_directory, load_txt_or_md
from rag.chunker import Chunk, chunk_document, chunk_documents
from rag.embedder import Embedder, EmbeddingError, EmbeddingTimeoutError
from rag.vector_store import IndexedChunk, VectorStore
from rag.retriever import RetrievalBundle, RetrievalResult, Retriever
from rag.pipeline import RAGAnswer, RAGPipeline, run_comparison_experiment

__all__ = [
    "Document",
    "load_directory",
    "load_txt_or_md",
    "Chunk",
    "chunk_document",
    "chunk_documents",
    "Embedder",
    "EmbeddingError",
    "EmbeddingTimeoutError",
    "IndexedChunk",
    "VectorStore",
    "RetrievalBundle",
    "RetrievalResult",
    "Retriever",
    "RAGAnswer",
    "RAGPipeline",
    "run_comparison_experiment",
]
