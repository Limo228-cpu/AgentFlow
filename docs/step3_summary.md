# Step 3 — RAG System

## Что реализовано

**`rag/`** — 6 модулей:

- **`loader.py`** — `load_txt_or_md(path)` загружает файл, нормализует переносы строк, убирает лишние пробелы, ограничивает серии пустых строк до 2. `load_directory(root)` рекурсивно обходит поддиректории.

- **`chunker.py`** — `chunk_document(doc, chunk_size=300, overlap=50)` разбивает документ на перекрывающиеся фрагменты. При length ≤ chunk_size возвращает один чанк. Оценка токенов — word_count / 1.3.

- **`embedder.py`** — `Embedder.embed(text)` обращается к Ollama `/embeddings` API. Кэш — JSON-файлы в `data/embeddings_cache/`, ключ = SHA256(text). `embed_batch()` последовательно эмбеддит список.

- **`vector_store.py`** — `VectorStore` на FAISS IndexFlatIP. L2-нормализация для cosine similarity. `save(path)` пишет `index.faiss` + `metadata.json`. `load(path)` восстанавливает полностью.

- **`retriever.py`** — `Retriever.retrieve(query, k)` → `RetrievalBundle` с `text`, `source`, `score`, `chunk_index`, `total_chunks`. `bundle.context()` возвращает отформатированную строку для подстановки в prompt.

- **`pipeline.py`** — `RAGPipeline.answer()` принимает `use_rag` и `top_k` как override'ы конфига. `run_comparison_experiment()` запускает baseline / k=3 / k=5 для списка queries.

## Конфигурация

```yaml
rag:
  enabled: true
  top_k: 3
  chunk_size: 300
  overlap: 50
```

## Логирование

Событие `rag_retrieval`:
```json
{
  "event": "rag_retrieval",
  "query": "What is the project architecture?",
  "top_k": 3,
  "sources": ["docs/architecture.md"],
  "latency_ms": 1842.3,
  "results_count": 3
}
```

Событие `rag_pipeline`:
```json
{
  "event": "rag_pipeline",
  "mode": "rag_k3",
  "latency_ms": 4215.6,
  "retrieval_latency_ms": 1842.3,
  "chunks_used": 3
}
```

## Тесты

15 тестов в `rag/test_rag.py`:

| # | Проверка |
|---|----------|
| 1 | Loader .txt — нормализация переносов |
| 2 | Loader .md |
| 3 | Loader — unsupported type отклоняется |
| 4 | Loader — empty file отклоняется |
| 5 | Loader — рекурсивный directory |
| 6 | Chunker — single chunk для короткого doc |
| 7 | Chunker — multiple chunks с overlap |
| 8 | VectorStore — add + search |
| 9 | VectorStore — save + reload |
| 10 | Retriever — top-k с mocked embedder |
| 11 | Embedder — cache hit избегает сети |
| 12 | RetrievalResult.to_dict() |
| 13 | RetrievalBundle.context() форматирование |
| 14 | Chunker — overlap между чанками |
| 15 | Chunker — invalid overlap вызывает ValueError |

## Эксперименты

Для запуска сравнения (нужен работающий Ollama):
```python
from rag.pipeline import run_comparison_experiment
from rag.vector_store import VectorStore

store = VectorStore.load("data/index")
results = run_comparison_experiment(store, queries=["...", "..."])
# results["baseline"] — ответы без RAG
# results["rag_k3"]   — ответы с 3 чанками
# results["rag_k5"]   — ответы с 5 чанками
```

Каждый результат содержит `answer`, `retrieval.latency_ms`, `retrieval.sources`, `mode` — можно сравнить вручную или автоматизировать метриками (BLEU, ROUGE, Faithfulness).

## Критерии готовности

- ✅ retrieval работает (mock + unit-тесты проходят)
- ✅ индекс сохраняется и загружается (test_vectorstore_save_load)
- ✅ сравнение baseline / k=3 / k=5 реализовано в `run_comparison_experiment()`
- ✅ документация: `docs/rag_design.md` + `docs/step3_summary.md`
