# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-04-23

### Fixed

#### A. Safety Gate — устранены ложные срабатывания
- **Проблема**: Простой substring-поиск `"authorization" in prompt` срабатывал на системном шаблоне `"authorization checker"`, блокируя легитимные образовательные запросы
- **Решение**: Проверка по границам слов (`\b`), split по пробелам для точного совпадения, извлечение только пользовательского запроса (`Task:`) из промпта
- **Файлы**: `mocks/mock_model.py`

#### B. step_id — гарантированная уникальная нумерация
- **Проблема**: Planner читал `step_id` из JSON-модели; модель могла присвоить всем шагам `id=0`
- **Решение**: `step_id=idx` (позиция в enumerate), модельное значение игнорируется
- **Файлы**: `agents/planner.py`

#### C. Logging — устранены конфликты с LogRecord reserved fields
- **Проблема**: `to_log_dict()` включал поля `message`, `level`, `module` — зарезервированные атрибуты Python `LogRecord`. При передаче в `logger.info(..., extra=d)` Python выбрасывал `TypeError`
- **Решение**: `Orchestrator._emit()` фильтрует `_RESERVED = frozenset([...])` — все LogRecord-поля исключаются из `extra`
- **Файлы**: `agents/orchestrator.py`

### Added
- Comprehensive test suite (30 unit tests)
- Mock mode for development without Ollama
- Replay mode for reproducible demonstrations
- Structured JSON logging
- Safety gate with three-tier decision system
- Memory persistence across sessions

## [0.1.0] - 2026-04-13

### Added
- Initial release
- RAG pipeline with FAISS vector store
- Multi-agent architecture (Planner, Executor, Verifier)
- FastAPI REST endpoints
- Gradio web interface
- Evaluation framework with metrics
- Configuration management with Pydantic
- Documentation suite

[0.2.0]: https://github.com/username/PenProject/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/username/PenProject/releases/tag/v0.1.0
