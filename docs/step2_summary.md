# Step 2 — Model Adapter

## Зачем отдельный adapter

Без него код напрямую вызывает HTTP-библиотеку (requests) в каждом месте, где нужен LLM. Это приводит к трём проблемам:

1. **Размножение параметров** — `temperature`, `max_tokens`, base URL дублируются по всему код base.
2. **Разнобой в обработке ошибок** — где-то ловим `ConnectionError`, где-то нет, ответы парсятся по-разному.
3. **Невозможность подмены** — нельзя переключить модель без изменения вызывающего кода.

Adapter решает все три: единая точка входа, единая валидация ответа, единая обработка ошибок. Вызывающий код получает просто `adapter.chat(messages)` или `adapter.generate(system, user)`.

## Что реализовано

**`models/model_adapter.py`** — класс `ModelAdapter` с двумя публичными методами:

```python
from models.model_adapter import get_adapter

adapter = get_adapter()

# single-shot
reply = adapter.generate(system="You are helpful.", user="Hello")

# multi-turn
reply = adapter.chat([
    {"role": "system", "content": "You are a research assistant."},
    {"role": "user",   "content": "Explain transformers."},
])
```

**Три собственных исключения** (каждое наследует от `Exception`):
- `ModelNotAvailableError` — HTTP-ошибка, отказ в соединении.
- `ModelTimeoutError` — превышен таймаут.
- `InvalidResponseError` — ответ не JSON или неверная структура.

**Конфигурация** — параметры читаются из `config.yaml → model`:
```yaml
model:
  name: "llama3"
  temperature: 0.7
  max_tokens: 512
```
Base URL берётся из переменной окружения `OLLAMA_BASE_URL`, по умолчанию `http://localhost:11434/v1`.

**Логирование** — каждыя успешная итерация пишет событие `model_call`:
```json
{
  "event": "model_call",
  "latency_ms": 1842.3,
  "model": "llama3",
  "input": "[2 msg(s), last=user] Explain transformers...",
  "output": "Transformers are a neural network architecture..."
}
```

**Singleton** — `ModelAdapter.__new__` возвращает единственный экземпляр. Обоснование: в одном процессе нет смысла в нескольких адаптерах — это лишние соединения и расход памяти. Единственный экземпляр гарантирует, что все компоненты работают с одной и той же конфигурацией.

## Альтернативы

| Подход | Плюсы | Минусы |
|--------|-------|--------|
| Прямые `requests.post` в коде | Никаких зависимостей | Хрупкость, копипаста |
| `openai` Python SDK | Типизация, retry, streaming | Привязка к OpenAI API |
| `litellm` | Единый интерфейс для 100+ провайдеров | Дополнительная зависимость, избыточно для одного runtime |
| **Наш adapter** | Минимальный, прозрачный, читаемый | Нужно поддерживать самому |

`litellm` — наиболее близкая готовая альтернатива. Если проект масштабируется до десятков провайдеров, стоит рассмотреть миграцию на него. На данном этапе собственный adapter проще и легче для отладки.

## Ограничения

1. **OpenAI-API-совместимость** — адаптер работает только с провайдерами, следующими OpenAI Chat Completions API (`/v1/chat/completions`). Ollama, LM Studio, LocalAI, Groq, Together — поддерживаются. pure REST без этого формата — нет.

2. **Нет streaming** — ответ возвращается целиком после завершения генерации. Streaming-ответы полезны для интерактивных UI, но усложняют логирование и обработку ошибок.

3. **Нет retry / circuit breaker** — при временном сбое сети вызов падает сразу. Для prod-режима стоит добавить `tenacity` или аналог.

4. **Нет batching** — несколько параллельных запросов идут как независимые вызовы. Если нужен пакетный inference, понадобится отдельный batch-метод.

5. **Secrets не изолированы** — base URL и потенциальные API-key передаются через environment variables. Для prod рекомендуется хранить ключи в secret manager (Vault, AWS Secrets Manager), а не в переменных окружения процесса.

## Тесты

10 тестов в `models/test_model_adapter.py`:

| # | Что проверяет |
|---|---------------|
| 1 | Singleton возвращает тот же объект |
| 2 | `temperature` читается из конфига |
| 3 | `max_tokens` читается из конфига |
| 4 | `ModelNotAvailableError` при HTTP-ошибке |
| 5 | `ModelTimeoutError` при таймауте |
| 6 | `InvalidResponseError` при невалидном JSON |
| 7 | `InvalidResponseError` при отсутствии `choices` |
| 8 | `generate()` формирует `chat()` с system + user |
| 9 | `generate()` без system отправляет только user |
| 10 | `get_adapter()` возвращает singleton |

**Live-тест** (`_live_test()`) — раскомментировать и запустить при работающем Ollama:
```bash
ollama pull llama3   # один раз
python -m pytest models/test_model_adapter.py -k live
```
