# imgtoletter

Веб-сервис распознавания рукописных символов (FastAPI + scikit-learn). ИТЗ, вариант 6.

Документация: [TASK](docs/TASK.md), [DESIGN](docs/DESIGN.md), [REPORT](docs/REPORT.md).

## Разработка

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pytest
uv run uvicorn imgtoletter.api.app:create_app --factory --reload
```

## Docker

```bash
docker compose up --build
curl localhost:8000/health/live
```

> Статус: каркас. Бизнес-логика (предобработка, модель, история) — в следующих этапах.
