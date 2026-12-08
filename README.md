# imgtoletter

Веб-сервис распознавания рукописных цифр: FastAPI + scikit-learn + PostgreSQL.
Индивидуальное творческое задание, вариант 6.

- [TASK.md](docs/TASK.md) — техническое задание
- [DESIGN.md](docs/DESIGN.md) — проектирование, диаграммы, обоснования
- [REPORT.md](docs/REPORT.md) — результаты, ограничения, выводы
- [DEFENSE.md](docs/DEFENSE.md) — план презентации и вопросы к защите

## Возможности
- Страница `/` с canvas: нарисуйте цифру и получите результат с топ-3 вероятностей.
- REST API: `POST /api/v1/predict` (файл PNG/JPEG), `POST /api/v1/predict/canvas` (data URL), `GET /api/v1/model`, `GET /api/v1/history`, `GET /health/live`, `GET /health/ready`. Документация OpenAPI: `/docs`.
- Ошибки в формате `application/problem+json` (413, 415, 422, 503).
- Модель: `StandardScaler` + `SVC(rbf)`, подбор параметров GridSearchCV, аугментация, точность на отложенной выборке digits 99.4%.

## Быстрый старт (Docker)
```bash
docker compose up --build
open http://localhost:8000
```
Образ обучает модель при сборке; compose поднимает PostgreSQL, применяет миграции и включает историю.

## Локальная разработка
Нужны Python 3.12+ и [uv](https://docs.astral.sh/uv/).
```bash
uv sync
uv run imgtoletter train                    # обучает модель -> models/model.joblib
uv run uvicorn imgtoletter.api.app:create_app --factory --reload
```
Проверки (те же, что в CI):
```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pytest            # покрытие не ниже 80%; тесты с PostgreSQL требуют Docker
```
Хуки: `uv run pre-commit install`.

## Примеры
```bash
curl -F file=@digit.png http://localhost:8000/api/v1/predict
curl http://localhost:8000/api/v1/model
curl 'http://localhost:8000/api/v1/history?limit=10'
```

## Настройки (переменные окружения, префикс `IMGTOLETTER_`)
| Переменная | По умолчанию | Назначение |
|---|---|---|
| `MODEL_PATH` | `models/model.joblib` | путь к модели |
| `DATABASE_URL` | `postgresql+asyncpg://imgtoletter:imgtoletter@localhost:5432/imgtoletter` | БД истории |
| `HISTORY_ENABLED` | `false` | включить историю |
| `MAX_UPLOAD_BYTES` | `1048576` | лимит размера файла |
| `CONFIDENCE_THRESHOLD` | `0.5` | ниже порога результат помечается `uncertain` |
| `OTEL_ENABLED` | `false` | трейсы OpenTelemetry в консоль |
| `LOG_LEVEL` | `INFO` | уровень логирования |

## Структура
```
src/imgtoletter/
  domain/        # модели, ошибки, порты (Protocol)
  application/   # use case предсказания
  adapters/      # preprocessing (Pillow), ml (sklearn), persistence (SQLAlchemy)
  api/           # FastAPI: маршруты, схемы, DI, ошибки, UI
migrations/      # Alembic
tests/           # unit + integration
docs/            # TASK, DESIGN, REPORT, DEFENSE
```

## Ограничения
Распознаются только цифры 0–9. Модель обучена на небольшом датасете digits (8×8), на живом почерке точность заметно ниже, чем на тесте (см. REPORT.md).
