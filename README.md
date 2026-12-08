# imgtoletter

Веб-сервис распознавания рукописных цифр и заглавных русских букв: FastAPI + scikit-learn + PostgreSQL.
Индивидуальное творческое задание, вариант 6.

- [TASK.md](docs/TASK.md) — техническое задание
- [DESIGN.md](docs/DESIGN.md) — проектирование, диаграммы, обоснования
- [REPORT.md](docs/REPORT.md) — результаты, ограничения, выводы
- [DEFENSE.md](docs/DEFENSE.md) — план презентации и вопросы к защите

## Возможности
- Два режима: **цифры** (0–9) и **русские буквы** (33 заглавные, режим `letters`). Режимы независимы, у каждого своя модель.
- Страница `/` с canvas: выберите режим, нарисуйте символ и получите результат с топ-3 вероятностей.
- REST API: `POST /api/v1/predict?mode=digits|letters` (файл PNG/JPEG), `POST /api/v1/predict/canvas?mode=...` (data URL), `GET /api/v1/modes`, `GET /api/v1/model?mode=...`, `GET /api/v1/history`, `GET /health/live`, `GET /health/ready`. Документация OpenAPI: `/docs`.
- Ошибки в формате `application/problem+json` (413, 415, 422, 503).
- Модель: `StandardScaler` + `SVC(rbf)`, подбор параметров GridSearchCV. Точность на отложенной выборке: цифры (sklearn digits, с аугментацией) 99.4%, буквы (CoMNIST) 92.7%.

## Быстрый старт (Docker)
```bash
docker compose up --build
open http://localhost:8000
```
Образ при сборке обучает обе модели (буквы: скачивание датасета CoMNIST с проверкой SHA-256, сборка занимает несколько минут); compose поднимает PostgreSQL, применяет миграции и включает историю.

## Локальная разработка
Нужны Python 3.12+ и [uv](https://docs.astral.sh/uv/).
```bash
uv sync
uv run imgtoletter train digits             # -> models/digits.joblib (секунды)
uv run imgtoletter train letters            # -> models/letters.joblib (скачает CoMNIST, ~2 мин)
uv run imgtoletter train all                # обе модели
# или с локальным архивом: imgtoletter train letters --data Cyrillic.zip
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
curl -F file=@letter.png 'http://localhost:8000/api/v1/predict?mode=letters'
curl http://localhost:8000/api/v1/model
curl 'http://localhost:8000/api/v1/history?limit=10'
```

## Настройки (переменные окружения, префикс `IMGTOLETTER_`)
| Переменная | По умолчанию | Назначение |
|---|---|---|
| `MODEL_DIR` | `models` | каталог моделей (`digits.joblib`, `letters.joblib`) |
| `DATA_DIR` | `data` | куда скачивается архив CoMNIST при обучении букв |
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
Цифры 0–9 и только заглавные русские буквы; строчных букв и других алфавитов нет. Цифры обучены на небольшом датасете digits (8×8), на живом почерке точность заметно ниже, чем на тесте (см. REPORT.md).

## Данные и лицензии
Буквы обучаются на датасете [CoMNIST](https://github.com/GregVial/CoMNIST) (Gregory Vial, краудсорсинг, лицензия CC BY-SA 4.0). Архив скачивается при обучении и не хранится в репозитории; фиксируется коммит и проверяется SHA-256. Обученная модель букв является производной от этих данных.
