# imgtoletter

Веб-сервис распознавания рукописных цифр и заглавных русских букв: FastAPI + scikit-learn + PostgreSQL.
Индивидуальное творческое задание, вариант 6.

- [TASK.md](docs/TASK.md) — техническое задание
- [DESIGN.md](docs/DESIGN.md) — проектирование, диаграммы, обоснования
- [REPORT.md](docs/REPORT.md) — результаты, ограничения, выводы
- [DEFENSE.md](docs/DEFENSE.md) — план презентации и вопросы к защите

## Возможности
- Основной режим `all` (по умолчанию): **одна модель на всё** — цифры 0–9 и русские буквы, заглавные и строчные (53 класса). Внешне похожие пары регистров (О/о, С/с, К/к и др.) объединены в один класс. Дополнительно остались специализированные режимы `digits` (только цифры) и `letters` (только заглавные буквы, CoMNIST).
- Страница `/` с canvas и кнопкой «Загрузить фото» (PNG/JPEG до 10 МБ; для фото выравнивается освещение, учитывается поворот EXIF, убирается шум): выберите режим, нарисуйте символ и получите результат с топ-3 вероятностей.
- REST API: `POST /api/v1/predict?mode=digits|letters` (файл PNG/JPEG), `POST /api/v1/predict/canvas?mode=...` (data URL), `GET /api/v1/modes`, `GET /api/v1/model?mode=...`, `GET /api/v1/history`, `GET /health/live`, `GET /health/ready`. Документация OpenAPI: `/docs`.
- Ошибки в формате `application/problem+json` (413, 415, 422, 503).
- Модель: `StandardScaler` + `SVC(rbf)`, подбор параметров GridSearchCV. Точность на отложенной выборке: `all` 89.5% (macro-F1 0.893), `digits` 99.4%, `letters` 92.7%.

## Быстрый старт (Docker)
```bash
docker compose up --build
open http://localhost:8000
```
Образ собирается быстро и модель не содержит. При первом запуске контейнер обучает модель `all` по готовому набору `data/charset.npz` (~4–5 минут, сервис отвечает после окончания обучения) и сохраняет её в томе `models`; следующие сборки и запуски используют готовую модель. compose поднимает PostgreSQL, применяет миграции и включает историю. Чтобы переобучить модель (например, после изменения набора данных или кода обучения), удалите том: `docker compose down` и `docker volume rm <проект>_models`.

## Локальная разработка
Нужны Python 3.12+ и [uv](https://docs.astral.sh/uv/).
```bash
uv sync
uv run imgtoletter train                    # режим all -> models/all.joblib (~4 мин, данные data/charset.npz)
uv run imgtoletter train digits             # необязательно: только цифры (секунды)
uv run imgtoletter train letters            # необязательно: только заглавные буквы (скачает CoMNIST)
uv run imgtoletter train everything         # все три модели
# пересобрать набор: imgtoletter build-dataset --cmnist-dir <клон cmnist> --comnist-zip Cyrillic.zip --mnist-dir <MNIST PNG>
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
curl -F file=@symbol.png http://localhost:8000/api/v1/predict
curl -F file=@letter.png 'http://localhost:8000/api/v1/predict?mode=letters'
curl http://localhost:8000/api/v1/model
curl 'http://localhost:8000/api/v1/history?limit=10'
```

## Настройки (переменные окружения, префикс `IMGTOLETTER_`)
| Переменная | По умолчанию | Назначение |
|---|---|---|
| `MODEL_DIR` | `models` | каталог моделей (`all.joblib`, `digits.joblib`, `letters.joblib`) |
| `DATA_DIR` | `data` | каталог данных (`charset.npz`, архив CoMNIST для режима `letters`) |
| `DATABASE_URL` | `postgresql+asyncpg://imgtoletter:imgtoletter@localhost:5432/imgtoletter` | БД истории |
| `HISTORY_ENABLED` | `false` | включить историю |
| `MAX_UPLOAD_BYTES` | `10485760` | лимит размера файла |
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
Только цифры и русские буквы. Объединены регистры похожих букв (О/о, С/с и др.: модель не отличает заглавную от строчной), также неизбежно путаются О и 0, а простая «1» похожа на «У/у» (в таких случаях ставится флаг низкой уверенности). Обучающие данные — смесь печатных и курсивных образцов, на другом почерке точность может быть ниже (см. REPORT.md).

## Данные и лицензии
Набор `data/charset.npz` (в репозитории, 23 400 уменьшенных образцов 16×16) собран из:
- [MNIST](http://yann.lecun.com/exdb/mnist/) — цифры (Y. LeCun, C. Cortes, C. Burges; CC BY-SA 3.0);
- [Cyrillic-MNIST](https://github.com/bolattleubayev/cmnist) — курсивные русские буквы обоих регистров (Tleubayev и др., LREC 2022); явная лицензия в репозитории не указана, используется в учебных целях с указанием авторства;
- [CoMNIST](https://github.com/GregVial/CoMNIST) — заглавные буквы (Gregory Vial, CC BY-SA 4.0). Для режима `letters` архив скачивается при обучении с проверкой SHA-256.

Обученные модели являются производными от этих данных; при распространении нужна атрибуция.
