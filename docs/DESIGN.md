# DESIGN.md — Проектирование (ИТЗ, вариант 6)

## 1. Обзор
Сервис распознавания рукописных цифр: scikit-learn (модель) + FastAPI (HTTP) + PostgreSQL (история). Архитектура — гексагональная (ports & adapters): доменное ядро не знает про FastAPI, sklearn и БД.

> **Актуальное состояние.** Разделы 2, 6, 7, 10 и 11 написаны на этапе проектирования (digits 8×8). Итоговая реализация (одна модель на 53 класса, 16×16, шкала 0..255, набор `data/charset.npz`) описана в §16; при расхождении верен §16.

## 2. Выбор технологий и обоснования

| Область | Выбор | Альтернативы | Почему |
|---|---|---|---|
| Веб-фреймворк | **FastAPI** | Litestar, Flask | Требуется заданием; Pydantic v2, DI через `Depends`, автодокументация OpenAPI. Litestar быстрее, но экосистема и знакомство у FastAPI шире. |
| Валидация/настройки | **Pydantic v2 + pydantic-settings** | dataclasses, attrs | Единые схемы для API и конфигурации, строгая валидация. |
| ML | **scikit-learn** | PyTorch/Keras | Задание требует scikit; для табличных 8×8/28×28 признаков SVM даёт ≥97 % без GPU. |
| Модель | **SVC (RBF)** в `Pipeline(StandardScaler→SVC(probability=True))` | LogisticRegression, RandomForest, MLP, kNN | См. §6: лучшая точность на digits при малом размере; Random Forest/MLP — как baseline в отчёте. |
| Изображения | **Pillow + NumPy** | OpenCV | OpenCV тяжёлый (сотни МБ в образе), нам хватает crop/resize/invert. |
| Сериализация модели | **joblib** + SHA-256 + `metadata.json` | skops, ONNX | joblib стандартен для sklearn; pickle небезопасен, поэтому проверка хэша и доверенный путь. skops/ONNX — возможное улучшение. |
| БД | **SQLAlchemy 2.0 (async) + asyncpg + Alembic, PostgreSQL** | SQLite, Tortoise | Типизированный 2.0-стиль, миграции, реальная БД в интеграционных тестах через testcontainers. |
| Тесты | **pytest, pytest-asyncio, pytest-cov, httpx.AsyncClient, testcontainers, hypothesis (опц.)** | unittest | Фикстуры, параметризация, требования методички. |
| Качество | **uv, ruff (lint+format), mypy --strict, pre-commit** | poetry, black, pylint | Единый быстрый тулинг; pylint избыточен при ruff (методичка относит «pylint без ruff» к ошибкам). |
| Observability | **logging (текстовый формат) + OpenTelemetry** | Prometheus-only | OTel указан в методичке; готовая инструментация FastAPI (спаны выводятся в консоль). |
| Датасет | *(исходный план)* **sklearn `load_digits` (8×8)**; *в реализации* `data/charset.npz`: MNIST + Cyrillic-MNIST + CoMNIST, 23 400 образцов 16×16, 53 класса | EMNIST | digits встроен, не требует сети → детерминированные тесты и быстрый CI. MNIST — для демонстрации на 28×28 через конфиг `FEATURE_SHAPE`. |

## 3. Архитектурный стиль
**Гексагональная архитектура** (облегчённая clean architecture). Выбрана вместо CQRS/event-driven: нагрузка простая, один синхронный use case «предсказать», отдельные read/write модели и брокер дали бы лишнюю сложность. Инференс sklearn — CPU-bound, поэтому выполняется в `run_in_executor`/threadpool, чтобы не блокировать event loop.

```mermaid
flowchart LR
  subgraph Adapters_in[Входящие адаптеры]
    API[FastAPI routers]
    CLI[CLI train]
    UI[Static canvas page]
  end
  subgraph Core[Ядро]
    UC[PredictUseCase]
    TR[TrainUseCase]
    DOM[Domain: Prediction, ModelInfo]
    P1((ImagePreprocessor port))
    P2((Classifier port))
    P3((HistoryRepository port))
  end
  subgraph Adapters_out[Исходящие адаптеры]
    PIL[PillowPreprocessor]
    SK[SklearnClassifier + ModelStore]
    PG[SqlAlchemyHistoryRepo]
  end
  UI --> API
  API --> UC
  CLI --> TR
  UC --> P1 & P2 & P3
  TR --> P2
  P1 -.-> PIL
  P2 -.-> SK
  P3 -.-> PG
  PG --> DB[(PostgreSQL)]
  SK --> FS[(model.joblib)]
```

## 4. Структура пакета
```
src/handwriting/
  domain/        # models.py (Prediction, ModelInfo), errors.py, ports.py (Protocol)
  application/   # predict.py, train.py, history.py (use cases)
  adapters/
    preprocessing/pillow_preprocessor.py
    ml/sklearn_classifier.py, model_store.py, datasets.py
    persistence/models.py, repository.py, session.py
  api/           # app factory, routers, schemas (Pydantic), deps.py, errors.py
  cli.py         # typer: train / evaluate
  config.py      # pydantic-settings
  logging.py, telemetry.py
  static/index.html
```
Правило зависимостей: `domain` ← `application` ← `adapters`/`api`. Порты — `typing.Protocol`; реализации помечаются `@override`. Сборка зависимостей — в `api/deps.py` (composition root) через `lifespan`.

## 5. Интерфейсы (порты)
```python
class ImagePreprocessor(Protocol):
    def to_features(self, raw: bytes) -> NDArray[np.float64]: ...


class Classifier(Protocol):
    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def info(self) -> ModelInfo: ...


class HistoryRepository(Protocol):
    async def add(self, rec: PredictionRecord) -> None: ...
    async def list(self, limit: int, offset: int) -> Sequence[PredictionRecord]: ...
```

## 6. Модель и обучение
1. Загрузка датасета → stratified split 80/20 (`random_state` фиксирован).
2. `Pipeline(StandardScaler, SVC(kernel="rbf", probability=True))`.
3. `GridSearchCV` (в итоговой реализации `C ∈ {3, 10}`, `gamma=scale`, 3-fold, `GroupKFold` при аугментации; сетка сокращена ради времени обучения на 53 классах).
4. Метрики: accuracy, macro-F1, confusion matrix → в `metadata.json`.
5. Сравнение baseline-моделей (LogReg, kNN, RandomForest, MLP) — таблица в REPORT.md.
6. Артефакт: `model.joblib` + `metadata.json` (версия, хэш, метрики, версия sklearn). При загрузке проверяются SHA-256 и совпадение мажорной версии sklearn.

**Trade-off:** SVC медленнее обучается на больших выборках (O(n²–n³)), но на digits (1.8k) обучение секунды, а точность выше, чем у RF/LogReg. Для MNIST (70k) документируется переход на `HistGradientBoosting`/MLP или подвыборку.

## 7. Предобработка изображения
```mermaid
flowchart TD
  A[bytes] --> B[Валидация: размер, формат, пиксели]
  B --> C[Grayscale]
  C --> D{Фон светлый?}
  D -- да --> E[Инверсия]
  D -- нет --> F
  E --> F[Bounding box по порогу]
  F --> G[Квадрат с отступом + центрирование]
  G --> H[Resize до 16x16, LANCZOS]
  H --> I[Масштаб 0..255, flatten]
```
Центрирование критично: пользовательские рисунки иначе систематически расходятся с распределением обучающих данных. Пустой холст → `EmptyImageError` (HTTP 422).

## 8. Модель данных
```mermaid
erDiagram
  PREDICTIONS {
    uuid id PK
    timestamptz created_at
    smallint label
    real confidence
    char64 image_sha256
    varchar model_version
    jsonb probabilities
  }
```
Исходное изображение не хранится (приватность, размер) — только хэш. Индекс по `created_at DESC`.

## 9. HTTP API
| Метод | Путь | Ответ |
|---|---|---|
| POST | `/api/v1/predict` | 200 `PredictionOut`; 413 слишком большой; 415 не изображение; 422 пустое/некорректное |
| POST | `/api/v1/predict/canvas` | то же, тело `{ "image": "data:image/png;base64,…" }` |
| GET | `/api/v1/history` | 200 `Page[PredictionOut]` |
| GET | `/api/v1/model` | 200 `ModelInfoOut` |
| GET | `/health/live`, `/health/ready` | 200/503 (ready: модель загружена и, при включённой истории, БД отвечает) |

Ошибки доменного слоя (`InvalidImageError`, `EmptyImageError`, `ModelNotLoadedError`) мапятся в HTTP централизованно exception handlers (формат RFC 7807 `application/problem+json`).

```mermaid
sequenceDiagram
  participant U as Браузер
  participant A as FastAPI router
  participant UC as PredictUseCase
  participant P as Preprocessor
  participant C as Classifier
  participant R as HistoryRepo
  U->>A: POST /predict (PNG)
  A->>UC: execute(bytes)
  UC->>P: to_features
  UC->>C: predict_proba (threadpool)
  UC->>R: add(record)
  UC-->>A: Prediction
  A-->>U: 200 JSON
```

## 10. Стратегия тестирования
| Уровень | Что | Инструменты |
|---|---|---|
| Unit | предобработка (параметризованно: инверсия, пустой холст, огромный файл, не-изображение), use cases с фейковыми портами, конфиг | pytest, parametrize |
| Модель | обучение на digits даёт accuracy ≥ 0.95; round-trip сохранения; отказ при неверном SHA-256 | pytest, tmp_path |
| API | httpx `AsyncClient` + `dependency_overrides` с моками классификатора и репозитория; негативные коды 413/415/422/503 | pytest-asyncio |
| Integration | репозиторий и миграции против реального PostgreSQL; сквозной сценарий predict→history | testcontainers |
| Свойства (опц.) | предобработка не падает на случайных изображениях и всегда возвращает вектор нужной формы | hypothesis |

Моки — только на границах (классификатор, БД, время). Порог `--cov-fail-under=80`, ветки включены (`--cov-branch`). Тестовая картинка генерируется кодом из `digits.images`, а не внешним файлом.

## 11. Метрики качества
Покрытие ≥ 80 % (цель 90 %); `mypy --strict` без ошибок; `ruff` без замечаний; accuracy ≥ 97 % на digits (для единой модели из 53 классов достигнуто 89.5 %, см. REPORT); p95 инференса < 100 мс (замер в тесте/бенчмарке); цикломатическая сложность ≤ 10 (правило ruff `C901`).

## 12. CI/CD
GitHub Actions: `lint` (ruff) → `typecheck` (mypy) → `test` (pytest + Docker для testcontainers, загрузка coverage) → `docker` (build, smoke `/health/live`). Кэш uv. Pre-commit: ruff, ruff-format, mypy, trailing-whitespace, check-yaml.

## 13. Docker
Multi-stage: builder (`uv sync --frozen --no-dev`) → runtime `python:3.12-slim`, non-root, `HEALTHCHECK`. Модель обучается на этапе сборки образа (`handwriting train`) либо монтируется томом. `docker-compose.yml`: app + postgres.

## 14. Риски и меры
| Риск | Мера |
|---|---|
| Рисунки пользователя отличаются от digits | центрирование/нормализация, порог уверенности, опция MNIST |
| Небезопасность pickle/joblib | доверенный путь, SHA-256, документирование |
| Блокировка event loop | CPU-bound в threadpool |
| Нестабильные тесты | фиксированные seed, без сети, без внешних файлов |
| Docker в CI для testcontainers | ubuntu-runner имеет Docker; локально — маркер `integration` |

## 15. План реализации (после согласования)
1. Каркас: pyproject, ruff/mypy, pre-commit, CI.
2. Domain + ports + конфиг.
3. Предобработка + тесты.
4. Обучение/ModelStore + CLI + тесты.
5. API + DI + обработка ошибок + тесты.
6. Репозиторий истории, Alembic, integration-тесты.
7. UI canvas, OTel, Docker.
8. REPORT.md, README, презентация.

## 16. Изменения по итогам реализации
Документ выше описывает проект до кода. Отличия, появившиеся при реализации:

| Что | Было в проекте | Стало | Почему |
|---|---|---|---|
| Название пакета | `handwriting` | `imgtoletter` | совпадает с репозиторием |
| Поля при предобработке | 1/6 размера | 2%, ресайз LANCZOS | на рендерах digits поля 1/6 давали ~13–18% точности, 2% дали 94–97% |
| Обучение | GridSearchCV на исходных данных | аугментация обучающей части (сдвиги, утолщение) и `GroupKFold` по исходному образцу | модель с лучшим CV хуже переносилась на рисунки; аугментация подняла результат на рисунках с ~47% до ~73% и точность на digits до 99.4% |
| Запись истории | часть основного сценария | необязательная, «по возможности»; настройка `IMGTOLETTER_HISTORY_ENABLED` | сбой БД не должен ломать распознавание |
| Ошибки истории | не описаны | `HistoryUnavailableError` -> 503 | единый маппинг доменных ошибок |
| Модель в Docker | монтируется или обучается при сборке | обучается при первом запуске (`train all --if-missing`) и хранится в томе `models` | пересборка образа без изменений обучения не вызывает переобучения (раньше каждая сборка тратила ~4 минуты) |
| OpenTelemetry | трейсы FastAPI и SQLAlchemy, метрики | трейсы запросов FastAPI и спан `predict` с меткой и уверенностью; вывод в консоль; включается `IMGTOLETTER_OTEL_ENABLED`; метрик и трассировки SQLAlchemy нет | достаточно для демонстрации, внешний коллектор (OTLP) не подключён |
| hypothesis | опционально | не используется | покрытие и параметризованных тестов достаточно |
| `GET /api/v1/history` | описан | реализован, добавлен `total` | удобнее для постраничной выдачи |
| Метки классов | целые числа 0–9 | строки (`"7"`, `"Ж"`), `Prediction.candidates` (топ-3) вместо массива вероятностей | поддержка букв |
| Режимы | одна модель | `RecognitionMode` (digits: 8×8, letters: 16×16), модель на режим, параметр `mode` в API, `model_dir` вместо `model_path` | добавлены русские буквы (CoMNIST) по запросу после первой версии |
| История | `label smallint`, `probabilities` | миграция `0002`: `mode`, `label varchar(8)`, `candidates` | строковые метки и режимы |
| Загрузка фото | только canvas и PNG/JPEG-файл | кнопка «Загрузить фото»; для JPEG и больших изображений: EXIF-поворот, уменьшение до 1024 px, выравнивание фона, порог Оцу, отбрасывание пятен и рамки, выбор полярности, утолщение штрихов; лимит 10 МБ и 50 Мпикс | фото с телефона тяжелее рисунков и имеют тени и шум |
| Единый режим `all` | отдельные режимы | модель `all` (16×16, 53 класса: цифры + буквы двух регистров), по умолчанию; `digits` и `letters` оставлены | запрос пользователя «один режим на всё»; источники: MNIST, Cyrillic-MNIST, CoMNIST, собираются командой `build-dataset` в `data/charset.npz` |
| Регистры букв | не планировались | для А Б В Г Д Е Ё З Р Т раздельные классы, остальные объединены («О/о») | заглавная и строчная форма выглядят одинаково (как у авторов Cyrillic-MNIST) |
| Датасет букв | не планировался | CoMNIST, скачивание при обучении, фиксированный коммит и SHA-256, чтение zip без распаковки на диск | лицензия CC BY-SA 4.0, безопасность |
| Режимы `digits` и `letters` | оставлены рядом с `all` | убраны: одна модель (`all.joblib`), нет параметра `mode`, `GET /api/v1/modes` и переключателя на странице; миграция `0003` удаляет колонку `mode` | по запросу пользователя; в Docker обучалась только `all`, остальные режимы были недоступны |
| Сбой БД истории | `SQLAlchemyError` -> 503 | также ошибки драйвера (`OSError`: отказ соединения, неизвестный хост, таймаут подключения 3 с) -> `HistoryUnavailableError` | asyncpg бросает их до обёртки SQLAlchemy, и без этого `/predict` отвечал 500 |
| Непредвиденные ошибки | не описаны | повреждённые файлы (`SyntaxError`/`ValueError` из Pillow) -> 422; любая другая ошибка -> 500 в формате problem+json с записью в лог | единый формат ошибок |
