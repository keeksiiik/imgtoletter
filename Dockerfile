FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY alembic.ini ./
COPY migrations ./migrations
COPY data/charset.npz ./data/charset.npz
RUN uv sync --frozen --no-dev

FROM python:3.12-slim
RUN useradd --create-home app
WORKDIR /app
COPY --from=builder /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
# Models are trained on first start (a few minutes) and kept in /app/models, which compose
# mounts as a volume, so rebuilding the image does not retrain them.
RUN mkdir /app/models && chown app /app/models
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=600s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health/live')"
CMD ["sh", "-c", "imgtoletter train all --if-missing && exec uvicorn imgtoletter.api.app:create_app --factory --host 0.0.0.0 --port 8000"]
