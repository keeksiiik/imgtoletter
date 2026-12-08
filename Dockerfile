FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY alembic.ini ./
COPY migrations ./migrations
RUN uv sync --frozen --no-dev
# Train both models; letters need the CoMNIST archive (downloaded, checksum-verified, then removed).
RUN .venv/bin/imgtoletter train all --output-dir /app/models && rm -rf /app/data

FROM python:3.12-slim
RUN useradd --create-home app
WORKDIR /app
COPY --from=builder /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health/live')"
CMD ["uvicorn", "imgtoletter.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
