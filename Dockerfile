FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml ./
COPY configs ./configs
COPY src ./src
COPY data ./data
COPY pipelines ./pipelines

RUN pip install --upgrade pip && \
    pip install --no-cache-dir . && \
    python -m pipelines.generate_datasets && \
    python -m pipelines.ingest_kb

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "aegis_ops.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
