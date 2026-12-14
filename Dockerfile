FROM python:3.11-slim

# LightGBM requires libgomp1 at runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.7.3 /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY web ./web
COPY scripts ./scripts

RUN uv sync --frozen --no-dev

RUN mkdir -p /app/data/raw /app/artifacts

ENV PYTHONUNBUFFERED=1 \
    PORT=8000 \
    REGIMERADAR_DATA_DIR=/app/data \
    REGIMERADAR_ARTIFACTS_DIR=/app/artifacts \
    REGIMERADAR_ENABLE_RECORDER=1 \
    REGIMERADAR_AUTO_RETRAIN_MINUTES=60

EXPOSE 8000

CMD ["sh", "-c", "uv run --no-sync uvicorn regimeradar.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
