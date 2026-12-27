# Stage 1: Build production frontend
FROM node:22-alpine AS web-build
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --ignore-scripts
COPY web/ ./
RUN npm run build

# Stage 2: Build Python wheel (core SDK + optional server)
FROM python:3.13-slim AS py-build
WORKDIR /src
COPY pyproject.toml LICENSE README.md ./
COPY tensorix/ ./tensorix/
COPY server/ ./server/
RUN pip install --no-cache-dir --upgrade pip build \
    && python -m build --wheel --outdir /wheels

# Stage 3: Minimal non-root runtime
FROM python:3.13-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TENSORIX_FRONTEND_DIR=/app/web/dist \
    TENSORIX_STORAGE_DIR=/app/artifacts

RUN groupadd --system --gid 10001 tensorix \
    && useradd --system --uid 10001 --gid tensorix --create-home tensorix

WORKDIR /app
COPY --from=py-build /wheels/*.whl /tmp/wheels/
RUN pip install --no-cache-dir /tmp/wheels/*.whl \
    && rm -rf /tmp/wheels \
    && pip install --no-cache-dir "fastapi>=0.115,<1.0" "pydantic>=2.7,<3.0" "uvicorn>=0.30,<1.0" \
    && mkdir -p /app/artifacts \
    && chown -R tensorix:tensorix /app

COPY --from=web-build --chown=tensorix:tensorix /src/web/dist /app/web/dist

USER tensorix
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)"

STOPSIGNAL SIGTERM
CMD ["python", "-c", "import os, uvicorn; from pathlib import Path; from server.app import create_app; from server.config import ServerConfig; cfg = ServerConfig(host='0.0.0.0', port=8000, storage_dir=Path(os.environ.get('TENSORIX_STORAGE_DIR', '/app/artifacts')), frontend_dir=Path(os.environ.get('TENSORIX_FRONTEND_DIR', '/app/web/dist'))); uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port)"]
