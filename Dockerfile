# syntax=docker/dockerfile:1.7

FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.6.6 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project \
    && rm -rf /app/.venv/lib/python3.11/site-packages/pip* \
              /app/.venv/lib/python3.11/site-packages/setuptools* \
              /app/.venv/lib/python3.11/site-packages/wheel* \
              /root/.cache

FROM python:3.11-slim AS runtime

RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && rm -rf /usr/local/lib/python3.11/site-packages/pip* \
              /usr/local/lib/python3.11/site-packages/setuptools* \
              /usr/local/lib/python3.11/site-packages/wheel* \
              /usr/local/lib/python3.11/site-packages/pkg_resources* \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --chown=appuser:appuser api/ /app/api/
COPY --chown=appuser:appuser agent/ /app/agent/
COPY --chown=appuser:appuser config/ /app/config/
COPY --chown=appuser:appuser mcp_server/ /app/mcp_server/
COPY --chown=appuser:appuser knowledge/ /app/knowledge/

USER 10001
EXPOSE 8080

CMD ["sh", "-c", "exec /app/.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
