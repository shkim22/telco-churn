# Build stage: install locked dependencies, then train. The build fails if the
# model misses the quality gate, so every image holds a model that passed.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies change rarely, so they get their own cached layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

COPY scripts ./scripts
COPY config ./config
RUN .venv/bin/python scripts/train.py

# Runtime stage: no uv, source tree or training data.
FROM python:3.12-slim
RUN useradd --create-home app
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/models ./models
COPY --from=build /app/config/policy.yaml ./config/policy.yaml
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"
CMD ["uvicorn", "telco_churn.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
