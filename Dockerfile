# syntax=docker/dockerfile:1.7

# ---- build stage: resolve the locked dependencies into a virtualenv -----------------
FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies first, so source edits do not invalidate this layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --all-extras --no-install-project

COPY src ./src
RUN uv sync --locked --no-dev --all-extras --no-editable

# ---- runtime stage: no build tools, non-root user ----------------------------------
FROM python:3.13-slim
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY data ./data
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1
USER app
# Fake model by default; pass -e PANEL_PROVIDER=anthropic -e ANTHROPIC_API_KEY=... for Claude.
ENTRYPOINT ["panel"]
CMD ["run"]
