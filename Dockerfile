# One image for both the API and the Streamlit UI; docker-compose picks the command.
FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Install dependencies first (cached layer), without dev tools.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --group ui --no-install-project

COPY app ./app
COPY frontend ./frontend
COPY scripts ./scripts
COPY evaluation ./evaluation
COPY .streamlit ./.streamlit

RUN useradd --create-home --uid 1000 medassist \
    && mkdir -p /app/data/uploads /models \
    && chown -R medassist:medassist /app /models
USER medassist

EXPOSE 8000 8501
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
