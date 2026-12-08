# syntax=docker/dockerfile:1

# JobPilot API image.
#
#   docker build -t jobpilot-api .
#
# Two stages. The builder installs the dependencies and the package into a virtualenv;
# the runtime stage copies only that virtualenv plus the files needed at run time, so
# pip, build tools and caches never ship. The container runs as an unprivileged user.

ARG PYTHON_VERSION=3.11

# --------------------------------------------------------------------------- builder
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build

# Dependencies first, in their own layer: rebuilt only when pyproject.toml changes, not on
# every code edit. The list is read from pyproject.toml, the single source of truth.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" \
        > requirements.txt \
    && pip install -r requirements.txt

# Then the application package (its dependencies are already installed).
COPY jobpilot ./jobpilot
RUN pip install --no-deps .

# --------------------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN groupadd --system app && useradd --system --gid app --no-create-home app
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
# Not part of the package but used in the container: the migrations (run by the
# `migrate` service), and the seed script with its CSV and the chat CLI.
COPY alembic.ini ./
COPY migrations ./migrations
COPY scripts ./scripts
COPY data ./data

USER app
EXPOSE 8000

# /health checks the database (never the LLM) and answers 503 when it is unreachable;
# urlopen raises on any non-2xx status, so the check fails then.
HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# One process per container; scale by running more containers. The app factory configures
# JSON logging, and the access log comes from the app's own middleware.
CMD ["uvicorn", "jobpilot.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
