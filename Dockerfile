# Multi-stage Dockerfile for RAG Agent MCP Server (Poetry-based)
# Stage 1: Build stage — installs dependencies into a venv via poetry export
FROM python:3.14-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Upgrade pip and install Poetry + export plugin
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir "poetry>=2.0,<3.0" poetry-plugin-export

# --- Dependency layer (cached independently of source code) ---
# Copy ONLY the manifest + lockfile first. Changing src/ or README.md
# will NOT invalidate this layer, so pip reuses the cached install.
COPY pyproject.toml poetry.lock ./

# Export locked dependencies to requirements.txt and install them.
# --no-root skips installing the project itself (done in runtime stage).
# The export produces a fully pinned, hash-free requirements file from
# poetry.lock, guaranteeing the container matches local dev exactly.
RUN poetry export -f requirements.txt --output requirements.txt --without-hashes --no-interaction \
    && pip install --no-cache-dir -r requirements.txt

# --- Runtime stage ---
FROM python:3.14-slim AS runtime

WORKDIR /app

# Install runtime OS dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy pre-built virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash appuser

# Copy application source (changes here do NOT trigger dependency reinstall)
COPY src/ /app/src/
COPY pyproject.toml README.md /app/

# Schema vocabulary. schema_loader resolves .agents/schemas relative to the
# package root, so without this the container finds no schemas and
# list_schemas/add_document reject every datasource_id.
COPY .agents/schemas/ /app/.agents/schemas/

# Install the app package itself (--no-deps because deps are already in venv)
RUN pip install --no-cache-dir --no-deps /app

# Create logs directory
RUN mkdir -p /app/logs && chown -R appuser:appuser /app

WORKDIR /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "-m", "simple_rag.__main__"]