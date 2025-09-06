# -------------------
# Stage 1: Builder
# -------------------
FROM python:3.11-slim as builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl gcc g++ git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install dependencies with cache
COPY requirements.txt .

# Use pip cache to speed up build (requires BuildKit)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --user --default-timeout=100 -r requirements.txt -i https://pypi.org/simple

# Pre-download Hugging Face model
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"

# -------------------
# Stage 2: Final Image
# -------------------
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/models

# Create app user
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

# Copy installed Python packages from builder
COPY --from=builder /root/.local /usr/local
# Copy Hugging Face cached model
COPY --from=builder /root/.cache/huggingface /app/models

# Copy application code
COPY . .

# Remove unnecessary files to shrink image
RUN rm -rf /root/.cache /var/lib/apt/lists/*

# Set permissions
RUN mkdir -p materials logs && chown -R appuser:appuser /app
USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]