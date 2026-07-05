# =============================================================================
# Quant Trading System - Web API Server Dockerfile
# =============================================================================
# Lightweight container for the FastAPI web server with static files
# =============================================================================

FROM python:3.11-slim

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files
COPY pyproject.toml poetry.lock* ./

# Install pip dependencies directly (faster than Poetry in Docker)
RUN pip install --no-cache-dir \
    fastapi==0.104.1 \
    uvicorn[standard]==0.24.0 \
    python-multipart==0.0.6 \
    pydantic==2.5.2 \
    pydantic-settings==2.1.0 \
    python-dotenv==1.0.0 \
    httpx==0.25.2 \
    websockets==12.0 \
    aiofiles==23.2.1 \
    jinja2==3.1.2 \
    pyyaml==6.0.1 \
    numpy==1.26.2 \
    pandas==2.1.4 \
    scipy==1.11.4 \
    statsmodels==0.14.0 \
    scikit-learn==1.3.2 \
    watchfiles==0.21.0 \
    aiohttp==3.9.1 \
    python-jose[cryptography]==3.3.0

# Copy application code
COPY src/ ./src/
COPY config/ ./config/
COPY data/ ./data/
COPY .env ./

# Create necessary directories
RUN mkdir -p /app/data/logs /app/data/models

# Set PYTHONPATH so that 'api', 'security', 'prediction' and other packages resolve correctly.
# /app/src is needed for 'api', 'prediction', 'security' (without src. prefix).
# /app is needed for 'src.*' imports (with src. prefix) used throughout the codebase.
ENV PYTHONPATH=/app/src:/app

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

EXPOSE 8000

# Run the server using uvicorn directly for better signal handling
CMD ["python", "-u", "src/api/server.py"]
