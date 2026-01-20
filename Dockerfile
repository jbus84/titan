# Multi-stage build for smaller image
FROM python:3.10-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install python deps
COPY requirements-prod.txt .
RUN pip install --user --no-cache-dir -r requirements-prod.txt

# --- Runtime Stage ---
FROM python:3.10-slim as runtime

WORKDIR /app

# Install runtime libs (libgomp for LightGBM)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy Code
COPY src/ ./src/

# Copy Models (Optional, or mount as volume)
# We copy detailed models for default image, but runtime should mount volume
# COPY models/ ./models/ 

# Expose Port
EXPOSE 8000

# Entrypoint: Run Uvicorn
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
