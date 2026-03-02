# backend/Dockerfile
FROM python:3.12-slim

WORKDIR /app

# Install system dependencies for asyncpg, compilers, etc.
RUN apt-get update && apt-get install -y \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY backend/requirements.txt backend/
RUN pip install --no-cache-dir -r backend/requirements.txt

# Copy application code
COPY backend/ backend/
COPY pipeline/ pipeline/
COPY models/ models/

# PYTHONPATH lets us import `backend.` and `pipeline.` seamlessly
ENV PYTHONPATH=/app

# Expose FastAPI port
EXPOSE 8000

# Start Uvicorn
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
