# frontend/Dockerfile
FROM python:3.12-slim

WORKDIR /app

# Install Python requirements
COPY frontend/requirements.txt frontend/
RUN pip install --no-cache-dir -r frontend/requirements.txt

# Copy frontend code
COPY frontend/ frontend/

# PYTHONPATH support
ENV PYTHONPATH=/app

# Expose Streamlit port
EXPOSE 8501

# Start Streamlit
CMD ["streamlit", "run", "frontend/app.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
