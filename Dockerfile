FROM python:3.12-slim

WORKDIR /app

# Install system dependency required by scientific Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements-docker.txt .
RUN python -m pip install --no-cache-dir -r requirements-docker.txt

# Copy application files
COPY src/ ./src/
COPY models/ ./models/
COPY data/ ./data/
COPY database/ ./database/

# Create reports directory
RUN mkdir -p reports

# Python configuration
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# FastAPI port
EXPOSE 8000

# Start the API
CMD ["uvicorn", "src.prediction_api:app", "--host", "0.0.0.0", "--port", "8000"]