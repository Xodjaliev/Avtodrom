FROM python:3.10-slim

WORKDIR /app

# Install system dependencies.
# libgl1 (libgl1-mesa-glx no longer exists in current Debian): ultralytics pulls
# in the non-headless opencv-python, which needs libGL.so.1 at import time.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    tesseract-ocr \
    tesseract-ocr-rus \
    libgl1 \
    libglib2.0-0 \
    curl \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Install rclone (CRITICAL for stable Google Drive downloads)
RUN curl https://rclone.org/install.sh | bash

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code. .dockerignore keeps .env, data/ and venv/ out of the
# image; docker-compose passes .env in at runtime via env_file.
COPY . .

# Create data directories
RUN mkdir -p /app/data/videos /app/data/evidence /app/data/logs /app/data/frames

# Default command runs the web app. The worker service overrides this with:
#   rq worker avtodrom
EXPOSE 8000
CMD ["uvicorn", "web.app:app", "--host", "0.0.0.0", "--port", "8000"]
