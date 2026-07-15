# DeepStone API image. Build context = repo root:
#   docker build -f backend/Dockerfile -t deepstone-api .
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*

# Install CPU torch first for smaller layers (override with GPU wheels if needed)
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch torchvision \
 && pip install --no-cache-dir -r /app/backend/requirements.txt

COPY src /app/src
COPY config /app/config
COPY backend /app/backend
RUN mkdir -p /app/outputs/models /app/outputs/reports

EXPOSE 8000
WORKDIR /app/backend
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
