# Multi-stage Dockerfile for F1 Strategy Engineer (React + FastAPI + ML)
# Stage 1: Build React/Vite frontend
FROM node:20-slim AS frontend-builder
WORKDIR /app/F1_V
COPY F1_V/package*.json ./
RUN npm ci --silent
COPY F1_V/ ./
RUN npm run build

# Stage 2: Python FastAPI + ML runtime
FROM python:3.11-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HOST=0.0.0.0 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
COPY --from=frontend-builder /app/F1_V/dist ./F1_V/dist

EXPOSE 7860

CMD ["python", "server.py"]
