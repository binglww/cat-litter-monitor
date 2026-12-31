# Python service image for Intel N5105 (linux/amd64)
# Stage 1: Build React 19 + Tailwind + shadcn/ui static assets (zero Node.js in final runtime image!)
FROM node:20-alpine AS frontend-build
WORKDIR /src
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Lean Python 3.13 runtime with ONNX Runtime + FFmpeg
FROM python:3.13-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_WAIT_POLICY=PASSIVE \
    TZ=Asia/Shanghai

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt backend/requirements-n5105.txt ./
RUN pip install --no-compile --no-cache-dir --only-binary=:all: -r requirements-n5105.txt

COPY backend/app /app/app
COPY worker.py /app/worker.py
COPY --from=frontend-build /src/dist /app/static

RUN mkdir -p /data/clips /data/snapshots /data/dataset_raw /data/models /run/clm

EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
