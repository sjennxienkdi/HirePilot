# ============================================================
# HirePilot AI · Production Multi-Stage Dockerfile
# Stage 1: Build React 18 + Vite + Tailwind SPA
# Stage 2: Slim Python 3.11 FastAPI + LangGraph + Feishu Runtime
# ============================================================

# ---------- Stage 1: Frontend Builder ----------
FROM node:20-alpine AS frontend-builder

ARG NPM_REGISTRY=https://registry.npmjs.org
WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json* ./
RUN npm config set registry "$NPM_REGISTRY" && \
    if [ -f package-lock.json ]; then \
      npm ci --no-audit --no-fund; \
    else \
      npm install --no-audit --no-fund; \
    fi

COPY frontend/ ./
RUN npm run build


# ---------- Stage 2: Python Runtime ----------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000 \
    DATABASE_URL=sqlite:////app/data/hirepilot.db \
    UPLOAD_DIR=/app/data/uploads \
    HIREPILOT_ENV_FILE=/app/data/runtime.env

WORKDIR /app

# Minimal OS packages (timezone + TLS certificates for LLM/Feishu/Edge-TTS calls)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates tzdata \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && echo $TZ > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for optimal Docker layer caching
ARG PIP_INDEX_URL=https://pypi.org/simple
COPY requirements.txt ./
RUN pip install --no-cache-dir -i "$PIP_INDEX_URL" -r requirements.txt

# Copy backend source, sample datasets, launcher, and compiled React SPA
COPY backend/ ./backend/
COPY sample_data/ ./sample_data/
COPY run.py .env.example ./
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Ensure persistent runtime directories exist
RUN mkdir -p /app/data/uploads /app/data/tts_cache

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

CMD ["python", "run.py"]
