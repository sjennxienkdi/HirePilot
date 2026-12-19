#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  HirePilot AI - 智能招聘与模拟面试 Agent 平台 (uv 一键启动)"
echo "============================================================"

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "[INFO] 已根据 .env.example 生成默认 .env 配置（请按需填入 LLM_API_KEY 或开启 DEMO_MODE=true）"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[ERROR] 未检测到 uv，请先安装: https://docs.astral.sh/uv/"
  exit 1
fi

echo "[INFO] 正在使用 uv 同步 Python 虚拟环境 (.venv)..."
uv sync

if [ ! -f "frontend/dist/index.html" ]; then
  echo "[INFO] 正在构建前端界面..."
  (cd frontend && npm install --no-audit --no-fund && npm run build)
fi

echo "[INFO] 启动 HirePilot AI 服务: http://127.0.0.1:8000"
uv run python run.py
