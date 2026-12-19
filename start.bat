@echo off
chcp 65001 >nul
echo ============================================================
echo   HirePilot AI - 智能招聘与模拟面试 Agent 平台 (uv 一键启动)
echo ============================================================

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo [INFO] 已根据 .env.example 生成默认 .env 配置（请按需填入 LLM_API_KEY 或开启 DEMO_MODE=true）
)

where uv >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] 未检测到 uv，请先安装: https://docs.astral.sh/uv/
    pause
    exit /b 1
)

echo [INFO] 正在使用 uv 同步 Python 虚拟环境 (.venv)...
uv sync
if %errorlevel% neq 0 (
    echo [ERROR] uv sync 失败，请检查网络或 Python 环境。
    pause
    exit /b 1
)

if not exist "frontend\dist\index.html" (
    echo [INFO] 正在构建前端界面...
    pushd frontend
    call npm install --no-audit --no-fund
    call npm run build
    popd
)

echo [INFO] 启动 HirePilot AI 服务: http://127.0.0.1:8000
uv run python run.py
pause
