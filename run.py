"""One-command launcher for HirePilot AI (Backend API + compiled React Frontend)."""

from __future__ import annotations

import uvicorn

from backend.core.config import settings


if __name__ == "__main__":
    print("=" * 64)
    print("  HirePilot AI · 智能招聘与模拟面试 Agent 平台")
    print(f"  Web UI  : http://127.0.0.1:{settings.app_port}")
    print(f"  API Docs: http://127.0.0.1:{settings.app_port}/docs")
    print(f"  Mode    : {'Live LLM (' + settings.llm_model + ')' if settings.is_llm_configured else 'Zero-Config Demo Mode (可在设置页或 .env 切换真实模型)'}")
    print("=" * 64)
    uvicorn.run(
        "backend.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )
