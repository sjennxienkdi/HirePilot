"""Application configuration & runtime settings manager.

Security defaults:
- Binds to `127.0.0.1` by default for safe local demonstration.
- Server-side `ENABLE_LIVE_FEISHU_CLI_WRITES` defaults to `false`: clients cannot bypass
  safety preview merely by sending `dry_run=false`.
- Supports `API_ACCESS_TOKEN` for authenticating API / Settings / CLI operations whenever
  exposed over a network interface (and enforced on non-loopback bindings).
- Secrets are loaded strictly from `.env` and never hardcoded in source code.
"""

from __future__ import annotations

import hmac
import os
import re
import threading
from pathlib import Path
from typing import Any, Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
_ENV_OVERRIDE = (os.getenv("HIREPILOT_ENV_FILE") or "").strip()
ENV_FILE_PATH = Path(_ENV_OVERRIDE) if _ENV_OVERRIDE else (BASE_DIR / ".env")
_ENV_WRITE_LOCK = threading.Lock()

# Strict allowlist of runtime settings that may be persisted to local `.env` from Web UI.
# Server security gates (`API_ACCESS_TOKEN`, `ENABLE_LIVE_FEISHU_CLI_WRITES`,
# `FEISHU_VERIFICATION_TOKEN`, `APP_HOST`) are intentionally EXCLUDED.
FIELD_TO_ENV_KEY: dict[str, str] = {
    "demo_mode": "DEMO_MODE",
    "llm_provider": "LLM_PROVIDER",
    "llm_api_key": "LLM_API_KEY",
    "llm_base_url": "LLM_BASE_URL",
    "llm_model": "LLM_MODEL",
    "llm_temperature": "LLM_TEMPERATURE",
    "feishu_webhook_url": "FEISHU_WEBHOOK_URL",
    "feishu_webhook_secret": "FEISHU_WEBHOOK_SECRET",
    "feishu_app_id": "FEISHU_APP_ID",
    "feishu_app_secret": "FEISHU_APP_SECRET",
    "feishu_default_chat_id": "FEISHU_DEFAULT_CHAT_ID",
    "feishu_enable_ws": "FEISHU_ENABLE_WS",
    "feishu_auto_doc_on_advance": "FEISHU_AUTO_DOC_ON_ADVANCE",
    "feishu_auto_sync_bitable": "FEISHU_AUTO_SYNC_BITABLE",
    "feishu_active_jd_id": "FEISHU_ACTIVE_JD_ID",
    "feishu_bitable_app_token": "FEISHU_BITABLE_APP_TOKEN",
    "feishu_bitable_table_id": "FEISHU_BITABLE_TABLE_ID",
    "feishu_calendar_id": "FEISHU_CALENDAR_ID",
    "talent_pool_ttl_days": "TALENT_POOL_TTL_DAYS",
    "enable_edge_tts": "ENABLE_EDGE_TTS",
    "asr_model": "ASR_MODEL",
    "public_base_url": "PUBLIC_BASE_URL",
}
ALLOWED_PERSIST_ENV_KEYS: frozenset[str] = frozenset(FIELD_TO_ENV_KEY.values())


class Settings(BaseSettings):
    """Typed environment settings backed by `.env`."""

    model_config = SettingsConfigDict(
        env_file=[str(BASE_DIR / ".env"), str(ENV_FILE_PATH)],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Mode
    demo_mode: bool = Field(default=True, alias="DEMO_MODE")

    # Security & Server-Side Access Controls
    api_access_token: str = Field(default="", alias="API_ACCESS_TOKEN")
    enable_live_feishu_cli_writes: bool = Field(default=False, alias="ENABLE_LIVE_FEISHU_CLI_WRITES")
    allow_local_docker_no_auth: bool = Field(default=False, alias="ALLOW_LOCAL_DOCKER_NO_AUTH")

    # LLM Provider (OpenAI-compatible protocol)
    llm_provider: str = Field(default="openai", alias="LLM_PROVIDER")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_base_url: str = Field(default="https://api.openai.com/v1", alias="LLM_BASE_URL")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    llm_timeout: int = Field(default=60, alias="LLM_TIMEOUT")
    llm_max_retries: int = Field(default=3, alias="LLM_MAX_RETRIES")

    # Storage (SQLite single-source-of-truth + uploads + TTS cache)
    database_url: str = Field(
        default=f"sqlite:///{(DATA_DIR / 'hirepilot.db').as_posix()}",
        alias="DATABASE_URL",
    )
    upload_dir: str = Field(
        default=str(DATA_DIR / "uploads"),
        alias="UPLOAD_DIR",
    )

    # Feishu (Lark) Integration
    feishu_webhook_url: str = Field(default="", alias="FEISHU_WEBHOOK_URL")
    feishu_webhook_secret: str = Field(default="", alias="FEISHU_WEBHOOK_SECRET")
    feishu_app_id: str = Field(default="", alias="FEISHU_APP_ID")
    feishu_app_secret: str = Field(default="", alias="FEISHU_APP_SECRET")
    feishu_default_chat_id: str = Field(default="", alias="FEISHU_DEFAULT_CHAT_ID")
    feishu_enable_ws: bool = Field(default=True, alias="FEISHU_ENABLE_WS")
    feishu_auto_doc_on_advance: bool = Field(default=True, alias="FEISHU_AUTO_DOC_ON_ADVANCE")
    feishu_auto_sync_bitable: bool = Field(default=True, alias="FEISHU_AUTO_SYNC_BITABLE")
    feishu_active_jd_id: str = Field(default="", alias="FEISHU_ACTIVE_JD_ID")
    feishu_verification_token: str = Field(default="", alias="FEISHU_VERIFICATION_TOKEN")
    feishu_bitable_app_token: str = Field(default="", alias="FEISHU_BITABLE_APP_TOKEN")
    feishu_bitable_table_id: str = Field(default="", alias="FEISHU_BITABLE_TABLE_ID")
    feishu_calendar_id: str = Field(default="", alias="FEISHU_CALENDAR_ID")
    talent_pool_ttl_days: int = Field(default=90, ge=7, le=365, alias="TALENT_POOL_TTL_DAYS")

    # TTS & ASR
    enable_edge_tts: bool = Field(default=True, alias="ENABLE_EDGE_TTS")
    asr_model: str = Field(default="", alias="ASR_MODEL")

    # Server (safe local loopback by default)
    app_host: str = Field(default="127.0.0.1", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    public_base_url: str = Field(default="http://127.0.0.1:8000", alias="PUBLIC_BASE_URL")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:8000,http://localhost:8000",
        alias="CORS_ORIGINS",
    )

    def ensure_dirs(self) -> None:
        """Create required runtime data directories."""
        for p in [DATA_DIR, Path(self.upload_dir), DATA_DIR / "tts_cache"]:
            p.mkdir(parents=True, exist_ok=True)

    @property
    def is_llm_configured(self) -> bool:
        return bool(self.llm_api_key.strip()) and not self.demo_mode

    @property
    def is_api_auth_enabled(self) -> bool:
        return bool(self.api_access_token.strip())

    @property
    def is_loopback_host(self) -> bool:
        return self.app_host.strip() in {"127.0.0.1", "localhost", "::1"}

    @property
    def is_feishu_app_configured(self) -> bool:
        return bool(self.feishu_app_id.strip() and self.feishu_app_secret.strip())

    @property
    def is_feishu_app_bot_ready(self) -> bool:
        return self.is_feishu_app_configured and bool(self.feishu_default_chat_id.strip())

    @property
    def is_feishu_webhook_configured(self) -> bool:
        return bool(self.feishu_webhook_url.strip())

    @property
    def is_feishu_bitable_configured(self) -> bool:
        return bool(
            self.feishu_app_id.strip()
            and self.feishu_app_secret.strip()
            and self.feishu_bitable_app_token.strip()
            and self.feishu_bitable_table_id.strip()
        )

    @property
    def is_feishu_verification_configured(self) -> bool:
        return bool(self.feishu_verification_token.strip())


class RuntimeConfigUpdate(BaseModel):
    """Payload for live in-memory configuration updates from the Settings UI.

    Note: Server-side security gates (`enable_live_feishu_cli_writes`, `api_access_token`,
    `feishu_verification_token`) are intentionally NOT mutable via this HTTP DTO;
    they must be configured in server `.env`.
    """

    demo_mode: Optional[bool] = None
    llm_provider: Optional[str] = None
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    llm_temperature: Optional[float] = None
    feishu_webhook_url: Optional[str] = None
    feishu_webhook_secret: Optional[str] = None
    feishu_app_id: Optional[str] = None
    feishu_app_secret: Optional[str] = None
    feishu_default_chat_id: Optional[str] = None
    feishu_enable_ws: Optional[bool] = None
    feishu_auto_doc_on_advance: Optional[bool] = None
    feishu_auto_sync_bitable: Optional[bool] = None
    feishu_active_jd_id: Optional[str] = None
    feishu_bitable_app_token: Optional[str] = None
    feishu_bitable_table_id: Optional[str] = None
    feishu_calendar_id: Optional[str] = None
    talent_pool_ttl_days: Optional[int] = None
    enable_edge_tts: Optional[bool] = None
    public_base_url: Optional[str] = None


PROVIDER_PRESETS = {
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "models": ["deepseek-chat", "deepseek-reasoner"],
    },
    "qwen": {
        "label": "通义千问 (DashScope)",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "models": ["qwen-plus", "qwen-max", "qwen-turbo"],
    },
    "kimi": {
        "label": "Kimi (Moonshot)",
        "base_url": "https://api.moonshot.cn/v1",
        "models": ["moonshot-v1-32k", "moonshot-v1-8k"],
    },
    "ollama": {
        "label": "Ollama (本地开源模型)",
        "base_url": "http://localhost:11434/v1",
        "models": ["qwen2.5:14b", "llama3.1:8b", "deepseek-r1:14b"],
    },
    "custom": {
        "label": "自定义 OpenAI 兼容网关",
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o-mini", "deepseek-chat", "qwen-plus"],
    },
}


settings = Settings()
settings.ensure_dirs()


def _format_env_value(value: Any) -> str:
    """Format a safe single-line `.env` value (blocks newline injection)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    raw = str("" if value is None else value).replace("\r", "").replace("\n", "").strip()
    if not raw:
        return ""
    if any(ch in raw for ch in (" ", "#", '"', "'", "\t")):
        escaped = raw.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return raw


def persist_env_values(env_updates: dict[str, Any]) -> list[str]:
    """Atomically upsert allowlisted keys into local `.env` while preserving comments & formatting."""
    filtered = {k: _format_env_value(v) for k, v in env_updates.items() if k in ALLOWED_PERSIST_ENV_KEYS}
    if not filtered:
        return []

    with _ENV_WRITE_LOCK:
        target = ENV_FILE_PATH
        if target.exists():
            lines = target.read_text(encoding="utf-8").splitlines()
        else:
            example = BASE_DIR / ".env.example"
            lines = example.read_text(encoding="utf-8").splitlines() if example.exists() else []

        remaining = dict(filtered)
        updated_lines: list[str] = []
        key_re = re.compile(r"^\s*([A-Z0-9_]+)\s*=")

        for line in lines:
            m = key_re.match(line)
            if m and m.group(1) in remaining:
                key = m.group(1)
                updated_lines.append(f"{key}={remaining.pop(key)}")
            else:
                updated_lines.append(line)

        if remaining:
            if updated_lines and updated_lines[-1].strip():
                updated_lines.append("")
            for key, val in remaining.items():
                updated_lines.append(f"{key}={val}")

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
        tmp_path.replace(target)

    return sorted(filtered.keys())


def update_runtime_settings(patch: RuntimeConfigUpdate, *, persist: bool = True) -> Settings:
    """Hot-apply safe settings overrides in memory and persist allowlisted keys into local `.env`."""
    data = patch.model_dump(exclude_none=True)
    env_updates: dict[str, Any] = {}
    for key, value in data.items():
        if hasattr(settings, key):
            setattr(settings, key, value)
            if key in FIELD_TO_ENV_KEY:
                env_updates[FIELD_TO_ENV_KEY[key]] = value
    if persist and env_updates:
        try:
            persist_env_values(env_updates)
        except Exception:
            pass
    return settings


def verify_secret_token(provided: str, expected: str) -> bool:
    """Constant-time token comparison to avoid timing side-channels."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.strip(), expected.strip())


def mask_secret(secret: str) -> str:
    """Mask API keys/secrets for safe UI display."""
    s = (secret or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}{'*' * (len(s) - 8)}{s[-4:]}"
