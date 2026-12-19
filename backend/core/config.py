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
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"


class Settings(BaseSettings):
    """Typed environment settings backed by `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Mode
    demo_mode: bool = Field(default=True, alias="DEMO_MODE")

    # Security & Server-Side Access Controls
    api_access_token: str = Field(default="", alias="API_ACCESS_TOKEN")
    enable_live_feishu_cli_writes: bool = Field(default=False, alias="ENABLE_LIVE_FEISHU_CLI_WRITES")

    # LLM Provider (OpenAI-compatible protocol)
    llm_provider: str = Field(default="openai", alias="LLM_PROVIDER")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_base_url: str = Field(default="https://api.openai.com/v1", alias="LLM_BASE_URL")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    llm_timeout: int = Field(default=60, alias="LLM_TIMEOUT")
    llm_max_retries: int = Field(default=3, alias="LLM_MAX_RETRIES")

    # Embedding (optional; falls back to local bilingual hashing vectorizer)
    embedding_api_key: str = Field(default="", alias="EMBEDDING_API_KEY")
    embedding_base_url: str = Field(default="", alias="EMBEDDING_BASE_URL")
    embedding_model: str = Field(default="", alias="EMBEDDING_MODEL")

    # Storage
    database_url: str = Field(
        default=f"sqlite:///{(DATA_DIR / 'hirepilot.db').as_posix()}",
        alias="DATABASE_URL",
    )
    chroma_persist_dir: str = Field(
        default=str(DATA_DIR / "chroma_db"),
        alias="CHROMA_PERSIST_DIR",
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
    feishu_verification_token: str = Field(default="", alias="FEISHU_VERIFICATION_TOKEN")
    feishu_bitable_app_token: str = Field(default="", alias="FEISHU_BITABLE_APP_TOKEN")
    feishu_bitable_table_id: str = Field(default="", alias="FEISHU_BITABLE_TABLE_ID")

    # TTS
    enable_edge_tts: bool = Field(default=True, alias="ENABLE_EDGE_TTS")

    # Server (safe local loopback by default)
    app_host: str = Field(default="127.0.0.1", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:8000,http://localhost:8000",
        alias="CORS_ORIGINS",
    )

    def ensure_dirs(self) -> None:
        """Create required runtime data directories."""
        for p in [DATA_DIR, Path(self.chroma_persist_dir), Path(self.upload_dir), DATA_DIR / "tts_cache"]:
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
    feishu_bitable_app_token: Optional[str] = None
    feishu_bitable_table_id: Optional[str] = None
    enable_edge_tts: Optional[bool] = None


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
        "base_url": "http://127.0.0.1:3425/v1",
        "models": ["auto/deepseek-v4.1-flash"],
    },
}


settings = Settings()
settings.ensure_dirs()


def update_runtime_settings(patch: RuntimeConfigUpdate) -> Settings:
    """Apply safe in-memory settings overrides without modifying `.env` or security gates."""
    data = patch.model_dump(exclude_none=True)
    for key, value in data.items():
        if hasattr(settings, key):
            setattr(settings, key, value)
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
