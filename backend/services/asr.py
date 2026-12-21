"""Server-side Speech-to-Text (ASR) service backed by OpenAI-compatible `/audio/transcriptions`.

Eliminates reliance on Chrome's `webkitSpeechRecognition` (which calls Google's cloud speech API
and silently fails/hangs in Mainland China). Works across Chrome, Edge, Safari, and Firefox by
accepting 16kHz 16-bit mono PCM WAV audio recorded directly in the browser.

Auto-discovers available transcription models on the configured `LLM_BASE_URL` (e.g.,
`workbuddy/workbuddy-transcribe` on local gateways, or `whisper-1` on OpenAI-compatible gateways),
or uses explicit `ASR_MODEL` from `.env`.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import httpx

from backend.core.config import settings
from backend.harness.llm_gateway import llm_gateway

logger = logging.getLogger("hirepilot.asr")

_MODEL_LOCK = threading.Lock()
_DISCOVERED_CACHE: dict[str, Any] = {"base_url": "", "model": "", "ts": 0.0}
_DISCOVERY_TTL_SECONDS = 1800  # 30 minutes


def _discover_transcription_model() -> str:
    """Query `{llm_base_url}/models?kind=transcription` (with fallback to `/models`) to pick a live ASR model."""
    base = (settings.llm_base_url or "").strip().rstrip("/")
    api_key = (settings.llm_api_key or "").strip()
    if not base or not api_key:
        return "whisper-1"

    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        with httpx.Client(timeout=5.0, trust_env=False) as client:
            r = client.get(f"{base}/models", params={"kind": "transcription"}, headers=headers)
            if r.status_code == 200:
                payload = r.json()
                items = payload.get("data") if isinstance(payload, dict) else payload
                if isinstance(items, list):
                    for item in items:
                        mid = str(item.get("id") if isinstance(item, dict) else item or "").strip()
                        if mid:
                            return mid
    except Exception as exc:
        logger.debug("Transcription model auto-discovery skipped: %s", exc)
    return "whisper-1"


def resolve_asr_model(*, force_refresh: bool = False) -> str:
    explicit = (getattr(settings, "asr_model", "") or "").strip()
    if explicit:
        return explicit

    base = (settings.llm_base_url or "").strip().rstrip("/")
    now = time.time()
    with _MODEL_LOCK:
        if (
            not force_refresh
            and _DISCOVERED_CACHE["base_url"] == base
            and _DISCOVERED_CACHE["model"]
            and (now - float(_DISCOVERED_CACHE["ts"])) < _DISCOVERY_TTL_SECONDS
        ):
            return str(_DISCOVERED_CACHE["model"])

    model = _discover_transcription_model()
    with _MODEL_LOCK:
        _DISCOVERED_CACHE.update({"base_url": base, "model": model, "ts": now})
    return model


def transcribe_audio_bytes(
    audio_bytes: bytes,
    *,
    filename: str = "speech.wav",
    content_type: str = "audio/wav",
    language: str = "zh",
) -> dict[str, Any]:
    """Transcribe browser-recorded 16kHz PCM WAV audio into clean Chinese/English text."""
    if not audio_bytes or len(audio_bytes) < 200:
        return {"ok": False, "error": "录音时间太短，未采集到有效音频，请按住说话稍长一点。"}
    if len(audio_bytes) > 12 * 1024 * 1024:
        return {"ok": False, "error": "单段录音体积超过 12MB，请分段录制。"}
    if not settings.is_llm_configured:
        return {
            "ok": False,
            "error": "当前处于离线演示模式（未配置 API 密钥），服务端语音识别暂不可用，请直接打字作答。",
        }

    client = llm_gateway._build_client()
    model = resolve_asr_model()
    clean_name = (filename or "speech.wav").strip()
    clean_ct = (content_type or "audio/wav").strip()

    def _call_once(target_model: str) -> str:
        resp = client.audio.transcriptions.create(
            model=target_model,
            file=(clean_name, audio_bytes, clean_ct),
            language=language or "zh",
        )
        txt = getattr(resp, "text", None)
        if txt is None and isinstance(resp, dict):
            txt = resp.get("text")
        if txt is None:
            txt = str(resp or "")
        return str(txt).strip()

    try:
        text = _call_once(model)
        return {"ok": True, "text": text, "model": model}
    except Exception as exc:
        err_str = str(exc)
        # If cached model 404s (e.g. switched gateway), refresh discovery and retry once
        if "404" in err_str and not (getattr(settings, "asr_model", "") or "").strip():
            fresh_model = resolve_asr_model(force_refresh=True)
            if fresh_model and fresh_model != model:
                try:
                    text = _call_once(fresh_model)
                    return {"ok": True, "text": text, "model": fresh_model}
                except Exception as exc2:
                    err_str = str(exc2)
        logger.warning("Server-side ASR transcription failed (model=%s): %s", model, err_str[:240])
        if "15053" in err_str or "ASR recognition failed" in err_str:
            return {
                "ok": False,
                "error": "没有听清人声内容（可能环境太安静或麦克风音量过小），请靠近麦克风再试一次。",
            }
        return {"ok": False, "error": f"语音识别失败：{err_str[:160]}"}
