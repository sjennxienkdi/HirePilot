"""Neural Voice TTS service for Scenario 2 AI Mock Interviewer.

Uses Microsoft Edge Neural TTS (`edge-tts`) with persona-specific Chinese voices
and deterministic SHA-256 disk caching. If offline or disabled, returns None so
the frontend gracefully falls back to browser Web Speech API synthesis.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from backend.core.config import DATA_DIR, settings
from backend.prompts.templates import INTERVIEWER_PERSONAS

try:
    import edge_tts
    EDGE_TTS_AVAILABLE = True
except Exception:
    EDGE_TTS_AVAILABLE = False


TTS_CACHE_DIR = DATA_DIR / "tts_cache"
TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)


async def synthesize_speech_mp3(text: str, persona_id: str = "strict_cto") -> Path | None:
    """Synthesize persona-matched Chinese speech to an MP3 file (cached)."""
    if not settings.enable_edge_tts or not EDGE_TTS_AVAILABLE:
        return None

    clean_text = (text or "").strip()[:1200]
    if not clean_text:
        return None

    persona = INTERVIEWER_PERSONAS.get(persona_id) or INTERVIEWER_PERSONAS["strict_cto"]
    cache_key = hashlib.sha256(f"{persona.voice_edge_tts}|{persona.voice_rate}|{clean_text}".encode("utf-8")).hexdigest()[:24]
    out_path = TTS_CACHE_DIR / f"{cache_key}.mp3"

    if out_path.exists() and out_path.stat().st_size > 512:
        return out_path

    try:
        communicator = edge_tts.Communicate(
            text=clean_text,
            voice=persona.voice_edge_tts,
            rate=persona.voice_rate,
        )
        await communicator.save(str(out_path))
        if out_path.exists() and out_path.stat().st_size > 256:
            return out_path
    except Exception:
        if out_path.exists():
            out_path.unlink(missing_ok=True)
    return None
