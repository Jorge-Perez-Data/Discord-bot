from __future__ import annotations

import asyncio
import logging
import re
import uuid
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

# Parenthesized / bracketed YouTube boilerplate tags that sound awkward when read aloud
_NOISE_BRACKET_RE = re.compile(
    r"[\(\[\{]\s*(?:"
    r"official(?:\s+hd|\s+4k|\s+hq)?\s+(?:music\s+)?video|"
    r"official\s+(?:lyric\s+video|audio|visualizer|mv)|"
    r"video\s*(?:oficial|lyric|lyrics|clip|musical)|"
    r"videolyrics?|lyric\s+video|lyrics?|letra(?:\s+oficial)?|"
    r"audio(?:\s+oficial)?|visualizer|music\s+video|mv|"
    r"hd|4k|hq|full\s*hd|remastered(?:\s+\d{4})?|explicit|clean|prod\.?[^)\]\}]*"
    r")\s*[\)\]\}]",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_SEP_RE = re.compile(r"\s*[|•—–/\\]+\s*")
_NON_SPOKEN_RE = re.compile(r"[^\w\sáéíóúüñÁÉÍÓÚÜÑ,.'&+-]", re.UNICODE)
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_title_for_tts(title: str, *, max_length: int = 90) -> str:
    """Clean YouTube title noise so TTS reads the song name naturally."""
    cleaned = _URL_RE.sub("", title or "")
    cleaned = _NOISE_BRACKET_RE.sub(" ", cleaned)
    cleaned = _SEP_RE.sub(", ", cleaned)
    cleaned = _NON_SPOKEN_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s*,\s*(?:,\s*)+", ", ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip(" ,.-")

    if len(cleaned) > max_length:
        truncated = cleaned[:max_length].rsplit(" ", 1)[0].strip(" ,.-")
        cleaned = truncated or cleaned[:max_length].strip(" ,.-")

    return cleaned or "esta canción"


def build_announcement_text(title: str) -> str:
    """Build the spoken announcement phrase for a song title."""
    return f"Se está reproduciendo {clean_title_for_tts(title)}"


class TTSAnnouncer:
    """
    Generates short Spanish voice announcements as MP3 files using Microsoft Edge
    neural TTS (`edge-tts`, 100% free, no API key). Fails gracefully on network errors
    or timeouts so music playback is never blocked.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        voice: str = "es-CL-LorenzoNeural",
        rate: str = "+5%",
        output_dir: Path,
        timeout_seconds: float = 5.0,
    ):
        self.enabled = enabled
        self.voice = voice
        self.rate = rate
        self.output_dir = output_dir
        self.timeout_seconds = timeout_seconds
        self._warned_missing_dep = False
        self._cleanup_stale_files()

    def _cleanup_stale_files(self) -> None:
        if not self.output_dir.exists():
            return
        for stale in self.output_dir.glob("tts_*.mp3"):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass

    async def synthesize_to_file(self, text: str) -> Optional[Path]:
        if not self.enabled or not text.strip():
            return None

        try:
            import edge_tts
        except ImportError:
            if not self._warned_missing_dep:
                self._warned_missing_dep = True
                log.warning(
                    "TTS activado pero falta 'edge-tts'. Instálalo con: pip install edge-tts"
                )
            return None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        final_path = self.output_dir / f"tts_{uuid.uuid4().hex[:12]}.mp3"
        tmp_path = final_path.with_suffix(".tmp.mp3")

        async def _generate() -> bytes:
            comm = edge_tts.Communicate(text, voice=self.voice, rate=self.rate)
            audio = bytearray()
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    audio.extend(chunk["data"])
            return bytes(audio)

        try:
            mp3_bytes = await asyncio.wait_for(_generate(), timeout=self.timeout_seconds)
            if not mp3_bytes:
                return None
            tmp_path.write_bytes(mp3_bytes)
            tmp_path.replace(final_path)
            return final_path
        except asyncio.TimeoutError:
            log.warning("TTS excedió el tiempo máximo (%.1fs) para %r; omitiendo anuncio.", self.timeout_seconds, text)
        except Exception as exc:
            log.warning("No se pudo generar anuncio TTS (%s); continuando con la canción.", exc)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return None
