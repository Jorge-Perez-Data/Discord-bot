from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent


@dataclass
class TriggerEntry:
    keyword: str
    query: str
    description: str = ""


@dataclass
class BotConfig:
    discord_token: str
    command_prefix: str = "!"
    bot_status: str = "/play & /ayuda 🎧"
    bot_description: str = (
        'Bot de música de YouTube activado por voz ("El pichula") y comandos de texto. '
        "Usa /join, /play, /stop y /count."
    )

    # STT configuration
    stt_provider: str = "local"  # local | groq | openai | google
    stt_language: str = "es"
    whisper_model: str = "small"
    whisper_device: str = "auto"
    whisper_compute_type: str = "int8"
    groq_api_key: str = ""
    groq_whisper_model: str = "whisper-large-v3-turbo"
    openai_api_key: str = ""
    openai_whisper_model: str = "whisper-1"

    # Voice detection / VAD
    wake_word: str = "el pichula"
    voice_cooldown_seconds: float = 3.0
    auto_leave_empty_seconds: int = 300
    vad_silence_seconds: float = 1.0
    vad_min_speech_seconds: float = 0.45
    vad_max_speech_seconds: float = 8.0
    vad_rms_threshold: int = 450
    save_debug_clips: bool = False
    voice_debug_transcripts: bool = False

    # Playback / YouTube
    playback_mode: str = "stream"  # stream | mp3
    default_volume: float = 0.6
    normalize_audio: bool = True
    normalize_target_lufs: float = -16.0
    max_cache_files: int = 40
    ffmpeg_path: str = ""
    ytdlp_cookies_file: str = ""

    # Voice TTS announcements ("Se está reproduciendo ...")
    tts_announce_enabled: bool = True
    tts_voice: str = "es-CL-LorenzoNeural"
    tts_rate: str = "+5%"

    # Paths
    base_dir: Path = field(default_factory=lambda: BASE_DIR)
    data_dir: Path = field(default_factory=lambda: BASE_DIR)
    triggers_path: Path = field(default_factory=lambda: BASE_DIR / "triggers.json")
    counts_path: Path = field(default_factory=lambda: BASE_DIR / "counts.json")
    cache_dir: Path = field(default_factory=lambda: BASE_DIR / "audio_cache")
    tts_cache_dir: Path = field(default_factory=lambda: BASE_DIR / "audio_cache" / "tts")
    debug_clips_dir: Path = field(default_factory=lambda: BASE_DIR / "debug_clips")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "si", "sí", "on"}


def resolve_ffmpeg_executable(configured_path: str = "") -> str:
    """Resolve ffmpeg binary from explicit path, system PATH, or imageio-ffmpeg."""
    if configured_path:
        path = Path(configured_path)
        if path.is_file():
            return str(path)
        found = shutil.which(configured_path)
        if found:
            return found

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return bundled
    except Exception:
        pass

    raise FileNotFoundError(
        "No se encontró 'ffmpeg'. Instala 'imageio-ffmpeg' (pip install imageio-ffmpeg) "
        "o agrega ffmpeg.exe al PATH de Windows / FFMPEG_PATH en .env."
    )


def load_config(env_path: Path | None = None) -> BotConfig:
    env_file = env_path or (BASE_DIR / ".env")
    if env_file.exists():
        load_dotenv(env_file, override=False)

    data_dir_env = os.getenv("DATA_DIR", "").strip()
    data_dir = Path(data_dir_env).expanduser().resolve() if data_dir_env else BASE_DIR
    data_dir.mkdir(parents=True, exist_ok=True)

    cfg = BotConfig(
        discord_token=os.getenv("DISCORD_TOKEN", "").strip(),
        command_prefix=os.getenv("COMMAND_PREFIX", "!").strip() or "!",
        bot_status=os.getenv("BOT_STATUS", "/play & /ayuda 🎧").strip(),
        bot_description=os.getenv(
            "BOT_DESCRIPTION",
            'Bot de música de YouTube activado por voz ("El pichula") y comandos de texto. Usa /join, /play, /stop y /count.',
        ).strip(),
        stt_provider=os.getenv("STT_PROVIDER", "local").strip().lower(),
        stt_language=os.getenv("STT_LANGUAGE", "es").strip().lower(),
        whisper_model=os.getenv("WHISPER_MODEL", "small").strip(),
        whisper_device=os.getenv("WHISPER_DEVICE", "auto").strip(),
        whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_whisper_model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_whisper_model=os.getenv("OPENAI_WHISPER_MODEL", "whisper-1").strip(),
        wake_word=os.getenv("WAKE_WORD", "el pichula").strip() or "el pichula",
        voice_cooldown_seconds=float(os.getenv("VOICE_COOLDOWN_SECONDS", "3.0")),
        auto_leave_empty_seconds=max(0, int(os.getenv("AUTO_LEAVE_EMPTY_SECONDS", "300"))),
        vad_silence_seconds=float(os.getenv("VAD_SILENCE_SECONDS", "1.0")),
        vad_min_speech_seconds=float(os.getenv("VAD_MIN_SPEECH_SECONDS", "0.45")),
        vad_max_speech_seconds=float(os.getenv("VAD_MAX_SPEECH_SECONDS", "8.0")),
        vad_rms_threshold=int(os.getenv("VAD_RMS_THRESHOLD", "450")),
        save_debug_clips=_parse_bool(os.getenv("SAVE_DEBUG_CLIPS"), False),
        voice_debug_transcripts=_parse_bool(os.getenv("VOICE_DEBUG_TRANSCRIPTS"), False),
        playback_mode=os.getenv("PLAYBACK_MODE", "stream").strip().lower(),
        default_volume=max(0.0, min(2.0, float(os.getenv("DEFAULT_VOLUME", "0.6")))),
        normalize_audio=_parse_bool(os.getenv("NORMALIZE_AUDIO"), True),
        normalize_target_lufs=max(-24.0, min(-8.0, float(os.getenv("NORMALIZE_TARGET_LUFS", "-16.0")))),
        max_cache_files=max(1, int(os.getenv("MAX_CACHE_FILES", "40"))),
        ffmpeg_path=os.getenv("FFMPEG_PATH", "").strip(),
        ytdlp_cookies_file=os.getenv("YTDLP_COOKIES_FILE", "").strip(),
        tts_announce_enabled=_parse_bool(os.getenv("TTS_ANNOUNCE_ENABLED"), True),
        tts_voice=os.getenv("TTS_VOICE", "es-CL-LorenzoNeural").strip() or "es-CL-LorenzoNeural",
        tts_rate=os.getenv("TTS_RATE", "+5%").strip() or "+5%",
        data_dir=data_dir,
        triggers_path=data_dir / "triggers.json",
        counts_path=data_dir / "counts.json",
        cache_dir=data_dir / "audio_cache",
        tts_cache_dir=data_dir / "audio_cache" / "tts",
        debug_clips_dir=data_dir / "debug_clips",
    )

    if cfg.playback_mode not in {"mp3", "stream"}:
        cfg.playback_mode = "stream"

    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_debug_clips:
        cfg.debug_clips_dir.mkdir(parents=True, exist_ok=True)

    return cfg


class TriggerStore:
    """Reads and writes keyword -> YouTube URL/query mappings in triggers.json."""

    def __init__(self, path: Path):
        self.path = path
        self._triggers: Dict[str, TriggerEntry] = {}
        self.reload()

    def reload(self) -> Dict[str, TriggerEntry]:
        self._triggers = {}
        if not self.path.exists():
            return self._triggers

        raw = json.loads(self.path.read_text(encoding="utf-8"))
        entries = raw.get("triggers", raw) if isinstance(raw, dict) else {}
        if not isinstance(entries, dict):
            return self._triggers

        for key, value in entries.items():
            norm_key = key.strip().lower()
            if not norm_key or norm_key.startswith("_"):
                continue
            if isinstance(value, str):
                self._triggers[norm_key] = TriggerEntry(keyword=norm_key, query=value.strip())
            elif isinstance(value, dict) and value.get("query"):
                self._triggers[norm_key] = TriggerEntry(
                    keyword=norm_key,
                    query=str(value["query"]).strip(),
                    description=str(value.get("description", "")).strip(),
                )
        return self._triggers

    def all(self) -> Dict[str, TriggerEntry]:
        return dict(self._triggers)

    def get(self, keyword: str) -> TriggerEntry | None:
        return self._triggers.get(keyword.strip().lower())

    def set_trigger(self, keyword: str, query: str, description: str = "") -> TriggerEntry:
        norm_key = keyword.strip().lower()
        entry = TriggerEntry(keyword=norm_key, query=query.strip(), description=description.strip())
        self._triggers[norm_key] = entry
        self.save()
        return entry

    def delete_trigger(self, keyword: str) -> bool:
        norm_key = keyword.strip().lower()
        if norm_key in self._triggers:
            del self._triggers[norm_key]
            self.save()
            return True
        return False

    def save(self) -> None:
        payload = {
            "_comentario": (
                "Asocia palabras clave (en minúsculas) con una URL exacta de YouTube "
                "o una búsqueda. También puedes editarlas desde Discord con !addtrigger y !deltrigger."
            ),
            "triggers": {
                key: {
                    "query": entry.query,
                    "description": entry.description,
                }
                for key, entry in self._triggers.items()
            },
        }
        tmp_path = self.path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(self.path)
