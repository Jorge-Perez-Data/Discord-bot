from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import threading
import wave
from abc import ABC, abstractmethod
from typing import Optional

import aiohttp

from config import BotConfig

log = logging.getLogger(__name__)

# Common Whisper hallucination artifacts on near-silent clips
_HALLUCINATION_SUBSTRINGS = (
    "subtitulos realizados",
    "subtítulos realizados",
    "subtitulos por",
    "subtítulos por",
    "amara.org",
    "gracias por ver",
    "suscribete",
    "suscríbete",
    "dale like",
    "comparte este video",
    "nos vemos en el proximo video",
    "nos vemos en el próximo video",
    "muchas gracias por su atencion",
    "muchas gracias por su atención",
)

_REPEATED_PHRASE_RE = re.compile(r"\b(\w+(?:\s+\w+){0,3})(?:[\s,.;:!¡?¿]+\1){2,}\b", re.IGNORECASE)


def _clean_transcript(text: str, *, prompt: str = "") -> str:
    cleaned = " ".join(text.strip().split())
    lower = cleaned.lower()
    if not cleaned:
        return ""
    for bad in _HALLUCINATION_SUBSTRINGS:
        if bad in lower:
            log.debug("Descartando posible alucinación STT: %r", cleaned)
            return ""
    # Reject exact prompt echoes (e.g. Whisper returning the bare initial_prompt on noise)
    if prompt:
        norm_out = re.sub(r"[^a-z0-9\s]", "", lower).strip()
        norm_prompt = re.sub(r"[^a-z0-9\s]", "", prompt.lower()).strip()
        if norm_out and norm_prompt and norm_out == norm_prompt:
            log.debug("Descartando eco exacto de initial_prompt STT: %r", cleaned)
            return ""
    # Reject repetitive hallucination loops (e.g., "gracias, gracias, gracias")
    if _REPEATED_PHRASE_RE.search(cleaned):
        log.debug("Descartando bucle repetitivo STT: %r", cleaned)
        return ""
    return cleaned


class BaseTranscriber(ABC):
    name: str = "base"

    @abstractmethod
    async def transcribe(self, wav_bytes: bytes, *, prompt: str = "") -> str:
        raise NotImplementedError

    async def warmup(self) -> None:
        """Optional preload step at startup."""
        return None

    async def close(self) -> None:
        return None


class LocalWhisperTranscriber(BaseTranscriber):
    """100% offline/free speech-to-text using faster-whisper (no API key needed)."""

    name = "local (faster-whisper)"

    def __init__(
        self,
        *,
        model_name: str = "small",
        device: str = "auto",
        compute_type: str = "int8",
        language: str = "es",
    ):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.language = None if (not language or language.lower() == "auto") else language
        self._model = None
        self._lock = threading.Lock()

    def _ensure_model(self):
        with self._lock:
            if self._model is not None:
                return self._model

            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "Falta 'faster-whisper'. Instálalo con: pip install faster-whisper"
                ) from exc

            cpu_threads = min(8, os.cpu_count() or 4)
            log.info(
                "Cargando modelo Whisper local '%s' (device=%s, compute_type=%s, threads=%d)...",
                self.model_name,
                self.device,
                self.compute_type,
                cpu_threads,
            )
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=cpu_threads,
                use_auth_token=False,
            )
            log.info("Modelo Whisper local '%s' listo.", self.model_name)
            return self._model

    async def warmup(self) -> None:
        await asyncio.to_thread(self._ensure_model)

    def _transcribe_sync(self, wav_bytes: bytes, prompt: str) -> str:
        import numpy as np

        model = self._ensure_model()

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            pcm = wf.readframes(wf.getnframes())

        if not pcm:
            return ""

        # Convert 16-bit signed mono 16kHz PCM directly to float32 [-1.0, 1.0]
        audio_f32 = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

        segments, _info = model.transcribe(
            audio_f32,
            language=self.language,
            initial_prompt=prompt or None,
            beam_size=2,
            best_of=1,
            vad_filter=True,
            vad_parameters={
                "threshold": 0.45,
                "min_speech_duration_ms": 250,
                "min_silence_duration_ms": 500,
                "speech_pad_ms": 300,
            },
            no_speech_threshold=0.55,
            log_prob_threshold=-1.15,
            compression_ratio_threshold=2.2,
            condition_on_previous_text=False,
        )

        valid_parts: list[str] = []
        for seg in segments:
            seg_text = (seg.text or "").strip()
            if not seg_text:
                continue
            no_speech = getattr(seg, "no_speech_prob", 0.0)
            avg_logprob = getattr(seg, "avg_logprob", 0.0)
            comp_ratio = getattr(seg, "compression_ratio", 1.0)
            if no_speech >= 0.55 or avg_logprob < -1.15 or comp_ratio > 2.2:
                log.debug(
                    "Descartando segmento dudoso STT (no_speech=%.2f, logprob=%.2f, comp=%.2f): %r",
                    no_speech,
                    avg_logprob,
                    comp_ratio,
                    seg_text,
                )
                continue
            valid_parts.append(seg_text)

        text = " ".join(valid_parts)
        return _clean_transcript(text, prompt=prompt)

    async def transcribe(self, wav_bytes: bytes, *, prompt: str = "") -> str:
        return await asyncio.to_thread(self._transcribe_sync, wav_bytes, prompt)


class OpenAICompatibleTranscriber(BaseTranscriber):
    """Cloud Whisper API client (works with Groq free tier and OpenAI)."""

    def __init__(
        self,
        *,
        provider_name: str,
        endpoint_url: str,
        api_key: str,
        model: str,
        language: str = "es",
    ):
        if not api_key:
            raise ValueError(
                f"Falta la API key para STT_PROVIDER={provider_name}. "
                "Configúrala en el archivo .env o cambia STT_PROVIDER=local para usarlo sin API key."
            )
        self.name = f"{provider_name} ({model})"
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.model = model
        self.language = language
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=20)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def transcribe(self, wav_bytes: bytes, *, prompt: str = "") -> str:
        session = await self._get_session()

        form = aiohttp.FormData()
        form.add_field("file", wav_bytes, filename="voice.wav", content_type="audio/wav")
        form.add_field("model", self.model)
        if self.language and self.language.lower() != "auto":
            form.add_field("language", self.language)
        if prompt:
            form.add_field("prompt", prompt)
        form.add_field("response_format", "verbose_json")
        form.add_field("temperature", "0")

        headers = {"Authorization": f"Bearer {self.api_key}"}

        async with session.post(self.endpoint_url, data=form, headers=headers) as resp:
            if resp.status >= 400:
                body = await resp.text()
                raise RuntimeError(f"Error API STT ({resp.status}): {body[:300]}")
            payload = await resp.json()

        segments = payload.get("segments")
        if isinstance(segments, list) and segments:
            valid_parts: list[str] = []
            for seg in segments:
                if not isinstance(seg, dict):
                    continue
                seg_text = str(seg.get("text") or "").strip()
                if not seg_text:
                    continue
                no_speech = float(seg.get("no_speech_prob", 0.0))
                avg_logprob = float(seg.get("avg_logprob", 0.0))
                comp_ratio = float(seg.get("compression_ratio", 1.0))
                if no_speech >= 0.55 or avg_logprob < -1.15 or comp_ratio > 2.2:
                    log.debug(
                        "Descartando segmento dudoso cloud STT (no_speech=%.2f, logprob=%.2f, comp=%.2f): %r",
                        no_speech,
                        avg_logprob,
                        comp_ratio,
                        seg_text,
                    )
                    continue
                valid_parts.append(seg_text)
            raw_text = " ".join(valid_parts)
        else:
            raw_text = str(payload.get("text", ""))

        return _clean_transcript(raw_text, prompt=prompt)

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()


class GoogleWebSpeechTranscriber(BaseTranscriber):
    """Lightweight free STT via SpeechRecognition's Google Web Speech API (no API key)."""

    name = "google (SpeechRecognition)"

    def __init__(self, *, language: str = "es"):
        self.language = "es-ES" if language == "es" else language
        try:
            import speech_recognition as sr
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'SpeechRecognition'. Instálalo con: pip install SpeechRecognition"
            ) from exc
        self._sr = sr
        self._recognizer = sr.Recognizer()

    def _transcribe_sync(self, wav_bytes: bytes) -> str:
        with self._sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio = self._recognizer.record(source)
        try:
            text = self._recognizer.recognize_google(audio, language=self.language)
            return _clean_transcript(text)
        except self._sr.UnknownValueError:
            return ""
        except self._sr.RequestError as exc:
            log.warning("Error en Google Web Speech API: %s", exc)
            return ""

    async def transcribe(self, wav_bytes: bytes, *, prompt: str = "") -> str:
        return await asyncio.to_thread(self._transcribe_sync, wav_bytes)


class HybridTranscriber(BaseTranscriber):
    """
    Two-stage STT:
      1. Local faster-whisper screens all voice audio privately & for free.
      2. Only clips containing the wake word + song request are sent to Groq
         (whisper-large-v3-turbo) for high-accuracy Spanish/English title recognition.
      Falls back cleanly to the local transcript if Groq fails or hits rate limits.
    """

    def __init__(
        self,
        *,
        local: LocalWhisperTranscriber,
        cloud: OpenAICompatibleTranscriber,
    ):
        self.local = local
        self.cloud = cloud
        self.name = f"hybrid (local:{local.model_name} -> {cloud.name})"

    async def warmup(self) -> None:
        await self.local.warmup()

    async def transcribe(self, wav_bytes: bytes, *, prompt: str = "") -> str:
        return await self.local.transcribe(wav_bytes, prompt=prompt)

    async def refine(self, wav_bytes: bytes, *, prompt: str = "") -> Optional[str]:
        try:
            text = await self.cloud.transcribe(wav_bytes, prompt=prompt)
            return text or None
        except Exception as exc:
            log.warning("Groq STT falló (usando transcripción local como respaldo): %s", exc)
            return None

    async def close(self) -> None:
        await self.local.close()
        await self.cloud.close()


def create_transcriber(cfg: BotConfig) -> BaseTranscriber:
    provider = cfg.stt_provider.lower()
    if provider == "local":
        return LocalWhisperTranscriber(
            model_name=cfg.whisper_model,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute_type,
            language=cfg.stt_language,
        )
    if provider == "hybrid":
        local = LocalWhisperTranscriber(
            model_name=cfg.whisper_model,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute_type,
            language=cfg.stt_language,
        )
        if not cfg.groq_api_key:
            log.warning(
                "STT_PROVIDER=hybrid pero GROQ_API_KEY está vacía en .env; "
                "usando solo Whisper local hasta que agregues tu GROQ_API_KEY."
            )
            return local
        cloud = OpenAICompatibleTranscriber(
            provider_name="groq",
            endpoint_url="https://api.groq.com/openai/v1/audio/transcriptions",
            api_key=cfg.groq_api_key,
            model=cfg.groq_whisper_model,
            language=cfg.stt_language,
        )
        return HybridTranscriber(local=local, cloud=cloud)
    if provider == "groq":
        return OpenAICompatibleTranscriber(
            provider_name="groq",
            endpoint_url="https://api.groq.com/openai/v1/audio/transcriptions",
            api_key=cfg.groq_api_key,
            model=cfg.groq_whisper_model,
            language=cfg.stt_language,
        )
    if provider == "openai":
        return OpenAICompatibleTranscriber(
            provider_name="openai",
            endpoint_url="https://api.openai.com/v1/audio/transcriptions",
            api_key=cfg.openai_api_key,
            model=cfg.openai_whisper_model,
            language=cfg.stt_language,
        )
    if provider == "google":
        return GoogleWebSpeechTranscriber(language=cfg.stt_language)

    raise ValueError(
        f"STT_PROVIDER='{cfg.stt_provider}' no es válido. Usa uno de: hybrid, local, groq, openai, google."
    )
