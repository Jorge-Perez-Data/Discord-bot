from __future__ import annotations

import array
import asyncio
from collections import deque
import io
import logging
import math
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Deque, Dict, Optional, Tuple

import discord
from discord.ext import voice_recv

log = logging.getLogger(__name__)

# Discord sends 48kHz, stereo (2 channels), 16-bit signed little-endian PCM
DISCORD_SAMPLE_RATE = 48000
DISCORD_CHANNELS = 2
DISCORD_SAMPLE_WIDTH = 2
DISCORD_BYTES_PER_SECOND = DISCORD_SAMPLE_RATE * DISCORD_CHANNELS * DISCORD_SAMPLE_WIDTH  # 192,000

STT_SAMPLE_RATE = 16000
STT_CHANNELS = 1
STT_SAMPLE_WIDTH = 2


def calculate_rms(pcm_16bit_le: bytes) -> float:
    """Compute root-mean-square amplitude of signed 16-bit little-endian PCM."""
    if len(pcm_16bit_le) < 2:
        return 0.0
    usable = len(pcm_16bit_le) - (len(pcm_16bit_le) % 2)
    try:
        import numpy as np

        samples = np.frombuffer(pcm_16bit_le[:usable], dtype=np.int16).astype(np.float64)
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(samples * samples)))
    except ImportError:
        samples = array.array("h")
        samples.frombytes(pcm_16bit_le[:usable])
        if not samples:
            return 0.0
        mean_sq = sum(s * s for s in samples) / len(samples)
        return math.sqrt(mean_sq)


def pcm48k_stereo_to_16k_mono(pcm_bytes: bytes) -> bytes:
    """
    Downsample Discord's 48kHz stereo 16-bit PCM to 16kHz mono 16-bit PCM
    using stereo averaging + 3x box-filter decimation (48000 / 3 = 16000).
    """
    # Each output sample requires 3 stereo frames = 3 * 2 channels * 2 bytes = 12 bytes
    usable = len(pcm_bytes) - (len(pcm_bytes) % 12)
    if usable <= 0:
        return b""

    try:
        import numpy as np

        stereo = np.frombuffer(pcm_bytes[:usable], dtype=np.int16).reshape(-1, 2)
        mono_48k = stereo.astype(np.int32).mean(axis=1)
        mono_16k = mono_48k.reshape(-1, 3).mean(axis=1)
        return np.clip(mono_16k, -32768, 32767).astype(np.int16).tobytes()
    except ImportError:
        samples = array.array("h")
        samples.frombytes(pcm_bytes[:usable])
        out = array.array("h")
        # 6 int16 values = 3 stereo frames (L0, R0, L1, R1, L2, R2)
        for i in range(0, len(samples), 6):
            avg = (
                samples[i]
                + samples[i + 1]
                + samples[i + 2]
                + samples[i + 3]
                + samples[i + 4]
                + samples[i + 5]
            ) // 6
            out.append(avg)
        return out.tobytes()


def pcm_to_wav_bytes(
    pcm_bytes: bytes,
    *,
    sample_rate: int = STT_SAMPLE_RATE,
    channels: int = STT_CHANNELS,
    sample_width: int = STT_SAMPLE_WIDTH,
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


@dataclass
class _UserSpeechBuffer:
    key_id: int
    user: Optional[discord.abc.User]
    user_id: Optional[int]
    chunks: bytearray = field(default_factory=bytearray)
    started_at: float = field(default_factory=time.monotonic)
    last_voice_at: float = field(default_factory=time.monotonic)
    last_packet_at: float = field(default_factory=time.monotonic)
    active_voice_bytes: int = 0
    peak_rms: float = 0.0

    @property
    def total_seconds(self) -> float:
        return len(self.chunks) / DISCORD_BYTES_PER_SECOND

    @property
    def active_voice_seconds(self) -> float:
        return self.active_voice_bytes / DISCORD_BYTES_PER_SECOND


# Discord Opus audio RTP payload type (video/screenshare/RTX packets use other payload types)
DISCORD_OPUS_PAYLOAD_TYPE = 120


def install_opus_payload_filter(vc: voice_recv.VoiceRecvClient) -> None:
    """
    Wrap VoiceRecvClient's PacketRouter.feed_rtp to drop non-Opus RTP packets
    (e.g., screen-share video / RTX packets) before they hit OpusDecoder and
    spam 'Opus decode error: corrupted stream'.
    """
    reader = getattr(vc, "_reader", None)
    router = getattr(reader, "packet_router", None)
    if router is None or getattr(router, "_opus_payload_filtered", False):
        return

    original_feed = router.feed_rtp
    dropped = {"count": 0}

    def _filtered_feed_rtp(packet) -> None:
        payload = getattr(packet, "payload", DISCORD_OPUS_PAYLOAD_TYPE)
        if payload != DISCORD_OPUS_PAYLOAD_TYPE:
            dropped["count"] += 1
            if dropped["count"] == 1 or dropped["count"] % 500 == 0:
                log.debug(
                    "Ignorando paquete RTP no-Opus (payload=%s, ssrc=%s, total=%d)",
                    payload,
                    getattr(packet, "ssrc", "?"),
                    dropped["count"],
                )
            return
        original_feed(packet)

    router.feed_rtp = _filtered_feed_rtp  # type: ignore[method-assign]
    router._opus_payload_filtered = True  # type: ignore[attr-defined]


# Pre-roll / silence padding constants to prevent clipped consonants and smashed words
_PREROLL_MAX_FRAMES = 10  # ~200ms at 20ms per Discord Opus frame
_PREROLL_MAX_AGE_SECONDS = 0.45
_PACKET_GAP_SILENCE_THRESHOLD_SECONDS = 0.08
_WAV_EDGE_SILENCE_SECONDS = 0.25


# Callback receives (user_or_none, resolved_discord_user_id_or_none, wav_bytes)
SpeechCallback = Callable[[Optional[discord.abc.User], Optional[int], bytes], Awaitable[None]]


class VoiceTriggerSink(voice_recv.AudioSink):
    """
    Captures per-user decrypted PCM from Discord voice channels, detects speech
    utterances via energy-based VAD + silence timeout, converts them to 16kHz mono WAV,
    and invokes an async callback on the bot's event loop.

    Works even when `intents.members` is disabled (resolves user_id from SSRC when
    `user` is not in the member cache).
    """

    def __init__(
        self,
        *,
        loop: asyncio.AbstractEventLoop,
        on_utterance: SpeechCallback,
        rms_threshold: int = 220,
        silence_seconds: float = 1.0,
        min_speech_seconds: float = 0.45,
        max_speech_seconds: float = 8.0,
        save_debug_clips: bool = False,
        debug_clips_dir: Optional[Path] = None,
    ):
        super().__init__()
        self._voice_client = None
        self.loop = loop
        self.on_utterance = on_utterance
        self.rms_threshold = rms_threshold
        self.silence_seconds = silence_seconds
        self.min_speech_seconds = min_speech_seconds
        self.max_speech_seconds = max_speech_seconds
        self.save_debug_clips = save_debug_clips
        self.debug_clips_dir = debug_clips_dir

        self._buffers: Dict[int, _UserSpeechBuffer] = {}
        self._preroll: Dict[int, Deque[Tuple[float, bytes]]] = {}
        self._lock = threading.Lock()
        self._logged_first_audio = False
        self._stop_event = threading.Event()
        self._monitor_thread = threading.Thread(
            target=self._silence_monitor_loop,
            name=f"voice-vad-monitor-{id(self):x}",
            daemon=True,
        )
        self._monitor_thread.start()

    def wants_opus(self) -> bool:
        return False

    def _resolve_speaker(
        self,
        user: Optional[discord.abc.User],
        data: voice_recv.VoiceData,
    ) -> tuple[Optional[int], Optional[int]]:
        """Return (buffer_key, discord_user_id)."""
        if user is not None:
            return user.id, user.id

        packet = getattr(data, "packet", None)
        ssrc = getattr(packet, "ssrc", None)
        if ssrc is None:
            return None, None

        vc = self.voice_client
        if vc is not None:
            uid = vc._get_id_from_ssrc(ssrc)  # type: ignore[attr-defined]
            if uid is not None:
                return uid, uid

        # Negative key avoids collision with real Discord snowflake IDs
        return -int(ssrc), None

    def write(self, user: Optional[discord.abc.User], data: voice_recv.VoiceData) -> None:
        if user is not None and getattr(user, "bot", False):
            return
        pcm = data.pcm
        if not pcm:
            return

        key_id, user_id = self._resolve_speaker(user, data)
        if key_id is None:
            return

        # Skip audio coming from the bot itself if resolved by ID
        vc = self.voice_client
        if vc is not None and vc.user is not None and user_id == vc.user.id:
            return

        rms = calculate_rms(pcm)
        now = time.monotonic()
        is_voice = rms >= self.rms_threshold

        if is_voice and not self._logged_first_audio:
            self._logged_first_audio = True
            dave_ver = getattr(getattr(vc, "_connection", None), "dave_protocol_version", "?")
            log.info(
                "Audio de voz recibido correctamente (user=%s, user_id=%s, rms=%.0f, DAVE=%s)",
                getattr(user, "display_name", None),
                user_id,
                rms,
                dave_ver,
            )

        ready_to_dispatch: Optional[_UserSpeechBuffer] = None

        with self._lock:
            buf = self._buffers.get(key_id)
            if buf is None:
                if not is_voice:
                    ring = self._preroll.get(key_id)
                    if ring is None:
                        ring = deque(maxlen=_PREROLL_MAX_FRAMES)
                        self._preroll[key_id] = ring
                    ring.append((now, pcm))
                    return
                buf = _UserSpeechBuffer(
                    key_id=key_id,
                    user=user,
                    user_id=user_id,
                    started_at=now,
                    last_voice_at=now,
                    last_packet_at=now,
                )
                ring = self._preroll.pop(key_id, None)
                if ring:
                    for ts, pre_pcm in ring:
                        if now - ts <= _PREROLL_MAX_AGE_SECONDS:
                            buf.chunks.extend(pre_pcm)
                self._buffers[key_id] = buf
            else:
                if buf.user is None and user is not None:
                    buf.user = user
                if buf.user_id is None and user_id is not None:
                    buf.user_id = user_id

                # Preserve natural pauses when Discord's voice gate / DTX stops sending RTP packets
                gap_s = now - buf.last_packet_at
                if gap_s > _PACKET_GAP_SILENCE_THRESHOLD_SECONDS:
                    remaining_s = max(0.0, self.max_speech_seconds - buf.total_seconds)
                    pad_s = min(gap_s - 0.02, self.silence_seconds, remaining_s)
                    pad_bytes = int(pad_s * DISCORD_BYTES_PER_SECOND)
                    pad_bytes -= pad_bytes % 12  # Keep 48kHz stereo -> 16kHz mono 3-frame alignment
                    if pad_bytes > 0:
                        buf.chunks.extend(b"\x00" * pad_bytes)
                buf.last_packet_at = now

            buf.chunks.extend(pcm)
            if is_voice:
                buf.last_voice_at = now
                buf.active_voice_bytes += len(pcm)
                if rms > buf.peak_rms:
                    buf.peak_rms = rms

            if buf.total_seconds >= self.max_speech_seconds:
                ready_to_dispatch = self._buffers.pop(key_id, None)

        if ready_to_dispatch is not None:
            self._finalize_buffer(ready_to_dispatch)

    def _silence_monitor_loop(self) -> None:
        while not self._stop_event.wait(0.1):
            now = time.monotonic()
            expired: list[_UserSpeechBuffer] = []

            with self._lock:
                for key_id, buf in list(self._buffers.items()):
                    if now - buf.last_voice_at >= self.silence_seconds:
                        expired.append(self._buffers.pop(key_id))
                for key_id, ring in list(self._preroll.items()):
                    if not ring or (now - ring[-1][0]) > _PREROLL_MAX_AGE_SECONDS * 2:
                        self._preroll.pop(key_id, None)

            for buf in expired:
                self._finalize_buffer(buf)

    def _finalize_buffer(self, buf: _UserSpeechBuffer) -> None:
        if buf.active_voice_seconds < self.min_speech_seconds:
            return
        min_peak = max(self.rms_threshold * 1.15, self.rms_threshold + 60)
        if buf.peak_rms < min_peak:
            return

        mono_16k = pcm48k_stereo_to_16k_mono(bytes(buf.chunks))
        if not mono_16k:
            return

        # Add brief silence margins so Whisper & Silero VAD don't clip first/last syllables
        edge_pad = b"\x00" * (int(STT_SAMPLE_RATE * _WAV_EDGE_SILENCE_SECONDS) * STT_SAMPLE_WIDTH)
        wav_bytes = pcm_to_wav_bytes(edge_pad + mono_16k + edge_pad)

        if self.save_debug_clips and self.debug_clips_dir is not None:
            try:
                self.debug_clips_dir.mkdir(parents=True, exist_ok=True)
                stamp = int(time.time() * 1000)
                uid_tag = buf.user_id if buf.user_id is not None else abs(buf.key_id)
                clip_path = self.debug_clips_dir / f"user_{uid_tag}_{stamp}.wav"
                clip_path.write_bytes(wav_bytes)
            except Exception:
                log.exception("No se pudo guardar clip de depuración")

        if not self.loop.is_closed():
            asyncio.run_coroutine_threadsafe(
                self.on_utterance(buf.user, buf.user_id, wav_bytes),
                self.loop,
            )

    def cleanup(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._buffers.clear()
            self._preroll.clear()
