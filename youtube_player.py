from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Optional
from urllib.parse import urlparse

import discord
import yt_dlp

from config import BotConfig, resolve_ffmpeg_executable
from tts import TTSAnnouncer, build_announcement_text

log = logging.getLogger(__name__)

_ALLOWED_YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
    }
)
_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]")
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")

MAX_QUERY_LENGTH = 200
MAX_QUEUE_SIZE = 25
MAX_STREAM_DURATION_SECONDS = 4 * 3600  # 4 hours
MAX_MP3_DURATION_SECONDS = 30 * 60  # 30 minutes


class UserFacingError(ValueError):
    """Safe validation error whose message can be shown directly in Discord chat."""


def stop_audio_only(vc: discord.VoiceClient) -> None:
    """
    Stop audio playback WITHOUT stopping VoiceRecvClient's voice listener.
    (On VoiceRecvClient, `vc.stop()` also calls `vc.stop_listening()`.)
    """
    if hasattr(vc, "stop_playing"):
        vc.stop_playing()  # type: ignore[attr-defined]
    else:
        vc.stop()


@dataclass
class Track:
    video_id: str
    title: str
    webpage_url: str
    duration: int
    requested_by: str
    mp3_path: Optional[Path] = None
    stream_url: Optional[str] = None
    trigger_phrase: str = ""

    @property
    def duration_formatted(self) -> str:
        if not self.duration or self.duration <= 0:
            return "En vivo / Desconocido"
        mins, secs = divmod(int(self.duration), 60)
        hours, mins = divmod(mins, 60)
        if hours:
            return f"{hours}:{mins:02d}:{secs:02d}"
        return f"{mins}:{secs:02d}"


class GuildAudioPlayer:
    """Manages audio queue and playback state for a single Discord guild."""

    def __init__(self, guild_id: int, default_volume: float = 0.6):
        self.guild_id = guild_id
        self.volume = default_volume
        self.queue: Deque[Track] = deque()
        self.current: Optional[Track] = None
        self.text_channel: Optional[discord.abc.Messageable] = None
        self.playback_id: int = 0
        self.tts_enabled: Optional[bool] = None
        self.lock = asyncio.Lock()


class YouTubeAudioManager:
    """
    Searches YouTube via yt-dlp (restricted strictly to YouTube domains to prevent SSRF),
    streams or converts audio to MP3 via FFmpeg, and manages per-guild queues.
    """

    def __init__(self, cfg: BotConfig):
        self.cfg = cfg
        self.ffmpeg_exe = resolve_ffmpeg_executable(cfg.ffmpeg_path)
        self.cookies_path = self._resolve_cookies_file(cfg.ytdlp_cookies_file, cfg.data_dir)
        self.tts = TTSAnnouncer(
            enabled=cfg.tts_announce_enabled,
            voice=cfg.tts_voice,
            rate=cfg.tts_rate,
            output_dir=cfg.tts_cache_dir,
        )
        self.players: Dict[int, GuildAudioPlayer] = {}
        self._download_locks: Dict[str, asyncio.Lock] = {}
        log.info("FFmpeg detectado en: %s", self.ffmpeg_exe)
        if cfg.tts_announce_enabled:
            log.info("Anuncio por voz TTS activo (voz=%s, rate=%s)", cfg.tts_voice, cfg.tts_rate)
        if self.cookies_path:
            log.info("Usando archivo de cookies de YouTube: %s", self.cookies_path)

    def is_tts_enabled(self, guild_id: int) -> bool:
        player = self.get_player(guild_id)
        if player.tts_enabled is not None:
            return player.tts_enabled
        return self.cfg.tts_announce_enabled

    def set_tts_enabled(self, guild_id: int, enabled: bool) -> None:
        player = self.get_player(guild_id)
        player.tts_enabled = enabled

    @staticmethod
    def _resolve_cookies_file(configured: str, data_dir: Path) -> Optional[Path]:
        if not configured:
            return None
        candidate = Path(configured).expanduser()
        if not candidate.is_absolute():
            candidate = (data_dir / candidate).resolve()
        if candidate.is_file():
            return candidate
        log.warning("YTDLP_COOKIES_FILE apunta a un archivo que no existe: %s", candidate)
        return None

    def get_player(self, guild_id: int) -> GuildAudioPlayer:
        if guild_id not in self.players:
            self.players[guild_id] = GuildAudioPlayer(guild_id, self.cfg.default_volume)
        return self.players[guild_id]

    @staticmethod
    def _sanitize_video_id(raw_id: str, fallback_seed: str) -> str:
        cleaned = _SAFE_ID_RE.sub("", raw_id or "")[:32]
        if cleaned:
            return cleaned
        return hashlib.sha256(fallback_seed.encode("utf-8", errors="ignore")).hexdigest()[:16]

    @staticmethod
    def _normalize_target(query_or_url: str) -> str:
        cleaned = " ".join(query_or_url.strip().split())
        if not cleaned:
            raise UserFacingError("Escribe el nombre de una canción o un enlace de YouTube.")
        if len(cleaned) > MAX_QUERY_LENGTH:
            raise UserFacingError(f"La búsqueda es demasiado larga (máximo {MAX_QUERY_LENGTH} caracteres).")

        # Block explicit protocol schemes other than http(s) YouTube URLs
        # (prevents file://, ftp://, ytsearch999:, internal SSRF URLs, etc.)
        if "://" in cleaned or _SCHEME_RE.match(cleaned):
            parsed = urlparse(cleaned)
            host = (parsed.hostname or "").lower()
            if parsed.scheme not in {"http", "https"} or host not in _ALLOWED_YOUTUBE_HOSTS:
                raise UserFacingError("Solo se permiten enlaces válidos de YouTube (`youtube.com` o `youtu.be`).")
            return cleaned

        # Also catch scheme-less YouTube links like "youtu.be/..." or "www.youtube.com/..."
        lower = cleaned.lower()
        if lower.startswith(("youtube.com/", "www.youtube.com/", "m.youtube.com/", "music.youtube.com/", "youtu.be/")):
            return f"https://{cleaned}"

        return f"ytsearch1:{cleaned}"

    def _extract_info_sync(self, target: str) -> dict:
        ydl_opts = {
            "format": "bestaudio[ext=webm]/bestaudio[ext=m4a]/bestaudio/best",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "default_search": "ytsearch1",
            "extract_flat": False,
            "skip_download": True,
            "socket_timeout": 15,
            "allowed_extractors": ["youtube", "youtube:search", "youtube:tab"],
        }
        if self.cookies_path is not None:
            ydl_opts["cookiefile"] = str(self.cookies_path)
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(target, download=False)
            if not info:
                raise UserFacingError("No se encontró ningún video en YouTube para esa búsqueda.")
            if "entries" in info:
                entries = [e for e in info["entries"] if e]
                if not entries:
                    raise UserFacingError("No se encontró ningún video en YouTube para esa búsqueda.")
                info = entries[0]

            extractor_key = str(info.get("extractor_key") or info.get("extractor") or "").lower()
            if extractor_key and "youtube" not in extractor_key:
                raise UserFacingError("Solo se permite reproducir contenido de YouTube.")
            return info

    def _download_and_convert_mp3_sync(self, webpage_url: str, video_id: str) -> Path:
        self.cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_root = self.cfg.cache_dir.resolve()
        final_mp3 = (cache_root / f"{video_id}.mp3").resolve()
        if not final_mp3.is_relative_to(cache_root):
            raise RuntimeError("Ruta de caché inválida.")

        if final_mp3.exists() and final_mp3.stat().st_size > 0:
            final_mp3.touch()
            return final_mp3

        raw_template = str(cache_root / f"{video_id}.raw.%(ext)s")
        ydl_opts = {
            "format": "bestaudio/best",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "outtmpl": raw_template,
            "overwrites": True,
            "socket_timeout": 15,
            "allowed_extractors": ["youtube"],
        }
        if self.cookies_path is not None:
            ydl_opts["cookiefile"] = str(self.cookies_path)

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(webpage_url, download=True)
            downloaded_path = Path(ydl.prepare_filename(info)).resolve()

        if not downloaded_path.is_relative_to(cache_root) or not downloaded_path.exists():
            matches = list(cache_root.glob(f"{video_id}.raw.*"))
            if not matches:
                raise FileNotFoundError(f"No se pudo descargar el audio para {video_id}")
            downloaded_path = matches[0].resolve()
            if not downloaded_path.is_relative_to(cache_root):
                raise RuntimeError("Ruta de descarga inválida.")

        temp_mp3 = (cache_root / f"{video_id}.tmp.mp3").resolve()
        cmd = [
            self.ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file",
            "-i",
            str(downloaded_path),
            "-vn",
            "-codec:a",
            "libmp3lame",
            "-q:a",
            "2",
            str(temp_mp3),
        ]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
            if proc.returncode != 0 or not temp_mp3.exists():
                raise RuntimeError(f"Error convirtiendo a MP3 con FFmpeg: {proc.stderr.strip()}")
            temp_mp3.replace(final_mp3)
        finally:
            if downloaded_path.exists():
                downloaded_path.unlink(missing_ok=True)
            if temp_mp3.exists():
                temp_mp3.unlink(missing_ok=True)

        self._prune_cache()
        return final_mp3

    def _prune_cache(self) -> None:
        mp3_files = sorted(
            self.cfg.cache_dir.glob("*.mp3"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in mp3_files[self.cfg.max_cache_files :]:
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass

    async def prepare_track(
        self,
        query_or_url: str,
        *,
        requested_by: str,
        trigger_phrase: str = "",
    ) -> Track:
        target = self._normalize_target(query_or_url)
        info = await asyncio.to_thread(self._extract_info_sync, target)

        webpage_url = str(info.get("webpage_url") or "")
        if webpage_url:
            parsed_page = urlparse(webpage_url)
            if parsed_page.scheme != "https" or (parsed_page.hostname or "").lower() not in _ALLOWED_YOUTUBE_HOSTS:
                raise UserFacingError("El resultado obtenido no pertenece a YouTube.")

        video_id = self._sanitize_video_id(str(info.get("id") or ""), webpage_url or target)
        title = str(info.get("title") or query_or_url)[:180]
        duration = int(info.get("duration") or 0)
        is_live = bool(info.get("is_live"))

        if self.cfg.playback_mode == "mp3":
            if is_live:
                raise UserFacingError("No se pueden descargar transmisiones en vivo en modo MP3.")
            if duration > MAX_MP3_DURATION_SECONDS:
                raise UserFacingError("El video supera el límite de 30 minutos para descarga MP3.")

            if len(self._download_locks) > 200:
                self._download_locks.clear()
            lock = self._download_locks.setdefault(video_id, asyncio.Lock())
            async with lock:
                mp3_path = await asyncio.to_thread(
                    self._download_and_convert_mp3_sync,
                    webpage_url,
                    video_id,
                )
            return Track(
                video_id=video_id,
                title=title,
                webpage_url=webpage_url,
                duration=duration,
                requested_by=requested_by,
                mp3_path=mp3_path,
                trigger_phrase=trigger_phrase,
            )

        if not is_live and duration > MAX_STREAM_DURATION_SECONDS:
            raise UserFacingError("El video supera la duración máxima permitida (4 horas).")

        stream_url = str(info.get("url") or "")
        if not stream_url.startswith("https://"):
            raise RuntimeError(f"Stream URL inválida o no HTTPS para {video_id}")

        return Track(
            video_id=video_id,
            title=title,
            webpage_url=webpage_url,
            duration=duration,
            requested_by=requested_by,
            stream_url=stream_url,
            trigger_phrase=trigger_phrase,
        )

    def _audio_ffmpeg_options(self) -> str:
        if self.cfg.normalize_audio:
            target_i = max(-24.0, min(-8.0, float(self.cfg.normalize_target_lufs)))
            return f"-vn -af loudnorm=I={target_i:.1f}:TP=-1.5:LRA=11"
        return "-vn"

    def _build_audio_source(self, track: Track, volume: float) -> discord.PCMVolumeTransformer:
        ffmpeg_opts = self._audio_ffmpeg_options()
        if track.mp3_path is not None:
            raw_source = discord.FFmpegPCMAudio(
                str(track.mp3_path),
                executable=self.ffmpeg_exe,
                before_options="-protocol_whitelist file",
                options=ffmpeg_opts,
            )
        elif track.stream_url is not None:
            raw_source = discord.FFmpegPCMAudio(
                track.stream_url,
                executable=self.ffmpeg_exe,
                before_options=(
                    "-reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5 "
                    "-protocol_whitelist https,tcp,tls,crypto"
                ),
                options=ffmpeg_opts,
            )
        else:
            raise RuntimeError("El track no tiene archivo MP3 ni stream URL.")

        return discord.PCMVolumeTransformer(raw_source, volume=volume)

    def _build_tts_audio_source(self, tts_path: Path, player_volume: float) -> discord.PCMVolumeTransformer:
        raw_source = discord.FFmpegPCMAudio(
            str(tts_path),
            executable=self.ffmpeg_exe,
            before_options="-protocol_whitelist file",
            options="-vn",
        )
        # Keep spoken announcement clearly audible even if music volume is lower
        tts_vol = min(1.25, max(player_volume, 0.85))
        return discord.PCMVolumeTransformer(raw_source, volume=tts_vol)

    async def skip_current(self, vc: discord.VoiceClient) -> bool:
        """Skip current playback (including mid-TTS announcement) and advance queue."""
        player = self.get_player(vc.guild.id)
        async with player.lock:
            if not (vc.is_playing() or vc.is_paused()):
                return False
            player.playback_id += 1
            stop_audio_only(vc)
            return True

    async def stop_all(self, vc: discord.VoiceClient) -> None:
        """Stop playback (including any pending TTS->track transition) and clear queue."""
        player = self.get_player(vc.guild.id)
        async with player.lock:
            player.queue.clear()
            player.current = None
            player.playback_id += 1
            if vc.is_playing() or vc.is_paused():
                stop_audio_only(vc)

    async def enqueue_or_play(
        self,
        vc: discord.VoiceClient,
        track: Track,
        *,
        interrupt: bool = False,
        text_channel: Optional[discord.abc.Messageable] = None,
        announce: bool = True,
    ) -> bool:
        """
        Adds track to guild queue and starts playback immediately if idle.
        Returns True if started immediately, False if queued.
        """
        player = self.get_player(vc.guild.id)
        if text_channel is not None:
            player.text_channel = text_channel

        async with player.lock:
            if vc.is_playing() or vc.is_paused():
                if not interrupt and len(player.queue) >= MAX_QUEUE_SIZE:
                    raise UserFacingError(f"La cola ya alcanzó el máximo de {MAX_QUEUE_SIZE} canciones.")
                if interrupt:
                    player.queue.appendleft(track)
                    player.playback_id += 1
                    stop_audio_only(vc)  # after-callback will pop & start the track at front
                    return True
                player.queue.append(track)
                return False

            player.queue.appendleft(track)
            await self._start_next_locked(vc, player, announce=announce)
            return True

    def _play_track_audio_locked(
        self,
        vc: discord.VoiceClient,
        player: GuildAudioPlayer,
        track: Track,
    ) -> None:
        source = self._build_audio_source(track, player.volume)
        loop = asyncio.get_running_loop()

        def _after_playback(error: Optional[Exception]) -> None:
            if error:
                log.error("Error durante reproducción en guild %s: %s", vc.guild.id, error)
            if not loop.is_closed():
                asyncio.run_coroutine_threadsafe(self._on_track_finished(vc), loop)

        vc.play(source, after=_after_playback)

    async def _start_next_locked(
        self,
        vc: discord.VoiceClient,
        player: GuildAudioPlayer,
        *,
        announce: bool = True,
    ) -> None:
        if not vc.is_connected():
            player.current = None
            return

        if not player.queue:
            player.current = None
            return

        track = player.queue.popleft()
        player.current = track
        player.playback_id += 1
        expected_id = player.playback_id

        if announce and player.text_channel is not None:
            await self.send_now_playing(player.text_channel, track)

        if self.is_tts_enabled(player.guild_id):
            spoken_text = build_announcement_text(track.title)
            tts_path = await self.tts.synthesize_to_file(spoken_text)
            if not vc.is_connected() or player.playback_id != expected_id:
                if tts_path is not None:
                    tts_path.unlink(missing_ok=True)
                return
            if tts_path is not None:
                try:
                    tts_source = self._build_tts_audio_source(tts_path, player.volume)
                    loop = asyncio.get_running_loop()

                    def _after_tts(error: Optional[Exception]) -> None:
                        try:
                            tts_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                        if error:
                            log.warning("Error reproduciendo anuncio TTS en guild %s: %s", vc.guild.id, error)
                        if not loop.is_closed():
                            asyncio.run_coroutine_threadsafe(
                                self._on_tts_finished(vc, track, expected_id),
                                loop,
                            )

                    vc.play(tts_source, after=_after_tts)
                    return
                except Exception as exc:
                    log.warning("Error iniciando audio TTS (%s); reproduciendo canción directamente.", exc)
                    try:
                        tts_path.unlink(missing_ok=True)
                    except OSError:
                        pass

        self._play_track_audio_locked(vc, player, track)

    async def _on_tts_finished(
        self,
        vc: discord.VoiceClient,
        track: Track,
        expected_id: int,
    ) -> None:
        player = self.get_player(vc.guild.id)
        async with player.lock:
            if not vc.is_connected():
                player.current = None
                return
            if vc.is_playing() or vc.is_paused():
                return
            if player.playback_id == expected_id and player.current is track:
                try:
                    self._play_track_audio_locked(vc, player, track)
                except Exception:
                    log.exception("Error iniciando canción tras anuncio TTS en guild %s", vc.guild.id)
                    await self._start_next_locked(vc, player)
            elif player.queue:
                await self._start_next_locked(vc, player)
            else:
                player.current = None

    async def _on_track_finished(self, vc: discord.VoiceClient) -> None:
        player = self.get_player(vc.guild.id)
        async with player.lock:
            if vc.is_connected() and not vc.is_playing() and not vc.is_paused():
                await self._start_next_locked(vc, player)

    def build_now_playing_embed(self, track: Track) -> discord.Embed:
        embed = discord.Embed(
            title="Reproduciendo",
            description=f"**[{track.title}]({track.webpage_url})**",
            color=discord.Color.red(),
        )
        embed.add_field(name="Duración", value=track.duration_formatted, inline=True)
        embed.add_field(name="Pedido por", value=track.requested_by, inline=True)
        if track.trigger_phrase:
            embed.set_footer(text=f"Voz detectada: \"{track.trigger_phrase}\"")
        return embed

    def build_now_playing_text(self, track: Track) -> str:
        lines = [
            f"▶️ **Reproduciendo:** **{track.title}** (`{track.duration_formatted}`)",
            f"Pedido por: **{track.requested_by}**",
        ]
        if track.webpage_url:
            lines.append(f"<{track.webpage_url}>")
        if track.trigger_phrase:
            lines.append(f"🎙️ Voz detectada: `{track.trigger_phrase}`")
        return "\n".join(lines)

    async def send_now_playing(
        self,
        target: discord.abc.Messageable,
        track: Track,
    ) -> None:
        embed = self.build_now_playing_embed(track)
        try:
            await target.send(embed=embed)
        except discord.Forbidden:
            log.warning(
                "Sin permiso 'Insertar enlaces' (Embed Links) en %s; enviando anuncio de reproducción en texto plano.",
                target,
            )
            try:
                await target.send(self.build_now_playing_text(track))
            except Exception:
                log.debug("No se pudo enviar anuncio de reproducción en texto plano.")
        except Exception:
            log.debug("No se pudo enviar embed de reproducción al canal de texto.")
