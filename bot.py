from __future__ import annotations

import asyncio
import logging
from logging.handlers import RotatingFileHandler
import sys
import time
from typing import Dict, Optional

import discord
from discord.ext import commands, voice_recv

from config import BotConfig, TriggerStore, load_config
from counter import PichulaCounterStore, count_pichula_occurrences
from matcher import (
    build_refiner_prompt,
    has_wake_word_with_payload,
    parse_voice_command,
)
from transcriber import BaseTranscriber, HybridTranscriber, create_transcriber
from voice_listener import VoiceTriggerSink, install_opus_payload_filter
from youtube_player import UserFacingError, YouTubeAudioManager, stop_audio_only

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
# Reduce noisy third-party logs while keeping useful diagnostics
logging.getLogger("discord.ext.voice_recv.reader").setLevel(logging.WARNING)
logging.getLogger("discord.ext.voice_recv.opus").setLevel(logging.WARNING)

log = logging.getLogger("discord-voice-bot")


class VoiceYouTubeBot(commands.Bot):
    def __init__(self, cfg: BotConfig):
        intents = discord.Intents.default()
        intents.message_content = True
        intents.voice_states = True
        intents.guilds = True

        super().__init__(
            command_prefix=cfg.command_prefix,
            intents=intents,
            help_command=None,
            allowed_mentions=discord.AllowedMentions(everyone=False, roles=False, users=True),
        )

        self.cfg = cfg
        self.triggers = TriggerStore(cfg.triggers_path)
        self.counter = PichulaCounterStore(cfg.counts_path)
        self.audio = YouTubeAudioManager(cfg)
        self.transcriber: BaseTranscriber = create_transcriber(cfg)

        self.guild_debug_transcripts: Dict[int, bool] = {}
        self.guild_voice_interrupt: Dict[int, bool] = {}
        self._last_voice_trigger_at: Dict[int, float] = {}
        self._stt_semaphores: Dict[int, asyncio.Semaphore] = {}
        self._empty_leave_tasks: Dict[int, asyncio.Task] = {}
        self._startup_done: bool = False

    def _get_stt_semaphore(self, guild_id: int) -> asyncio.Semaphore:
        if guild_id not in self._stt_semaphores:
            self._stt_semaphores[guild_id] = asyncio.Semaphore(2)
        return self._stt_semaphores[guild_id]

    def is_debug_transcripts_enabled(self, guild_id: int) -> bool:
        return self.guild_debug_transcripts.get(guild_id, self.cfg.voice_debug_transcripts)

    def is_voice_interrupt_enabled(self, guild_id: int) -> bool:
        return self.guild_voice_interrupt.get(guild_id, False)

    def _build_invite_url(self) -> str:
        if not self.user:
            return ""
        perms = discord.Permissions(
            view_channel=True,
            send_messages=True,
            embed_links=True,
            read_message_history=True,
            connect=True,
            speak=True,
            use_voice_activation=True,
        )
        return discord.utils.oauth_url(
            self.user.id,
            permissions=perms,
            scopes=("bot", "applications.commands"),
        )

    async def setup_hook(self) -> None:
        self._register_commands()

    async def on_ready(self) -> None:
        log.info("Bot conectado como %s (ID: %s)", self.user, self.user.id if self.user else "?")
        log.info("Motor STT activo: %s | Idioma: %s", self.transcriber.name, self.cfg.stt_language)
        log.info("Palabra clave principal: '%s' | Modo reproducción: %s", self.cfg.wake_word, self.cfg.playback_mode)
        log.info("Triggers cargados (%d): %s", len(self.triggers.all()), list(self.triggers.all().keys()))

        guild_names = [f"{g.name} (ID: {g.id})" for g in self.guilds]
        log.info("Servidores donde está el bot (%d): %s", len(guild_names), guild_names)
        if not self.guilds:
            log.warning(
                "El bot NO está en ningún servidor todavía. Invítalo con este enlace:\n%s",
                self._build_invite_url(),
            )
        else:
            log.info("Enlace de invitación (con todos los permisos): %s", self._build_invite_url())

        if self.cfg.bot_status:
            try:
                await self.change_presence(
                    status=discord.Status.online,
                    activity=discord.CustomActivity(name=self.cfg.bot_status[:128]),
                )
            except Exception as exc:
                log.warning("No se pudo establecer el estado personalizado del bot: %s", exc)

        if not self._startup_done:
            self._startup_done = True

            # Sync bot profile description ("Sobre mí") if configured in .env
            if self.cfg.bot_description:
                try:
                    app = await self.application_info()
                    desired_desc = self.cfg.bot_description[:400]
                    if (app.description or "").strip() != desired_desc:
                        await app.edit(description=desired_desc)
                        log.info("Descripción del perfil del bot actualizada en Discord.")
                except Exception as exc:
                    log.warning("No se pudo actualizar la descripción del bot: %s", exc)

            # Sync slash commands GLOBALLY so Discord displays the 'Comandos' buttons
            # and the '{/}' Supports Commands badge on the bot's profile card.
            try:
                global_synced = await self.tree.sync()
                log.info("Comandos slash globales sincronizados (%d comandos).", len(global_synced))
            except Exception as exc:
                log.warning("No se pudieron sincronizar comandos slash globales: %s", exc)

            # Clear any legacy per-guild command copies to prevent duplicate slash commands
            for guild in self.guilds:
                try:
                    self.tree.clear_commands(guild=guild)
                    await self.tree.sync(guild=guild)
                except Exception:
                    pass

            # Pre-load local Whisper model in background so the first voice command is fast
            asyncio.create_task(self._warmup_transcriber())

    async def on_guild_join(self, guild: discord.Guild) -> None:
        log.info("Bot agregado al servidor: %s (ID: %s)", guild.name, guild.id)

    def _format_count_message(
        self,
        guild_id: int,
        user_id: int,
        mention: str,
        *,
        is_self: bool = True,
        prefix_mention: bool = False,
    ) -> str:
        total = self.counter.get_count(guild_id, user_id)
        if is_self:
            lead = f"{mention} — " if prefix_mention else ""
            msg = f"{lead}Dijiste {total} veces pichula"
        else:
            msg = f"{mention} dijo {total} veces pichula"
        if total > 100:
            msg += f"\n{mention} parece que te encanta mucho la pichula"
        return msg

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return
        if message.guild is not None:
            hits = count_pichula_occurrences(message.content)
            if hits > 0:
                update = self.counter.add(
                    message.guild.id,
                    message.author.id,
                    hits,
                    display_name=message.author.display_name,
                )
                if update.crossed_over_100:
                    try:
                        await message.channel.send(
                            f"{message.author.mention} parece que te encanta mucho la pichula"
                        )
                    except Exception:
                        pass

            # Natural text phrase: "el pichula, dame la cuenta" (works without prefix!)
            if not message.content.startswith(self.cfg.command_prefix):
                parsed = parse_voice_command(
                    message.content,
                    wake_word=self.cfg.wake_word,
                    triggers={},
                )
                if parsed is not None and parsed.action == "count":
                    try:
                        reply = self._format_count_message(
                            message.guild.id,
                            message.author.id,
                            message.author.mention,
                            is_self=True,
                        )
                        await message.channel.send(reply)
                    except Exception:
                        pass
                    return
        if message.content.startswith(self.cfg.command_prefix):
            location = f"{message.guild.name} / #{message.channel}" if message.guild else "DM"
            log.info("[Comando recibido] %s | %s: %s", location, message.author, message.content)
        await self.process_commands(message)

    async def on_command_error(self, ctx: commands.Context, error: commands.CommandError) -> None:
        orig = getattr(error, "original", error)
        if isinstance(error, commands.CommandNotFound):
            return
        if isinstance(error, commands.MissingRequiredArgument):
            await ctx.send(f"❌ Te faltó un argumento (`{error.param.name}`). Usa `{self.cfg.command_prefix}ayuda`.")
            return
        if isinstance(error, commands.MissingPermissions):
            await ctx.send("❌ Necesitas permiso de **Administrar servidor** para usar ese comando.")
            return
        if isinstance(error, commands.CommandOnCooldown):
            await ctx.send(f"⏳ Espera **{error.retry_after:.1f}s** antes de volver a usar este comando.")
            return
        if isinstance(orig, UserFacingError):
            await ctx.send(f"❌ {orig}")
            return
        if isinstance(orig, discord.Forbidden):
            log.error("Sin permisos en '%s' / #%s: %s", ctx.guild, ctx.channel, orig)
            try:
                await ctx.send(
                    "❌ Me faltan permisos en este canal o canal de voz "
                    "(necesito `Ver canal`, `Enviar mensajes`, `Insertar enlaces`, `Conectar` y `Hablar`)."
                )
            except Exception:
                pass
            return

        log.exception("Error ejecutando comando '%s': %s", ctx.command, orig)
        try:
            await ctx.send("❌ Ocurrió un error interno ejecutando el comando. Revisa la consola del bot.")
        except Exception:
            pass

    async def _warmup_transcriber(self) -> None:
        try:
            await self.transcriber.warmup()
        except Exception:
            log.exception("Error precargando el motor de reconocimiento de voz")

    def _count_human_members(self, vc: discord.VoiceClient) -> int:
        """Count non-bot users in the bot's voice channel even without intents.members."""
        channel = vc.channel
        if channel is None:
            return 0
        bot_id = self.user.id if self.user else None
        voice_states = getattr(channel, "voice_states", None)
        if isinstance(voice_states, dict):
            count = 0
            for user_id in voice_states.keys():
                if bot_id is not None and user_id == bot_id:
                    continue
                member = vc.guild.get_member(user_id)
                if member is not None and getattr(member, "bot", False):
                    continue
                count += 1
            return count
        return sum(1 for m in getattr(channel, "members", []) if not getattr(m, "bot", False))

    def _cancel_empty_leave_timer(self, guild_id: int) -> None:
        task = self._empty_leave_tasks.pop(guild_id, None)
        if task is not None and not task.done():
            task.cancel()

    def _update_empty_channel_timer(self, guild: discord.Guild) -> None:
        if self.cfg.auto_leave_empty_seconds <= 0:
            self._cancel_empty_leave_timer(guild.id)
            return

        vc = guild.voice_client
        if vc is None or not vc.is_connected() or vc.channel is None:
            self._cancel_empty_leave_timer(guild.id)
            return

        humans = self._count_human_members(vc)
        if humans == 0:
            existing = self._empty_leave_tasks.get(guild.id)
            if existing is None or existing.done():
                log.info(
                    "Canal '%s' vacío en guild %s; desconectando en %ds si no entra nadie.",
                    vc.channel.name,
                    guild.id,
                    self.cfg.auto_leave_empty_seconds,
                )
                self._empty_leave_tasks[guild.id] = asyncio.create_task(
                    self._auto_leave_after_delay(guild.id)
                )
        else:
            existing = self._empty_leave_tasks.get(guild.id)
            if existing is not None and not existing.done():
                log.info("Actividad detectada en '%s'; temporizador de auto-desconexión cancelado.", vc.channel.name)
            self._cancel_empty_leave_timer(guild.id)

    async def _auto_leave_after_delay(self, guild_id: int) -> None:
        try:
            await asyncio.sleep(self.cfg.auto_leave_empty_seconds)
        except asyncio.CancelledError:
            return

        try:
            guild = self.get_guild(guild_id)
            if guild is None:
                return
            vc = guild.voice_client
            if vc is None or not vc.is_connected() or vc.channel is None:
                return
            if self._count_human_members(vc) > 0:
                return

            player = self.audio.get_player(guild_id)
            await self.audio.stop_all(vc)

            if hasattr(vc, "is_listening") and vc.is_listening():
                vc.stop_listening()  # type: ignore[attr-defined]

            channel_name = vc.channel.name
            await vc.disconnect()
            log.info(
                "Desconectado automáticamente de '%s' en guild %s tras %ds vacío.",
                channel_name,
                guild_id,
                self.cfg.auto_leave_empty_seconds,
            )

            if player.text_channel is not None:
                try:
                    await player.text_channel.send(
                        "👋 Chao giles qliaos, ni ahí con estar solo en el canal a lo arturo albornoz 💀"
                    )
                except Exception:
                    pass
        finally:
            self._empty_leave_tasks.pop(guild_id, None)

    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        if before.channel == after.channel:
            return
        self._update_empty_channel_timer(member.guild)

    async def close(self) -> None:
        for guild_id in list(self._empty_leave_tasks.keys()):
            self._cancel_empty_leave_timer(guild_id)
        for vc in list(self.voice_clients):
            try:
                if isinstance(vc, voice_recv.VoiceRecvClient) and vc.is_listening():
                    vc.stop_listening()
                await vc.disconnect(force=True)
            except Exception:
                pass
        await self.transcriber.close()
        await super().close()

    def _start_listening(self, vc: voice_recv.VoiceRecvClient) -> None:
        if vc.is_listening():
            return

        guild_id = vc.guild.id
        loop = asyncio.get_running_loop()

        async def _on_utterance(
            user: Optional[discord.abc.User],
            user_id: Optional[int],
            wav_bytes: bytes,
        ) -> None:
            await self._handle_voice_utterance(guild_id, user, user_id, wav_bytes)

        sink = VoiceTriggerSink(
            loop=loop,
            on_utterance=_on_utterance,
            rms_threshold=self.cfg.vad_rms_threshold,
            silence_seconds=self.cfg.vad_silence_seconds,
            min_speech_seconds=self.cfg.vad_min_speech_seconds,
            max_speech_seconds=self.cfg.vad_max_speech_seconds,
            save_debug_clips=self.cfg.save_debug_clips,
            debug_clips_dir=self.cfg.debug_clips_dir,
        )
        vc.listen(sink)
        install_opus_payload_filter(vc)

        # Send a few silent Opus frames so Discord's voice server starts forwarding
        # incoming RTP packets immediately (even before the bot plays audio).
        try:
            for _ in range(5):
                vc.send_audio_packet(b"\xf8\xff\xfe", encode=False)
        except Exception:
            log.debug("No se pudieron enviar frames de silencio iniciales", exc_info=True)

        dave_ver = getattr(getattr(vc, "_connection", None), "dave_protocol_version", "?")
        log.info(
            "Escucha de voz iniciada en guild %s (%s) | DAVE=%s | RMS>=%d",
            guild_id,
            vc.channel,
            dave_ver,
            self.cfg.vad_rms_threshold,
        )

    async def _resolve_voice_speaker(
        self,
        guild_id: int,
        user: Optional[discord.abc.User],
        user_id: Optional[int],
    ) -> tuple[Optional[int], str, str]:
        """Return (resolved_user_id, display_name, mention_str)."""
        if user is not None:
            return user.id, getattr(user, "display_name", str(user)), user.mention

        if user_id is None:
            return None, "Desconocido", "Desconocido"

        guild = self.get_guild(guild_id)
        member = guild.get_member(user_id) if guild else None
        if member is not None:
            return member.id, member.display_name, member.mention

        cached_user = self.get_user(user_id)
        if cached_user is not None:
            return cached_user.id, cached_user.display_name, cached_user.mention

        try:
            fetched = await self.fetch_user(user_id)
            return fetched.id, fetched.display_name, fetched.mention
        except Exception:
            return user_id, f"Usuario {user_id}", f"<@{user_id}>"

    async def _handle_voice_utterance(
        self,
        guild_id: int,
        user: Optional[discord.abc.User],
        user_id: Optional[int],
        wav_bytes: bytes,
    ) -> None:
        resolved_id, display_name, mention = await self._resolve_voice_speaker(guild_id, user, user_id)

        queued_at = time.monotonic()
        sem = self._get_stt_semaphore(guild_id)
        async with sem:
            if (time.monotonic() - queued_at) > 6.0:
                log.debug("Descartando audio atrasado (>6s en cola) de %s", display_name)
                return
            # Run Stage-1 transcription WITHOUT an initial_prompt so Whisper does not
            # hallucinate the wake word into background audio, TikToks, or mumbled speech.
            try:
                transcript = await self.transcriber.transcribe(wav_bytes, prompt="")
            except Exception as exc:
                log.error("Error transcribiendo voz de %s: %s", display_name, exc)
                return

        if not transcript:
            return

        # Hybrid mode: local Whisper heard "El pichula pone ..." or an unrecognized
        # direct wake-word phrase -> send ONLY this clip to Groq whisper-large-v3-turbo
        # for accurate Spanish/English command and song title transcription.
        triggers = self.triggers.all()
        if isinstance(self.transcriber, HybridTranscriber) and has_wake_word_with_payload(
            transcript,
            wake_word=self.cfg.wake_word,
            triggers=triggers,
        ):
            refiner_prompt = build_refiner_prompt(self.cfg.wake_word)
            refined = await self.transcriber.refine(wav_bytes, prompt=refiner_prompt)
            if refined:
                local_cmd = parse_voice_command(transcript, wake_word=self.cfg.wake_word, triggers=triggers)
                refined_cmd = parse_voice_command(refined, wake_word=self.cfg.wake_word, triggers=triggers)
                if refined_cmd is not None or local_cmd is None:
                    log.info(
                        "[Voz refinada | %s] %s: %r -> %r",
                        guild_id,
                        display_name,
                        transcript,
                        refined,
                    )
                    transcript = refined
                else:
                    # Keep the local command ONLY if Groq merely dropped the leading
                    # wake word while still hearing a valid command (e.g. "pone Linkin Park").
                    # If Groq heard completely unrelated speech (e.g. "¡Hasta la próxima!"),
                    # trust Groq and cancel the local hallucination.
                    prefixed_refined_cmd = parse_voice_command(
                        f"{self.cfg.wake_word} {refined}",
                        wake_word=self.cfg.wake_word,
                        triggers=triggers,
                    )
                    if prefixed_refined_cmd is not None:
                        log.info(
                            "[Voz refinada descartada | %s] %s: %r (manteniendo local %r)",
                            guild_id,
                            display_name,
                            refined,
                            transcript,
                        )
                    else:
                        log.info(
                            "[Voz refinada canceló falso positivo | %s] %s: %r -> %r",
                            guild_id,
                            display_name,
                            transcript,
                            refined,
                        )
                        transcript = refined

        log.info("[Voz | %s] %s: %s", guild_id, display_name, transcript)

        player = self.audio.get_player(guild_id)
        if self.is_debug_transcripts_enabled(guild_id) and player.text_channel is not None:
            try:
                await player.text_channel.send(f"🎙️ **{display_name}**: `{transcript}`")
            except Exception:
                pass

        # Count "pichula" spoken in voice BEFORE executing so "el pichula, dame la cuenta"
        # reflects the up-to-date total immediately.
        hits = count_pichula_occurrences(transcript) if resolved_id is not None else 0
        crossed_100 = False
        if resolved_id is not None and hits > 0:
            update = self.counter.add(
                guild_id,
                resolved_id,
                hits,
                display_name=display_name,
            )
            crossed_100 = update.crossed_over_100

        matched = await self._execute_voice_transcript(
            guild_id,
            display_name,
            transcript,
            speaker_id=resolved_id,
            speaker_mention=mention,
        )

        # If Whisper matched the wake word via fuzzy spelling without literal "pichula"
        if resolved_id is not None and hits == 0 and matched and "pichula" in self.cfg.wake_word.lower():
            update = self.counter.add(
                guild_id,
                resolved_id,
                1,
                display_name=display_name,
            )
            crossed_100 = update.crossed_over_100

        if crossed_100 and player.text_channel is not None:
            try:
                await player.text_channel.send(
                    f"{mention} parece que te encanta mucho la pichula"
                )
            except Exception:
                pass

    async def _execute_voice_transcript(
        self,
        guild_id: int,
        speaker_name: str,
        transcript: str,
        *,
        speaker_id: Optional[int] = None,
        speaker_mention: str = "",
        bypass_cooldown: bool = False,
    ) -> bool:
        cmd = parse_voice_command(
            transcript,
            wake_word=self.cfg.wake_word,
            triggers=self.triggers.all(),
        )
        if cmd is None:
            return False

        now = time.monotonic()
        last = self._last_voice_trigger_at.get(guild_id, 0.0)
        cooldown = (
            min(1.0, self.cfg.voice_cooldown_seconds)
            if cmd.action in {"stop", "skip", "pause", "resume"}
            else self.cfg.voice_cooldown_seconds
        )
        if not bypass_cooldown and (now - last) < cooldown:
            log.info("Cooldown de voz activo en guild %s (%.1fs), ignorando '%s'", guild_id, cooldown, transcript)
            return False
        self._last_voice_trigger_at[guild_id] = now

        guild = self.get_guild(guild_id)
        if guild is None or guild.voice_client is None or not guild.voice_client.is_connected():
            return False

        vc = guild.voice_client
        player = self.audio.get_player(guild_id)
        channel = player.text_channel

        log.info(
            "Comando de voz detectado [%s] por %s -> action=%s query=%r",
            cmd.matched_keyword,
            speaker_name,
            cmd.action,
            cmd.query,
        )

        if cmd.action == "count":
            if channel and speaker_id is not None:
                mention_str = speaker_mention or f"<@{speaker_id}>"
                msg = self._format_count_message(
                    guild_id,
                    speaker_id,
                    mention_str,
                    is_self=True,
                    prefix_mention=True,
                )
                await channel.send(msg)
            return True

        if cmd.action == "stop":
            await self.audio.stop_all(vc)
            if channel:
                await channel.send(f"⏹️ Detenido por voz (**{speaker_name}**: `{transcript}`).")
            return True

        if cmd.action == "skip":
            if await self.audio.skip_current(vc):
                if channel:
                    await channel.send(f"⏭️ Saltado por voz (**{speaker_name}**).")
            else:
                log.info("Comando skip por voz de %s ignorado: no hay nada reproduciéndose.", speaker_name)
            return True

        if cmd.action == "pause":
            if vc.is_playing():
                vc.pause()
                if channel:
                    await channel.send(f"⏸️ Pausado por voz (**{speaker_name}**).")
            return True

        if cmd.action == "resume":
            if vc.is_paused():
                vc.resume()
                if channel:
                    await channel.send(f"▶️ Reanudado por voz (**{speaker_name}**).")
            return True

        if cmd.action == "play" and cmd.query:
            try:
                track = await self.audio.prepare_track(
                    cmd.query,
                    requested_by=f"{speaker_name} (voz)",
                    trigger_phrase=transcript,
                )
                started = await self.audio.enqueue_or_play(
                    vc,
                    track,
                    interrupt=self.is_voice_interrupt_enabled(guild_id),
                    text_channel=channel,
                )
                if not started and channel:
                    pos = len(player.queue)
                    await channel.send(
                        f"🎵 En cola (#{pos}): **{track.title}** (`{track.duration_formatted}`)"
                    )
            except UserFacingError as exc:
                if channel:
                    await channel.send(f"❌ {exc}")
            except Exception:
                log.exception("Error preparando track desde voz")
                if channel:
                    await channel.send("❌ No pude reproducir ese video en este momento.")
            return True

        return False

    async def _ensure_voice(self, ctx: commands.Context) -> voice_recv.VoiceRecvClient | None:
        if not ctx.guild:
            await ctx.send("❌ Este comando solo funciona dentro de un servidor.")
            return None

        author_voice = getattr(ctx.author, "voice", None)
        if not author_voice or not author_voice.channel:
            await ctx.send("❌ Primero entra a un canal de voz.")
            return None

        target_channel = author_voice.channel
        vc = ctx.guild.voice_client

        if vc is None:
            vc = await target_channel.connect(
                cls=voice_recv.VoiceRecvClient,
                self_deaf=False,
                self_mute=False,
            )
        elif vc.channel != target_channel:
            await vc.move_to(target_channel)

        if not isinstance(vc, voice_recv.VoiceRecvClient):
            await vc.disconnect(force=True)
            vc = await target_channel.connect(
                cls=voice_recv.VoiceRecvClient,
                self_deaf=False,
                self_mute=False,
            )

        player = self.audio.get_player(ctx.guild.id)
        player.text_channel = ctx.channel
        self._update_empty_channel_timer(ctx.guild)
        return vc

    async def _require_same_voice_channel(self, ctx: commands.Context) -> discord.VoiceClient | None:
        """Prevent users outside the bot's voice channel from disrupting playback."""
        if not ctx.guild or not ctx.guild.voice_client:
            await ctx.send("No estoy conectado a ningún canal de voz.")
            return None

        vc = ctx.guild.voice_client
        perms = getattr(ctx.author, "guild_permissions", None)
        is_mod = bool(perms and (perms.manage_channels or perms.administrator))
        author_voice = getattr(ctx.author, "voice", None)
        same_channel = bool(author_voice and author_voice.channel and author_voice.channel.id == vc.channel.id)

        if not same_channel and not is_mod:
            await ctx.send("❌ Debes estar en el mismo canal de voz que el bot para usar este comando.")
            return None
        return vc

    async def _send_embed_or_text(
        self,
        target: commands.Context | discord.abc.Messageable,
        embed: discord.Embed,
        fallback_text: str,
    ) -> None:
        """Send an embed, falling back cleanly to plain text if Embed Links is disabled."""
        try:
            await target.send(embed=embed)
        except discord.Forbidden:
            log.warning("Sin permiso 'Insertar enlaces' (Embed Links); enviando respuesta en texto plano.")
            await target.send(fallback_text)

    def _register_commands(self) -> None:
        @self.hybrid_command(name="join", aliases=["entrar", "conectar"])
        async def join_cmd(ctx: commands.Context):
            """Conecta el bot a tu canal de voz y activa la escucha por palabra clave."""
            await ctx.defer()
            vc = await self._ensure_voice(ctx)
            if vc is None:
                return

            self._start_listening(vc)
            examples = (
                f"• Di **`{self.cfg.wake_word}, pone <canción o video>`** (también `pon`, `poneme`, `reproduce`)\n"
                f"• Di **`{self.cfg.wake_word}, reproduce esta canción <nombre>`**\n"
                f"• Di **`{self.cfg.wake_word} skipea`** / **`para`** / **`salta`** / **`pausa`** / **`sigue`**\n"
                f"• Di **`{self.cfg.wake_word} count`** / **`dame la cuenta`** para ver cuántas veces dijiste pichula"
            )
            embed = discord.Embed(
                title="🎙️ Bot conectado y escuchando",
                description=f"Conectado a **{vc.channel.name}**",
                color=discord.Color.green(),
            )
            embed.add_field(name="Palabra clave", value=f"`{self.cfg.wake_word}`", inline=True)
            embed.add_field(name="Motor de voz (STT)", value=f"`{self.transcriber.name}`", inline=True)
            embed.add_field(name="Ejemplos por voz", value=examples, inline=False)
            fallback = (
                f"🎙️ **Bot conectado y escuchando** en **{vc.channel.name}**\n"
                f"Palabra clave: `{self.cfg.wake_word}` | Motor STT: `{self.transcriber.name}`\n"
                f"{examples}"
            )
            await self._send_embed_or_text(ctx, embed, fallback)

        @self.hybrid_command(name="leave", aliases=["salir", "desconectar"])
        async def leave_cmd(ctx: commands.Context):
            """Desconecta el bot del canal de voz."""
            vc = await self._require_same_voice_channel(ctx)
            if vc is None:
                return

            self._cancel_empty_leave_timer(ctx.guild.id)
            await self.audio.stop_all(vc)
            if isinstance(vc, voice_recv.VoiceRecvClient) and vc.is_listening():
                vc.stop_listening()
            await vc.disconnect()
            await ctx.send("👋 Desconectado del canal de voz.")

        @self.hybrid_command(name="listen", aliases=["escuchar"])
        async def listen_cmd(ctx: commands.Context):
            """Activa la detección de voz en el canal actual."""
            await ctx.defer()
            vc = await self._ensure_voice(ctx)
            if vc is None:
                return
            self._start_listening(vc)
            await ctx.send(f"🎙️ Escucha de voz activada. Palabra clave: **`{self.cfg.wake_word}`**.")

        @self.hybrid_command(name="stoplisten", aliases=["dejar_escuchar"])
        async def stoplisten_cmd(ctx: commands.Context):
            """Desactiva la detección de voz sin salir del canal."""
            vc = await self._require_same_voice_channel(ctx)
            if vc is None:
                return
            if isinstance(vc, voice_recv.VoiceRecvClient) and vc.is_listening():
                vc.stop_listening()
                await ctx.send("🔇 Escucha de voz desactivada.")
            else:
                await ctx.send("La escucha de voz ya estaba desactivada.")

        @self.hybrid_command(
            name="play",
            aliases=["p", "reproducir", "pon", "pone", "poneme", "musica", "m", "yt", "youtube", "pichula"],
        )
        @discord.app_commands.describe(query="Nombre de la canción o enlace de YouTube")
        @commands.cooldown(1, 3.0, commands.BucketType.user)
        async def play_cmd(ctx: commands.Context, *, query: str):
            """Reproduce una URL o búsqueda de YouTube."""
            if ctx.interaction is not None:
                await ctx.defer()
            vc = await self._ensure_voice(ctx)
            if vc is None:
                return

            self._start_listening(vc)
            try:
                track = await self.audio.prepare_track(
                    query,
                    requested_by=ctx.author.display_name,
                )
                is_slash = ctx.interaction is not None
                started = await self.audio.enqueue_or_play(
                    vc,
                    track,
                    interrupt=False,
                    text_channel=ctx.channel,
                    announce=not is_slash,
                )
                if started:
                    if is_slash:
                        await self._send_embed_or_text(
                            ctx,
                            self.audio.build_now_playing_embed(track),
                            self.audio.build_now_playing_text(track),
                        )
                else:
                    player = self.audio.get_player(ctx.guild.id)
                    await ctx.send(
                        f"🎵 Añadido a la cola (#{len(player.queue)}): **{track.title}** (`{track.duration_formatted}`)"
                    )
            except UserFacingError as exc:
                await ctx.send(f"❌ {exc}")
            except Exception:
                log.exception("Error en comando !play")
                await ctx.send("❌ No se pudo reproducir ese video. Verifica el enlace o intenta otra búsqueda.")

        @self.hybrid_command(name="skip", aliases=["salta", "siguiente", "skipea"])
        async def skip_cmd(ctx: commands.Context):
            """Salta la canción actual."""
            vc = await self._require_same_voice_channel(ctx)
            if vc is None:
                return
            if await self.audio.skip_current(vc):
                await ctx.send("⏭️ Canción saltada.")
            else:
                await ctx.send("No hay nada reproduciéndose ahora.")

        @self.hybrid_command(name="stop", aliases=["para", "detener"])
        async def stop_cmd(ctx: commands.Context):
            """Detiene la reproducción y limpia la cola."""
            vc = await self._require_same_voice_channel(ctx)
            if vc is None or not ctx.guild:
                return
            await self.audio.stop_all(vc)
            await ctx.send("⏹️ Reproducción detenida y cola limpiada.")

        @self.hybrid_command(name="pause", aliases=["pausa"])
        async def pause_cmd(ctx: commands.Context):
            """Pausa la reproducción actual."""
            vc = await self._require_same_voice_channel(ctx)
            if vc is None:
                return
            if vc.is_playing():
                vc.pause()
                await ctx.send("⏸️ Pausado.")
            else:
                await ctx.send("No hay audio reproduciéndose.")

        @self.hybrid_command(name="resume", aliases=["sigue", "reanudar"])
        async def resume_cmd(ctx: commands.Context):
            """Reanuda la reproducción pausada."""
            vc = await self._require_same_voice_channel(ctx)
            if vc is None:
                return
            if vc.is_paused():
                vc.resume()
                await ctx.send("▶️ Reanudado.")
            else:
                await ctx.send("El audio no está pausado.")

        @self.hybrid_command(name="volume", aliases=["vol", "volumen"])
        @discord.app_commands.describe(percent="Volumen de 0 a 150 (por defecto 60)")
        async def volume_cmd(ctx: commands.Context, percent: int):
            """Ajusta el volumen de 0 a 100 (hasta 150 si quieres boost)."""
            vc = await self._require_same_voice_channel(ctx)
            if vc is None or not ctx.guild:
                return
            clamped = max(0, min(150, percent))
            vol = clamped / 100.0
            player = self.audio.get_player(ctx.guild.id)
            player.volume = vol
            if isinstance(vc.source, discord.PCMVolumeTransformer):
                vc.source.volume = vol
            await ctx.send(f"🔊 Volumen ajustado a **{clamped}%**.")

        @self.hybrid_command(name="queue", aliases=["cola"])
        async def queue_cmd(ctx: commands.Context):
            """Muestra la canción actual y la cola de reproducción."""
            if not ctx.guild:
                return
            player = self.audio.get_player(ctx.guild.id)
            if not player.current and not player.queue:
                await ctx.send("La cola está vacía.")
                return

            lines = []
            plain_lines = []
            if player.current:
                lines.append(
                    f"**Ahora:** [{player.current.title}]({player.current.webpage_url}) "
                    f"(`{player.current.duration_formatted}`)"
                )
                plain_lines.append(
                    f"**Ahora:** **{player.current.title}** (`{player.current.duration_formatted}`)"
                )
            for idx, item in enumerate(list(player.queue)[:10], start=1):
                lines.append(f"`{idx}.` [{item.title}]({item.webpage_url}) (`{item.duration_formatted}`)")
                plain_lines.append(f"`{idx}.` {item.title} (`{item.duration_formatted}`)")

            if len(player.queue) > 10:
                extra = f"... y {len(player.queue) - 10} más."
                lines.append(extra)
                plain_lines.append(extra)

            embed = discord.Embed(
                title="🎶 Cola de reproducción",
                description="\n".join(lines),
                color=discord.Color.blurple(),
            )
            await self._send_embed_or_text(
                ctx,
                embed,
                "🎶 **Cola de reproducción**\n" + "\n".join(plain_lines),
            )

        @self.hybrid_command(name="triggers", aliases=["palabras"])
        async def triggers_cmd(ctx: commands.Context):
            """Lista todas las palabras clave guardadas en triggers.json."""
            self.triggers.reload()
            items = self.triggers.all()
            if not items:
                await ctx.send("No hay atajos fijos configurados. Puedes hablar directamente diciendo 'El pichula, reproduce ...'.")
                return

            lines = [f"• **`{k}`** → `{v.query}`" for k, v in items.items()]
            embed = discord.Embed(
                title="🗣️ Palabras clave por voz",
                description="\n".join(lines),
                color=discord.Color.gold(),
            )
            embed.set_footer(text=f"Palabra clave principal: '{self.cfg.wake_word}' | Edita con !addtrigger / !deltrigger")
            await self._send_embed_or_text(
                ctx,
                embed,
                "🗣️ **Palabras clave por voz**\n" + "\n".join(lines),
            )

        @self.command(name="addtrigger")
        @commands.has_permissions(manage_guild=True)
        async def addtrigger_cmd(ctx: commands.Context, *, payload: str):
            """Agrega o edita una palabra clave: !addtrigger el pichula | https://youtu.be/..."""
            if "|" not in payload:
                await ctx.send(
                    "Uso correcto: `!addtrigger <palabra clave> | <URL de YouTube o búsqueda>`\n"
                    "Ejemplo: `!addtrigger el pichula | https://www.youtube.com/watch?v=...`"
                )
                return

            keyword, query = (part.strip() for part in payload.split("|", 1))
            if not keyword or not query:
                await ctx.send("❌ Debes indicar tanto la palabra clave como la URL o búsqueda.")
                return
            if len(keyword) > 60:
                await ctx.send("❌ La palabra clave es demasiado larga (máximo 60 caracteres).")
                return
            if len(self.triggers.all()) >= 50 and self.triggers.get(keyword) is None:
                await ctx.send("❌ Límite alcanzado (máximo 50 triggers guardados).")
                return

            # Validate target against YouTube whitelist before saving
            self.audio._normalize_target(query)
            entry = self.triggers.set_trigger(keyword, query)
            await ctx.send(f"✅ Trigger guardado: **`{entry.keyword}`** → `{entry.query}`")

        @self.command(name="deltrigger")
        @commands.has_permissions(manage_guild=True)
        async def deltrigger_cmd(ctx: commands.Context, *, keyword: str):
            """Elimina una palabra clave de triggers.json."""
            if self.triggers.delete_trigger(keyword):
                await ctx.send(f"🗑️ Trigger **`{keyword.strip().lower()}`** eliminado.")
            else:
                await ctx.send(f"No encontré el trigger `{keyword}`.")

        @self.hybrid_command(name="voicedebug")
        @commands.has_permissions(manage_guild=True)
        async def voicedebug_cmd(ctx: commands.Context):
            """Activa/desactiva mostrar en el chat todo lo que el bot transcribe por voz."""
            if not ctx.guild:
                return
            current = self.is_debug_transcripts_enabled(ctx.guild.id)
            self.guild_debug_transcripts[ctx.guild.id] = not current
            state = "ACTIVADO" if not current else "DESACTIVADO"
            await ctx.send(f"🛠️ Modo debug de transcripciones por voz: **{state}**.")

        @self.hybrid_command(name="voiceinterrupt")
        @commands.has_permissions(manage_guild=True)
        async def voiceinterrupt_cmd(ctx: commands.Context):
            """Alterna si un comando de voz interrumpe la canción actual o la pone en cola."""
            if not ctx.guild:
                return
            current = self.is_voice_interrupt_enabled(ctx.guild.id)
            self.guild_voice_interrupt[ctx.guild.id] = not current
            mode = "INTERRUMPIR inmediatamente" if not current else "AÑADIR A LA COLA"
            await ctx.send(f"🔀 Cuando hables por voz, el bot ahora va a: **{mode}**.")

        @self.hybrid_command(name="voicetts", aliases=["tts"])
        @commands.has_permissions(manage_guild=True)
        async def voicetts_cmd(ctx: commands.Context):
            """Activa o desactiva la voz que anuncia 'Se está reproduciendo ...'."""
            if not ctx.guild:
                return
            new_state = not self.audio.is_tts_enabled(ctx.guild.id)
            self.audio.set_tts_enabled(ctx.guild.id, new_state)
            state = "ACTIVADO" if new_state else "DESACTIVADO"
            await ctx.send(f"🗣️ Anuncio por voz antes de cada canción: **{state}**.")

        @self.hybrid_command(name="testvoice")
        @discord.app_commands.describe(frase="Frase de prueba, ej: El pichula pon Linkin Park")
        @commands.cooldown(1, 3.0, commands.BucketType.user)
        async def testvoice_cmd(ctx: commands.Context, *, frase: str):
            """Simula una frase hablada para probar la detección sin micrófono."""
            await ctx.defer()
            vc = await self._ensure_voice(ctx)
            if vc is None:
                return
            matched = await self._execute_voice_transcript(
                ctx.guild.id,
                ctx.author.display_name,
                frase,
                speaker_id=ctx.author.id,
                speaker_mention=ctx.author.mention,
                bypass_cooldown=True,
            )
            if not matched:
                await ctx.send(
                    f"ℹ️ La frase `{frase}` no coincide con la palabra clave `{self.cfg.wake_word}` "
                    "ni con ningún trigger de `triggers.json`."
                )
            else:
                await ctx.send(f"✅ Frase simulada: `{frase}`")

        @self.hybrid_command(name="count", aliases=["contador", "contar", "cuenta"])
        @discord.app_commands.describe(usuario="Usuario a consultar (déjalo vacío para ver el tuyo)")
        async def count_cmd(ctx: commands.Context, usuario: Optional[discord.Member] = None):
            """Muestra cuántas veces dijiste 'pichula' (por texto o por voz)."""
            if not ctx.guild:
                await ctx.send("❌ Este comando solo funciona dentro de un servidor.")
                return

            target = usuario or ctx.author
            msg = self._format_count_message(
                ctx.guild.id,
                target.id,
                target.mention,
                is_self=(target.id == ctx.author.id),
            )
            await ctx.send(msg)

        @self.hybrid_command(name="ayuda", aliases=["help", "helpbot"])
        async def ayuda_cmd(ctx: commands.Context):
            """Muestra la guía de comandos por voz y por texto."""
            p = self.cfg.command_prefix
            voice_help = (
                f"• **`{self.cfg.wake_word}, pone <canción o video>`** (también `pon`, `poneme`, `ponete`, `reproduce`)\n"
                f"• **`{self.cfg.wake_word}, reproduce esta canción <nombre>`** → Busca y reproduce desde YouTube\n"
                f"• **`{self.cfg.wake_word} skipea`** / **`para`** / **`salta`** / **`pausa`** / **`sigue`** → Controla el audio\n"
                f"• **`{self.cfg.wake_word} count`** / **`dame la cuenta`** → Muestra cuántas veces dijiste pichula"
            )
            text_help = (
                f"`{p}join` — Conecta y activa escucha por voz\n"
                f"`{p}leave` — Desconecta el bot\n"
                f"`{p}play <url o búsqueda>` (o `{p}pone`, `{p}pon`, `{p}musica`, `{p}p`) — Pone música de YouTube\n"
                f"`{p}skip` / `{p}stop` / `{p}pause` / `{p}resume` / `{p}queue`\n"
                f"`{p}volume <0-100>` — Ajusta el volumen\n"
                f"`{p}count [@usuario]` — Muestra cuántas veces dijiste pichula\n"
                f"`{p}listen` / `{p}stoplisten` — Activar/pausar micrófono del bot\n"
                f"`{p}voicedebug` — Ver en el chat todo lo que escucha el bot\n"
                f"`{p}voiceinterrupt` — Elegir si la voz interrumpe o encola\n"
                f"`{p}voicetts` — Activar/desactivar anuncio por voz ('Se está reproduciendo...')\n"
                f"`{p}testvoice <frase>` — Probar el reconocimiento sin micrófono"
            )
            embed = discord.Embed(
                title="🎧 Bot de Discord — Música + Control por Voz",
                color=discord.Color.blue(),
            )
            embed.add_field(name="🎤 Comandos de Voz (hablando en el canal)", value=voice_help, inline=False)
            embed.add_field(name="⌨️ Comandos de Texto (también funcionan con `/`)", value=text_help, inline=False)
            await self._send_embed_or_text(
                ctx,
                embed,
                f"🎧 **Bot de Discord — Música + Control por Voz**\n\n**🎤 Comandos de Voz:**\n{voice_help}\n\n**⌨️ Comandos de Texto:**\n{text_help}",
            )


def _ensure_opus_loaded() -> None:
    """Load libopus explicitly on Linux/GCP containers if not already loaded."""
    if discord.opus.is_loaded():
        return
    import ctypes.util

    candidates = [
        ctypes.util.find_library("opus"),
        "libopus.so.0",
        "libopus.so",
        "libopus.0.dylib",
    ]
    for lib in candidates:
        if not lib:
            continue
        try:
            discord.opus.load_opus(lib)
            log.info("libopus cargado desde: %s", lib)
            return
        except OSError:
            continue


def main() -> None:
    cfg = load_config()
    if not cfg.discord_token or cfg.discord_token == "PEGA_AQUI_TU_TOKEN_DE_DISCORD":
        print(
            "\n[ERROR] Falta DISCORD_TOKEN en tu archivo .env.\n"
            "1. Abre el archivo .env\n"
            "2. Pega el Bot Token (desde https://discord.com/developers/applications -> pestaña 'Bot' -> Reset Token)\n"
            "3. Vuelve a ejecutar: python bot.py\n"
        )
        sys.exit(1)

    if cfg.discord_token.count(".") != 2:
        print(
            "\n[ERROR] El DISCORD_TOKEN en .env no parece ser un Bot Token válido.\n"
            "Probablemente copiaste el 'Client Secret' de la pestaña OAuth2 (32 caracteres sin puntos).\n"
            "Un Bot Token real tiene ~70 caracteres y 2 puntos (formato: XXXXX.YYYYYY.ZZZZZZ).\n"
            "Ve a Discord Developer Portal -> tu aplicación -> pestaña 'Bot' (menú izquierdo) -> 'Reset Token'.\n"
        )
        sys.exit(1)

    _ensure_opus_loaded()
    try:
        log_file = cfg.data_dir / "bot.log"
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=2_000_000,
            backupCount=2,
            encoding="utf-8",
        )
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
        )
        logging.getLogger().addHandler(file_handler)
    except Exception:
        log.warning("No se pudo abrir archivo de log rotativo bot.log", exc_info=True)

    bot = VoiceYouTubeBot(cfg)
    bot.run(cfg.discord_token, log_handler=None)


if __name__ == "__main__":
    main()
