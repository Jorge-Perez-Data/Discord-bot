from __future__ import annotations

import asyncio
import io
import math
import struct
import subprocess
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from config import BotConfig, TriggerEntry, TriggerStore, resolve_ffmpeg_executable
from counter import PichulaCounterStore, count_pichula_occurrences
from matcher import build_whisper_prompt, has_wake_word_with_payload, normalize_text, parse_voice_command
from transcriber import (
    GoogleWebSpeechTranscriber,
    HybridTranscriber,
    LocalWhisperTranscriber,
    OpenAICompatibleTranscriber,
    _clean_transcript,
    create_transcriber,
)
from voice_listener import (
    DISCORD_BYTES_PER_SECOND,
    DISCORD_SAMPLE_RATE,
    STT_SAMPLE_RATE,
    VoiceTriggerSink,
    calculate_rms,
    pcm48k_stereo_to_16k_mono,
    pcm_to_wav_bytes,
)
from youtube_player import Track, UserFacingError, YouTubeAudioManager, stop_audio_only
from tts import build_announcement_text, clean_title_for_tts


def _make_triggers() -> dict[str, TriggerEntry]:
    return {
        "el pichula": TriggerEntry(
            keyword="el pichula",
            query="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            description="Video principal",
        ),
        "himno": TriggerEntry(
            keyword="himno",
            query="himno nacional epico",
            description="Otro trigger",
        ),
    }


def _make_sine_pcm_48k_stereo(duration_s: float, freq_hz: float = 440.0, amp: int = 8000) -> bytes:
    total_frames = int(DISCORD_SAMPLE_RATE * duration_s)
    buf = bytearray()
    for i in range(total_frames):
        val = int(amp * math.sin(2.0 * math.pi * freq_hz * i / DISCORD_SAMPLE_RATE))
        buf.extend(struct.pack("<hh", val, val))
    return bytes(buf)


# --- 1. Matcher tests ---


def test_normalize_text_strips_accents_and_punctuation():
    assert normalize_text("¡El Pichúla, pon canción!") == "el pichula pon cancion"


def test_matcher_exact_wake_word_plays_configured_trigger():
    cmd = parse_voice_command("El pichula", wake_word="el pichula", triggers=_make_triggers())
    assert cmd is not None
    assert cmd.action == "play"
    assert cmd.source == "trigger"
    assert cmd.query == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_matcher_fuzzy_wake_word_handles_stt_typos():
    # Common STT variations ("pichula" without article or slight phonetic drift)
    cmd1 = parse_voice_command("oye pichula", wake_word="el pichula", triggers=_make_triggers())
    assert cmd1 is not None
    assert cmd1.action == "play"
    assert cmd1.query == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    cmd2 = parse_voice_command("el pichulo pon despacito", wake_word="el pichula", triggers=_make_triggers())
    assert cmd2 is not None
    assert cmd2.action == "play"
    assert cmd2.source == "dynamic"
    assert cmd2.query == "despacito"


def test_matcher_dynamic_youtube_prompt_after_wake_word():
    cmd = parse_voice_command(
        "Oye el pichula, ponme Linkin Park In The End",
        wake_word="el pichula",
        triggers=_make_triggers(),
    )
    assert cmd is not None
    assert cmd.action == "play"
    assert cmd.source == "dynamic"
    assert cmd.query == "linkin park in the end"

    cmd2 = parse_voice_command(
        "El pichula, reproduce esta canción Bohemian Rhapsody",
        wake_word="el pichula",
        triggers={},
    )
    assert cmd2 is not None
    assert cmd2.action == "play"
    assert cmd2.source == "dynamic"
    assert cmd2.query == "bohemian rhapsody"

    cmd3 = parse_voice_command(
        "El pichula, por favor ponme la canción que se llama Lamento Boliviano",
        wake_word="el pichula",
        triggers={},
    )
    assert cmd3 is not None
    assert cmd3.action == "play"
    assert cmd3.source == "dynamic"
    assert cmd3.query == "lamento boliviano"

    cmd4 = parse_voice_command(
        "El pichula pone linkin park. El pichula pone linkin park.",
        wake_word="el pichula",
        triggers={},
    )
    assert cmd4 is not None
    assert cmd4.action == "play"
    assert cmd4.query == "linkin park"

    cmd5 = parse_voice_command(
        "El pichula, pone JB the voice",
        wake_word="el pichula",
        triggers={},
    )
    assert cmd5 is not None
    assert cmd5.action == "play"
    assert cmd5.query == "jb the voice"

    cmd6 = parse_voice_command(
        "El pichula, poneme Breaking Benjamin",
        wake_word="el pichula",
        triggers={},
    )
    assert cmd6 is not None
    assert cmd6.action == "play"
    assert cmd6.query == "breaking benjamin"

    # Casual mention without a play verb must NOT trigger a random YouTube search
    assert parse_voice_command("jaja el pichula vamos a jugar", wake_word="el pichula", triggers={}) is None
    assert parse_voice_command("el pichula", wake_word="el pichula", triggers={}) is None


def test_matcher_voice_controls_after_wake_word():
    triggers = _make_triggers()
    assert parse_voice_command("El pichula para", wake_word="el pichula", triggers=triggers).action == "stop"
    assert parse_voice_command("El pichula, para ya", wake_word="el pichula", triggers=triggers).action == "stop"
    assert parse_voice_command("¡El pichula! ¡Para, por favor!", wake_word="el pichula", triggers=triggers).action == "stop"
    assert parse_voice_command("Oye, el pichula para porfa", wake_word="el pichula", triggers=triggers).action == "stop"
    assert parse_voice_command("El pichula, para todo", wake_word="el pichula", triggers=triggers).action == "stop"
    assert parse_voice_command("El pichula, para la canción", wake_word="el pichula", triggers=triggers).action == "stop"
    assert parse_voice_command("El pichula, para este tema", wake_word="el pichula", triggers=triggers).action == "stop"
    assert parse_voice_command("El pichula, corta la música", wake_word="el pichula", triggers=triggers).action == "stop"
    assert parse_voice_command("El pichula, corta la wea", wake_word="el pichula", triggers=triggers).action == "stop"
    assert parse_voice_command("El pichula siguiente", wake_word="el pichula", triggers=triggers).action == "skip"
    assert parse_voice_command("El pichula, salta esta canción", wake_word="el pichula", triggers=triggers).action == "skip"
    assert parse_voice_command("El pichula, cambia esta", wake_word="el pichula", triggers=triggers).action == "skip"
    assert parse_voice_command("El pichula, skipea", wake_word="el pichula", triggers=triggers).action == "skip"
    assert parse_voice_command("El pichula, skipea esta canción", wake_word="el pichula", triggers=triggers).action == "skip"
    assert parse_voice_command("El pichula, esquipea", wake_word="el pichula", triggers=triggers).action == "skip"
    # Real Whisper phonetic mishearings from voice logs
    assert parse_voice_command("El pichula esquipe de la cación.", wake_word="el pichula", triggers=triggers).action == "skip"
    assert parse_voice_command("El pichula que bea.", wake_word="el pichula", triggers=triggers).action == "skip"
    assert parse_voice_command("El pichula, puedes skipear esta canción", wake_word="el pichula", triggers=triggers).action == "skip"
    assert parse_voice_command("El pichula, pon la siguiente", wake_word="el pichula", triggers=triggers).action == "skip"
    assert parse_voice_command("El pichula, pon otra canción", wake_word="el pichula", triggers=triggers).action == "skip"
    assert parse_voice_command("Skipea, el pichula", wake_word="el pichula", triggers=triggers).action == "skip"
    assert parse_voice_command("Para la música, el pichula", wake_word="el pichula", triggers=triggers).action == "stop"
    assert parse_voice_command("El pichula pon pausa", wake_word="el pichula", triggers=triggers).action == "pause"
    assert parse_voice_command("El pichula quita la pausa", wake_word="el pichula", triggers=triggers).action == "resume"
    assert parse_voice_command("El pichula sigue porfa", wake_word="el pichula", triggers=triggers).action == "resume"
    assert parse_voice_command("El pichula sigue la música", wake_word="el pichula", triggers=triggers).action == "resume"
    # Preposition "para" and conversational verbs in casual speech must NOT trigger controls
    assert parse_voice_command("El pichula para mí es el mejor bot", wake_word="el pichula", triggers={}) is None
    assert parse_voice_command(
        "¿Podemos abrir la cámara corazada con tan solo dispararle en gente a hacer el pichula para hacerlo?",
        wake_word="el pichula",
        triggers={},
    ) is None
    assert parse_voice_command("El pichula pausa", wake_word="el pichula", triggers=triggers).action == "pause"
    assert parse_voice_command("El pichula sigue", wake_word="el pichula", triggers=triggers).action == "resume"
    assert parse_voice_command("El pichula, dame la cuenta", wake_word="el pichula", triggers=triggers).action == "count"
    assert parse_voice_command("El pichula dime la cuenta", wake_word="el pichula", triggers=triggers).action == "count"
    assert parse_voice_command("El pichula cuantas veces llevo", wake_word="el pichula", triggers=triggers).action == "count"
    assert parse_voice_command("El pichula COUNT.", wake_word="el pichula", triggers=triggers).action == "count"
    assert parse_voice_command("El Pichula Account", wake_word="el pichula", triggers=triggers).action == "count"
    assert parse_voice_command("El pichula cuenta", wake_word="el pichula", triggers=triggers).action == "count"
    assert parse_voice_command("El pichula, pone cuenta conmigo", wake_word="el pichula", triggers=triggers).action == "play"
    assert has_wake_word_with_payload("El pichula, dame la cuenta", wake_word="el pichula") is False
    assert has_wake_word_with_payload("El pichula COUNT.", wake_word="el pichula") is False
    assert has_wake_word_with_payload("El Pichula Account", wake_word="el pichula") is False


def test_matcher_secondary_trigger_and_unrelated_speech():
    triggers = _make_triggers()
    cmd = parse_voice_command("pon el himno ahora", wake_word="el pichula", triggers=triggers)
    assert cmd is not None
    assert cmd.action == "play"
    assert cmd.matched_keyword == "himno"
    assert cmd.query == "himno nacional epico"

    assert parse_voice_command("hola chicos vamos a jugar", wake_word="el pichula", triggers=triggers) is None


def test_whisper_prompt_includes_keywords():
    prompt = build_whisper_prompt("el pichula", _make_triggers())
    assert "el pichula" in prompt
    assert "himno" in prompt


# --- 2. TriggerStore persistence tests ---


def test_trigger_store_crud(tmp_path: Path):
    path = tmp_path / "triggers.json"
    store = TriggerStore(path)
    assert store.all() == {}

    store.set_trigger("El Pichula", "https://youtu.be/abc", "demo")
    reloaded = TriggerStore(path)
    entry = reloaded.get("el pichula")
    assert entry is not None
    assert entry.query == "https://youtu.be/abc"

    assert reloaded.delete_trigger("EL PICHULA") is True
    assert TriggerStore(path).get("el pichula") is None


# --- 3. Audio DSP & VoiceTriggerSink tests ---


def test_audio_rms_and_downsampling_to_valid_wav():
    silence = b"\x00" * 3840
    assert calculate_rms(silence) == 0.0

    tone = _make_sine_pcm_48k_stereo(0.5, freq_hz=440.0, amp=10000)
    assert len(tone) == int(DISCORD_BYTES_PER_SECOND * 0.5)
    assert calculate_rms(tone) > 6500

    mono_16k = pcm48k_stereo_to_16k_mono(tone)
    # 0.5s * 16000 samples/s * 2 bytes = 16000 bytes
    assert len(mono_16k) == 16000

    wav_bytes = pcm_to_wav_bytes(mono_16k)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == STT_SAMPLE_RATE
        assert wf.getnframes() == 8000


def test_voice_trigger_sink_segments_utterance_on_silence():
    async def _run():
        captured: list[tuple[int | None, bytes]] = []
        done = asyncio.Event()

        async def _cb(user, user_id, wav_bytes: bytes):
            captured.append((user_id, wav_bytes))
            done.set()

        loop = asyncio.get_running_loop()
        sink = VoiceTriggerSink(
            loop=loop,
            on_utterance=_cb,
            rms_threshold=200,
            silence_seconds=0.2,
            min_speech_seconds=0.2,
            max_speech_seconds=3.0,
        )
        try:
            fake_user = SimpleNamespace(id=12345, bot=False, display_name="Tester")
            fake_bot = SimpleNamespace(id=99999, bot=True, display_name="Bot")

            # Bot audio must be ignored
            sink.write(fake_bot, SimpleNamespace(pcm=_make_sine_pcm_48k_stereo(0.3, amp=8000)))

            # Real user speaks 0.3s in 20ms frames
            frame = _make_sine_pcm_48k_stereo(0.02, amp=8000)
            for _ in range(15):
                sink.write(fake_user, SimpleNamespace(pcm=frame))

            await asyncio.wait_for(done.wait(), timeout=2.0)
            assert len(captured) == 1
            uid, wav_bytes = captured[0]
            assert uid == 12345
            assert wav_bytes[:4] == b"RIFF"
        finally:
            sink.cleanup()

    asyncio.run(_run())


def test_voice_trigger_sink_works_when_member_not_cached():
    async def _run():
        captured: list[tuple[int | None, bytes]] = []
        done = asyncio.Event()

        async def _cb(user, user_id, wav_bytes: bytes):
            captured.append((user_id, wav_bytes))
            done.set()

        loop = asyncio.get_running_loop()
        sink = VoiceTriggerSink(
            loop=loop,
            on_utterance=_cb,
            rms_threshold=200,
            silence_seconds=0.2,
            min_speech_seconds=0.2,
            max_speech_seconds=3.0,
        )
        # Simulate VoiceRecvClient where member cache returned None, only SSRC->user_id exists
        sink._voice_client = SimpleNamespace(
            user=SimpleNamespace(id=111),
            _connection=SimpleNamespace(dave_protocol_version=1),
            _get_id_from_ssrc=lambda ssrc: 777777 if ssrc == 42 else None,
        )
        try:
            frame = _make_sine_pcm_48k_stereo(0.02, amp=8000)
            for _ in range(15):
                sink.write(None, SimpleNamespace(pcm=frame, packet=SimpleNamespace(ssrc=42)))

            await asyncio.wait_for(done.wait(), timeout=2.0)
            assert len(captured) == 1
            assert captured[0][0] == 777777
        finally:
            sink.cleanup()

    asyncio.run(_run())


def test_pichula_counter_and_over_100_milestone(tmp_path: Path):
    assert count_pichula_occurrences("El pichula pon música") == 1
    assert count_pichula_occurrences("Píchula, pichulas, PICHULA!") == 3
    assert count_pichula_occurrences("hola mundo") == 0

    store = PichulaCounterStore(tmp_path / "counts.json")
    u1 = store.add(guild_id=1, user_id=10, amount=100, display_name="Kyor")
    assert u1.new_count == 100
    assert u1.crossed_over_100 is False  # "más de 100 veces" -> > 100

    u2 = store.add(guild_id=1, user_id=10, amount=1, display_name="Kyor")
    assert u2.new_count == 101
    assert u2.crossed_over_100 is True

    u3 = store.add(guild_id=1, user_id=10, amount=2, display_name="Kyor")
    assert u3.new_count == 103
    assert u3.crossed_over_100 is False

    # Persisted cleanly
    reloaded = PichulaCounterStore(tmp_path / "counts.json")
    assert reloaded.get_count(1, 10) == 103


def test_bot_registers_play_aliases_and_count_hybrid_command():
    from bot import VoiceYouTubeBot

    bot = VoiceYouTubeBot(BotConfig(discord_token="a.b.c"))
    bot._register_commands()

    cmd_names = {c.name for c in bot.commands}
    slash_names = {c.name for c in bot.tree.get_commands()}
    assert "count" in cmd_names and "count" in slash_names
    assert "play" in cmd_names and "play" in slash_names

    play_cmd = bot.get_command("play")
    assert play_cmd is not None
    assert "pon" in play_cmd.aliases
    assert "musica" in play_cmd.aliases


# --- 4. Transcriber factory & hallucination filter ---


def test_transcriber_factory_and_hallucination_cleaning():
    assert _clean_transcript("Subtítulos realizados por la comunidad de Amara.org") == ""
    assert _clean_transcript("¡Suscríbete! ¡Suscríbete!") == ""
    assert _clean_transcript("  El   pichula  ") == "El pichula"

    local_cfg = BotConfig(discord_token="x", stt_provider="local")
    assert isinstance(create_transcriber(local_cfg), LocalWhisperTranscriber)

    groq_cfg = BotConfig(discord_token="x", stt_provider="groq", groq_api_key="gsk_test")
    assert isinstance(create_transcriber(groq_cfg), OpenAICompatibleTranscriber)

    google_cfg = BotConfig(discord_token="x", stt_provider="google")
    assert isinstance(create_transcriber(google_cfg), GoogleWebSpeechTranscriber)

    with pytest.raises(ValueError):
        create_transcriber(BotConfig(discord_token="x", stt_provider="groq", groq_api_key=""))


# --- 5. Runtime integration: FFmpeg -> MP3 + Discord DAVE / Opus check ---


def test_ffmpeg_converts_wav_to_real_mp3(tmp_path: Path):
    ffmpeg_exe = resolve_ffmpeg_executable()
    src_wav = tmp_path / "sample.wav"
    out_mp3 = tmp_path / "sample.mp3"

    tone_16k = pcm48k_stereo_to_16k_mono(_make_sine_pcm_48k_stereo(0.3, amp=9000))
    src_wav.write_bytes(pcm_to_wav_bytes(tone_16k))

    proc = subprocess.run(
        [ffmpeg_exe, "-y", "-loglevel", "error", "-i", str(src_wav), "-vn", "-codec:a", "libmp3lame", "-q:a", "2", str(out_mp3)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_mp3.exists() and out_mp3.stat().st_size > 500


def test_discord_dave_and_voice_recv_stack_imports():
    import davey
    import discord
    from discord.ext import voice_recv

    # discord.py 2.7.1 requires davey 0.1.x (<0.2.0) for E2EE key derivation
    major_minor = tuple(int(p) for p in davey.__version__.split(".")[:2])
    assert (0, 1) <= major_minor < (0, 2), f"Incompatible davey version: {davey.__version__}"
    assert hasattr(davey, "DaveSession")
    assert hasattr(davey, "MediaType")
    assert hasattr(voice_recv, "VoiceRecvClient")
    assert hasattr(voice_recv.opus.PacketDecoder, "_dave_decrypt")
    enc = discord.opus.Encoder()
    assert enc is not None


def test_youtube_manager_cache_pruning(tmp_path: Path):
    cfg = BotConfig(discord_token="x", cache_dir=tmp_path, max_cache_files=2)
    mgr = YouTubeAudioManager(cfg)

    for idx in range(4):
        p = tmp_path / f"vid{idx}.mp3"
        p.write_bytes(b"ID3" + bytes([idx]) * 10)
        time.sleep(0.02)

    mgr._prune_cache()
    remaining = sorted(p.name for p in tmp_path.glob("*.mp3"))
    assert remaining == ["vid2.mp3", "vid3.mp3"]


# --- 6. Security hardening tests ---


def test_security_blocks_ssrf_and_non_youtube_urls():
    # Valid inputs
    assert YouTubeAudioManager._normalize_target("linkin park") == "ytsearch1:linkin park"
    assert YouTubeAudioManager._normalize_target("https://www.youtube.com/watch?v=dQw4w9WgXcQ").startswith("https://")
    assert YouTubeAudioManager._normalize_target("https://youtu.be/dQw4w9WgXcQ").startswith("https://")
    assert YouTubeAudioManager._normalize_target("youtu.be/dQw4w9WgXcQ") == "https://youtu.be/dQw4w9WgXcQ"

    # Blocked SSRF, local file, arbitrary domain, and ytsearch amplification
    bad_inputs = [
        "http://127.0.0.1:8080/admin",
        "http://localhost/secret",
        "http://169.254.169.254/latest/meta-data/",
        "file:///C:/Windows/System32/drivers/etc/hosts",
        "https://evil.example.com/playlist.m3u8",
        "ytsearch100:dos attack",
        "   ",
        "a" * 250,
    ]
    for bad in bad_inputs:
        with pytest.raises(UserFacingError):
            YouTubeAudioManager._normalize_target(bad)


def test_security_sanitizes_video_id_against_path_traversal():
    assert YouTubeAudioManager._sanitize_video_id("../../etc/passwd", "seed") == "etcpasswd"
    assert YouTubeAudioManager._sanitize_video_id("../../../", "seed") != ""
    assert "/" not in YouTubeAudioManager._sanitize_video_id("../a\\b", "seed")
    assert "\\" not in YouTubeAudioManager._sanitize_video_id("../a\\b", "seed")


def test_security_bot_disables_everyone_and_role_mentions():
    from bot import VoiceYouTubeBot

    bot = VoiceYouTubeBot(BotConfig(discord_token="a.b.c"))
    assert bot.allowed_mentions.everyone is False
    assert bot.allowed_mentions.roles is False
    assert bot.allowed_mentions.users is True


def test_stop_audio_only_preserves_voice_listening():
    calls: list[str] = []

    class FakeVoiceRecv:
        def stop_playing(self):
            calls.append("stop_playing")

        def stop_listening(self):
            calls.append("stop_listening")

        def stop(self):
            calls.append("stop")

    stop_audio_only(FakeVoiceRecv())
    assert calls == ["stop_playing"]


def test_hybrid_stt_mode_gating_and_fallback():
    # Only wake word + dynamic payload OR garbled direct command triggers Groq Stage 2
    assert has_wake_word_with_payload("El pichula pon, dey, viva voz.", wake_word="el pichula") is True
    assert has_wake_word_with_payload("El pichula pone JB the voice", wake_word="el pichula") is True
    assert has_wake_word_with_payload("El pichula con Linkin Park", wake_word="el pichula") is True
    assert has_wake_word_with_payload("El pichula que vea", wake_word="el pichula") is True
    assert has_wake_word_with_payload("hola chicos vamos a jugar", wake_word="el pichula") is False
    assert has_wake_word_with_payload("jaja el pichula vamos a jugar", wake_word="el pichula") is False
    assert has_wake_word_with_payload("El pichula salta", wake_word="el pichula") is False
    assert has_wake_word_with_payload("El pichula esquipe de la cación.", wake_word="el pichula") is False
    assert has_wake_word_with_payload("El pichula", wake_word="el pichula") is False

    # Without GROQ_API_KEY, hybrid falls back gracefully to local
    no_key_cfg = BotConfig(discord_token="a.b.c", stt_provider="hybrid", groq_api_key="")
    assert isinstance(create_transcriber(no_key_cfg), LocalWhisperTranscriber)

    # With GROQ_API_KEY, creates HybridTranscriber
    with_key_cfg = BotConfig(discord_token="a.b.c", stt_provider="hybrid", groq_api_key="gsk_test")
    tr = create_transcriber(with_key_cfg)
    assert isinstance(tr, HybridTranscriber)

    # Simulate end-to-end _handle_voice_utterance refinement in bot.py
    from bot import VoiceYouTubeBot

    async def _run():
        bot = VoiceYouTubeBot(with_key_cfg)
        captured: list[str] = []
        stage1_prompts: list[str] = []

        async def _fake_local(wav, *, prompt=""):
            stage1_prompts.append(prompt)
            return "El pichula pon, dey, viva voz."

        async def _fake_cloud(wav, *, prompt=""):
            return "El pichula, pone JB the voice"

        async def _fake_exec(guild_id, speaker, text, **kwargs):
            captured.append(text)
            return True

        bot.transcriber.local.transcribe = _fake_local  # type: ignore[attr-defined]
        bot.transcriber.cloud.transcribe = _fake_cloud  # type: ignore[attr-defined]
        bot._execute_voice_transcript = _fake_exec  # type: ignore[method-assign]

        fake_user = SimpleNamespace(id=42, display_name="Kyor", mention="<@42>")
        await bot._handle_voice_utterance(999, fake_user, 42, b"RIFFfake")
        assert stage1_prompts == [""]  # Stage 1 runs without wake-word prompt bias
        assert captured == ["El pichula, pone JB the voice"]

        # Verify graceful fallback if Groq throws an error (e.g., 429)
        async def _failing_cloud(wav, *, prompt=""):
            raise RuntimeError("429 Too Many Requests")

        bot.transcriber.cloud.transcribe = _failing_cloud  # type: ignore[attr-defined]
        captured.clear()
        await bot._handle_voice_utterance(999, fake_user, 42, b"RIFFfake")
        assert captured == ["El pichula pon, dey, viva voz."]

        # Verify Groq rescues a garbled local verb ("El pichula que vea" -> "El pichula, skipea")
        async def _garbled_local(wav, *, prompt=""):
            return "El pichula que vea."

        async def _rescued_cloud(wav, *, prompt=""):
            return "El pichula, skipea."

        bot.transcriber.local.transcribe = _garbled_local  # type: ignore[attr-defined]
        bot.transcriber.cloud.transcribe = _rescued_cloud  # type: ignore[attr-defined]
        captured.clear()
        await bot._handle_voice_utterance(999, fake_user, 42, b"RIFFfake")
        assert captured == ["El pichula, skipea."]

        # Verify valid local command is NOT lost if Groq drops ONLY the wake word
        async def _dropped_wake_cloud(wav, *, prompt=""):
            return "pone Linkin Park"

        bot.transcriber.local.transcribe = _fake_local  # type: ignore[attr-defined]
        bot.transcriber.cloud.transcribe = _dropped_wake_cloud  # type: ignore[attr-defined]
        captured.clear()
        await bot._handle_voice_utterance(999, fake_user, 42, b"RIFFfake")
        assert captured == ["El pichula pon, dey, viva voz."]

        # Verify Groq cancels a local hallucination when it hears completely unrelated speech
        async def _debunked_cloud(wav, *, prompt=""):
            return "¡Hasta la próxima!"

        bot.transcriber.local.transcribe = _fake_local  # type: ignore[attr-defined]
        bot.transcriber.cloud.transcribe = _debunked_cloud  # type: ignore[attr-defined]
        captured.clear()
        await bot._handle_voice_utterance(999, fake_user, 42, b"RIFFfake")
        assert captured == ["¡Hasta la próxima!"]

    asyncio.run(_run())


def test_voice_trigger_sink_preserves_dtx_pauses_and_edge_padding():
    async def _run():
        captured: list[bytes] = []
        done = asyncio.Event()

        async def _cb(user, user_id, wav_bytes: bytes):
            captured.append(wav_bytes)
            done.set()

        loop = asyncio.get_running_loop()
        sink = VoiceTriggerSink(
            loop=loop,
            on_utterance=_cb,
            rms_threshold=200,
            silence_seconds=0.35,
            min_speech_seconds=0.2,
            max_speech_seconds=4.0,
        )
        try:
            fake_user = SimpleNamespace(id=555, bot=False, display_name="Speaker")
            soft_frame = _make_sine_pcm_48k_stereo(0.02, amp=80)  # Below RMS threshold (pre-roll)
            loud_frame = _make_sine_pcm_48k_stereo(0.02, amp=8000)

            # Soft onset frames before voice threshold triggers
            for _ in range(3):
                sink.write(fake_user, SimpleNamespace(pcm=soft_frame))
            # First word (~0.16s)
            for _ in range(8):
                sink.write(fake_user, SimpleNamespace(pcm=loud_frame))
            # Simulate 0.18s Discord DTX pause where no RTP packets arrive
            await asyncio.sleep(0.18)
            # Second word (~0.16s)
            for _ in range(8):
                sink.write(fake_user, SimpleNamespace(pcm=loud_frame))

            await asyncio.wait_for(done.wait(), timeout=2.0)
            assert len(captured) == 1
            with wave.open(io.BytesIO(captured[0]), "rb") as wf:
                duration_s = wf.getnframes() / wf.getframerate()
            # 0.06s pre-roll + 0.32s speech + ~0.16s DTX silence + 0.50s edge padding >= 0.95s
            assert duration_s >= 0.95
        finally:
            sink.cleanup()

    asyncio.run(_run())


def test_gcp_data_dir_and_ytdlp_cookies_file(tmp_path: Path, monkeypatch):
    from config import load_config

    data_dir = tmp_path / "bot_data"
    cookies_file = data_dir / "cookies.txt"
    data_dir.mkdir()
    cookies_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

    monkeypatch.setenv("DISCORD_TOKEN", "a.b.c")
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("YTDLP_COOKIES_FILE", "cookies.txt")

    cfg = load_config(env_path=tmp_path / "nonexistent.env")
    assert cfg.data_dir == data_dir.resolve()
    assert cfg.counts_path == data_dir.resolve() / "counts.json"
    assert cfg.triggers_path == data_dir.resolve() / "triggers.json"

    mgr = YouTubeAudioManager(cfg)
    assert mgr.cookies_path == cookies_file.resolve()


def test_auto_leave_when_voice_channel_empty_and_cancel_on_rejoin():
    from bot import VoiceYouTubeBot

    async def _run():
        cfg = BotConfig(discord_token="a.b.c", auto_leave_empty_seconds=1)
        bot = VoiceYouTubeBot(cfg)
        # Speed up timer for unit test
        bot.cfg.auto_leave_empty_seconds = 0.08  # type: ignore[assignment]

        disconnected = asyncio.Event()
        sent_messages: list[str] = []

        class FakeTextChannel:
            async def send(self, content):
                sent_messages.append(content)

        class FakeVoiceChannel:
            def __init__(self, voice_states):
                self.id = 555
                self.name = "General"
                self.voice_states = voice_states

        class FakeVC:
            def __init__(self, guild, channel):
                self.guild = guild
                self.channel = channel
                self._connected = True
                self.stopped_listening = False

            def is_connected(self):
                return self._connected

            def is_playing(self):
                return False

            def is_paused(self):
                return False

            def is_listening(self):
                return not self.stopped_listening

            def stop_listening(self):
                self.stopped_listening = True

            async def disconnect(self):
                self._connected = False
                disconnected.set()

        class FakeGuild:
            def __init__(self):
                self.id = 888
                self.voice_client = None

            def get_member(self, uid):
                return None  # Simulate intents.members=False (uncached human)

        guild = FakeGuild()
        # Bot user id = 1; human user id = 999 (uncached in guild.get_member!)
        bot._connection.user = SimpleNamespace(id=1)  # type: ignore[attr-defined]
        channel = FakeVoiceChannel(voice_states={1: object(), 999: object()})
        vc = FakeVC(guild, channel)
        guild.voice_client = vc
        bot.get_guild = lambda gid: guild if gid == 888 else None  # type: ignore[method-assign]
        bot.audio.get_player(888).text_channel = FakeTextChannel()

        # 1. With uncached human present, count must be 1 -> no timer started
        assert bot._count_human_members(vc) == 1
        bot._update_empty_channel_timer(guild)
        assert 888 not in bot._empty_leave_tasks

        # 2. Human leaves -> timer starts; human rejoins quickly -> timer cancelled
        channel.voice_states = {1: object()}
        bot._update_empty_channel_timer(guild)
        assert 888 in bot._empty_leave_tasks
        await asyncio.sleep(0.02)
        channel.voice_states = {1: object(), 999: object()}
        bot._update_empty_channel_timer(guild)
        assert 888 not in bot._empty_leave_tasks
        await asyncio.sleep(0.1)
        assert vc.is_connected() is True

        # 3. Human leaves and stays gone -> bot disconnects cleanly after timeout
        channel.voice_states = {1: object()}
        bot._update_empty_channel_timer(guild)
        await asyncio.wait_for(disconnected.wait(), timeout=1.0)
        assert vc.is_connected() is False
        assert vc.stopped_listening is True
        assert len(sent_messages) == 1
        assert "Chao giles qliaos" in sent_messages[0]

    asyncio.run(_run())


def test_now_playing_falls_back_to_plain_text_when_embed_links_forbidden(tmp_path: Path):
    import discord

    async def _run():
        cfg = BotConfig(discord_token="a.b.c", cache_dir=tmp_path)
        mgr = YouTubeAudioManager(cfg)
        track = Track(
            video_id="abc123",
            title="CHANEL - JB the Voice",
            webpage_url="https://www.youtube.com/watch?v=abc123",
            duration=194,
            requested_by="Pxixpxe (voz)",
            trigger_phrase="El pichula, pone JB the voice",
        )

        sent_texts: list[str] = []

        class FakeNoEmbedChannel:
            async def send(self, content=None, *, embed=None):
                if embed is not None:
                    resp = SimpleNamespace(status=403, reason="Forbidden")
                    raise discord.Forbidden(resp, {"code": 50013, "message": "Missing Permissions"})
                sent_texts.append(content)

        await mgr.send_now_playing(FakeNoEmbedChannel(), track)
        assert len(sent_texts) == 1
        assert "Reproduciendo" in sent_texts[0]
        assert "CHANEL - JB the Voice" in sent_texts[0]
        assert "3:14" in sent_texts[0]
        assert "Pxixpxe (voz)" in sent_texts[0]
        assert "El pichula, pone JB the voice" in sent_texts[0]

    asyncio.run(_run())


def test_tts_title_cleaning_and_announcement_text():
    assert build_announcement_text("CHANEL - JB the Voice ( VideoLyric )") == (
        "Se está reproduciendo CHANEL - JB the Voice"
    )
    assert build_announcement_text("Linkin Park - In The End [Official HD Music Video]") == (
        "Se está reproduciendo Linkin Park - In The End"
    )
    assert build_announcement_text("Bad Bunny - Tití Me Preguntó (Video Oficial) | Un Verano Sin Ti") == (
        "Se está reproduciendo Bad Bunny - Tití Me Preguntó, Un Verano Sin Ti"
    )
    assert clean_title_for_tts("   ") == "esta canción"
    long_clean = clean_title_for_tts("palabra " * 30, max_length=40)
    assert len(long_clean) <= 40


def test_tts_plays_before_song_and_respects_skip_and_stop(tmp_path: Path):
    async def _run():
        cfg = BotConfig(
            discord_token="a.b.c",
            cache_dir=tmp_path,
            tts_cache_dir=tmp_path / "tts",
            tts_announce_enabled=True,
        )
        mgr = YouTubeAudioManager(cfg)

        played: list[str] = []
        tts_calls: list[str] = []

        async def _fake_synth(text: str):
            tts_calls.append(text)
            p = tmp_path / "tts" / f"fake_{len(tts_calls)}.mp3"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"ID3fake")
            return p

        mgr.tts.synthesize_to_file = _fake_synth  # type: ignore[method-assign]
        mgr._build_tts_audio_source = lambda path, vol: f"TTS:{path.name}"  # type: ignore[method-assign]
        mgr._build_audio_source = lambda track, vol: f"TRACK:{track.video_id}"  # type: ignore[method-assign]

        class FakeVC:
            def __init__(self):
                self.guild = SimpleNamespace(id=777)
                self._playing = False
                self._after = None

            def is_connected(self):
                return True

            def is_playing(self):
                return self._playing

            def is_paused(self):
                return False

            def play(self, source, *, after=None):
                played.append(source)
                self._playing = True
                self._after = after

            def finish_current(self):
                cb = self._after
                self._playing = False
                self._after = None
                if cb:
                    cb(None)

            def stop_playing(self):
                self.finish_current()

        vc = FakeVC()
        track1 = Track("vid1", "CHANEL - JB the Voice ( VideoLyric )", "https://youtu.be/vid1", 194, "Kyor")
        track2 = Track("vid2", "In The End (Official Video)", "https://youtu.be/vid2", 216, "Kyor")

        # 1. Normal flow: TTS plays first -> finishes (temp file deleted) -> Track 1 plays
        await mgr.enqueue_or_play(vc, track1, announce=False)
        assert played == ["TTS:fake_1.mp3"]
        assert tts_calls == ["Se está reproduciendo CHANEL - JB the Voice"]
        assert (tmp_path / "tts" / "fake_1.mp3").exists()

        vc.finish_current()
        await asyncio.sleep(0.05)
        assert not (tmp_path / "tts" / "fake_1.mp3").exists()
        assert played == ["TTS:fake_1.mp3", "TRACK:vid1"]

        # 2. Skip mid-TTS: enqueue track2 while track1 plays, finish track1 -> track2 TTS starts -> skip_current cancels track2!
        await mgr.enqueue_or_play(vc, track2, announce=False)
        vc.finish_current()
        await asyncio.sleep(0.05)
        assert played[-1] == "TTS:fake_2.mp3"

        skipped = await mgr.skip_current(vc)
        assert skipped is True
        await asyncio.sleep(0.05)
        # Track 2 audio must NOT have played because it was skipped during its TTS intro
        assert "TRACK:vid2" not in played

        # 3. Stop mid-TTS: start track1 again -> stop_all cancels track1 cleanly
        await mgr.enqueue_or_play(vc, track1, announce=False)
        assert played[-1] == "TTS:fake_3.mp3"
        await mgr.stop_all(vc)
        await asyncio.sleep(0.05)
        assert played.count("TRACK:vid1") == 1

    asyncio.run(_run())


def test_audio_normalization_equalizes_quiet_and_loud_tracks(tmp_path: Path):
    from youtube_player import Track

    quiet_wav = tmp_path / "quiet.wav"
    loud_wav = tmp_path / "loud.wav"

    def _write_tone(path: Path, amp: int) -> None:
        samples = [int(amp * math.sin(2.0 * math.pi * 440.0 * i / STT_SAMPLE_RATE)) for i in range(STT_SAMPLE_RATE * 3)]
        path.write_bytes(pcm_to_wav_bytes(struct.pack(f"<{len(samples)}h", *samples)))

    _write_tone(quiet_wav, 1200)
    _write_tone(loud_wav, 28000)

    cfg = BotConfig(discord_token="a.b.c", normalize_audio=True, normalize_target_lufs=-16.0)
    mgr = YouTubeAudioManager(cfg)

    def _avg_rms(path: Path) -> float:
        track = Track(video_id="t", title="t", webpage_url="https://youtu.be/t", duration=3, requested_by="u", mp3_path=path)
        src = mgr._build_audio_source(track, 1.0)
        try:
            vals = [calculate_rms(src.read()) for _ in range(120)][40:]
            return sum(vals) / len(vals)
        finally:
            src.cleanup()

    rms_quiet = _avg_rms(quiet_wav)
    rms_loud = _avg_rms(loud_wav)
    assert rms_quiet > 2000
    assert abs(rms_quiet - rms_loud) / max(rms_quiet, rms_loud) < 0.05


def test_false_positive_guards_and_prompt_echo_rejection():
    from voice_listener import install_opus_payload_filter

    # Everyday Spanish sentences that previously triggered false positives
    false_positives = [
        "que chula pasa esa jugada",
        "la pelicula cuenta la historia",
        "esa pelicula sigue buena",
        "la pelicula cambia al final",
        "que pasa pichula",
        "el pichula me robo la cuenta",
        "el pichula equipo completo",
        "el pichula pasa por ahi",
        "el pichula cuenta un chiste",
        # Preposition "para" + infinitives/enclitics/nouns & mid-sentence mentions
        "¿Podemos abrir la cámara corazada con tan solo dispararle en gente a hacer el pichula para hacerlo?",
        "¿Podemos abrir la cámara corazada con tan solo dispararle en gente a hacer el pichula para?",
        "el pichula para hacerlo",
        "el pichula para entrar",
        "el pichula para nada",
        "el pichula para eso",
        "el pichula sigue jugando",
        "el pichula salta ahi",
        "el pichula cambia de arma",
        "el pichula corta el cable",
    ]
    for phrase in false_positives:
        assert parse_voice_command(phrase, wake_word="el pichula", triggers={}) is None, phrase

    assert (
        has_wake_word_with_payload(
            "¿Podemos abrir la cámara corazada con tan solo dispararle en gente a hacer el pichula para hacerlo?",
            wake_word="el pichula",
        )
        is False
    )

    # Whisper prompt echoes and repetition loops are filtered out
    assert _clean_transcript("el pichula.", prompt="el pichula.") == ""
    assert _clean_transcript("Gracias. Gracias. Gracias.") == ""
    assert _clean_transcript("El pichula, pone Linkin Park", prompt="el pichula.") == "El pichula, pone Linkin Park"

    # Non-Opus RTP payload filter blocks video/screenshare packets (payload != 120)
    received: list[int] = []

    class FakeRouter:
        def feed_rtp(self, packet):
            received.append(packet.payload)

    fake_vc = SimpleNamespace(_reader=SimpleNamespace(packet_router=FakeRouter()))
    install_opus_payload_filter(fake_vc)
    fake_vc._reader.packet_router.feed_rtp(SimpleNamespace(payload=103, ssrc=15488))
    fake_vc._reader.packet_router.feed_rtp(SimpleNamespace(payload=120, ssrc=15488))
    assert received == [120]
