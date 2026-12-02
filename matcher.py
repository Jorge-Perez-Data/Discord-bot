from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, Literal, Optional, Tuple

from config import TriggerEntry

ActionType = Literal["play", "stop", "skip", "pause", "resume", "count"]

_LEAD_ARTICLES = ("el ", "la ", "los ", "las ", "un ", "una ")

_COURTESY_PREFIXES = (
    "por favor ",
    "porfa ",
    "porfis ",
    "oye ",
    "please ",
    "pls ",
    "me ",
    "puedes ",
    "podrias ",
)

_PLAY_ACTION_PREFIXES = (
    "reproduceme ",
    "reproduce ",
    "reproducir ",
    "poneme ",
    "ponme ",
    "ponele ",
    "ponete ",
    "ponle ",
    "ponte ",
    "pongame ",
    "ponga ",
    "poner ",
    "pone ",
    "pon ",
    "buscame ",
    "busca ",
    "buscar ",
    "tocame ",
    "toca ",
    "tocar ",
    "colocame ",
    "coloca ",
    "colocar ",
    "tirate ",
    "tira ",
    "suelta ",
    "mandale ",
    "play ",
)

_PLAY_NOUN_FILLERS = (
    "esta cancion que se llama ",
    "la cancion que se llama ",
    "una cancion que se llama ",
    "este video que se llama ",
    "el video que se llama ",
    "este tema que se llama ",
    "el tema que se llama ",
    "esta cancion llamada ",
    "la cancion llamada ",
    "este video llamado ",
    "el video llamado ",
    "esta cancion de ",
    "la cancion de ",
    "una cancion de ",
    "este video de ",
    "el video de ",
    "un video de ",
    "este tema de ",
    "el tema de ",
    "esta musica de ",
    "la musica de ",
    "esta cancion ",
    "la cancion ",
    "este video ",
    "el video ",
    "este tema ",
    "el tema ",
    "esta musica ",
    "la musica ",
    "video de ",
    "cancion de ",
    "tema de ",
    "musica de ",
    "que se llama ",
    "llamada ",
    "llamado ",
)

_PLAY_FILLER_PREFIXES = _COURTESY_PREFIXES + _PLAY_ACTION_PREFIXES + _PLAY_NOUN_FILLERS

_COURTESY_WORDS = {"por", "favor", "porfa", "porfis", "pls", "please", "oye", "eh", "ey"}

_CONTROL_ALIASES: Dict[str, ActionType] = {
    "para": "stop",
    "parar": "stop",
    "parala": "stop",
    "detente": "stop",
    "deten": "stop",
    "detener": "stop",
    "corta": "stop",
    "cortala": "stop",
    "apaga": "stop",
    "apagala": "stop",
    "frena": "stop",
    "basta": "stop",
    "callate": "stop",
    "silencio": "stop",
    "stop": "stop",
    "salta": "skip",
    "saltar": "skip",
    "saltala": "skip",
    "saltate": "skip",
    "siguiente": "skip",
    "cambia": "skip",
    "cambiala": "skip",
    "pasala": "skip",
    "skipea": "skip",
    "skippea": "skip",
    "esquipea": "skip",
    "skipear": "skip",
    "skipeala": "skip",
    "skip": "skip",
    "next": "skip",
    "pausa": "pause",
    "pausar": "pause",
    "pause": "pause",
    "sigue": "resume",
    "continua": "resume",
    "continuar": "resume",
    "reanuda": "resume",
    "reanudar": "resume",
    "resume": "resume",
}

_COUNT_PHRASES = (
    "dame la cuenta",
    "dime la cuenta",
    "pasa la cuenta",
    "pasame la cuenta",
    "muestrame la cuenta",
    "ver la cuenta",
    "mi cuenta",
    "la cuenta",
    "cuantas veces",
    "cuanto llevo",
    "cuantas llevo",
    "mi contador",
    "el contador",
    "conteo",
)


@dataclass
class VoiceCommand:
    action: ActionType
    raw_text: str
    matched_keyword: str
    query: Optional[str] = None
    source: Literal["trigger", "dynamic", "control"] = "trigger"


def normalize_text(text: str) -> str:
    """Lowercase, strip Spanish accents/diacritics, and remove punctuation."""
    nfkd = unicodedata.normalize("NFKD", text)
    no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", no_accents.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _find_phrase_span(
    norm_text: str,
    norm_phrase: str,
    *,
    allow_fuzzy: bool = True,
    fuzzy_threshold: float = 0.82,
) -> Optional[Tuple[int, int]]:
    """
    Find norm_phrase inside norm_text on word boundaries.
    Returns (start_word_idx, end_word_idx_exclusive) or None.
    """
    if not norm_text or not norm_phrase:
        return None

    text_words = norm_text.split()
    phrase_words = norm_phrase.split()
    n = len(phrase_words)
    if n == 0 or len(text_words) < n:
        return None

    # 1. Exact word-sequence match
    for i in range(len(text_words) - n + 1):
        if text_words[i : i + n] == phrase_words:
            return (i, i + n)

    if not allow_fuzzy:
        return None

    # 2. Fuzzy match on same-length n-gram window (requires decent length to avoid false positives)
    if len(norm_phrase) >= 6:
        best_span: Optional[Tuple[int, int]] = None
        best_ratio = 0.0
        for i in range(len(text_words) - n + 1):
            window = " ".join(text_words[i : i + n])
            ratio = SequenceMatcher(None, window, norm_phrase).ratio()
            if ratio >= fuzzy_threshold and ratio > best_ratio:
                best_ratio = ratio
                best_span = (i, i + n)
        if best_span is not None:
            return best_span

    # 3. If phrase starts with an article (e.g., "el pichula"), also match core word ("pichula")
    # when the core is distinctive (>= 6 chars).
    for article in _LEAD_ARTICLES:
        if norm_phrase.startswith(article):
            core = norm_phrase[len(article) :].strip()
            if len(core) >= 6:
                return _find_phrase_span(
                    norm_text,
                    core,
                    allow_fuzzy=True,
                    fuzzy_threshold=max(fuzzy_threshold, 0.78),
                )

    return None


def _extract_play_query(norm_remainder: str) -> Optional[str]:
    """
    Extract a YouTube search query ONLY when the remainder starts with a play verb
    (e.g., 'pone ...', 'pon ...', 'poneme ...', 'reproduce ...', 'busca ...').
    Returns None if no play verb was spoken (so casual mentions of 'el pichula'
    in conversation do not accidentally trigger random videos).
    """
    result = norm_remainder.strip()
    changed = True
    while changed:
        changed = False
        for prefix in _COURTESY_PREFIXES:
            if result.startswith(prefix):
                result = result[len(prefix) :].strip()
                changed = True
                break

    has_action = False
    for prefix in _PLAY_ACTION_PREFIXES:
        if result.startswith(prefix):
            result = result[len(prefix) :].strip()
            has_action = True
            break

    if not has_action:
        return None

    changed = True
    while changed:
        changed = False
        for prefix in _PLAY_NOUN_FILLERS:
            if result.startswith(prefix):
                result = result[len(prefix) :].strip()
                changed = True
                break

    return result


def _strip_play_prefixes(norm_remainder: str) -> str:
    extracted = _extract_play_query(norm_remainder)
    return extracted if extracted is not None else norm_remainder.strip()


def _is_only_courtesy(text: str) -> bool:
    words = [w for w in text.split() if w]
    return not words or all(w in _COURTESY_WORDS for w in words)


def parse_voice_command(
    transcript: str,
    *,
    wake_word: str,
    triggers: Dict[str, TriggerEntry],
) -> Optional[VoiceCommand]:
    """
    Interpret a Spanish voice transcript into an actionable VoiceCommand.

    Priority:
      1. Wake word detected (e.g., "El pichula"):
         - Followed by a control verb ("para", "salta", "pausa", "sigue") -> control command
         - Followed by a query ("El pichula pon linkin park") -> play matching trigger or YouTube search
         - Spoken alone ("El pichula") -> play mapped trigger for wake_word (or search wake_word)
      2. Any configured keyword trigger from triggers.json detected directly in the phrase.
    """
    norm_text = normalize_text(transcript)
    if not norm_text:
        return None

    norm_wake = normalize_text(wake_word)
    norm_triggers: Dict[str, TriggerEntry] = {
        normalize_text(k): v for k, v in triggers.items() if normalize_text(k)
    }

    wake_span = _find_phrase_span(norm_text, norm_wake, allow_fuzzy=True, fuzzy_threshold=0.75)
    if wake_span is not None:
        words = norm_text.split()
        after_words = words[wake_span[1] :]
        after_text = " ".join(after_words).strip()

        # Case 1A: Wake word + control word (e.g., "el pichula para", "el pichula skipea esta canción", "el pichula dame la cuenta")
        if after_words:
            if any(phrase in after_text for phrase in _COUNT_PHRASES):
                return VoiceCommand(
                    action="count",
                    raw_text=transcript,
                    matched_keyword=wake_word,
                    source="control",
                )
            first_meaningful = next((w for w in after_words if w not in _COURTESY_WORDS), "")
            if first_meaningful in _CONTROL_ALIASES and len(after_words) <= 6:
                return VoiceCommand(
                    action=_CONTROL_ALIASES[first_meaningful],
                    raw_text=transcript,
                    matched_keyword=wake_word,
                    source="control",
                )

        # Case 1B: Wake word + play action + song/video prompt
        # e.g., "El pichula, pone Linkin Park" / "El pichula, reproduce esta canción..."
        # If the wake word was repeated inside the same clip, trim before the repetition
        # so we don't send duplicated wake words into the YouTube search query.
        repeat_span = _find_phrase_span(after_text, norm_wake, allow_fuzzy=True, fuzzy_threshold=0.78)
        if repeat_span is not None:
            before_repeat = " ".join(after_words[: repeat_span[0]]).strip()
            after_repeat = " ".join(after_words[repeat_span[1] :]).strip()
            after_text = after_repeat if _extract_play_query(after_repeat) else before_repeat

        cleaned_query = _extract_play_query(after_text)
        if cleaned_query and not _is_only_courtesy(cleaned_query) and len(cleaned_query) >= 2:
            # Check if the requested title matches a saved trigger first
            if cleaned_query in norm_triggers:
                entry = norm_triggers[cleaned_query]
                return VoiceCommand(
                    action="play",
                    raw_text=transcript,
                    matched_keyword=entry.keyword,
                    query=entry.query,
                    source="trigger",
                )
            return VoiceCommand(
                action="play",
                raw_text=transcript,
                matched_keyword=wake_word,
                query=cleaned_query,
                source="dynamic",
            )

        # Case 1C: Wake word spoken without a play verb -> ONLY fire if an explicit
        # fixed trigger was saved for wake_word in triggers.json (avoids accidental
        # triggers during casual conversation).
        if norm_wake in norm_triggers and (not after_text or _is_only_courtesy(after_text)):
            entry = norm_triggers[norm_wake]
            return VoiceCommand(
                action="play",
                raw_text=transcript,
                matched_keyword=entry.keyword,
                query=entry.query,
                source="trigger",
            )

        return None

    # Case 2: Direct trigger keyword match (longest keywords first)
    for norm_key, entry in sorted(norm_triggers.items(), key=lambda kv: len(kv[0]), reverse=True):
        span = _find_phrase_span(
            norm_text,
            norm_key,
            allow_fuzzy=(len(norm_key) >= 6),
            fuzzy_threshold=0.84,
        )
        if span is not None:
            return VoiceCommand(
                action="play",
                raw_text=transcript,
                matched_keyword=entry.keyword,
                query=entry.query,
                source="trigger",
            )

    return None


def has_wake_word_with_payload(
    transcript: str,
    *,
    wake_word: str,
    triggers: Optional[Dict[str, TriggerEntry]] = None,
) -> bool:
    """
    In hybrid STT mode (local gate -> Groq cloud refiner), return True ONLY when
    local Whisper detected the wake word + a play action + song query
    (e.g., 'El pichula, pone ...').

    Normal chat, casual mentions without a play verb, and short control commands
    ('salta', 'para', 'pausa', 'sigue') return False -> 0 cloud API calls.
    """
    cmd = parse_voice_command(
        transcript,
        wake_word=wake_word,
        triggers=triggers or {},
    )
    return cmd is not None and cmd.action == "play" and cmd.source == "dynamic"


def build_refiner_prompt(wake_word: str) -> str:
    """Bilingual hint for Stage-2 cloud refinement (Groq whisper-large-v3-turbo)."""
    return (
        f"{wake_word.strip()}, pone. "
        "Petición de canción o artista de YouTube (nombres en español o inglés)."
    )


def build_whisper_prompt(wake_word: str, triggers: Dict[str, TriggerEntry]) -> str:
    """
    Build a concise vocabulary hint so Whisper spells custom keywords (like 'Pichula')
    properly without giving it full command templates that it could hallucinate on silence.
    """
    keywords = [wake_word.strip()]
    for entry in triggers.values():
        if entry.keyword and entry.keyword.lower() != wake_word.strip().lower():
            keywords.append(entry.keyword)
    joined = ", ".join(dict.fromkeys(keywords))
    return f"{joined}."
