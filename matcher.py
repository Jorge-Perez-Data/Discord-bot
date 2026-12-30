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
    "oe ",
    "ey ",
    "eh ",
    "please ",
    "pls ",
    "ya ",
    "dale ",
    "weon ",
    "wn ",
    "po ",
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
    "poni ",
    "buscame ",
    "busca ",
    "buscar ",
    "tocame ",
    "toca ",
    "tocar ",
    "colocame ",
    "coloca ",
    "colocar ",
    "tirame ",
    "tirate ",
    "tirale ",
    "tira ",
    "tirar ",
    "sueltame ",
    "suelta ",
    "mandame ",
    "mandale ",
    "manda ",
    "play ",
)

_PLAY_ACTION_WORDS = frozenset(p.strip() for p in _PLAY_ACTION_PREFIXES)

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

_COURTESY_WORDS = {"por", "favor", "porfa", "porfis", "pls", "please", "oye", "oe", "eh", "ey"}

_CONTROL_LEAD_FILLERS = _COURTESY_WORDS | {
    "me",
    "puedes",
    "podrias",
    "ya",
    "dale",
    "weon",
    "wn",
    "po",
    "a",
    "ver",
}

# Strict tail whitelist for ambiguous single-word controls ("para", "cambia",
# "sigue", "salta", "corta") when NOT matched by an explicit media phrase in
# _CONTROL_PHRASES. Using a whitelist instead of a blacklist prevents everyday
# Spanish phrases ("para hacerlo", "para entrar", "sigue jugando", "cambia de arma",
# "salta ahí", "corta el cable") from falsely triggering stop/skip/resume.
_AMBIGUOUS_CONTROL_TAIL_WORDS = frozenset(
    {
        "ya",
        "ahora",
        "altiro",
        "altoque",
        "por",
        "favor",
        "porfa",
        "porfis",
        "pls",
        "please",
        "weon",
        "wn",
        "po",
        "todo",
        "nomas",
    }
)

_CONTROL_ALIASES: Dict[str, ActionType] = {
    # Stop
    "para": "stop",
    "parar": "stop",
    "parala": "stop",
    "paralo": "stop",
    "parate": "stop",
    "parame": "stop",
    "detente": "stop",
    "deten": "stop",
    "detenla": "stop",
    "detenlo": "stop",
    "detener": "stop",
    "corta": "stop",
    "cortala": "stop",
    "cortalo": "stop",
    "cortame": "stop",
    "cortar": "stop",
    "apaga": "stop",
    "apagala": "stop",
    "apagalo": "stop",
    "apagar": "stop",
    "frena": "stop",
    "frenala": "stop",
    "frenalo": "stop",
    "frenar": "stop",
    "quitala": "stop",
    "quitalo": "stop",
    "sacala": "stop",
    "sacalo": "stop",
    "basta": "stop",
    "callate": "stop",
    "silencio": "stop",
    "stop": "stop",
    # Skip
    "salta": "skip",
    "saltas": "skip",
    "saltar": "skip",
    "saltala": "skip",
    "saltalo": "skip",
    "saltate": "skip",
    "saltame": "skip",
    "siguiente": "skip",
    "siguente": "skip",
    "proxima": "skip",
    "proximo": "skip",
    "cambia": "skip",
    "cambias": "skip",
    "cambiar": "skip",
    "cambiala": "skip",
    "cambialo": "skip",
    "cambiame": "skip",
    "pasala": "skip",
    "pasalo": "skip",
    "skipea": "skip",
    "skipe": "skip",
    "skipeas": "skip",
    "skipeo": "skip",
    "skipear": "skip",
    "skipeala": "skip",
    "skipealo": "skip",
    "skipeate": "skip",
    "skipeame": "skip",
    "skippea": "skip",
    "skippe": "skip",
    "skippeas": "skip",
    "skippear": "skip",
    "skippeala": "skip",
    "skippealo": "skip",
    "skipia": "skip",
    "skipiar": "skip",
    "skipiala": "skip",
    "skipa": "skip",
    "skipar": "skip",
    "skip": "skip",
    "skips": "skip",
    "esquipea": "skip",
    "esquipe": "skip",
    "esquipeas": "skip",
    "esquipeo": "skip",
    "esquipear": "skip",
    "esquipeala": "skip",
    "esquipealo": "skip",
    "esquipia": "skip",
    "esquipiar": "skip",
    "esquipa": "skip",
    "esquipar": "skip",
    "quipea": "skip",
    "quipe": "skip",
    "quipa": "skip",
    "next": "skip",
    # Pause
    "pausa": "pause",
    "pausar": "pause",
    "pausala": "pause",
    "pausalo": "pause",
    "pausame": "pause",
    "pause": "pause",
    # Resume
    "sigue": "resume",
    "siguela": "resume",
    "siguelo": "resume",
    "continua": "resume",
    "continuala": "resume",
    "continualo": "resume",
    "continuar": "resume",
    "reanuda": "resume",
    "reanudala": "resume",
    "reanudalo": "resume",
    "reanudar": "resume",
    "despausa": "resume",
    "despausar": "resume",
    "despausala": "resume",
    "despausalo": "resume",
    "resume": "resume",
    # Count (avoid bare "cuenta" as a standalone trigger; require explicit phrases like "dame la cuenta")
    "count": "count",
    "counts": "count",
    "account": "count",
    "caunt": "count",
    "contador": "count",
    "conteo": "count",
}

_CONTROL_PHRASES: Tuple[Tuple[str, ActionType], ...] = (
    ("pon la siguiente", "skip"),
    ("pone la siguiente", "skip"),
    ("poneme la siguiente", "skip"),
    ("pon otra", "skip"),
    ("pone otra", "skip"),
    ("poneme otra", "skip"),
    ("otra cancion", "skip"),
    ("otro tema", "skip"),
    ("siguiente cancion", "skip"),
    ("siguiente tema", "skip"),
    ("pasa a la siguiente", "skip"),
    ("cambia de cancion", "skip"),
    ("cambia de tema", "skip"),
    ("cambia el tema", "skip"),
    ("cambia este tema", "skip"),
    ("cambia la cancion", "skip"),
    ("cambia esta cancion", "skip"),
    ("cambia la musica", "skip"),
    ("cambia esta", "skip"),
    ("salta la cancion", "skip"),
    ("salta esta cancion", "skip"),
    ("salta el tema", "skip"),
    ("salta este tema", "skip"),
    ("salta el video", "skip"),
    ("salta esta", "skip"),
    ("skipea la cancion", "skip"),
    ("skipea esta", "skip"),
    ("esquipe de la", "skip"),
    ("que bea", "skip"),
    ("pon pausa", "pause"),
    ("pone pausa", "pause"),
    ("ponle pausa", "pause"),
    ("poner pausa", "pause"),
    ("pon en pausa", "pause"),
    ("pone en pausa", "pause"),
    ("ponle en pausa", "pause"),
    ("quita pausa", "resume"),
    ("quita la pausa", "resume"),
    ("saca pausa", "resume"),
    ("saca la pausa", "resume"),
    ("sigue la musica", "resume"),
    ("sigue con la musica", "resume"),
    ("sigue la cancion", "resume"),
    ("sigue con la cancion", "resume"),
    ("dale play", "resume"),
    ("pon play", "resume"),
    ("pone play", "resume"),
    ("quita la musica", "stop"),
    ("quita esta musica", "stop"),
    ("saca la musica", "stop"),
    ("saca esta musica", "stop"),
    ("quita la cancion", "stop"),
    ("saca la cancion", "stop"),
    ("para la musica", "stop"),
    ("para esta musica", "stop"),
    ("para esa musica", "stop"),
    ("para la cancion", "stop"),
    ("para esta cancion", "stop"),
    ("para esa cancion", "stop"),
    ("para el tema", "stop"),
    ("para este tema", "stop"),
    ("para ese tema", "stop"),
    ("para el video", "stop"),
    ("para este video", "stop"),
    ("para ese video", "stop"),
    ("para el audio", "stop"),
    ("para este audio", "stop"),
    ("para la wea", "stop"),
    ("para el bot", "stop"),
    ("corta la musica", "stop"),
    ("corta esta musica", "stop"),
    ("corta la cancion", "stop"),
    ("corta esta cancion", "stop"),
    ("corta el tema", "stop"),
    ("corta el video", "stop"),
    ("corta la wea", "stop"),
    ("pasa la cancion", "skip"),
    ("pasa este tema", "skip"),
    ("pasa esta cancion", "skip"),
)

# Restrict fuzzy control matching to distinctive roots (>=6 chars) to prevent false
# positives on everyday words like "equipo", "falta", "cuentos", "pasta", "carta".
_FUZZY_CONTROL_KEYS = (
    "skipea",
    "skipear",
    "skipeala",
    "skippea",
    "skippear",
    "esquipea",
    "esquipear",
    "siguiente",
    "detente",
    "detener",
    "reanuda",
    "reanudar",
    "despausa",
    "despausar",
    "contador",
)

# Conversational verbs that are only safe right after the wake word in short commands
_AMBIGUOUS_SINGLE_CONTROLS = frozenset({"para", "cambia", "sigue", "salta", "corta"})

# Only unambiguous commands may appear BEFORE the wake word ("skipea, el pichula")
_PRE_WAKE_SAFE_WORDS = frozenset(
    {
        "skipea",
        "skippea",
        "esquipea",
        "skip",
        "skipeala",
        "saltala",
        "detente",
        "stop",
        "pausa",
        "pausala",
        "despausa",
        "reanuda",
        "silencio",
        "callate",
        "count",
    }
)

_COUNT_PHRASES = (
    "dame la cuenta",
    "dime la cuenta",
    "pasa la cuenta",
    "pasame la cuenta",
    "muestrame la cuenta",
    "ver la cuenta",
    "cuantas veces",
    "cuanto llevo",
    "cuantas llevo",
    "mi contador",
    "el contador",
    "mi count",
    "el count",
    "dame el count",
    "dime el count",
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
            # Guard against drastically shorter/longer words falsely matching (e.g. "chula" vs "pichula")
            if abs(len(window) - len(norm_phrase)) > max(2, len(norm_phrase) // 4):
                continue
            if n == 1 and len(window) < len(norm_phrase) - 1:
                continue
            ratio = SequenceMatcher(None, window, norm_phrase).ratio()
            if ratio >= fuzzy_threshold and ratio > best_ratio:
                best_ratio = ratio
                best_span = (i, i + n)
        if best_span is not None:
            return best_span

    # 3. If phrase starts with an article (e.g., "el pichula"), also match core word ("pichula")
    # when the core is distinctive (>= 6 chars), using a strict threshold so unrelated words
    # like "pelicula" (0.80) or "chula" (0.83) do NOT trigger false positives.
    for article in _LEAD_ARTICLES:
        if norm_phrase.startswith(article):
            core = norm_phrase[len(article) :].strip()
            if len(core) >= 6:
                return _find_phrase_span(
                    norm_text,
                    core,
                    allow_fuzzy=True,
                    fuzzy_threshold=max(fuzzy_threshold, 0.85),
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


def _match_control_action(
    words: list[str],
    *,
    pre_wake: bool = False,
    before_words: Optional[list[str]] = None,
) -> Optional[ActionType]:
    """
    Match control actions ('skip', 'stop', 'pause', 'resume', 'count') from
    normalized words spoken after (or just before) the wake word.
    Handles natural filler prefixes, multi-word phrases, and Whisper phonetic typos
    while guarding against everyday Spanish false positives.
    """
    if not words:
        return None

    full_text = " ".join(words)
    if any(phrase in full_text for phrase in _COUNT_PHRASES):
        return "count"

    idx = 0
    while idx < len(words) and words[idx] in _CONTROL_LEAD_FILLERS:
        idx += 1
    meaningful = words[idx:]
    if not meaningful:
        return None

    meaningful_text = " ".join(meaningful)
    non_filler_before = [w for w in (before_words or []) if w not in _CONTROL_LEAD_FILLERS]

    if len(meaningful) <= 6:
        for phrase, action in _CONTROL_PHRASES:
            if meaningful_text == phrase or meaningful_text.startswith(f"{phrase} "):
                return action

    if meaningful == ["play"] and not pre_wake and len(non_filler_before) <= 1:
        return "resume"
    if meaningful == ["cuenta"] and not pre_wake and len(non_filler_before) <= 1:
        return "count"

    first = meaningful[0]
    if pre_wake and first not in _PRE_WAKE_SAFE_WORDS:
        return None

    if first in _CONTROL_ALIASES:
        if first in _AMBIGUOUS_SINGLE_CONTROLS:
            # Bare conversational verbs ("para", "cambia", "sigue", "salta", "corta")
            # are only accepted when directly addressing the bot at the start of the
            # clip and followed at most by courtesy/urgency fillers (strict whitelist).
            if len(non_filler_before) > 1:
                return None
            tail = meaningful[1:]
            if len(tail) > 3 or not all(w in _AMBIGUOUS_CONTROL_TAIL_WORDS for w in tail):
                return None
            return _CONTROL_ALIASES[first]
        if len(meaningful) <= 6:
            return _CONTROL_ALIASES[first]

    # Fuzzy fallback only for distinctive control roots (e.g., "skipea" -> "skipeaa", "esquipea")
    if len(first) >= 6 and first not in _PLAY_ACTION_WORDS and len(meaningful) <= 6:
        best_action: Optional[ActionType] = None
        best_ratio = 0.0
        for key in _FUZZY_CONTROL_KEYS:
            ratio = SequenceMatcher(None, first, key).ratio()
            if ratio >= 0.86 and ratio > best_ratio:
                best_ratio = ratio
                best_action = _CONTROL_ALIASES[key]
        if best_action is not None:
            return best_action

    return None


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
         - Followed (or preceded) by a control verb ("skipea", "para", "salta", "pausa", "sigue") -> control command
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

    wake_span = _find_phrase_span(norm_text, norm_wake, allow_fuzzy=True, fuzzy_threshold=0.82)
    if wake_span is not None:
        words = norm_text.split()
        before_words = words[: wake_span[0]]
        after_words = words[wake_span[1] :]
        after_text = " ".join(after_words).strip()

        # Case 1A: Wake word + control word/phrase (e.g., "el pichula para", "el pichula skipea esta canción", "el pichula dame la cuenta")
        if after_words:
            control_action = _match_control_action(
                after_words,
                pre_wake=False,
                before_words=before_words,
            )
            if control_action is not None:
                return VoiceCommand(
                    action=control_action,
                    raw_text=transcript,
                    matched_keyword=wake_word,
                    source="control",
                )

        # Case 1A-bis: Unambiguous control word right BEFORE wake word when nothing follows
        # (e.g., "skipea, el pichula", "para la música, el pichula")
        if before_words and len(before_words) <= 4 and (not after_text or _is_only_courtesy(after_text)):
            pre_action = _match_control_action(before_words, pre_wake=True)
            if pre_action is not None:
                return VoiceCommand(
                    action=pre_action,
                    raw_text=transcript,
                    matched_keyword=wake_word,
                    source="control",
                )

        # Case 1B: Wake word + play action + song/video prompt
        # e.g., "El pichula, pone Linkin Park" / "El pichula, reproduce esta canción..."
        # If the wake word was repeated inside the same clip, trim before the repetition
        # so we don't send duplicated wake words into the YouTube search query.
        repeat_span = _find_phrase_span(after_text, norm_wake, allow_fuzzy=True, fuzzy_threshold=0.84)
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
    In hybrid STT mode (local gate -> Groq cloud refiner), return True when:
      1. Local Whisper detected the wake word + a dynamic play request
         (e.g., 'El pichula, pone ...') so Groq transcribes song/artist names accurately.
      2. Local Whisper detected the speaker directly addressing the bot at the start
         of the utterance ('El pichula <unrecognized words>') so Groq can rescue
         garbled local verbs (e.g., 'skipea' -> 'que vea', 'pon' -> 'con').

    Normal chat, mid-sentence casual mentions, bare wake word, and already-recognized
    control commands ('salta', 'skipea', 'para', 'pausa', 'sigue', 'dame la cuenta')
    return False -> 0 cloud API calls.
    """
    cmd = parse_voice_command(
        transcript,
        wake_word=wake_word,
        triggers=triggers or {},
    )
    if cmd is not None:
        return cmd.action == "play" and cmd.source == "dynamic"

    norm_text = normalize_text(transcript)
    norm_wake = normalize_text(wake_word)
    if not norm_text or not norm_wake:
        return False

    wake_span = _find_phrase_span(norm_text, norm_wake, allow_fuzzy=True, fuzzy_threshold=0.82)
    if wake_span is None:
        return False

    words = norm_text.split()
    before_words = words[: wake_span[0]]
    after_words = words[wake_span[1] :]
    if not after_words or len(after_words) > 8:
        return False
    if _is_only_courtesy(" ".join(after_words)):
        return False

    # Only escalate unparsed clips when the user directly addressed the bot at the start
    # (avoids sending casual mid-sentence mentions like "jaja el pichula vamos a jugar").
    return all(w in _CONTROL_LEAD_FILLERS for w in before_words)


def build_refiner_prompt(wake_word: str) -> str:
    """Concise bilingual vocabulary hint for Stage-2 cloud refinement (Groq whisper-large-v3-turbo)."""
    return (
        f"Asistente de música en español llamado {wake_word.strip()}. "
        "Puede incluir nombres de canciones o artistas en español o inglés y el verbo skipea."
    )


def build_whisper_prompt(wake_word: str, triggers: Dict[str, TriggerEntry]) -> str:
    """
    Keep the Stage-1 Whisper prompt strictly to custom nouns (NOT command lists like
    'pone, skipea, para, count'), because Whisper frequently echoes command-word lists
    on silence/noise and causes false positives.
    """
    keywords = [wake_word.strip()]
    seen_lower = {wake_word.strip().lower()}
    for entry in triggers.values():
        if entry.keyword and entry.keyword.lower() not in seen_lower:
            keywords.append(entry.keyword)
            seen_lower.add(entry.keyword.lower())
    joined = ", ".join(dict.fromkeys(keywords))
    return f"{joined}."
