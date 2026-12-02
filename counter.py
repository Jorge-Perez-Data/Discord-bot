from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

from matcher import normalize_text

_PICHULA_PATTERN = re.compile(r"\bpichulas?\b")


def count_pichula_occurrences(text: str) -> int:
    """Count occurrences of 'pichula' (or 'pichulas', accent/case-insensitive)."""
    norm = normalize_text(text)
    if not norm:
        return 0
    return len(_PICHULA_PATTERN.findall(norm))


@dataclass
class CountUpdate:
    previous_count: int
    new_count: int
    crossed_over_100: bool


class PichulaCounterStore:
    """Persists per-guild, per-user 'pichula' word counts in counts.json."""

    def __init__(self, path: Path):
        self.path = path
        self._data: Dict[str, Dict[str, Dict[str, object]]] = {}
        self.reload()

    def reload(self) -> None:
        self._data = {}
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        guilds = raw.get("guilds", {}) if isinstance(raw, dict) else {}
        if isinstance(guilds, dict):
            self._data = guilds

    def get_count(self, guild_id: int, user_id: int) -> int:
        guild_bucket = self._data.get(str(guild_id), {})
        user_entry = guild_bucket.get(str(user_id), {})
        try:
            return int(user_entry.get("count", 0))
        except (TypeError, ValueError):
            return 0

    def add(self, guild_id: int, user_id: int, amount: int, *, display_name: str = "") -> CountUpdate:
        if amount <= 0:
            current = self.get_count(guild_id, user_id)
            return CountUpdate(previous_count=current, new_count=current, crossed_over_100=False)

        g_key = str(guild_id)
        u_key = str(user_id)
        guild_bucket = self._data.setdefault(g_key, {})
        entry = guild_bucket.setdefault(u_key, {"name": display_name, "count": 0})

        prev = int(entry.get("count", 0))
        new_total = prev + amount
        entry["count"] = new_total
        if display_name:
            entry["name"] = display_name

        self.save()
        return CountUpdate(
            previous_count=prev,
            new_count=new_total,
            crossed_over_100=(prev <= 100 < new_total),
        )

    def top(self, guild_id: int, limit: int = 10) -> list[Tuple[int, str, int]]:
        guild_bucket = self._data.get(str(guild_id), {})
        rows: list[Tuple[int, str, int]] = []
        for uid_str, entry in guild_bucket.items():
            try:
                rows.append((int(uid_str), str(entry.get("name", uid_str)), int(entry.get("count", 0))))
            except (TypeError, ValueError):
                continue
        rows.sort(key=lambda r: r[2], reverse=True)
        return rows[:limit]

    def save(self) -> None:
        payload = {"guilds": self._data}
        tmp_path = self.path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(self.path)
