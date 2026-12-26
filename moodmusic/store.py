"""What the app remembers, in one JSON file on your own computer (``data/user_history.json``)."""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .recommend import Song, Taste

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "user_history.json"
PLATFORMS = ("YouTube", "YouTube Music", "Spotify")


@dataclass
class Profile:
    language: str = "Hindi"
    star: str = ""
    platform: str = "YouTube"
    votes: dict[str, list[float]] = field(default_factory=dict)
    log: list[dict] = field(default_factory=list)
    version: int = 2

    @property
    def taste(self) -> Taste:
        return Taste(self.votes)

    @property
    def recent(self) -> list[str]:
        return [e["key"] for e in self.log[:12] if e.get("key")]

    def note(self, song: Song, mood: str, action: str) -> None:
        """Remember that a song was ``liked`` or ``skipped``."""
        self.taste.learn(song, action != "skipped")
        now = dt.datetime.now().isoformat(sep=" ", timespec="minutes")
        self.log.insert(0, {"when": now, "mood": mood, "action": action, "title": song.title,
                            "artist": song.artists[0], "language": song.language, "key": song.key})  # fmt: skip
        del self.log[60:]


def load(path: Path | str = DEFAULT_PATH) -> Profile:
    try:
        raw = json.loads(Path(path).read_text("utf-8"))
        return _upgrade(raw) if raw.get("version") != 2 else Profile(**raw)
    except FileNotFoundError:
        return Profile()
    except (ValueError, TypeError, AttributeError):  # damaged file: keep it aside, start clean
        Path(path).replace(Path(path).with_suffix(".broken.json"))
        return Profile()


def save(profile: Profile, path: Path | str = DEFAULT_PATH) -> None:
    """Write to a temporary file first, so a crash can never leave half a history behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(asdict(profile), f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _upgrade(old: dict) -> Profile:
    """Histories written by version 1 keep working: favourites become a small head start."""
    p = Profile(
        language=old.get("last_language", "Hindi"),
        star=old.get("last_actor", ""),
        platform=old.get("last_platform", "YouTube"),
    )
    if old.get("history"):  # v1 filled the lists with defaults, only a used history says anything
        for h in old["history"]:
            for f in (f"star:{h.get('actor')}", f"language:{h.get('language')}"):
                if "None" not in f and "Any Artist" not in f:
                    p.votes.setdefault(f, [0.0, 0.0])[0] += 0.35
    return p
