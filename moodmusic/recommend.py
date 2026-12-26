"""From a mood to a playlist.

Every song sits on the valence-energy map. A playlist is a walk across that map: *stay* keeps to
your mood, *lift* starts exactly where you are and moves a little brighter with each song. What you
like and skip is learned per artist, film star and language with Thompson sampling.
"""

from __future__ import annotations

import csv
import math
import random
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, quote_plus

from .moods import LIFT_TARGET, MOODS

CATALOGUE = Path(__file__).parent / "data" / "songs.csv"
PULL = 3.0  # how strongly learned taste bends the ranking
WIDTH = 0.17  # how far on the map a song may be before it stops feeling right


@dataclass(frozen=True)
class Song:
    title: str
    artists: tuple[str, ...]
    film: str
    actors: tuple[str, ...]
    language: str
    valence: float
    energy: float
    tags: frozenset[str]

    @property
    def key(self) -> str:
        return f"{self.title}|{self.artists[0]}"

    @property
    def stars(self) -> tuple[str, ...]:
        return self.artists + self.actors

    @property
    def query(self) -> str:
        film = "" if self.film in ("", self.title) else f" {self.film}"
        return f"{self.title} {self.artists[0]}{film}"

    def link(self, platform: str = "YouTube") -> str:
        return search_link(self.query, platform)


def search_link(query: str, platform: str) -> str:
    if platform == "Spotify":
        return f"https://open.spotify.com/search/{quote(query, safe='')}"
    if platform == "YouTube Music":
        return f"https://music.youtube.com/search?q={quote_plus(query)}"
    return f"https://www.youtube.com/results?search_query={quote_plus(query)}"


@lru_cache(maxsize=1)
def catalogue() -> tuple[Song, ...]:
    split = lambda s: tuple(x.strip() for x in s.split(";") if x.strip())  # noqa: E731
    with open(CATALOGUE, encoding="utf-8", newline="") as f:
        return tuple(
            Song(
                r["title"],
                split(r["artists"]),
                r["film"],
                split(r["actors"]),
                r["language"],
                float(r["valence"]),
                float(r["energy"]),
                frozenset(split(r["tags"])),
            )  # fmt: skip
            for r in csv.DictReader(f)
        )


def languages() -> list[str]:
    return list(dict.fromkeys(s.language for s in catalogue()))


def stars(language: str | None = None) -> list[str]:
    """Singers and film stars, the ones with most songs first."""
    count: dict[str, int] = {}
    for s in catalogue():
        if language in (None, "", s.language):
            for who in dict.fromkeys(s.stars):
                count[who] = count.get(who, 0) + 1
    return sorted(count, key=lambda w: (-count[w], w))


@dataclass
class Taste:
    """Likes and skips per feature, e.g. ``artist:Arijit Singh`` -> [3, 1]."""

    votes: dict[str, list[float]] = field(default_factory=dict)

    @staticmethod
    def features(song: Song) -> list[str]:
        return list(dict.fromkeys(f"star:{w}" for w in song.stars)) + [f"language:{song.language}"]

    def learn(self, song: Song, liked: bool, weight: float = 1.0) -> None:
        for f in self.features(song):
            v = self.votes.setdefault(f, [0.0, 0.0])
            v[0 if liked else 1] += weight

    def sample(self, song: Song, rng: random.Random) -> float:
        """How much you might enjoy this song: 1 is "no opinion", above is better.

        One draw from the Beta belief about each feature. Unknown features vary, which is what makes
        the app try new artists; known ones settle on what you showed it.
        """
        pull = 0.0
        for f in self.features(song):
            up, down = self.votes.get(f, (0.0, 0.0))
            pull += rng.betavariate(2 + up, 2 + down) - 0.5
        return math.exp(PULL * pull)

    def favourite(self, song: Song) -> str | None:
        best = max(self.features(song), key=lambda f: self.votes.get(f, (0, 0))[0] - self.votes.get(f, (0, 0))[1])
        up, down = self.votes.get(best, (0, 0))
        return best.split(":", 1)[1] if up - down >= 1 else None


@dataclass(frozen=True)
class Pick:
    song: Song
    target: tuple[float, float]  # where on the map this step of the playlist wanted to be
    why: str


def path(start: tuple[float, float], steps: int, lift: bool) -> list[tuple[float, float]]:
    if not lift or steps < 2:
        return [start] * steps
    ease = [(1 - math.cos(math.pi * i / (steps - 1))) / 2 for i in range(steps)]
    return [tuple(a + (b - a) * t for a, b in zip(start, LIFT_TARGET)) for t in ease]


class Playlist:
    """Six (or n) picks along a path. Keeps what it needs to swap one song without touching the rest."""

    def __init__(
        self,
        mood: str,
        *,
        language: str | None = None,
        star: str | None = None,
        lift: bool = False,
        taste: Taste | None = None,
        recent: Iterable[str] = (),
        n: int = 6,
        seed: int | None = None,
    ):
        self.mood, self.lift, self.star = MOODS[mood], lift, (star or "").strip().casefold()
        self.taste, self.recent, self.rng = taste or Taste(), set(recent), random.Random(seed)
        self.pool = [s for s in catalogue() if not language or s.language == language]
        self.targets = path((self.mood.valence, self.mood.energy), n, lift)
        self.picks: list[Pick] = []
        draws = {s.key: self.taste.sample(s, self.rng) for s in self.pool}
        for i in range(min(n, len(self.pool))):
            self.picks.append(self._best(i, self.picks, draws))

    def swap(self, i: int) -> None:
        """Replace song ``i`` (it was skipped) with the next best one for the same spot."""
        self.recent.add(self.picks[i].song.key)
        others = self.picks[:i] + self.picks[i + 1 :]
        if len(self.pool) > len(self.picks):
            draws = {s.key: self.taste.sample(s, self.rng) for s in self.pool}
            self.picks[i] = self._best(i, others, draws, avoid=self.picks[i].song.key)

    def _best(self, i: int, others: list[Pick], draws: dict[str, float], avoid: str = "") -> Pick:
        v, e = self.targets[i]
        taken = {p.song.key for p in others} | {avoid}
        kind = not self.lift or i < len(self.targets) / 3  # a lifting playlist leaves the mood behind

        def score(s: Song) -> float:
            fit = math.exp(-((s.valence - v) ** 2 + (s.energy - e) ** 2) / (2 * WIDTH**2))
            is_star = bool(self.star) and any(self.star == w.casefold() for w in s.stars)
            same_artist = sum(bool(set(s.artists) & set(p.song.artists)) for p in others)
            same_film = sum(bool(s.film) and s.film == p.song.film for p in others)
            return (
                fit * (1 + 0.35 * (kind and self.mood.tag in s.tags) + 0.9 * is_star) * draws[s.key]
                - 0.16 * (0 if is_star else same_artist)
                - 0.12 * same_film
                - 0.45 * (s.key in self.recent)
            )

        song = max((s for s in self.pool if s.key not in taken), key=score)
        return Pick(song, (v, e), self._why(song, i))

    def _why(self, song: Song, i: int) -> str:
        if match := next((w for w in song.stars if w.casefold() == self.star), None):
            return f"with {match}, your pick"
        if fav := self.taste.favourite(song):
            return f"you liked {fav} before"
        if self.lift:
            return "starts where you are" if i == 0 else "brighter" if i >= len(self.targets) - 2 else "one step up"
        return f"{self.mood.tag} song" if self.mood.tag in song.tags else "same spot on the mood map"


def recommend(mood: str, **options) -> list[Pick]:
    return Playlist(mood, **options).picks
