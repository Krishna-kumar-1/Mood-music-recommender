"""The mood network, run with NumPy alone.

Training needs TensorFlow (``train.py``). Using the result is four matrix products, so the app
does not make anybody install half a gigabyte to read a face.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import measure, vector
from .gestures import pose_mood

WEIGHTS = Path(__file__).parent / "data" / "model.npz"


@dataclass
class Reading:
    mood: str
    probs: dict[str, float]  # the network's own answer for the five face moods
    measures: dict[str, float]
    reason: str
    pose: bool = False  # True when a rule about the pose decided, not the network


class MoodNet:
    def __init__(self, path: Path | str = WEIGHTS):
        with np.load(path) as f:
            self.labels = [str(x) for x in f["labels"]]
            self.template = f["template"].astype(np.float64)
            self.mean, self.axes = f["mean"].astype(np.float32), f["axes"].astype(np.float32)
            n = sum(k.startswith("w") for k in f.files)
            self.layers = [(f[f"w{i}"].astype(np.float32), f[f"b{i}"].astype(np.float32)) for i in range(n)]

        self.stamp = hashlib.sha256(b"".join(w.tobytes() for w, _ in self.layers)).hexdigest()[:12]
        self._mine: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def size(self) -> int:
        return self.mean.size + self.axes.size + sum(w.size + b.size for w, b in self.layers)

    def wear(self, a: np.ndarray | None, b: np.ndarray | None) -> None:
        """Use a personal correction (see ``personal.py``), or take it off with None."""
        self._mine = None if a is None else (a, b)

    @property
    def personal(self) -> bool:
        return self._mine is not None

    def inside(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(n, 468, 2+) pixels -> the last hidden layer and the raw scores of the shared network."""
        x = (vector(np.asarray(points, np.float64), self.template).astype(np.float32) - self.mean) @ self.axes
        for w, b in self.layers[:-1]:
            x = np.maximum(x @ w + b, 0)
        w, b = self.layers[-1]
        return x, x @ w + b

    def predict(self, points: np.ndarray) -> np.ndarray:
        """(n, 468, 2+) pixels -> (n, 5) probabilities, in the order of ``labels``."""
        hidden, scores = self.inside(points)
        if self._mine:
            scores = scores + hidden @ self._mine[0] + self._mine[1]
        x = np.exp(scores - scores.max(1, keepdims=True))
        return x / x.sum(1, keepdims=True)

    def read(self, face: np.ndarray, hands: list[np.ndarray] | None = None) -> Reading:
        """One face (468, 2+) and any hands (21, 2+), in pixels."""
        probs = dict(zip(self.labels, map(float, self.predict(face[None])[0])))
        m = measure(face)
        if pose := pose_mood(face, m, probs, hands or []):
            return Reading(pose[0], probs, m, pose[1], True)
        mood = max(probs, key=probs.get)
        return Reading(mood, probs, m, explain(mood, m))


def explain(mood: str, m: dict[str, float]) -> str:
    """What a person would point at, taken from the measurements, never from the network."""
    seen = []
    if m["smile"] > 0.012:
        seen.append("mouth corners up")
    elif m["smile"] < -0.004:
        seen.append("mouth corners down")
    if m["jaw"] > 0.06:
        seen.append("mouth open")
    if m["brow"] > 0.145:
        seen.append("brows raised")
    elif m["brow"] < 0.12:
        seen.append("brows lowered")
    return ", ".join(seen) or ("relaxed face" if mood == "neutral" else "the whole face together")
