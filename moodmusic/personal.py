"""Teach it your face: a small correction learned on your own computer, from about a minute of video.

People rest and smile differently. The shared network stays as it is; a linear layer on top of its last
hidden layer learns only the difference for you. It is fitted with plain NumPy in a few milliseconds,
pulled towards "no change", and kept only if it also wins on frames it did not learn from.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "my_face.npz"
PULL_BACK = 0.02  # strength of "no change"
MIN_FRAMES = 12  # per mood, before learning makes sense


@dataclass
class Lesson:
    before: float  # share of held-out frames the shared network got right, averaged over the moods
    after: float  # the same with your correction
    kept: bool
    frames: int


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - x.max(1, keepdims=True))
    return x / x.sum(1, keepdims=True)


def fit(hidden: np.ndarray, logits: np.ndarray, truth: np.ndarray, steps: int = 400, rate: float = 0.5):
    """Regularised logistic regression that starts from the network's own logits."""
    size = np.sqrt((hidden**2).sum(1).mean()) or 1.0
    h, goal = hidden / size, np.eye(logits.shape[1])[truth]
    weight = (1 / np.bincount(truth, minlength=logits.shape[1]).clip(1))[truth][:, None]
    weight = weight / weight.sum()
    a, b = np.zeros((h.shape[1], logits.shape[1])), np.zeros(logits.shape[1])
    for _ in range(steps):
        miss = (softmax(logits + h @ a + b) - goal) * weight
        a -= rate * (h.T @ miss + PULL_BACK * a)
        b -= rate * (miss.sum(0) + PULL_BACK * b)
    return (a / size).astype(np.float32), b.astype(np.float32)


def balanced(answer: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([np.mean(answer[truth == c] == c) for c in np.unique(truth)]))


def teach(net, recordings: dict[str, np.ndarray], path: Path | str = DEFAULT_PATH) -> Lesson:
    """``recordings``: mood -> (frames, 468, 2+) pixels in the order they were filmed.

    Neighbouring video frames are nearly the same picture, so the test is the last third of every
    recording, never a random third.
    """
    recordings = {k: v for k, v in recordings.items() if k in net.labels and len(v) >= MIN_FRAMES}
    if len(recordings) < 2:
        raise ValueError(f"Record at least two moods, {MIN_FRAMES} frames each.")
    hidden, logits, truth, late = [], [], [], []
    for mood, points in recordings.items():
        h, z = net.inside(points)
        hidden.append(h)
        logits.append(z)
        truth.append(np.full(len(h), net.labels.index(mood)))
        late.append(np.arange(len(h)) >= len(h) * 2 / 3)
    hidden, logits, truth, late = map(np.concatenate, (hidden, logits, truth, late))
    a, b = fit(hidden[~late], logits[~late], truth[~late])
    before = balanced(logits[late].argmax(1), truth[late])
    after = balanced((logits[late] + hidden[late] @ a + b).argmax(1), truth[late])
    kept = after > before
    if kept:
        a, b = fit(hidden, logits, truth)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, a=a, b=b, stamp=net.stamp)
        net.wear(a, b)
    return Lesson(before, after, kept, len(truth))


def put_on(net, path: Path | str = DEFAULT_PATH) -> bool:
    """Load the saved correction, if there is one and it belongs to this version of the network."""
    try:
        with np.load(path) as f:
            if str(f["stamp"]) != net.stamp:
                return False
            net.wear(f["a"], f["b"])
            return True
    except (FileNotFoundError, KeyError, ValueError):
        return False


def forget(net, path: Path | str = DEFAULT_PATH) -> None:
    Path(path).unlink(missing_ok=True)
    net.wear(None, None)
