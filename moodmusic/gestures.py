"""Moods that are poses, not expressions. Plain rules, so the app can say why it chose them."""

from __future__ import annotations

import numpy as np

WIDE_JAW = 0.125  # lip gap as a share of face height
TILT = 9.0  # degrees
FINGERTIPS = [4, 8, 12, 16, 20]


def pose_mood(
    face: np.ndarray, measures: dict[str, float], probs: dict[str, float], hands: list[np.ndarray]
) -> tuple[str, str] | None:
    """Return (mood, reason) when a pose decides the mood, or None to trust the network.

    ``face`` is (468, 2+) and every hand (21, 2+), all in the same pixels.
    """
    top, chin = face[10, 1], face[152, 1]
    left, right = face[:, 0].min(), face[:, 0].max()
    width, height = right - left, chin - top

    def on_forehead(hand: np.ndarray) -> bool:
        tips = hand[FINGERTIPS]
        inside = (tips[:, 0] > left - 0.1 * width) & (tips[:, 0] < right + 0.1 * width)
        high = (tips[:, 1] > top - 0.35 * height) & (tips[:, 1] < face[168, 1])
        return int((inside & high).sum()) >= 2

    if len(hands) == 1 and on_forehead(hands[0]):
        return "not_ok", "one hand on the forehead"
    if len(hands) >= 2 and all(h[:, 1].min() < chin for h in hands[:2]):
        return "energy", "both hands up"
    if measures["jaw"] > WIDE_JAW:
        return "shocked", "jaw wide open"
    if probs.get("happy", 0) > 0.5 and abs(measures["roll"]) > TILT:
        return "romantic", f"a smile with the head tilted {abs(measures['roll']):.0f}°"
    return None
