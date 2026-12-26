"""The nine moods, and where each one sits on the valence-energy plane.

Valence: 0 unpleasant to 1 pleasant. Energy: 0 calm to 1 excited. This is the "circumplex" map
that emotion research has used since Russell (1980); songs in ``data/songs.csv`` live on the same map.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Mood:
    key: str
    name: str
    emoji: str
    colour: str
    valence: float
    energy: float
    tag: str  # the kind of song that suits it
    how: str  # how to show it to the camera


MOODS = {
    m.key: m
    for m in (
        Mood("happy", "Happy", "😊", "#FFC23C", 0.88, 0.78, "dance", "Smile"),
        Mood("sad", "Sad", "😢", "#5B8DEF", 0.18, 0.32, "sad", "Mouth corners down, inner brows up"),
        Mood("angry", "Angry", "😠", "#FF5A4E", 0.32, 0.92, "angry", "Brows down, lips tight"),
        Mood("surprised", "Surprised", "😮", "#B07CFF", 0.84, 0.86, "dance", "Brows up, mouth a little open"),
        Mood("shocked", "Shocked", "😱", "#FF7AC6", 0.62, 0.94, "workout", "Jaw dropped wide"),
        Mood("romantic", "Romantic", "❤️", "#FF6F91", 0.70, 0.44, "romantic", "Smile with your head tilted"),
        Mood("energy", "Energy", "⚡", "#36E2A0", 0.72, 0.95, "workout", "Both hands up"),
        Mood("not_ok", "Not OK", "😔", "#7E8AA8", 0.50, 0.26, "calm", "One hand on your forehead"),
        Mood("neutral", "Neutral", "😐", "#4FD0E0", 0.58, 0.44, "calm", "Relax your face"),
    )
}
FACE_MOODS = ("angry", "happy", "neutral", "sad", "surprised")  # what the network was trained on
LIFTABLE = ("sad", "angry", "not_ok")  # moods a listener may want to move away from
LIFT_TARGET = (0.88, 0.70)
