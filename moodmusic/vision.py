"""Camera pictures in, face and hand points out (MediaPipe Holistic)."""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from .engine import MoodNet, Reading
from .moods import MOODS

_holistic = mp.solutions.holistic
_contours = tuple(_holistic.FACEMESH_CONTOURS)
_mesh = tuple(_holistic.FACEMESH_TESSELATION)
_hand = tuple(mp.solutions.hands.HAND_CONNECTIONS)


class FaceReader:
    """Finds the face and hands in a picture and reads the mood. One per video stream."""

    def __init__(self, net: MoodNet, still: bool = False):
        self.net = net
        self._holistic = _holistic.Holistic(static_image_mode=still, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def read(self, bgr: np.ndarray) -> tuple[Reading | None, np.ndarray | None, list[np.ndarray]]:
        height, width = bgr.shape[:2]
        found = self._holistic.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not found.face_landmarks:
            return None, None, []
        scale = np.array([width, height, width], float)
        pixels = lambda marks: np.array([[p.x, p.y, p.z] for p in marks.landmark]) * scale  # noqa: E731
        face = pixels(found.face_landmarks)
        hands = [pixels(h) for h in (found.left_hand_landmarks, found.right_hand_landmarks) if h]
        return self.net.read(face, hands), face, hands

    def close(self) -> None:
        self._holistic.close()


def _bgr(hex_colour: str) -> tuple[int, int, int]:
    return tuple(int(hex_colour[i : i + 2], 16) for i in (5, 3, 1))


def draw(bgr: np.ndarray, face: np.ndarray | None, hands: list[np.ndarray], mood: str) -> np.ndarray:
    """Lay the mesh over the picture in the colour of the mood. Changes ``bgr`` in place."""
    if face is None:
        return bgr
    colour = _bgr(MOODS[mood].colour) if mood else (235, 235, 235)
    fine = bgr.copy()
    pts = np.round(face[:, :2] * 16).astype(int)  # 4 fractional bits, so lines do not jitter
    thick = max(1, round(np.ptp(face[:, 1]) / 260))
    for a, b in _mesh:
        cv2.line(fine, tuple(pts[a]), tuple(pts[b]), colour, 1, cv2.LINE_AA, 4)
    cv2.addWeighted(fine, 0.28, bgr, 0.72, 0, bgr)
    for a, b in _contours:
        cv2.line(bgr, tuple(pts[a]), tuple(pts[b]), colour, thick, cv2.LINE_AA, 4)
    for hand in hands:
        h = np.round(hand[:, :2] * 16).astype(int)
        for a, b in _hand:
            cv2.line(bgr, tuple(h[a]), tuple(h[b]), (255, 255, 255), thick + 1, cv2.LINE_AA, 4)
    return bgr
