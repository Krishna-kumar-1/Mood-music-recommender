"""Face geometry that does not care how you sit.

MediaPipe gives 468 face points in picture coordinates. Tilt your head or lean back and every
number changes, although your expression did not. Before anything is classified, each face is
moved, turned and resized so that a few points which expressions barely move (eye corners, nose
bridge, nostrils) land on the same template. What is left is the expression.
"""

from __future__ import annotations

import numpy as np

BROWS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
EYES = [33, 160, 159, 158, 133, 153, 145, 144, 362, 385, 386, 387, 263, 373, 374, 380]
MOUTH = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
]  # fmt: skip
FRAME = [
    50, 280, 205, 425, 36, 266, 187, 411, 216, 436, 206, 426, 49, 279, 98, 327, 2, 1, 4, 152,
    148, 377, 176, 400, 234, 454, 10, 9, 8, 168, 6, 197, 195,
]  # fmt: skip
POINTS = np.array(BROWS + EYES + MOUTH + FRAME)  # the 109 points the network reads
ANCHORS = np.array([33, 133, 362, 263, 168, 6, 197, 195, 2, 98, 327])  # hardly move with expression


def normalise(points: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Least-squares fit of position, roll and size onto ``template``.

    ``points`` is (n, 468, 2 or 3) in *pixels* (a picture that is not square must not squash the
    face). Returns (n, 468, 2). With the anchors written as complex numbers a and the template as t,
    the best turn-and-resize is the single complex number  sum(conj(a) * t) / sum(|a|^2).
    """
    a = points[:, ANCHORS, 0] + 1j * points[:, ANCHORS, 1]
    centre = a.mean(1, keepdims=True)
    a = a - centre
    t = template[:, 0] + 1j * template[:, 1]
    t = t - t.mean()
    turn = (np.conj(a) * t).sum(1) / (np.abs(a) ** 2).sum(1)
    z = (points[..., 0] + 1j * points[..., 1] - centre) * turn[:, None]
    return np.stack([z.real, z.imag], -1)


def vector(points: np.ndarray, template: np.ndarray) -> np.ndarray:
    """(n, 468, 2+) pixels -> (n, 218) numbers for the network."""
    return normalise(points, template)[:, POINTS].reshape(len(points), -1)


def measure(points: np.ndarray) -> dict[str, float]:
    """A few human-readable measurements of one face, (468, 2+) in pixels."""
    p = np.asarray(points, float)[:, :2]
    gap = lambda a, b: float(np.linalg.norm(p[a] - p[b]))  # noqa: E731
    height, width = gap(10, 152) or 1.0, gap(234, 454) or 1.0
    eyes = p[263] - p[33]
    roll = float(np.degrees(np.arctan2(eyes[1], eyes[0])))
    c, s = np.cos(np.radians(-roll)), np.sin(np.radians(-roll))
    level = p @ np.array([[c, s], [-s, c]])  # upright again, so "up" means up for this face
    return {
        "jaw": gap(13, 14) / height,
        "smile": float(((level[13, 1] + level[14, 1]) - (level[61, 1] + level[291, 1])) / 2 / height),
        "mouth": gap(61, 291) / width,
        "brow": (gap(105, 159) + gap(334, 386)) / 2 / height,
        "eyes": (gap(159, 145) + gap(386, 374)) / 2 / height,
        "roll": roll,
    }
