from pathlib import Path

import numpy as np
import pytest

from moodmusic.engine import MoodNet

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def net():
    return MoodNet()


@pytest.fixture(scope="session")
def faces():
    """The synthetic people that ship with the repository: points (n, 468, 3), moods, persons."""
    with np.load(ROOT / "data" / "synthetic_faces.npz") as f:
        points = np.zeros((len(f["points"]), 468, 3))
        points[:, f["index"]] = f["points"] / 32.0
        return points, f["mood"], f["person"]


@pytest.fixture
def one(faces):
    """A picture of the first person who shows the given mood."""
    points, mood, _ = faces
    return lambda key, nth=0: points[np.flatnonzero(mood == key)[nth]].copy()
