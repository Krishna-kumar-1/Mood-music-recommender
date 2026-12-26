import numpy as np
import pytest

from moodmusic.engine import Reading
from moodmusic.tracker import MoodTracker


def hand_at(x, y, size):
    """21 points of an upright open hand whose fingertips are around (x, y)."""
    grid = np.array([[(i % 5 - 2) * size * 0.2, (i // 5) * size * 0.25] for i in range(21)])
    hand = grid + [x, y]
    hand[[4, 8, 12, 16, 20]] = [[x + d * size * 0.2, y] for d in (-2, -1, 0, 1, 2)]
    return hand


@pytest.fixture
def frame(one):
    face = one("neutral")
    seen = face[face[:, 0] > 0]
    return face, seen[:, 0].min(), seen[:, 0].max(), face[10, 1], face[152, 1]


def only_seen(face):
    """The shipped file holds 109 of the 468 points; put the rest in the middle of the face."""
    face = face.copy()
    face[(face == 0).all(1)] = face[168]
    return face


def test_both_hands_up_is_energy(net, frame):
    face, left, right, top, chin = frame
    size = chin - top
    hands = [hand_at(left - size, top, size), hand_at(right + size, top, size)]
    assert net.read(only_seen(face), hands).mood == "energy"


def test_hands_in_the_lap_change_nothing(net, frame):
    face, left, right, top, chin = frame
    size = chin - top
    hands = [hand_at(left, chin + size, size), hand_at(right, chin + size, size)]
    assert net.read(only_seen(face), hands).mood == net.read(only_seen(face)).mood


def test_hand_on_the_forehead_is_not_ok(net, frame):
    face, left, right, top, chin = frame
    reading = net.read(only_seen(face), [hand_at((left + right) / 2, top + 0.1 * (chin - top), (chin - top) * 0.6)])
    assert reading.mood == "not_ok" and reading.pose


def test_wide_jaw_is_shocked(net, one):
    face = only_seen(one("shocked"))
    face[[14, 17, 152], 1] += 0.1 * (face[152, 1] - face[10, 1])  # drop the jaw by a tenth of the face
    reading = net.read(face)
    assert reading.measures["jaw"] > 0.125 and reading.mood == "shocked" and reading.reason == "jaw wide open"


def test_smile_with_tilt_is_romantic(net, one):
    face = only_seen(one("happy"))
    roll = net.read(face).measures["roll"]
    for want, mood in ((0, "happy"), (14, "romantic"), (-14, "romantic")):
        a = np.radians(want - roll)
        turned = face.copy()
        turned[:, :2] = face[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        assert net.read(turned).mood == mood


def says(mood, share=0.8, pose=False):
    others = [m for m in ("angry", "happy", "neutral", "sad", "surprised") if m != mood]
    return Reading(mood, {mood: share} | {m: (1 - share) / 4 for m in others}, {}, mood, pose)


def test_tracker_ignores_a_flicker_and_follows_a_change():
    t = MoodTracker()
    for i in range(20):
        t.update(says("neutral"), i / 20)
    assert t.update(says("angry"), 1.0).mood == "neutral"  # one odd frame
    for i in range(30):
        state = t.update(says("happy"), 1.05 + i / 20)
    assert state.mood == "happy" and state.reason == "happy" and state.share > 0.6


def test_tracker_forgets_after_the_face_is_gone():
    t = MoodTracker()
    t.update(says("sad"), 0.0)
    assert t.update(None, 1.0).mood == "sad"
    assert t.update(None, 9.0).mood == ""


def test_trackers_do_not_share_anything():
    a, b = MoodTracker(), MoodTracker()
    a.update(says("happy"), 0.0)
    assert b.read(0.0).mood == ""
