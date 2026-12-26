import numpy as np
import pytest

from moodmusic.engine import MoodNet
from moodmusic.features import measure, vector


def moved(points, degrees=0.0, zoom=1.0, shift=(0.0, 0.0)):
    a = np.radians(degrees)
    out = points.copy()
    out[..., :2] = points[..., :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) * zoom + shift
    return out


@pytest.mark.parametrize(
    "degrees, zoom, shift", [(20, 1, (0, 0)), (-35, 1, (0, 0)), (0, 0.3, (0, 0)), (0, 3, (400, -90)), (15, 0.5, (80, 30))]
)
def test_tilt_distance_and_position_change_nothing(net, faces, degrees, zoom, shift):
    sample = faces[0][::40]
    np.testing.assert_allclose(vector(moved(sample, degrees, zoom, shift), net.template), vector(sample, net.template), atol=1e-6)
    np.testing.assert_allclose(net.predict(moved(sample, degrees, zoom, shift)), net.predict(sample), atol=1e-4)


def test_clear_expressions_are_read_correctly(net, faces):
    """Measured on people the network was trained with, so this guards the code, not the quality.
    The honest numbers, on people it never saw, come from train.py and are in docs/MODEL.md."""
    points, mood, _ = faces
    truth = np.array(["surprised" if m == "shocked" else m for m in mood])
    said = np.array(net.labels)[net.predict(points).argmax(1)]
    assert np.mean([np.mean(said[truth == m] == m) for m in net.labels]) > 0.75
    assert np.mean(said[truth == "happy"] == "happy") > 0.95


def test_probabilities_add_up(net, faces):
    p = net.predict(faces[0][:50])
    assert p.shape == (50, 5) and np.allclose(p.sum(1), 1) and (p >= 0).all()


def test_measurements_mean_what_they_say(one):
    neutral, happy, shocked = (measure(one(m)) for m in ("neutral", "happy", "shocked"))
    assert happy["smile"] > neutral["smile"] and happy["mouth"] > neutral["mouth"]
    assert shocked["jaw"] > 0.1 > neutral["jaw"]
    level = measure(one("neutral"))["roll"]
    assert measure(moved(one("neutral"), 12))["roll"] == pytest.approx(level + 12, abs=0.01)
    assert measure(moved(one("happy"), 25, 2))["smile"] == pytest.approx(happy["smile"], abs=1e-9)


def test_network_is_small(net):
    assert net.size < 40_000


def test_reason_fits_the_mood(net, one):
    assert "corners up" in net.read(one("happy")).reason


def test_unknown_correction_is_refused(tmp_path, net):
    from moodmusic import personal

    np.savez(tmp_path / "old.npz", a=np.zeros((64, 5)), b=np.zeros(5), stamp="another network")
    fresh = MoodNet()
    assert not personal.put_on(fresh, tmp_path / "old.npz") and not fresh.personal
    assert not personal.put_on(fresh, tmp_path / "nothing.npz")
