import numpy as np
import pytest

from moodmusic import personal
from moodmusic.engine import MoodNet


def person_with_odd_face(faces, net, rng):
    """Someone whose resting face looks angry to the network, filmed for 30 frames per mood."""
    points, mood, _ = faces
    probs = net.predict(points)
    angry = net.labels.index("angry")
    frown = points[np.flatnonzero(mood == "neutral")[probs[mood == "neutral"][:, angry].argmax()]]
    smile = points[np.flatnonzero(mood == "happy")[4]]
    film = lambda p: p + rng.normal(0, 0.25, (30, *p.shape)) * (p != 0)  # noqa: E731
    return {"neutral": film(frown), "happy": film(smile)}


def test_learns_an_unusual_face_and_can_forget_it(tmp_path, faces):
    net, rng, path = MoodNet(), np.random.default_rng(0), tmp_path / "me.npz"
    film = person_with_odd_face(faces, net, rng)
    lesson = personal.teach(net, film, path)
    assert lesson.kept and lesson.after > lesson.before and path.exists() and net.personal
    said = net.predict(film["neutral"]).argmax(1)
    assert np.mean(said == net.labels.index("neutral")) > 0.9
    again = MoodNet()
    assert personal.put_on(again, path)
    np.testing.assert_allclose(again.predict(film["happy"]), net.predict(film["happy"]), atol=1e-6)
    personal.forget(net, path)
    assert not net.personal and not path.exists()


def test_is_thrown_away_when_it_does_not_help(tmp_path, faces):
    net, path = MoodNet(), tmp_path / "me.npz"
    points, mood, _ = faces
    right = net.predict(points).argmax(1)
    easy = {m: points[(mood == m) & (right == net.labels.index(m))][:20] for m in ("happy", "neutral")}
    assert not personal.teach(net, easy, path).kept
    assert not path.exists() and not net.personal


def test_needs_enough_examples(net, faces):
    with pytest.raises(ValueError, match="at least two moods"):
        personal.teach(net, {"happy": faces[0][:30]})
