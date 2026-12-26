"""The parts that need the full installation: camera pictures and the page. Skipped without it."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("streamlit_webrtc")  # before MediaPipe, as in the app: the other way round can crash with TensorFlow
pytest.importorskip("mediapipe")
cv2 = pytest.importorskip("cv2")

FACES = Path(__file__).parent / "faces"


@pytest.mark.parametrize("mood", ["happy", "sad", "angry", "surprised", "shocked"])
def test_reads_a_rendered_face(net, mood):
    from moodmusic.vision import FaceReader, draw

    picture = cv2.imread(str(FACES / f"{mood}.jpg"))
    reader = FaceReader(net, still=True)
    reading, face, hands = reader.read(picture)
    reader.close()
    assert reading.mood == mood and face.shape == (468, 3) and hands == []
    before = picture.copy()
    assert (draw(picture, face, hands, mood) != before).any()


def test_an_empty_room_has_no_mood(net):
    from moodmusic.vision import FaceReader

    reader = FaceReader(net, still=True)
    assert reader.read(np.full((480, 640, 3), 90, np.uint8))[0] is None
    reader.close()


@pytest.fixture
def page(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from moodmusic import store, ui

    monkeypatch.setattr(ui, "webrtc_streamer", lambda **_: SimpleNamespace(video_processor=None))
    monkeypatch.setattr(store, "DEFAULT_PATH", tmp_path / "history.json")
    monkeypatch.setattr(store.load, "__defaults__", (tmp_path / "history.json",))
    monkeypatch.setattr(store.save, "__defaults__", (tmp_path / "history.json",))
    return AppTest.from_string("from moodmusic.ui import page\npage()", default_timeout=60), tmp_path / "history.json"


def shown(at):
    return " ".join(m.value for m in at.markdown)


def test_page_opens_without_a_camera(page):
    at, _ = page
    at.run()
    assert not at.exception
    assert "No face yet" in shown(at)


def test_choosing_a_mood_gives_songs_and_learns_from_votes(page):
    at, file = page
    at.session_state["source"] = "I'll choose"
    at.run()
    assert not at.exception and "Happy playlist" in shown(at)
    like = next(b for b in at.button if b.key and b.key.startswith("like0"))
    like.click().run()
    skip = next(b for b in at.button if b.key and b.key.startswith("skip1"))
    skip.click().run()
    assert not at.exception
    from moodmusic import store

    actions = [e["action"] for e in store.load(file).log]
    assert actions == ["skipped", "liked"]
