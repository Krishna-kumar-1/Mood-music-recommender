"""Copy the network, the moods and the songs into ``docs/data`` for the browser version.

python tools/build_web.py           write the files
python tools/build_web.py --check   fail if they are out of date (used by the tests)
"""

from __future__ import annotations

import base64
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from moodmusic.engine import MoodNet  # noqa: E402
from moodmusic.features import ANCHORS, POINTS  # noqa: E402
from moodmusic.moods import MOODS  # noqa: E402
from moodmusic.recommend import catalogue  # noqa: E402


def contents() -> dict[str, str]:
    net = MoodNet()
    pack = lambda a: base64.b64encode(np.asarray(a, "<f4").tobytes()).decode()  # noqa: E731
    model = {
        "labels": net.labels, "points": POINTS.tolist(), "anchors": ANCHORS.tolist(),
        "template": pack(net.template), "mean": pack(net.mean), "axes": pack(net.axes),
        "layers": [{"w": pack(w), "b": pack(b)} for w, b in net.layers],
    }  # fmt: skip
    songs = [dataclasses.asdict(s) | {"tags": sorted(s.tags)} for s in catalogue()]
    small = {"ensure_ascii": False, "separators": (",", ":")}
    return {
        "model.json": json.dumps(model, **small),
        "songs.json": json.dumps(songs, **small),
        "moods.json": json.dumps([dataclasses.asdict(m) for m in MOODS.values()], **small),
    }


def main() -> None:
    folder = ROOT / "docs" / "data"
    old = [n for n, text in contents().items() if not (folder / n).exists() or (folder / n).read_text("utf-8") != text]
    if "--check" in sys.argv:
        sys.exit(f"Out of date: {', '.join(old)}. Run python tools/build_web.py" if old else 0)
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in contents().items():
        (folder / name).write_text(text, "utf-8")
    print("Wrote", ", ".join(contents()))


if __name__ == "__main__":
    main()
