"""Train the shared mood network and write ``moodmusic/data/model.npz``.

    pip install -r requirements-train.txt
    python train.py --photos PATH      cross-validate on people it has not seen, then train on everyone
    python train.py                    the same with the synthetic faces alone (weaker on real people)

PATH is a clone of https://github.com/muxspace/facial_expressions (photos of many people with a mood
label each). The photos are only read: this repository contains neither them nor their face points.
The synthetic faces in ``data/synthetic_faces.npz`` belong to nobody, see ``docs/MODEL.md``.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from moodmusic.features import ANCHORS, vector  # noqa: E402
from moodmusic.moods import FACE_MOODS  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "moodmusic" / "data" / "model.npz"
SYNTHETIC = ROOT / "data" / "synthetic_faces.npz"
CACHE = ROOT / "data" / "photo_points.npz"  # git-ignored: points of real people stay on your computer
WORDS = {"anger": "angry", "happiness": "happy", "neutral": "neutral", "sadness": "sad", "surprise": "surprised"}
WIDTHS, DROPOUT, AXES, EPOCHS = (128, 64), 0.4, 60, 25
# A face is neutral most of the day, so other answers must bring a little more evidence.
BIAS = np.array([-0.3, 0.0, 0.3, -0.1, 0.0])  # angry, happy, neutral, sad, surprised


def load_synthetic():
    with np.load(SYNTHETIC) as f:
        points = np.zeros((len(f["points"]), 468, 3), np.float32)
        points[:, f["index"]] = f["points"] / 32.0
        mood = np.array([FACE_MOODS.index("surprised" if m == "shocked" else m) for m in f["mood"]])
        return points, mood, f["person"].astype(int), f["mirror"].astype(int)


def load_photos(folder: Path):
    if not CACHE.exists():
        import cv2
        import mediapipe as mp

        with open(folder / "data" / "legend.csv", encoding="utf-8") as f:
            labels = {r["image"]: WORDS.get(r["emotion"].lower()) for r in csv.DictReader(f)}
        mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, min_detection_confidence=0.3)
        points, mood, person = [], [], []
        for name, label in sorted(labels.items()):
            picture = cv2.imread(str(folder / "images" / name)) if label else None
            if picture is None:
                continue
            zoom = 640 / max(picture.shape[:2])
            picture = cv2.resize(picture, None, fx=zoom, fy=zoom)
            found = mesh.process(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)).multi_face_landmarks
            if found:
                h, w = picture.shape[:2]
                points.append([[p.x * w, p.y * h, p.z * w] for p in found[0].landmark])
                mood.append(FACE_MOODS.index(label))
                person.append(re.sub(r"_\d{4}\.jpg$", "", name))  # Name_0003.jpg -> Name
        np.savez_compressed(CACHE, points=np.array(points, np.float32), mood=mood, person=person)
    with np.load(CACHE) as f:
        return f["points"], f["mood"], np.unique(f["person"], return_inverse=True)[1]


def make_template(points: np.ndarray) -> np.ndarray:
    a = points[:, ANCHORS, :2]
    a = a - a.mean(1, keepdims=True)
    a = (a / np.sqrt((a**2).sum((1, 2), keepdims=True))).mean(0)
    return a / np.sqrt((a**2).sum()) * 3


def turn(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """See every face from a slightly different side, using MediaPipe's depth."""
    yaw, pitch = rng.uniform(-0.4, 0.4, len(points)), rng.uniform(-0.3, 0.3, len(points))
    x, y, z = np.moveaxis(points - points[:, [168]], -1, 0)
    x, z = x * np.cos(yaw)[:, None] + z * np.sin(yaw)[:, None], z * np.cos(yaw)[:, None] - x * np.sin(yaw)[:, None]
    return np.stack([x, y * np.cos(pitch)[:, None] - z * np.sin(pitch)[:, None]], -1)


def fit(sets, mirror: np.ndarray, seed: int = 0) -> dict[str, np.ndarray]:
    """``sets``: list of (points, mood). Every set counts the same, and so does every mood in it."""
    import tensorflow as tf

    rng = np.random.default_rng(seed)
    points = np.concatenate([p for p, _ in sets])
    mood = np.concatenate([m for _, m in sets])
    weight = np.concatenate([(len(m) / 5 / np.bincount(m, minlength=5).clip(1))[m] for _, m in sets])
    template = make_template(sets[0][0])
    flipped = points[:, mirror] * np.array([-1, 1, 1], np.float32)
    seen = [points, flipped, turn(points, rng), turn(flipped, rng)]
    x = np.concatenate([vector(p, template) for p in seen])
    mean, spread = x.mean(0), x.std(0)
    _, power, basis = np.linalg.svd(np.cov(((x - mean) / spread).T))
    axes = (basis[:AXES] / np.sqrt(power[:AXES])[:, None]).T / spread[:, None]
    z, goal, weight = ((x - mean) @ axes).astype(np.float32), np.eye(5)[np.tile(mood, 4)], np.tile(weight, 4)

    tf.keras.utils.set_random_seed(seed)
    inputs = h = tf.keras.Input((AXES,))
    h = tf.keras.layers.GaussianNoise(0.25)(h)
    for width in WIDTHS:
        h = tf.keras.layers.Dense(width, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(5e-4))(h)
        h = tf.keras.layers.Dropout(DROPOUT)(h)
    net = tf.keras.Model(inputs, tf.keras.layers.Dense(5, activation="softmax")(h))
    pace = tf.keras.optimizers.schedules.CosineDecay(2e-3, EPOCHS * len(z) // 256)
    net.compile(tf.keras.optimizers.Adam(pace), tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1))
    net.fit(z, goal, sample_weight=weight, epochs=EPOCHS, batch_size=256, verbose=0)

    out = {"labels": np.array(FACE_MOODS), "template": template, "mean": mean, "axes": axes}
    dense = [layer for layer in net.layers if isinstance(layer, tf.keras.layers.Dense)]
    for i, layer in enumerate(dense):
        w, b = layer.get_weights()
        if layer is dense[-1]:
            b = b + BIAS
        out[f"w{i}"], out[f"b{i}"] = w.astype(np.float16), b.astype(np.float16)
    return {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in out.items()}


def answers(model: dict[str, np.ndarray], points: np.ndarray, path: Path) -> np.ndarray:
    from moodmusic.engine import MoodNet  # score the exact code and weights that the app runs

    np.savez_compressed(path, **model)
    return MoodNet(path).predict(points).argmax(1)


def people_folds(person: np.ndarray, n: int = 5) -> np.ndarray:
    """All pictures of a person go to the same fold."""
    ids = np.unique(person)
    return np.random.default_rng(0).permutation(len(ids))[np.searchsorted(ids, person)] % n


def report(name: str, truth: np.ndarray, said: np.ndarray) -> None:
    recall = [float(np.mean(said[truth == c] == c)) for c in range(5)]
    each = "  ".join(f"{m} {r:.0%}" for m, r in zip(FACE_MOODS, recall))
    print(
        f"{name:16s} {len(truth):6d} pictures   balanced {np.mean(recall):.1%}   accuracy {np.mean(said == truth):.1%}   {each}"
    )


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--photos", type=Path, help="clone of github.com/muxspace/facial_expressions")
    ask.add_argument("--out", type=Path, default=MODEL)
    ask.add_argument("--skip-check", action="store_true", help="train without cross-validation")
    todo = ask.parse_args()

    fake, fake_mood, fake_person, mirror = load_synthetic()
    names, data = ["synthetic faces"], [(fake, fake_mood, people_folds(fake_person))]
    if todo.photos:
        real, real_mood, real_person = load_photos(todo.photos)
        names, data = ["photos", *names], [(real, real_mood, people_folds(real_person)), *data]
    if not todo.skip_check:
        said = [np.zeros(len(m), int) for _, m, _ in data]
        scratch = todo.out.with_suffix(".fold.npz")
        for fold in range(5):
            model = fit([(p[f != fold], m[f != fold]) for p, m, f in data], mirror)
            for s, (p, _, f) in zip(said, data):
                s[f == fold] = answers(model, p[f == fold], scratch)
            print(f"fold {fold + 1} of 5 done", flush=True)
        scratch.unlink()
        for name, s, (_, m, _) in zip(names, said, data):
            report(name, m, s)
    np.savez_compressed(todo.out, **fit([(p, m) for p, m, _ in data], mirror))
    print("Wrote", todo.out)


if __name__ == "__main__":
    main()
