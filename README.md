<div align="center">

<a href="https://krishna-kumar-1.github.io/Mood-music-recommender/"><img src="assets/banner.webp" alt="Mood Music: your face picks the next song. Five 3D-rendered faces, happy, surprised, angry, sad and shocked, each with its face mesh." width="100%"></a>

**Reads your expression, places it on a mood map, and walks a playlist across that map.**

[![tests](https://github.com/Krishna-kumar-1/Mood-music-recommender/actions/workflows/tests.yml/badge.svg)](https://github.com/Krishna-kumar-1/Mood-music-recommender/actions/workflows/tests.yml)
![Python 3.10 to 3.12](https://img.shields.io/badge/python-3.10_to_3.12-3776AB?logo=python&logoColor=white)
![Network: 82 KB](https://img.shields.io/badge/network-82_KB-FF6F91)
[![MIT licence](https://img.shields.io/badge/licence-MIT-36E2A0)](LICENSE)

### [▶ Try it in your browser](https://krishna-kumar-1.github.io/Mood-music-recommender/)

Nothing to install. No camera? It also runs on a 3D face.

</div>

<br>

<img src="assets/demo.webp" alt="The app at work: a 3D-rendered face smiles, gets angry and turns sad. The mesh follows, a dot moves across the mood map, and the playlist changes." width="100%">

<sub>The real browser version. The face is a 3D model, not a person.</sub>

## What it does

- **Reads nine moods.** A small neural network tells happy, sad, angry, surprised and neutral apart. Clear rules add four poses: shocked, romantic, energy and "not OK".
- **Picks real songs.** 242 songs in nine languages sit on the same map of happiness and energy as your mood. Ask for a singer or a film star and they come first.
- **Lifts you up, if you want.** Instead of staying in a bad mood, the playlist can start where you are and get a little brighter with every song.
- **Learns your taste.** Every like and skip changes what comes next, and it keeps trying new artists.
- **Learns your face.** Show each mood for five seconds and the desktop app corrects itself for you, but only if a test shows that it helps.

## How good is it?

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="assets/accuracy-dark.svg"><img src="assets/accuracy-light.svg" width="410" alt="Right answers on people it never saw, average over five moods. Photos: 29% before, 60% now. Synthetic people: 42% before, 80% now. Guessing gives 20%."></picture>
&nbsp;&nbsp;
<picture><source media="(prefers-color-scheme: dark)" srcset="assets/tilt-dark.svg"><img src="assets/tilt-light.svg" width="410" alt="Same answer when the head tilts. Before: 67% at 5 degrees and 21% at 30. Now: 100% at every tilt."></picture>
</p>

"Before" is version 1 of this project, which had learned from 600 video frames of a single person. The right answers were counted only on people the network had never seen. [docs/MODEL.md](docs/MODEL.md) has the method, the numbers for each mood, and what it still gets wrong.

## How it works

<img src="assets/how.webp" alt="Three pictures of the same smile, tilted left, upright and tilted right. After straightening, their face points lie almost exactly on top of each other. The network reads the shape, and the mood becomes a place on the map of happiness and energy." width="100%">

1. **Find.** MediaPipe marks 468 points on the face and 21 on each hand.
2. **Straighten.** One complex multiplication moves, turns and resizes the face onto a template. Tilt, distance and position disappear, and only the expression is left.
3. **Read.** An 82 KB network answers with five probabilities. It runs on NumPy in the app and on plain JavaScript in the browser, with the same weights. A test checks that both give the same answers.
4. **Steady.** Answers are averaged over the last moments, so one odd frame changes nothing.
5. **Choose.** Songs are ranked by how close they are on the map, how well they fit the wish for a star, and by taste learned with Thompson sampling.

```mermaid
flowchart LR
  A[Camera] --> B[MediaPipe<br>468 face points] --> C[Straighten] --> D[Network<br>five moods]
  A --> H[Hands] --> P[Pose rules<br>four moods]
  C --> P
  D --> T[Steady mood] --> M((Mood map))
  P --> T
  M --> L[Playlist]
  V[Likes and skips] --> L
```

## Run it on your computer

You need [Python 3.10, 3.11 or 3.12](https://www.python.org/downloads/) and a webcam.

```bash
git clone https://github.com/Krishna-kumar-1/Mood-music-recommender.git
cd Mood-music-recommender
python app.py
```

The first start installs what is missing, then the app opens in your browser. On Windows you can also double-click `assets\launch_helper.bat`, which sets up its own environment.

| | In the browser | On your computer |
|---|:---:|:---:|
| Moods from the face | ✓ | ✓ |
| Moods from the hands (energy, not OK) | | ✓ |
| Playlists, lifting, likes and skips | ✓ | ✓ |
| Teach it your face | | ✓ |
| Read a single photo | | ✓ |

## Make it yours

- **Add songs:** one line each in [`moodmusic/data/songs.csv`](moodmusic/data/songs.csv), then run `python tools/build_web.py`. Happiness and energy go from 0 to 1. The values in the list are estimates set by hand, so change what feels wrong.
- **Retrain the network:** `pip install -r requirements-train.txt`, then see the top of [`train.py`](train.py). TensorFlow is needed only for this.
- **Run the tests:** `pip install -r requirements-dev.txt`, then `pytest`.

<details>
<summary><b>What is where</b></summary>

```text
app.py                    start here: checks the installation and opens the page
inference.py              camera and mood only, in a plain window
train.py                  trains and tests the network
moodmusic/
  features.py             straightens the face
  engine.py               the network, in NumPy
  gestures.py             the four pose rules
  tracker.py              keeps the answer steady
  personal.py             "Teach it your face"
  recommend.py            mood map, playlists, taste
  store.py                what it remembers
  vision.py, ui.py        MediaPipe and the Streamlit page
  data/                   the network and the songs
docs/                     the browser version (GitHub Pages) and MODEL.md
data/synthetic_faces.npz  7,700 faces that belong to nobody
tests/                    Python and JavaScript
```

</details>

## Privacy

Pictures are read on your own device and thrown away at once. The desktop app can only be opened from your own computer. Likes, skips and the correction for your face are files in `data/`, which git ignores. A song button opens a search on YouTube, YouTube Music or Spotify, and only that site learns what you clicked. The browser version loads Google's MediaPipe from the jsDelivr network.

It reads the shape of a face, not what you feel. Please use it to pick songs, not to judge people.

## Credits

[MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0) finds the face. The synthetic faces and the 3D face in the pictures were made with the [ICT face model](https://github.com/ICT-VGL/ICT-FaceKit) (MIT). The network was also trained on labels and photos from [muxspace/facial_expressions](https://github.com/muxspace/facial_expressions), which are not part of this repository.

[MIT licence](LICENSE) · made by [Krishna Kumar](https://github.com/Krishna-kumar-1)
