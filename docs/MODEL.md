# The mood network

What it is, what it was tested on, and where it fails.

## In one table

| | Version 1 | Version 2 |
|---|---|---|
| Input | 1,020 raw coordinates of face and hands | 109 face points, straightened first |
| Size | 655,622 numbers, 5.3 MB | 29,687 numbers, 82 KB |
| Needs TensorFlow to run | yes | no, NumPy or a browser |
| Trained on | 600 video frames of one person | 13,353 photos of many people and 7,700 synthetic faces |
| Right on photos of strangers, average of five moods | 28.8% | **60.5%** |
| Right on photos of strangers, all pictures | 33.6% | **71.0%** |
| Right on synthetic strangers, average of five moods | 41.6% | **80.0%** |
| Same answer after tilting the head by 15° | 25% | **100%** |

Guessing among five moods is right 20% of the time.

## Straighten the face, then read it

MediaPipe returns 468 points in picture coordinates. Eleven of them (eye corners, nose bridge, nostrils) hardly move when an expression changes. Written as complex numbers, these anchors $a_k$ are fitted to a fixed template $t_k$ by one multiplication, which turns and resizes the face at once:

```math
z = \frac{\sum_k \overline{(a_k - \bar a)}\,(t_k - \bar t)}{\sum_k |a_k - \bar a|^2}
\qquad\qquad p' = z\,(p - \bar a)
```

After this step, position, distance and head tilt are gone from the numbers, exactly and not approximately. That is why the last row of the table is 100%, and `tests/test_face.py` checks it. Turning the head sideways or nodding is different: those change the picture itself. The training faces are therefore also shown from random angles of up to 23° sideways and 17° up or down, using MediaPipe's depth values.

The 109 straightened points are reduced to 60 whitened principal components, followed by layers of 128 and 64 units and five outputs.

## Rules for poses

Four moods are poses, so plain rules decide them and the app says which rule it was (`moodmusic/gestures.py`):

- **Shocked**: the gap between the lips is more than 12.5% of the face height.
- **Romantic**: a smile with the head tilted by more than 9°.
- **Energy**: both hands above the chin.
- **Not OK**: one hand on the forehead.

These rules are checked by tests with constructed hands. They have not been measured on recordings of people.

## How it was tested

`python train.py --photos PATH` repeats everything. The data is split into five parts **by person**: every answer in the table comes from a network that never saw that person, mirrored and turned copies included.

- **Photos**: [muxspace/facial_expressions](https://github.com/muxspace/facial_expressions), pictures of public scenes with one mood label each: 250 angry, 5,658 happy, 6,826 neutral, 255 sad and 364 surprised. The labels are noisy. Many "angry" and "sad" pictures show someone in the middle of a sentence.
- **Synthetic people**: 1,100 random faces made with the [ICT face model](https://github.com/ICT-VGL/ICT-FaceKit), with random expressions, skin, light, distance and head pose. The labels are exact, but the expressions are the ones I defined. They ship with this repository, because they belong to nobody.

Version 1 was scored generously: its "romantic" counted as happy, "shocked" as surprised and "not OK" as sad.

| Right answers per mood | Angry | Happy | Neutral | Sad | Surprised |
|---|---|---|---|---|---|
| Photos | 47% | 76% | 69% | 40% | 70% |
| Synthetic people | 66% | 99% | 70% | 73% | 93% |

A face is neutral most of the day, so the last layer asks for a little more evidence before it says angry or sad.

## Teach it your face

People rest and smile differently, and no shared network fits everyone. In the app, five seconds per mood are enough to fit a small linear correction on top of the last hidden layer (`moodmusic/personal.py`). It is plain regularised logistic regression that starts from the network's own answer.

- The test is always the **last third of each recording**. Neighbouring video frames are almost the same picture, so a random split would only flatter the result.
- If the correction does not win on that part, it is thrown away.
- Only the correction is stored, in `data/my_face.npz` on your computer.

Tried on 30 new synthetic people, taught in one sitting and tested in a second one with other light, distance and head pose: **67.6% before, 86.1% after**. It helped 25 of them, changed nothing for 3 and hurt 2.

## What did not work

- **Subtracting a resting face.** The usual trick of comparing everyone with their own neutral picture made the photo results worse.
- **More points.** All 468 points were no better than the chosen 109.
- **The old accuracy.** Version 1 looked 85% right with a random split. On the last third of the same recordings it got between 37% and 57%.

## Please do not use it for

Judging people. It reads the shape of a face at one moment, not what somebody feels, and on photos of strangers it is wrong about three times in ten. It is made for picking songs, where a wrong answer costs one skip.
