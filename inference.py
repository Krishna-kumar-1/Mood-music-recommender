"""Only the camera and the mood, in a plain window, without the web page. Press q to close it.

python inference.py [camera number]
"""

import sys

import cv2

from moodmusic import personal
from moodmusic.engine import MoodNet
from moodmusic.moods import MOODS
from moodmusic.tracker import MoodTracker
from moodmusic.vision import FaceReader, draw


def main() -> None:
    camera = cv2.VideoCapture(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    if not camera.isOpened():
        sys.exit("No camera found. Close other programs that use it, or try another number: python inference.py 1")
    net = MoodNet()
    personal.put_on(net)
    reader, tracker = FaceReader(net), MoodTracker()
    try:
        while True:
            ok, picture = camera.read()
            if not ok:
                break
            picture = cv2.flip(picture, 1)
            reading, face, hands = reader.read(picture)
            state = tracker.update(reading)
            draw(picture, face, hands, state.mood)
            text = f"{MOODS[state.mood].name}: {state.reason}" if state.mood else "No face"
            cv2.putText(picture, text.replace("°", " deg"), (18, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(
                picture, text.replace("°", " deg"), (18, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA
            )
            cv2.imshow("Mood Music", picture)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        reader.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
