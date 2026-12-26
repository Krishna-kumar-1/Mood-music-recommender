"""Mood Music Recommender: start here.

    python app.py            installs what is missing, then opens the app in your browser
    python app.py --check    only checks that everything is in place

Streamlit runs this same file to draw the page, which is in ``moodmusic/ui.py``.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEEDED = {"numpy": "numpy", "cv2": "OpenCV", "mediapipe": "MediaPipe", "av": "PyAV",
          "streamlit": "Streamlit", "streamlit_webrtc": "streamlit-webrtc"}  # fmt: skip


def inside_streamlit() -> bool:
    runtime = sys.modules.get("streamlit.runtime")
    return bool(runtime and runtime.exists())


def missing() -> list[str]:
    return [name for module, name in NEEDED.items() if importlib.util.find_spec(module) is None]


def check_python() -> None:
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        have = ".".join(map(str, sys.version_info[:2]))
        sys.exit(f"MediaPipe needs Python 3.10, 3.11 or 3.12, and this is {have}. See https://www.python.org/downloads/")


def install() -> None:
    print("Installing:", ", ".join(missing()), "(the first time takes a few minutes)\n")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
    importlib.invalidate_caches()
    if left := missing():
        sys.exit(f"Still missing after the installation: {', '.join(left)}")


def desktop_shortcut() -> None:
    """Windows only: a clickable icon next to this file. It holds your own paths, so git ignores it."""
    link = ROOT / "Mood Music Recommender.lnk"
    if os.name != "nt" or link.exists():
        return
    env = os.environ | {"MM_LNK": str(link), "MM_ROOT": str(ROOT)}
    script = (
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:MM_LNK);"
        '$s.TargetPath="$env:MM_ROOT\\assets\\launch_helper.bat";$s.WorkingDirectory=$env:MM_ROOT;'
        '$s.IconLocation="$env:MM_ROOT\\assets\\app_icon.ico,0";$s.Save()'
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env, capture_output=True, check=False)


def launch() -> None:
    check_python()
    if missing():
        install()
    desktop_shortcut()
    if "--check" in sys.argv or "--check-only" in sys.argv:
        print("Everything is in place. Start with: python app.py")
        return
    print("Opening Mood Music Recommender. Press Ctrl+C here to stop it.")
    os.chdir(ROOT)  # Streamlit reads .streamlit/config.toml from here
    from streamlit.web import cli

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
    cli.main()


if inside_streamlit():
    from moodmusic.ui import page

    page()
elif __name__ == "__main__":
    launch()
