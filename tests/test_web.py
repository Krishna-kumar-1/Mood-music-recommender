import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from conftest import ROOT


def test_web_files_are_up_to_date():
    done = subprocess.run([sys.executable, ROOT / "tools" / "build_web.py", "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_browser_version_agrees_with_python(tmp_path, net, faces):
    cases = []
    for face in faces[0][::97]:
        r = net.read(face)
        cases.append(
            {
                "face": np.round(face[:, :2], 5).tolist(),
                "mood": r.mood,
                "reason": r.reason,
                "probs": r.probs,
                "measures": r.measures,
            }
        )
    file = tmp_path / "cases.json"
    file.write_text(json.dumps(cases))
    done = subprocess.run(
        ["node", "--test", ROOT / "tests" / "web.test.mjs"],
        env=os.environ | {"MM_CASES": str(file)},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
