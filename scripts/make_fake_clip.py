"""Red-team data generator: swap an identity onto every large face of a real clip with inswapper_128.

Produces a labelled fake clip for *evaluating the detector* (real vs. real-swapper output).
Usage: python scripts/make_fake_clip.py REAL.mp4 SOURCE_FACE.jpg OUT.mp4 [min_face_px]
Use only media you have the right to use.
"""
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # run from anywhere, no PYTHONPATH needed

import json
import sys

import cv2
import numpy as np

from aegis.models.faces import get_analyzer
from aegis.models.swapper import swap_face


def main(real: str, source: str, out: str, min_px: int = 60) -> None:
    fa = get_analyzer()
    src = cv2.imread(source)
    sf = fa.largest(src, with_landmarks=False, with_embedding=True)
    cap = cv2.VideoCapture(real)
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(out + ".tmp.avi", cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))   # MJPG/AVI stays readable if the run is cut short
    labels, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        faces = [f for f in fa.detect(fr) if f.width >= min_px]
        res, swapped = fr, False
        for f in sorted(faces, key=lambda f: -f.width):
            res = swap_face(src, sf, res, f)
            swapped = True
        vw.write(res)
        labels.append(bool(swapped))
        i += 1
        if i % 20 == 0:
            print(f"frame {i}", flush=True)
    vw.release()
    json.dump({"fps": fps, "swapped": labels}, open(out + ".labels.json", "w"))
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out + ".tmp.avi", "-i", real, "-map", "0:v", "-map", "1:a?",
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out], check=True)
    print("done", sum(labels), "of", len(labels), "frames swapped")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 60)
