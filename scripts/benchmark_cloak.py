"""Multi-pair benchmark of the image cloak against a real swapper (inswapper_128).

For each source photo S (cycled against the next photo as the swap target T):
  1. cloak S (ArcFace only, and ArcFace+FaceNet)
  2. swap S and cloaked(S) onto T with the real swapper
  3. ask every identity encoder how much the swapped face still looks like S

Small n by construction (a handful of public photos); it shows effect size and spread, not a population rate.
Usage: python scripts/benchmark_cloak.py OUT.json IMG1 IMG2 IMG3 [...]
"""
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # run from anywhere, no PYTHONPATH needed

import json
import sys
import time

import cv2
import numpy as np

from aegis.models.faces import get_analyzer
from aegis.shield.image import CloakParams, cloak_image
from aegis.shield.stress import stress_test


def main() -> None:
    out, paths = sys.argv[1], sys.argv[2:]
    imgs = [cv2.imread(p) for p in paths]
    fa = get_analyzer()
    for p, im in zip(paths, imgs):
        f = fa.largest(im, with_landmarks=False, thresh=0.4)
        print(p, "face px", None if f is None else int(f.width))
    results = []
    for mode, surr in (("arcface", ("arcface",)), ("arcface+facenet", ("arcface", "facenet"))):
        for i, (p, src) in enumerate(zip(paths, imgs)):
            tgt = imgs[(i + 1) % len(imgs)]
            t0 = time.time()
            res = cloak_image(src, CloakParams(eps=8.0, steps=30, surrogates=surr))
            st = stress_test(src, res.image, tgt, attacked=surr)
            row = {"mode": mode, "source": p, "target": paths[(i + 1) % len(imgs)], "seconds": round(time.time() - t0, 1),
                   "unprotected": st["unprotected"].get("similarity_to_you"), "protected": st["protected"].get("similarity_to_you"),
                   "protected_to_target": st["protected"].get("similarity_to_target")}
            results.append(row)
            print(json.dumps(row), flush=True)
            json.dump(results, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
