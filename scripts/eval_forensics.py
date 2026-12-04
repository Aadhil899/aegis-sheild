"""Measure which forensic cues separate real faces from real-swapper output, on a *paired* clip pair.

REAL  = a clip run through the same MJPG -> x264 pipeline as FAKE (so compression history is identical)
FAKE  = the same clip with every large face replaced by inswapper_128 (scripts/make_fake_clip.py)

Frames are compared index-for-index. Because frames within one clip are highly correlated, the fitted model
is validated on contiguous time blocks (fit on one half, test on the other), not on random folds.
This is a small, single-clip smoke test: it shows the cues carry signal, not how they generalise.

Usage: python scripts/eval_forensics.py REAL.mp4 FAKE.mp4 FAKE.mp4.labels.json [--neural] [--fit]
"""
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # run from anywhere, no PYTHONPATH needed

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from aegis.forensics.analyzer import bbox_from_landmarks
from aegis.forensics.spatial import COEF_PATH, FEATURES, face_masks, spatial_features
from aegis.models.faces import get_analyzer


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg), ties count half (Mann-Whitney)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def extract(path: str, idxs: set[int], neural: bool, stride_neural: int = 4) -> dict[int, dict]:
    fa = get_analyzer()
    if neural:
        from aegis.models import dfdc
    cap = cv2.VideoCapture(path)
    out, i, k = {}, 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in idxs:
            faces = [f for f in fa.detect(fr, thresh=0.5, max_faces=6) if f.width >= 60]
            if faces:
                f = max(faces, key=lambda f: f.width * f.height)
                l = fa.landmarks(fr, f)
                nb = bbox_from_landmarks(l)
                if nb[2] - nb[0] >= 70:
                    feat = spatial_features(fr, face_masks(l, fr.shape[:2]))
                    if feat is not None:
                        feat["face_w"] = float(nb[2] - nb[0])
                        if neural and k % stride_neural == 0:
                            feat["neural"] = dfdc.fake_probability(fr, [nb])[0]
                        out[i] = feat
                        k += 1
        i += 1
    cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("real"); ap.add_argument("fake"); ap.add_argument("labels")
    ap.add_argument("--neural", action="store_true"); ap.add_argument("--fit", action="store_true")
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--cache", default="")
    a = ap.parse_args()
    lab = json.load(open(a.labels))["swapped"]
    idxs = {i for i, s in enumerate(lab) if s and i % a.stride == 0}
    t0 = time.time()
    cache = Path(a.cache) if a.cache else None
    if cache and cache.is_file():
        d = json.load(open(cache)); R = {int(k): v for k, v in d["real"].items()}; F = {int(k): v for k, v in d["fake"].items()}
    else:
        R = extract(a.real, idxs, a.neural); F = extract(a.fake, idxs, a.neural)
        if cache:
            json.dump({"real": R, "fake": F}, open(cache, "w"))
    common = sorted(set(R) & set(F))
    print(f"paired frames with a usable face in both clips: {len(common)} (extraction {time.time() - t0:.0f}s)")
    if len(common) < 12:
        sys.exit("too few paired frames")
    res = {}
    def report(label, sel):
        for name in FEATURES:
            pf = np.array([F[i][name] for i in sel]); pr = np.array([R[i][name] for i in sel])
            if len(pf) < 8:
                continue
            res.setdefault(label, {})[name] = {"n": int(len(pf)), "auc_fake_higher": round(auc(pf, pr), 3), "real_mean": round(float(pr.mean()), 3),
                                               "fake_mean": round(float(pf.mean()), 3), "frac_pairs_fake_higher": round(float(np.mean(pf > pr)), 2)}
            print(f"{label:18s} {name:12s} n={len(pf):3d}  AUC(fake>real)={auc(pf, pr):.3f}  real {pr.mean():7.3f}  fake {pf.mean():7.3f}")
    report("all faces", common)
    for lo, hi in ((70, 100), (100, 140), (140, 400)):
        report(f"face {lo}-{hi}px", [i for i in common if lo <= R[i]["face_w"] < hi])
    rn = np.array([v["neural"] for v in R.values() if "neural" in v]); fn = np.array([v["neural"] for v in F.values() if "neural" in v])
    if len(rn) >= 8 and len(fn) >= 8:
        res["neural"] = {"n_real": int(len(rn)), "n_fake": int(len(fn)), "auc_fake_higher": round(auc(fn, rn), 3),
                         "real_median": round(float(np.median(rn)), 3), "fake_median": round(float(np.median(fn)), 3)}
        print(f"neural (DFDC B7)  n={len(rn)}/{len(fn)}  AUC(fake>real)={auc(fn, rn):.3f}  real median {np.median(rn):.3f}  fake median {np.median(fn):.3f}")
    if a.fit:
        fit_model(common, R, F, res)
    json.dump({"paired_frames": len(common), "features": res}, open(Path(a.fake).with_suffix(".eval.json"), "w"), indent=1)


def fit_model(common, R, F, res):
    names = [n for n in FEATURES if n in res]
    X = np.array([[R[i][n] for n in names] for i in common] + [[F[i][n] for n in names] for i in common])
    y = np.array([0] * len(common) + [1] * len(common))
    blk = np.array([0 if j < len(common) // 2 else 1 for j in range(len(common))] * 2)
    mu, sd = X.mean(0), X.std(0) + 1e-9

    def logreg(Xs, ys, l2=1.0, it=400, lr=0.1):
        w, b = np.zeros(Xs.shape[1]), 0.0
        for _ in range(it):
            p = 1 / (1 + np.exp(-(Xs @ w + b)))
            w -= lr * (Xs.T @ (p - ys) / len(ys) + l2 * w / len(ys)); b -= lr * (p - ys).mean()
        return w, b
    Z = (X - mu) / sd
    cv = []
    for tr, te in ((0, 1), (1, 0)):
        w, b = logreg(Z[blk == tr], y[blk == tr])
        s = Z[blk == te] @ w + b
        cv.append(auc(s[y[blk == te] == 1], s[y[blk == te] == 0]))
    print(f"time-block cross-validated AUC of the spatial model: {cv[0]:.3f} / {cv[1]:.3f}")
    w, b = logreg(Z, y)
    # shrink: coefficients are fitted to a single clip, so halve them to avoid over-confident scores elsewhere
    coef = {"features": names, "mean": mu.round(4).tolist(), "std": sd.round(4).tolist(), "w": (0.5 * w).round(3).tolist(),
            "b": round(0.5 * b, 3), "fitted_on": "one paired real/swapped clip; block-CV AUC %.2f/%.2f" % tuple(cv)}
    COEF_PATH.write_text(json.dumps(coef, indent=1))
    print("wrote", COEF_PATH, coef)


if __name__ == "__main__":
    main()
