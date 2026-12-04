"""Face-versus-scene spatial statistics.

Face swappers such as inswapper_128 synthesise the face at 128x128 and paste it back, so the swapped region
is typically softer and has a different noise texture than the surrounding frame, with a colour seam at the
paste boundary. These features measure exactly that. Which of them separate real from swapped faces is decided
empirically (``scripts/eval_forensics.py``), and the model coefficients are fitted from that measurement.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..models.faces import IDX_JAW, IDX_L_BROW, IDX_R_BROW

COEF_PATH = Path(__file__).with_name("spatial_coef.json")
FEATURES = ["softness", "noise_ratio", "edge_jump", "band_ratio"]


def face_masks(l: np.ndarray, shape: tuple[int, int]) -> dict:
    """Hull, inner (eroded), boundary bands and context ring masks from 68 landmarks."""
    h, w = shape
    pts = l[:, :2].astype(np.float32)
    jaw = pts[IDX_JAW]
    brows = pts[IDX_R_BROW + IDX_L_BROW].copy()
    face_h = pts[8, 1] - brows[:, 1].min()
    brows[:, 1] -= 0.28 * face_h                                      # reach up to the hairline
    hull_pts = cv2.convexHull(np.concatenate([jaw, brows]).astype(np.float32)).reshape(-1, 2)
    hull = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(hull, hull_pts.astype(np.int32), 255)
    k = max(3, int(0.05 * face_h)) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    inner = cv2.erode(hull, ker, iterations=2)
    band_in = cv2.subtract(hull, cv2.erode(hull, ker))
    outer = cv2.dilate(hull, ker, iterations=1)
    band_out = cv2.subtract(cv2.dilate(hull, ker, iterations=2), outer)
    k2 = max(5, int(0.30 * face_h)) | 1
    ring = cv2.subtract(cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))),
                        cv2.dilate(hull, ker, iterations=3))
    return {"hull": hull, "inner": inner, "band_in": band_in, "band_out": band_out, "ring": ring,
            "hull_pts": hull_pts.astype(np.float32)}


def _masked(arr: np.ndarray, m: np.ndarray) -> np.ndarray:
    return arr[m > 0]


def spatial_features(frame: np.ndarray, masks: dict) -> dict | None:
    """Features computed on a crop around the face. Positive 'softness' / 'noise_ratio' = face is smoother."""
    ys, xs = np.nonzero(masks["ring"] | masks["hull"])
    if len(ys) < 400:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = frame[y0:y1, x0:x1]
    m = {k: v[y0:y1, x0:x1] for k, v in masks.items() if k != "hull_pts"}
    if (m["inner"] > 0).sum() < 150 or (m["ring"] > 0).sum() < 150:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # high-frequency energy: Laplacian of the lightly smoothed image
    lap = cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0.8), cv2.CV_32F)
    hf_face = float(np.mean(_masked(lap, m["inner"]) ** 2)) + 1e-6
    hf_ring = float(np.mean(_masked(lap, m["ring"]) ** 2)) + 1e-6
    # fine noise residual
    res = gray - cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
    nz_face = float(np.std(_masked(res, m["inner"]))) + 1e-6
    nz_ring = float(np.std(_masked(res, m["ring"]))) + 1e-6
    # colour seam at the paste boundary (CIE Lab)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = _masked(lab, m["band_in"]), _masked(lab, m["band_out"])
    jump = float(np.linalg.norm(np.median(a, 0) - np.median(b, 0))) if len(a) > 30 and len(b) > 30 else 0.0
    # sharpness across the boundary relative to inside (a pasted face often has a soft rim)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    gm = np.sqrt(gx ** 2 + gy ** 2)
    band = float(np.mean(_masked(gm, m["band_in"]) + 1e-6) / (np.mean(_masked(gm, m["band_out"])) + 1e-6))
    return {"softness": float(np.log(hf_ring / hf_face)), "noise_ratio": float(np.log(nz_ring / nz_face)),
            "edge_jump": jump, "band_ratio": float(np.log(band)),
            "hf_ratio": float(np.sqrt(hf_face / hf_ring))}


class SpatialModel:
    """Logistic model over the spatial features. Coefficients come from spatial_coef.json (fitted on measured
    data); without it a conservative hand-set prior is used."""

    # Prior set from one paired real/swapped shot (14 frames, faces 140-207 px): softer face than surroundings
    # (softness +0.67 log units) and a softer rim (band_ratio +0.19) on swapped frames. Not validated elsewhere.
    DEFAULT = {"features": ["softness", "band_ratio"], "mean": [0.65, -0.08], "std": [1.0, 1.0], "w": [0.9, 3.0], "b": 0.0}

    def __init__(self) -> None:
        self.c = self.DEFAULT
        if COEF_PATH.is_file():
            try:
                self.c = json.loads(COEF_PATH.read_text())
            except Exception:
                pass

    def score(self, feat: dict) -> float:
        z = 0.0
        for name, mu, sd, w in zip(self.c["features"], self.c["mean"], self.c["std"], self.c["w"]):
            z += w * (feat.get(name, mu) - mu) / sd
        return float(np.tanh(z + self.c["b"]))
