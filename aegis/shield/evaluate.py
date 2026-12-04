"""Measure what a cloak actually does.

Everything here uses the *attacker's* pipeline (detect -> 5-point align -> embed) on the final
8-bit image, after real re-encoding (Pillow JPEG, OpenCV resize and denoise). Models the cloak was
not optimised against are reported separately as "held out".
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from ..models import identity
from ..models.faces import Face, get_analyzer


def _jpeg(img: np.ndarray, q: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img[:, :, ::-1]).save(buf, "JPEG", quality=q)
    return np.array(Image.open(io.BytesIO(buf.getvalue())))[:, :, ::-1].copy()


def _social(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(64, w // 2), max(64, h // 2)), interpolation=cv2.INTER_AREA)
    return _jpeg(small, 60)


def _denoise(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = 900 / max(h, w)
    work = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    return cv2.fastNlMeansDenoisingColored(work, None, 7, 7, 7, 21)


def _rescale_purify(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return _jpeg(up, 85)


CONDITIONS = [
    ("As posted (PNG, no re-encode)", lambda x: x),
    ("JPEG quality 90", lambda x: _jpeg(x, 90)),
    ("JPEG quality 75", lambda x: _jpeg(x, 75)),
    ("Social-media style: half size + JPEG 60", _social),
    ("Purification: non-local-means denoise", _denoise),
    ("Purification: down-up scale + JPEG 85", _rescale_purify),
]


def _match_face(faces: list[Face], ref_norm: np.ndarray, hw: tuple[int, int]) -> Face | None:
    h, w = hw
    best, best_iou = None, 0.0
    for f in faces:
        b = f.bbox / np.array([w, h, w, h], dtype=np.float32)
        ix1, iy1 = max(b[0], ref_norm[0]), max(b[1], ref_norm[1])
        ix2, iy2 = min(b[2], ref_norm[2]), min(b[3], ref_norm[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (b[2] - b[0]) * (b[3] - b[1]) + (ref_norm[2] - ref_norm[0]) * (ref_norm[3] - ref_norm[1]) - inter
        iou = inter / union if union > 0 else 0
        if iou > best_iou:
            best, best_iou = f, iou
    return best if best_iou > 0.3 else None


def embeddings_for(img: np.ndarray, ref_norm: np.ndarray, encoders) -> dict[str, np.ndarray] | None:
    fa = get_analyzer()
    faces = fa.analyse(img, with_landmarks=False, max_faces=6, thresh=0.4)
    f = _match_face(faces, ref_norm, img.shape[:2])
    return identity.embed_all(img, f, encoders) if f else None


def visibility(orig: np.ndarray, shielded: np.ndarray, face_bbox: np.ndarray) -> dict:
    diff = shielded.astype(np.float32) - orig.astype(np.float32)
    mse = float((diff ** 2).mean())
    psnr = 99.0 if mse < 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))
    x1, y1, x2, y2 = face_bbox.astype(int)
    o, s = orig[y1:y2, x1:x2], shielded[y1:y2, x1:x2]
    mse_f = float(((s.astype(np.float32) - o.astype(np.float32)) ** 2).mean())
    psnr_f = 99.0 if mse_f < 1e-9 else float(10 * np.log10(255.0 ** 2 / mse_f))
    ssim_f = float(structural_similarity(o, s, channel_axis=2, data_range=255)) if min(o.shape[:2]) >= 7 else 1.0
    return {
        "psnr_db": round(psnr, 1), "psnr_face_db": round(psnr_f, 1), "ssim_face": round(ssim_f, 3),
        "max_change_levels": int(np.abs(diff).max()), "mean_change_levels": round(float(np.abs(diff).mean()), 2),
        "changed_pixel_pct": round(float((np.abs(diff).max(axis=2) > 0).mean() * 100), 1),
    }


def evaluate_cloak(orig: np.ndarray, shielded: np.ndarray, attacked=("arcface",),
                   conditions=None) -> dict:
    fa = get_analyzer()
    encoders = identity.available_encoders()
    f0 = fa.largest(orig, with_landmarks=False, thresh=0.4)
    if f0 is None:
        raise ValueError("No face found in the original image.")
    h, w = orig.shape[:2]
    ref_norm = f0.bbox / np.array([w, h, w, h], dtype=np.float32)
    base = identity.embed_all(orig, f0, encoders)

    rows = []
    for name, fn in (conditions or CONDITIONS):
        row = {"condition": name, "unprotected": {}, "protected": {}, "protected_face_found": True}
        eu = embeddings_for(fn(orig), ref_norm, encoders)
        ep = embeddings_for(fn(shielded), ref_norm, encoders)
        if eu:
            row["unprotected"] = {k: round(v, 3) for k, v in identity.cosine(base, eu).items()}
        if ep:
            row["protected"] = {k: round(v, 3) for k, v in identity.cosine(base, ep).items()}
        else:
            row["protected_face_found"] = False
        rows.append(row)
    return {
        "encoders": [{"key": k, "role": "attacked" if k in attacked else "held-out"} for k in encoders],
        "rows": rows,
        "visibility": visibility(orig, shielded, f0.bbox),
    }


def diff_heatmap(orig: np.ndarray, shielded: np.ndarray, gain: float = 12.0) -> np.ndarray:
    """Amplified |difference| so the invisible perturbation can be inspected (BGR image)."""
    d = np.abs(shielded.astype(np.float32) - orig.astype(np.float32)).max(axis=2) * gain
    d = np.clip(d, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(d, cv2.COLORMAP_INFERNO)
