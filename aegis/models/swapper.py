"""inswapper_128 wrapper: a *red-team harness* for measuring the shield.

inswapper_128 is the face-swap model behind Roop, FaceFusion and Deep-Live-Cam. AegisShield uses it
for one purpose: to test whether a protected photo makes a real swapper produce a worse copy of the
person, and to generate labelled fake frames for evaluating the detector. It is not exposed as a
general "swap any face" feature.

Pre/post-processing follows the public InsightFace reference implementation.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np
import onnxruntime as ort

from .. import config
from . import registry
from .faces import Face, get_analyzer, norm_crop

_lock = threading.Lock()
_state: dict = {}


def _load():
    with _lock:
        if "sess" not in _state:
            path = registry.ensure("inswapper")
            emap_path = config.MODELS_DIR / "inswapper_emap.npy"
            if emap_path.exists():
                emap = np.load(emap_path)
            else:
                import onnx
                from onnx import numpy_helper
                emap = numpy_helper.to_array(onnx.load(str(path)).graph.initializer[-1])
                np.save(emap_path, emap)
            so = ort.SessionOptions()
            so.log_severity_level = 3
            if config.THREADS:
                so.intra_op_num_threads = config.THREADS
            _state["sess"] = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
            _state["emap"] = emap
        return _state["sess"], _state["emap"]


def swap_face(source_img: np.ndarray, source_face: Face, target_img: np.ndarray, target_face: Face) -> np.ndarray:
    """Return ``target_img`` with ``target_face`` replaced by the identity of ``source_face``."""
    sess, emap = _load()
    fa = get_analyzer()
    emb = source_face.embedding if source_face.embedding is not None else fa.embed(source_img, source_face)
    latent = emb.reshape(1, -1) @ emap
    latent = (latent / np.linalg.norm(latent)).astype(np.float32)

    aimg, m = norm_crop(target_img, target_face.kps, 128)
    blob = cv2.dnn.blobFromImage(aimg, 1.0 / 255.0, (128, 128), (0, 0, 0), swapRB=True)
    pred = sess.run(["output"], {"target": blob, "source": latent})[0][0]
    fake = np.clip(255 * pred.transpose(1, 2, 0), 0, 255).astype(np.uint8)[:, :, ::-1]

    h, w = target_img.shape[:2]
    inv = cv2.invertAffineTransform(m)
    fake_w = cv2.warpAffine(fake, inv, (w, h), borderValue=0.0).astype(np.float32)
    white = cv2.warpAffine(np.full((128, 128), 255, np.float32), inv, (w, h), borderValue=0.0)
    white[white > 20] = 255
    ys, xs = np.where(white == 255)
    if not len(ys):
        return target_img.copy()
    size = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min())))
    k = max(size // 10, 10)
    mask = cv2.erode(white, np.ones((k, k), np.uint8))
    k = max(size // 20, 5)
    mask = cv2.GaussianBlur(mask, (2 * k + 1, 2 * k + 1), 0) / 255.0
    mask = mask[:, :, None]
    return (mask * fake_w + (1 - mask) * target_img.astype(np.float32)).astype(np.uint8)
