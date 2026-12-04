"""Face detection, landmarks and identity embedding on onnxruntime (no insightface package needed).

Models (all from the InsightFace ``buffalo_l`` pack):
  * SCRFD ``det_10g``   : face boxes + 5 key points
  * ``1k3d68``          : 68 3-D landmarks (iBUG layout) for eyes, mouth, jaw, head pose
  * ArcFace ``w600k_r50``: 512-d identity embedding
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort

from .. import config
from . import registry

# Canonical ArcFace 5-point template for a 112x112 crop.
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

# iBUG 68-point index groups.
IDX_JAW = list(range(0, 17))
IDX_R_BROW = list(range(17, 22))
IDX_L_BROW = list(range(22, 27))
IDX_NOSE = list(range(27, 36))
IDX_R_EYE = list(range(36, 42))
IDX_L_EYE = list(range(42, 48))
IDX_MOUTH_OUTER = list(range(48, 60))
IDX_MOUTH_INNER = list(range(60, 68))


@dataclass
class Face:
    bbox: np.ndarray                 # x1, y1, x2, y2 in image pixels
    score: float
    kps: np.ndarray                  # (5, 2) left-eye, right-eye, nose, mouth-left, mouth-right
    lmk68: np.ndarray | None = None  # (68, 3)
    embedding: np.ndarray | None = None

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    def norm_bbox(self, w: int, h: int) -> list[float]:
        x1, y1, x2, y2 = self.bbox
        return [round(float(x1) / w, 4), round(float(y1) / h, 4),
                round(float(x2 - x1) / w, 4), round(float(y2 - y1) / h, 4)]


def _session(path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if config.THREADS:
        so.intra_op_num_threads = config.THREADS
    prov = [p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider") if p in ort.get_available_providers()]
    return ort.InferenceSession(str(path), sess_options=so, providers=prov + ["CPUExecutionProvider"])


def _bakes_in_norm(path) -> bool:
    """MXNet-exported models start with Sub/Mul nodes: they expect raw 0..255 input."""
    import onnx  # imported lazily; only needed once per model
    g = onnx.load(str(path), load_external_data=False).graph
    sub = mul = False
    for i, node in enumerate(g.node[:8]):
        if node.name.startswith(("Sub", "_minus")):
            sub = True
        if node.name.startswith(("Mul", "_mul")):
            mul = True
        if i < 3 and node.name == "bn_data":
            sub = mul = True
    return sub and mul


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares 2-D similarity (Umeyama). Returns the 2x3 matrix mapping src -> dst."""
    src = src.astype(np.float64)
    dst = dst.astype(np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    var_s = (sc ** 2).sum() / len(src)
    cov = dc.T @ sc / len(src)
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[1, 1] = -1
    r = u @ s @ vt
    scale = (d * np.diag(s)).sum() / max(var_s, 1e-12)
    t = mu_d - scale * r @ mu_s
    m = np.zeros((2, 3), dtype=np.float32)
    m[:, :2] = scale * r
    m[:, 2] = t
    return m


def align_matrix(kps: np.ndarray, size: int = 112) -> np.ndarray:
    """2x3 matrix mapping image coordinates to an ArcFace-aligned size x size crop."""
    if size % 112 == 0:
        ratio, diff_x = size / 112.0, 0.0
    else:                                   # 128 -> used by inswapper
        ratio = size / 128.0
        diff_x = 8.0 * ratio
    dst = ARCFACE_DST * ratio
    dst = dst.copy()
    dst[:, 0] += diff_x
    return similarity_transform(kps, dst)


def norm_crop(img_bgr: np.ndarray, kps: np.ndarray, size: int = 112) -> tuple[np.ndarray, np.ndarray]:
    m = align_matrix(kps, size)
    return cv2.warpAffine(img_bgr, m, (size, size), borderValue=0.0), m


class FaceAnalyzer:
    """Thread-safe, lazily-loaded detector + landmarker + embedder."""

    def __init__(self, det_size: int = 640) -> None:
        self.det_size = det_size
        self._lock = threading.Lock()
        self._det = self._lmk = self._rec = None
        self._rec_raw = self._lmk_raw = False

    # ---- lazy loading -------------------------------------------------
    def _load_det(self):
        if self._det is None:
            self._det = _session(registry.ensure("scrfd"))
            self._det_in = self._det.get_inputs()[0].name
            self._det_out = [o.name for o in self._det.get_outputs()]
        return self._det

    def _load_lmk(self):
        if self._lmk is None:
            p = registry.ensure("landmarks68")
            self._lmk_raw = _bakes_in_norm(p)
            self._lmk = _session(p)
            self._lmk_in = self._lmk.get_inputs()[0].name
        return self._lmk

    def _load_rec(self):
        if self._rec is None:
            p = registry.ensure("arcface")
            self._rec_raw = _bakes_in_norm(p)
            self._rec = _session(p)
            self._rec_in = self._rec.get_inputs()[0].name
        return self._rec

    # ---- detection ----------------------------------------------------
    def detect(self, img_bgr: np.ndarray, thresh: float = 0.5, max_faces: int = 8,
               det_size: int | None = None) -> list[Face]:
        det = self._load_det()
        size = det_size or self.det_size
        h, w = img_bgr.shape[:2]
        ratio = h / w
        if ratio > 1.0:
            nh, nw = size, max(1, int(size / ratio))
        else:
            nw, nh = size, max(1, int(size * ratio))
        scale = nh / h
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (size, size), (127.5,) * 3, swapRB=True)
        outs = det.run(self._det_out, {self._det_in: blob})

        scores_l, boxes_l, kps_l = [], [], []
        for idx, stride in enumerate((8, 16, 32)):
            scores = outs[idx][:, 0]
            bbox_p = outs[idx + 3] * stride
            kps_p = outs[idx + 6] * stride
            fh = fw = size // stride
            ys, xs = np.mgrid[:fh, :fw]
            centers = (np.stack([xs, ys], -1).astype(np.float32) * stride).reshape(-1, 2)
            centers = np.repeat(centers, 2, axis=0)  # 2 anchors per cell
            keep = np.where(scores >= thresh)[0]
            if not len(keep):
                continue
            c = centers[keep]
            b = bbox_p[keep]
            boxes_l.append(np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], 1))
            k = kps_p[keep].reshape(-1, 5, 2)
            kps_l.append(c[:, None, :] + k)
            scores_l.append(scores[keep])
        if not scores_l:
            return []
        scores = np.concatenate(scores_l)
        boxes = np.concatenate(boxes_l) / scale
        kps = np.concatenate(kps_l) / scale
        order = scores.argsort()[::-1]
        keep = self._nms(boxes[order], scores[order], 0.4)
        faces = []
        for i in order[keep][:max_faces]:
            bb = boxes[i].copy()
            bb[[0, 2]] = bb[[0, 2]].clip(0, w - 1)
            bb[[1, 3]] = bb[[1, 3]].clip(0, h - 1)
            faces.append(Face(bbox=bb.astype(np.float32), score=float(scores[i]), kps=kps[i].astype(np.float32)))
        return faces

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
        x1, y1, x2, y2 = boxes.T
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = np.arange(len(boxes))
        keep = []
        while order.size:
            i = order[0]
            keep.append(int(i))
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[1:][iou <= thr]
        return keep

    # ---- landmarks ----------------------------------------------------
    def landmarks(self, img_bgr: np.ndarray, face: Face) -> np.ndarray:
        """68 landmarks (x, y, z) in image pixel coordinates."""
        lmk = self._load_lmk()
        x1, y1, x2, y2 = face.bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        size = 192
        scale = size / (max(x2 - x1, y2 - y1) * 1.5)
        m = np.array([[scale, 0, size / 2 - cx * scale], [0, scale, size / 2 - cy * scale]], dtype=np.float32)
        crop = cv2.warpAffine(img_bgr, m, (size, size), borderValue=0.0)
        mean, std = (0.0, 1.0) if self._lmk_raw else (127.5, 128.0)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / std, (size, size), (mean,) * 3, swapRB=True)
        pred = lmk.run(None, {self._lmk_in: blob})[0][0].reshape(-1, 3)[-68:].copy()
        pred[:, :2] = (pred[:, :2] + 1) * (size // 2)
        pred[:, 2] *= size // 2
        inv = cv2.invertAffineTransform(m)
        xy = pred[:, :2] @ inv[:, :2].T + inv[:, 2]
        out = np.concatenate([xy, (pred[:, 2:3] / scale)], axis=1).astype(np.float32)
        face.lmk68 = out
        return out

    # ---- identity ------------------------------------------------------
    def embed_crop(self, crop112_bgr: np.ndarray) -> np.ndarray:
        rec = self._load_rec()
        mean, std = (0.0, 1.0) if self._rec_raw else (127.5, 127.5)
        blob = cv2.dnn.blobFromImage(crop112_bgr, 1.0 / std, (112, 112), (mean,) * 3, swapRB=True)
        e = rec.run(None, {self._rec_in: blob})[0][0]
        return (e / (np.linalg.norm(e) + 1e-9)).astype(np.float32)

    def embed(self, img_bgr: np.ndarray, face: Face) -> np.ndarray:
        crop, _ = norm_crop(img_bgr, face.kps, 112)
        face.embedding = self.embed_crop(crop)
        return face.embedding

    def analyse(self, img_bgr: np.ndarray, with_landmarks: bool = True, with_embedding: bool = False,
                max_faces: int = 4, thresh: float = 0.5) -> list[Face]:
        faces = self.detect(img_bgr, thresh=thresh, max_faces=max_faces)
        for f in faces:
            if with_landmarks:
                self.landmarks(img_bgr, f)
            if with_embedding:
                self.embed(img_bgr, f)
        return faces

    def largest(self, img_bgr: np.ndarray, **kw) -> Face | None:
        faces = self.analyse(img_bgr, **kw)
        if not faces:
            return None
        return max(faces, key=lambda f: f.width * f.height)


_ANALYZER: FaceAnalyzer | None = None
_ANALYZER_LOCK = threading.Lock()


def get_analyzer() -> FaceAnalyzer:
    global _ANALYZER
    with _ANALYZER_LOCK:
        if _ANALYZER is None:
            _ANALYZER = FaceAnalyzer()
        return _ANALYZER
