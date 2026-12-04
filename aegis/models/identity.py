"""Identity encoders used by the shield: one is the attack target, the others are held out.

* ArcFace R50 (``arcface``)  - white-box target; the identity encoder inside Roop / FaceFusion /
  Deep-Live-Cam style swappers. Run through onnx2torch so gradients flow.
* FaceNet VGGFace2 (``facenet``) - held-out judge (or second surrogate in ensemble mode).
* SFace (``sface``)             - held-out judge, run on onnxruntime.

The held-out judges are what make the evaluation honest: a cloak that only fools the model it was
optimised against proves very little.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import registry
from .faces import Face, norm_crop

_lock = threading.Lock()
_cache: dict[str, object] = {}


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _arcface_torch() -> torch.nn.Module:
    with _lock:
        if "arcface" not in _cache:
            import onnx
            try:
                from onnx2torch import convert
            except ImportError as exc:
                raise RuntimeError(
                    "Photo protection needs the 'onnx2torch' package. "
                    "Install it with: python -m pip install 'onnx2torch>=1.5'"
                ) from exc
            m = convert(onnx.load(str(registry.ensure("arcface")))).eval().to(device())
            for p in m.parameters():
                p.requires_grad_(False)
            _cache["arcface"] = m
        return _cache["arcface"]  # type: ignore[return-value]


def _facenet_torch() -> torch.nn.Module:
    with _lock:
        if "facenet" not in _cache:
            from facenet_pytorch import InceptionResnetV1
            m = InceptionResnetV1(pretrained=None, classify=False, num_classes=None)
            sd = torch.load(str(registry.ensure("facenet")), map_location="cpu")
            sd = {k: v for k, v in sd.items() if not k.startswith("logits.")}
            m.load_state_dict(sd, strict=False)
            m = m.eval().to(device())
            for p in m.parameters():
                p.requires_grad_(False)
            _cache["facenet"] = m
        return _cache["facenet"]  # type: ignore[return-value]


def _sface_onnx():
    with _lock:
        if "sface" not in _cache:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.log_severity_level = 3
            _cache["sface"] = ort.InferenceSession(str(registry.ensure("sface")), sess_options=so,
                                                   providers=["CPUExecutionProvider"])
        return _cache["sface"]


# ---- differentiable embedders: input is an aligned 112x112 RGB crop in [0, 1] ----------------------
def arcface_tensor(crop: torch.Tensor) -> torch.Tensor:
    e = _arcface_torch()((crop * 255.0 - 127.5) / 127.5)
    return F.normalize(e, dim=1)


def facenet_tensor(crop: torch.Tensor) -> torch.Tensor:
    x = F.interpolate(crop, size=(160, 160), mode="bilinear", align_corners=False)
    e = _facenet_torch()((x * 255.0 - 127.5) / 128.0)
    return F.normalize(e, dim=1)


TORCH_ENCODERS = {"arcface": arcface_tensor, "facenet": facenet_tensor}


# ---- non-differentiable embedders on a BGR image + face (what an attacker's pipeline does) ----------
def embed_all(img_bgr: np.ndarray, face: Face, which=("arcface", "facenet", "sface")) -> dict[str, np.ndarray]:
    crop, _ = norm_crop(img_bgr, face.kps, 112)
    out: dict[str, np.ndarray] = {}
    rgb = torch.from_numpy(crop[:, :, ::-1].copy()).permute(2, 0, 1)[None].float().div(255.0).to(device())
    with torch.no_grad():
        if "arcface" in which:
            out["arcface"] = arcface_tensor(rgb)[0].cpu().numpy()
        if "facenet" in which and registry.is_installed("facenet"):
            out["facenet"] = facenet_tensor(rgb)[0].cpu().numpy()
    if "sface" in which and registry.is_installed("sface"):
        s = _sface_onnx()
        blob = cv2.dnn.blobFromImage(crop, 1.0, (112, 112), (0, 0, 0), swapRB=True)
        e = s.run(None, {s.get_inputs()[0].name: blob})[0][0]
        out["sface"] = (e / (np.linalg.norm(e) + 1e-9)).astype(np.float32)
    return out


def cosine(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: float(np.dot(a[k], b[k])) for k in a if k in b}


def available_encoders() -> list[str]:
    names = ["arcface"]
    if registry.is_installed("facenet"):
        names.append("facenet")
    if registry.is_installed("sface"):
        names.append("sface")
    return names
