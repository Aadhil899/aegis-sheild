"""DFDC face-forgery classifier (EfficientNet-B7 NS) from the Deepfake Detection Challenge winner
(https://github.com/selimsef/dfdc_deepfake_challenge, MIT). Inference-only re-implementation:
a timm encoder + average pool + one linear unit, with the reference pre-processing."""

from __future__ import annotations

import threading

import cv2
import numpy as np
import timm
import torch

from . import registry

SIZE = 380
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_lock = threading.Lock()
_state: dict = {}


def _load():
    with _lock:
        if "m" not in _state:
            sd = torch.load(str(registry.ensure("dfdc_b7")), map_location="cpu", weights_only=False)["state_dict"]
            enc = timm.create_model("tf_efficientnet_b7_ns", pretrained=False, num_classes=0)
            enc.load_state_dict({k.replace("module.encoder.", ""): v for k, v in sd.items()
                                 if k.startswith("module.encoder.")}, strict=False)
            fc = torch.nn.Linear(2560, 1)
            fc.load_state_dict({"weight": sd["module.fc.weight"], "bias": sd["module.fc.bias"]})
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            _state.update(m=enc.eval().to(dev), fc=fc.eval().to(dev), dev=dev)
        return _state


def prepare(frame_bgr: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """Reference pre-processing: pad the face box by 1/3 on every side, isotropic resize, zero-pad to square."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    pw, ph = (x2 - x1) // 3, (y2 - y1) // 3
    crop = frame_bgr[max(y1 - ph, 0):min(y2 + ph, h), max(x1 - pw, 0):min(x2 + pw, w)]
    ch, cw = crop.shape[:2]
    s = SIZE / max(ch, cw)
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    crop = cv2.resize(crop, (max(1, int(cw * s)), max(1, int(ch * s))), interpolation=interp)
    canvas = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    canvas[:crop.shape[0], :crop.shape[1]] = crop
    return canvas


def fake_probability(frame_bgr: np.ndarray, bboxes: list[np.ndarray]) -> list[float]:
    """P(fake) for each face box in a BGR frame."""
    if not bboxes:
        return []
    st = _load()
    batch = []
    for b in bboxes:
        rgb = prepare(frame_bgr, b)[:, :, ::-1].astype(np.float32) / 255.0
        batch.append(((rgb - _MEAN) / _STD).transpose(2, 0, 1))
    x = torch.from_numpy(np.stack(batch)).to(st["dev"])
    with torch.no_grad():
        feat = st["m"].forward_features(x).mean(dim=(2, 3))
        return torch.sigmoid(st["fc"](feat))[:, 0].cpu().numpy().tolist()
