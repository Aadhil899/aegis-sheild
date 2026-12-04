"""Load the engines the main paths need and run each once at start-up, so the first real request is not slow.

Warmed: face finder (Scan, Protect photo), the ArcFace identity model (Protect photo), the neural fake-face check
(Scan), and the voice-cloak encoder. Not warmed, and loaded on first use instead: the held-out judges (FaceNet, SFace,
ECAPA) that only score a finished cloak, and the swapper. They add start-up time and memory that Scan never needs.

Each step loads real weights and runs real inference on a synthetic input; nothing here is faked. A step whose
weights are not installed is reported as "skipped". Progress is exposed at /api/warmup for the loading screen.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np

from ..models import registry

_lock = threading.Lock()
STATE: dict = {"started": False, "done": False, "seconds": None,
               "steps": [{"key": "faces", "label": "Face finder", "state": "waiting"},
                         {"key": "identity", "label": "Identity models", "state": "waiting"},
                         {"key": "forgery", "label": "Fake-face check", "state": "waiting"},
                         {"key": "voice", "label": "Voice models", "state": "waiting"}]}


def _frame() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(60, 190, (480, 640, 3), dtype=np.uint8)


def _fake_face():
    from ..models.faces import Face
    kps = np.array([[270, 200], [370, 200], [320, 250], [282, 300], [358, 300]], dtype=np.float32)
    return Face(bbox=np.array([220, 140, 420, 360], dtype=np.float32), score=1.0, kps=kps)


def _faces() -> bool:
    if not (registry.is_installed("scrfd") and registry.is_installed("landmarks68") and registry.is_installed("arcface")):
        return False
    from ..models.faces import get_analyzer
    fa, img, face = get_analyzer(), _frame(), _fake_face()
    fa.detect(img)
    fa.landmarks(img, face)
    fa.embed(img, face)
    return True


def _identity() -> bool:
    if not registry.is_installed("arcface") or not registry._have("torch"):
        return False
    import torch
    from ..models import identity
    with torch.no_grad():
        x = torch.zeros(1, 3, 112, 112, device=identity.device())
        identity.arcface_tensor(x)
    return True


def _forgery() -> bool:
    if not registry.is_installed("dfdc_b7") or not registry._have("torch"):
        return False
    from ..models import dfdc
    dfdc.fake_probability(_frame(), [np.array([220, 140, 420, 360])])
    return True


def _voice() -> bool:
    if not registry.is_installed("ge2e") or not registry._have("torch"):
        return False
    from ..models import speaker
    wav = (np.random.default_rng(1).standard_normal(32000) * 0.05).astype(np.float32)
    speaker.embed_numpy(wav)
    return True


_RUNNERS = {"faces": _faces, "identity": _identity, "forgery": _forgery, "voice": _voice}


def _run() -> None:
    t0 = time.time()
    for step in STATE["steps"]:
        step["state"] = "loading"
        try:
            step["state"] = "ready" if _RUNNERS[step["key"]]() else "skipped"
        except Exception as e:              # a broken engine is reported, never hidden
            step["state"], step["error"] = "failed", f"{type(e).__name__}: {e}"[:200]
    STATE["seconds"] = round(time.time() - t0, 1)
    STATE["done"] = True


def start() -> None:
    """Begin warming in the background (once). Set AEGIS_NO_WARMUP=1 to turn it off."""
    with _lock:
        if STATE["started"]:
            return
        STATE["started"] = True
    if os.environ.get("AEGIS_NO_WARMUP"):
        STATE["done"] = True
        for s in STATE["steps"]:
            s["state"] = "skipped"
        return
    threading.Thread(target=_run, name="warmup", daemon=True).start()


def status() -> dict:
    return {"done": STATE["done"], "seconds": STATE["seconds"], "steps": STATE["steps"]}
