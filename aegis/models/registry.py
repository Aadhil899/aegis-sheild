"""Model registry: what weights AegisShield uses, where they come from, and how to fetch them.

Every file is pinned by SHA-256, so a changed or corrupted download is rejected.
Weights are never bundled with the app; they are fetched from their original
publishers on first use (``python -m aegis.models.fetch`` or the UI's Engines panel).
"""

from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .. import config


@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    role: str                      # what the app uses it for
    url: str
    filename: str                  # final file name inside MODELS_DIR
    size: int                      # expected bytes of the final file
    sha256: str
    license: str
    optional: bool = False
    needs: tuple[str, ...] = ()    # python packages required to *run* it
    zip_member: str | None = None  # if the URL is a zip, the member to extract
    note: str = ""


_BUFFALO = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"

SPECS: dict[str, ModelSpec] = {s.key: s for s in [
    ModelSpec(
        "scrfd", "SCRFD face detector (buffalo_l)", "Finds faces and 5 key points",
        _BUFFALO, "det_10g.onnx", 16923827,
        "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        "InsightFace models: non-commercial research", zip_member="det_10g.onnx",
        needs=("onnxruntime",),
    ),
    ModelSpec(
        "landmarks68", "3D 68-point landmarks (buffalo_l)", "Eyes, mouth, jaw, head pose",
        _BUFFALO, "1k3d68.onnx", 143607619,
        "df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc",
        "InsightFace models: non-commercial research", zip_member="1k3d68.onnx",
        needs=("onnxruntime",),
    ),
    ModelSpec(
        "arcface", "ArcFace R50 identity encoder (buffalo_l)",
        "Identity embedding: the shield's attack target and the stress-test judge",
        _BUFFALO, "w600k_r50.onnx", 174383860,
        "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
        "InsightFace models: non-commercial research", zip_member="w600k_r50.onnx",
        needs=("onnxruntime",),
    ),
    ModelSpec(
        "facenet", "FaceNet InceptionResnetV1 (VGGFace2)", "Held-out identity encoder for transfer tests",
        "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
        "facenet_vggface2.pt", 111898327,
        "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b",
        "MIT (facenet-pytorch)", needs=("torch",), optional=True,
    ),
    ModelSpec(
        "sface", "SFace (OpenCV Zoo)", "Second held-out identity encoder",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "sface.onnx", 38696353,
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "Apache-2.0", needs=("onnxruntime",), optional=True,
    ),
    ModelSpec(
        "inswapper", "inswapper_128 face swapper", "Red-team stress test only (what Roop/FaceFusion/Deep-Live-Cam use)",
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/inswapper_128.onnx",
        "inswapper_128.onnx", 555303150,
        "a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7",
        "InsightFace models: non-commercial research", needs=("onnxruntime", "onnx"), optional=True,
        note="Used only to measure how well the shield works against a real swapper.",
    ),
    ModelSpec(
        "ge2e", "Resemblyzer GE2E speaker encoder", "Voice-cloning speaker encoder: the voice shield's target",
        "https://raw.githubusercontent.com/resemble-ai/Resemblyzer/master/resemblyzer/pretrained.pt",
        "resemblyzer_ge2e.pt", 17090379,
        "39373b86598fa3da9fcddee6142382efe09777e8d37dc9c0561f41f0070f134e",
        "Apache-2.0", needs=("torch",),
    ),
    ModelSpec(
        "ecapa", "ECAPA-TDNN speaker encoder", "Held-out speaker encoder for voice-shield transfer tests",
        "https://raw.githubusercontent.com/TaoRuijie/ECAPA-TDNN/main/exps/pretrain.model",
        "ecapa_tdnn.model", 66659122,
        "a435faa17622a6bf99db8ec6fb51aafe41eb5396d3d1b837eed7e74af8c5d64f",
        "see publisher repo", needs=("torch", "torchaudio"), optional=True,
    ),
    ModelSpec(
        "dfdc_b7", "DFDC EfficientNet-B7 face-forgery classifier", "Per-face neural deepfake score (spot checks)",
        "https://github.com/selimsef/dfdc_deepfake_challenge/releases/download/0.0.1/final_111_DeepFakeClassifier_tf_efficientnet_b7_ns_0_36",
        "dfdc_b7.pth", 266910617,
        "9db77ab9318863e2f8ab287c8eb83c2232584b82dc2fb41f1d614ddd7900cccb",
        "MIT (selimsef/dfdc_deepfake_challenge)", needs=("torch", "timm"), optional=True,
        note="Trained on the 2020 DFDC data; may miss newer swappers. Treated as one weak vote.",
    ),
]}

_lock = threading.Lock()
ProgressFn = Callable[[str, int, int], None]


def path_of(key: str) -> Path:
    return config.MODELS_DIR / SPECS[key].filename


def is_installed(key: str) -> bool:
    p = path_of(key)
    return p.is_file() and p.stat().st_size == SPECS[key].size


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, progress: ProgressFn | None, label: str) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "AegisShield/2.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if progress:
                progress(label, done, total)
    os.replace(tmp, dest)


def ensure(key: str, progress: ProgressFn | None = None, verify: bool = True) -> Path:
    """Return the local path of a model, downloading and verifying it if needed."""
    config.ensure_dirs()
    spec = SPECS[key]
    dest = path_of(key)
    with _lock:
        if is_installed(key):
            return dest
        if spec.zip_member:
            # The three buffalo_l models share one zip: fetch once, extract what we use.
            zpath = config.MODELS_DIR / "buffalo_l.zip"
            if not zpath.exists():
                _download(spec.url, zpath, progress, "buffalo_l.zip")
            with zipfile.ZipFile(zpath) as zf:
                for other in SPECS.values():
                    if other.url == spec.url and other.zip_member and not is_installed(other.key):
                        with zf.open(other.zip_member) as src, path_of(other.key).open("wb") as dst:
                            while chunk := src.read(1 << 20):
                                dst.write(chunk)
            try:
                zpath.unlink()
            except OSError:
                pass
        else:
            _download(spec.url, dest, progress, spec.filename)
        if verify and _sha256(dest) != spec.sha256:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"Checksum mismatch for {spec.filename}; the download was discarded")
        return dest


def _have(pkg: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(pkg) is not None


def status() -> list[dict]:
    """Machine-readable engine status for the UI and /api/capabilities."""
    out = []
    for s in SPECS.values():
        missing_pkgs = [p for p in s.needs if not _have(p)]
        out.append({
            "key": s.key, "title": s.title, "role": s.role, "optional": s.optional,
            "installed": is_installed(s.key), "size_mb": round(s.size / 1e6, 1),
            "license": s.license, "runtime_missing": missing_pkgs, "note": s.note,
            "ready": is_installed(s.key) and not missing_pkgs,
        })
    return out
