"""Image identity cloak.

Finds each face, then optimises a bounded perturbation (L-infinity budget, face-local, texture
weighted) that moves the face's identity embedding away from the real one in the ArcFace encoder,
the identity encoder used by common live face-swap tools. Optimisation is done *through* the same
5-point alignment an attacker's pipeline uses, and through random resize / blur / noise / JPEG so the
perturbation is meant to survive a normal upload.

This is a research-grade defence, not a guarantee: see ``evaluate.py`` for how it is measured.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..models import identity
from ..models.faces import Face, align_matrix, get_analyzer
from .diffjpeg import diff_jpeg

Progress = Callable[[float, str], None]


@dataclass
class CloakParams:
    eps: float = 8.0                       # budget in 8-bit levels, at the most textured pixels
    steps: int = 30
    surrogates: tuple[str, ...] = ("arcface",)
    region_scale: float = 1.7              # optimised region = face box x this
    max_faces: int = 3
    jpeg_quality: tuple[int, int] = (50, 92)
    seed: int = 7
    momentum: float = 0.9


@dataclass
class CloakResult:
    image: np.ndarray                      # BGR uint8, same size as the input
    faces: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    params: CloakParams | None = None


# ---------------------------------------------------------------------------------------------
def _theta(a: np.ndarray, hw: tuple[int, int], size: int, jitter: np.ndarray | None = None) -> torch.Tensor:
    """affine_grid theta that samples a size x size crop defined by region->crop matrix ``a``."""
    h, w = hw
    a3 = np.vstack([a, [0, 0, 1]]).astype(np.float64)
    if jitter is not None:
        a3 = jitter @ a3
    inv = np.linalg.inv(a3)
    p_out = np.array([[(size - 1) / 2, 0, (size - 1) / 2], [0, (size - 1) / 2, (size - 1) / 2], [0, 0, 1]])
    n_in = np.array([[2 / (w - 1), 0, -1], [0, 2 / (h - 1), -1], [0, 0, 1]])
    return torch.from_numpy((n_in @ inv @ p_out)[:2]).float()


def crop_tensor(x: torch.Tensor, a: np.ndarray, size: int = 112, jitter: np.ndarray | None = None) -> torch.Tensor:
    th = _theta(a, x.shape[-2:], size, jitter).to(x.device)[None]
    grid = F.affine_grid(th, (1, 3, size, size), align_corners=True)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = max(3, int(sigma * 4) | 1)
    ax = torch.arange(k, dtype=x.dtype, device=x.device) - k // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)


def _eot(x: torch.Tensor, rng: np.random.Generator, q_range: tuple[int, int]) -> torch.Tensor:
    """Random, differentiable stand-in for what a platform does to an upload."""
    h, w = x.shape[-2:]
    if rng.random() < 0.5:
        s = float(rng.uniform(0.5, 0.95))
        x = F.interpolate(x, scale_factor=s, mode="bilinear", antialias=True, align_corners=False)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    if rng.random() < 0.3:
        x = _gaussian_blur(x, float(rng.uniform(0.4, 1.1)))
    if rng.random() < 0.7:
        x = diff_jpeg(x, float(rng.uniform(*q_range)))
    if rng.random() < 0.3:
        x = torch.clamp(x + torch.randn_like(x) * float(rng.uniform(0.002, 0.01)), 0, 1)
    return x


def _feather_mask(h: int, w: int, bbox: np.ndarray, expand: float = 1.25) -> np.ndarray:
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    rx, ry = (bbox[2] - bbox[0]) / 2 * expand, (bbox[3] - bbox[1]) / 2 * expand * 1.05
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    m = np.clip(1.6 - 1.6 * d, 0, 1).astype(np.float32)           # solid in the middle, soft edge
    k = int(max(3, (bbox[2] - bbox[0]) * 0.12)) | 1
    return cv2.GaussianBlur(m, (k, k), 0)


def _texture_map(rgb01: np.ndarray, mask: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor((rgb01 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    mag = cv2.GaussianBlur(mag, (0, 0), 3)
    ref = np.percentile(mag[mask > 0.5], 90) if (mask > 0.5).any() else 1.0
    return np.clip(mag / max(ref, 1e-6), 0, 1)


def _region(face: Face, hw: tuple[int, int], scale: float) -> tuple[int, int, int, int]:
    h, w = hw
    x1, y1, x2, y2 = face.bbox
    side = max(x2 - x1, y2 - y1) * scale
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx1, ry1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    rx2, ry2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return rx1, ry1, rx2, ry2


# ---------------------------------------------------------------------------------------------
def _cloak_face(img_bgr: np.ndarray, face: Face, p: CloakParams, progress: Progress | None,
                base: float, span: float) -> tuple[np.ndarray, dict]:
    dev = identity.device()
    h, w = img_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = _region(face, (h, w), p.region_scale)
    reg_bgr = img_bgr[ry1:ry2, rx1:rx2]
    rh, rw = reg_bgr.shape[:2]
    rgb01 = reg_bgr[:, :, ::-1].astype(np.float32) / 255.0
    x0 = torch.from_numpy(rgb01.copy()).permute(2, 0, 1)[None].to(dev)

    kps = face.kps - np.array([rx1, ry1], dtype=np.float32)
    a = align_matrix(kps, 112)
    bbox = face.bbox - np.array([rx1, ry1, rx1, ry1], dtype=np.float32)

    mask = _feather_mask(rh, rw, bbox)
    tex = _texture_map(rgb01, mask)
    eps_map = (p.eps / 255.0) * mask * (0.5 + 0.9 * tex)
    eps_t = torch.from_numpy(eps_map)[None, None].to(dev)
    alpha = 2.5 * eps_t / max(1, p.steps)

    with torch.no_grad():
        ref = {s: identity.TORCH_ENCODERS[s](crop_tensor(x0, a)) for s in p.surrogates}

    rng = np.random.default_rng(p.seed)
    delta = (torch.rand_like(x0) * 2 - 1) * eps_t * 0.1
    mom = torch.zeros_like(x0)
    last = 1.0
    for step in range(p.steps):
        delta.requires_grad_(True)
        xa = torch.clamp(x0 + delta, 0, 1)
        xt = _eot(xa, rng, p.jpeg_quality)
        jit = np.array([[(s := rng.uniform(0.95, 1.05)), 0, rng.uniform(-2.5, 2.5) + 56 * (1 - s)],
                        [0, s, rng.uniform(-2.5, 2.5) + 56 * (1 - s)], [0, 0, 1]])
        crop = crop_tensor(xt, a, 112, jit)
        loss = sum(F.cosine_similarity(identity.TORCH_ENCODERS[s](crop), ref[s]).mean() for s in p.surrogates)
        loss = loss / len(p.surrogates)
        loss.backward()
        with torch.no_grad():
            g = delta.grad
            mom = p.momentum * mom + g / (g.abs().mean() + 1e-12)
            delta = delta.detach() - alpha * torch.sign(mom)
            delta = torch.max(torch.min(delta, eps_t), -eps_t)
            delta = torch.clamp(x0 + delta, 0, 1) - x0
        last = float(loss.detach())
        if progress:
            progress(base + span * (step + 1) / p.steps, f"Optimising identity cloak, step {step + 1}/{p.steps} (similarity {last:+.2f})")

    out = torch.clamp(x0 + delta.detach(), 0, 1)
    out_rgb = (out[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return out_rgb[:, :, ::-1], {"region": [rx1, ry1, rx2, ry2], "final_eot_similarity": round(last, 3)}


def cloak_image(img_bgr: np.ndarray, params: CloakParams | None = None,
                progress: Progress | None = None) -> CloakResult:
    p = params or CloakParams()
    t0 = time.time()
    fa = get_analyzer()
    if progress:
        progress(0.02, "Finding faces")
    faces = fa.analyse(img_bgr, with_landmarks=False, max_faces=p.max_faces)
    faces = [f for f in faces if min(f.width, f.height) >= 48]
    if not faces:
        raise ValueError("No usable face found (needs a face at least 48 px wide).")
    out = img_bgr.copy()
    reports = []
    n = len(faces)
    for i, f in enumerate(sorted(faces, key=lambda f: -f.width * f.height)):
        base, span = 0.05 + 0.9 * i / n, 0.9 / n
        reg, info = _cloak_face(img_bgr, f, p, progress, base, span)
        rx1, ry1, rx2, ry2 = info["region"]
        out[ry1:ry2, rx1:rx2] = reg
        reports.append({"bbox": [round(float(v), 1) for v in f.bbox], "score": round(f.score, 3), **info})
    if progress:
        progress(1.0, "Done")
    return CloakResult(image=out, faces=reports, seconds=round(time.time() - t0, 1), params=p)
