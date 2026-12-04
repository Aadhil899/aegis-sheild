"""A differentiable JPEG approximation (4:2:0 chroma, 8x8 DCT, quantisation with a
straight-through rounding estimator).

Used inside the shield optimiser so that the protective perturbation is optimised *through*
JPEG compression instead of being destroyed by the first re-upload. Evaluation never uses this
approximation: robustness is always re-measured with real JPEG encoding (Pillow).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_Q_LUMA = torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)
_Q_CHROMA = torch.full((8, 8), 99.0)
_Q_CHROMA[:4, :4] = torch.tensor([[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]],
                                 dtype=torch.float32)


def _dct_matrix() -> torch.Tensor:
    d = torch.zeros(8, 8)
    for k in range(8):
        for n in range(8):
            a = math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8)
            d[k, n] = a * math.cos((2 * n + 1) * k * math.pi / 16)
    return d


_D = _dct_matrix()


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def _qtable(base: torch.Tensor, quality: float) -> torch.Tensor:
    q = max(1.0, min(100.0, quality))
    scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    return torch.clamp(torch.floor((base * scale + 50.0) / 100.0), 1, 255)


def _blocks_dct(x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """x: (B,1,H,W) with H,W multiples of 8, values centred on 0 (range about -128..127)."""
    b, _, h, w = x.shape
    d = _D.to(x.device, x.dtype)
    blk = x.reshape(b, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4)          # B,hb,wb,8,8
    coef = d @ blk @ d.T
    coef = _ste_round(coef / q.to(x.device)) * q.to(x.device)               # quantise + dequantise
    rec = d.T @ coef @ d
    return rec.permute(0, 1, 3, 2, 4).reshape(b, 1, h, w)


def diff_jpeg(x: torch.Tensor, quality: float = 75.0) -> torch.Tensor:
    """x: (B,3,H,W) RGB in [0,1] -> JPEG-degraded RGB in [0,1], differentiable."""
    b, _, h, w = x.shape
    ph, pw = (-h) % 16, (-w) % 16
    xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
    rgb = xp * 255.0
    r, g, bl = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * bl
    cb = -0.168736 * r - 0.331264 * g + 0.5 * bl + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * bl + 128.0
    cb = F.interpolate(F.avg_pool2d(cb, 2), scale_factor=2, mode="nearest")
    cr = F.interpolate(F.avg_pool2d(cr, 2), scale_factor=2, mode="nearest")
    ql, qc = _qtable(_Q_LUMA, quality), _qtable(_Q_CHROMA, quality)
    y = _blocks_dct(y - 128.0, ql) + 128.0
    cb = _blocks_dct(cb - 128.0, qc) + 128.0
    cr = _blocks_dct(cr - 128.0, qc) + 128.0
    r2 = y + 1.402 * (cr - 128.0)
    g2 = y - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0)
    b2 = y + 1.772 * (cb - 128.0)
    out = torch.cat([r2, g2, b2], 1) / 255.0
    out = out[:, :, :h, :w]
    return torch.clamp(out, 0.0, 1.0)
