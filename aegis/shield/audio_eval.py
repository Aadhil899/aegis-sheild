"""Measure the voice cloak after real codecs (ffmpeg) and noise, on an attacked and a held-out encoder."""

from __future__ import annotations

import numpy as np

from .. import media
from ..models import registry
from ..models import speaker as sp
from .audio import _resample


def _noise(x: np.ndarray, sr: int) -> np.ndarray:
    rng = np.random.default_rng(1)
    return x + rng.standard_normal(len(x)).astype(np.float32) * np.sqrt(np.mean(x ** 2)) * 10 ** (-30 / 20)


CONDITIONS = [
    ("As shared (WAV)", None),
    ("Opus 24 kbps (voice-note style)", "opus24"),
    ("Opus 16 kbps", "opus16"),
    ("MP3 128 kbps", "mp3_128"),
    ("MP3 64 kbps", "mp3_64"),
    ("AAC 64 kbps", "aac_64"),
    ("Purification: added noise (30 dB SNR)", "noise"),
]


def _embeds(x16: np.ndarray, with_ecapa: bool) -> dict[str, np.ndarray]:
    out = {"ge2e": sp.embed_numpy(x16)}
    if with_ecapa:
        out["ecapa"] = sp.ecapa_embed(x16)
    return out


def evaluate_voice_cloak(orig: np.ndarray, shielded: np.ndarray, sr: int) -> dict:
    ecapa_ok = registry.is_installed("ecapa") and registry._have("torchaudio")
    if ecapa_ok:
        try:
            sp.ecapa()
        except Exception:
            ecapa_ok = False
    o16, s16 = _resample(orig, sr, sp.SR), _resample(shielded, sr, sp.SR)
    base = _embeds(o16, ecapa_ok)
    rows = []
    for name, cond in CONDITIONS:
        def apply(x):
            if cond is None:
                return x
            if cond == "noise":
                return _noise(x, sp.SR)
            y, _ = media.transcode(x, sp.SR, cond)
            return y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
        try:
            eu, ep = _embeds(apply(o16), ecapa_ok), _embeds(apply(s16), ecapa_ok)
        except Exception as e:  # codec missing in this ffmpeg build
            rows.append({"condition": name, "error": str(e)[:120]})
            continue
        rows.append({"condition": name,
                     "unprotected": {k: round(sp.cos(base[k], eu[k]), 3) for k in base},
                     "protected": {k: round(sp.cos(base[k], ep[k]), 3) for k in base}})
    return {"encoders": [{"key": "ge2e", "role": "attacked"}] + ([{"key": "ecapa", "role": "held-out"}] if ecapa_ok else []),
            "rows": rows}
