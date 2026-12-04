"""Voice cloak.

Optimises a small, speech-shaped perturbation that moves a recording's speaker embedding away from the
real speaker in the GE2E speaker encoder (the encoder family used by zero-shot voice cloners).

* The perturbation lives in the 0-8 kHz band the encoder sees and follows the speech energy envelope, so
  it is quiet when you are quiet.
* A signal-to-noise floor is *enforced* after optimisation (default 24 dB), not just hoped for.
* The optimiser sees random noise, band-limiting and time shifts so it is not tuned to one exact signal.

Lossy codecs and denoisers can weaken it; ``audio_eval.py`` measures that with real Opus/MP3/AAC.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from ..models import speaker as sp

Progress = Callable[[float, str], None]


@dataclass
class VoiceCloakParams:
    snr_db: float = 22.0        # minimum signal-to-perturbation ratio guaranteed on the output
    steps: int = 80
    seed: int = 7
    momentum: float = 0.9
    max_seconds: float = 40.0   # optimise at most this much audio (longer files are processed in chunks)


@dataclass
class VoiceCloakResult:
    audio: np.ndarray           # mono float32 at the input rate
    sr: int
    snr_db: float
    seconds: float
    info: dict


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    from math import gcd
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def _envelope(x: np.ndarray, sr: int, win_ms: float = 40.0) -> np.ndarray:
    n = max(1, int(sr * win_ms / 1000))
    k = np.ones(n, dtype=np.float32) / n
    env = np.sqrt(np.convolve(x ** 2, k, mode="same") + 1e-12)
    return env


def _window_weights(xn: np.ndarray, n_windows: int, stride_frames: int = 80) -> np.ndarray:
    """1 for windows that contain speech-level energy, 0 for near-silence."""
    w = np.zeros(n_windows, dtype=np.float32)
    for i in range(n_windows):
        a = i * stride_frames * 160
        seg = xn[a:a + sp.PARTIAL_FRAMES * 160]
        if len(seg) and 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) > -45:
            w[i] = 1.0
    return w if w.sum() else np.ones(n_windows, dtype=np.float32)


def snr_db(x: np.ndarray, d: np.ndarray) -> float:
    return float(10 * np.log10((np.mean(x ** 2) + 1e-12) / (np.mean(d ** 2) + 1e-12)))


def _eot(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    if rng.random() < 0.6:                                    # additive noise at 30-50 dB SNR
        snr = rng.uniform(30, 50)
        p = x.pow(2).mean().sqrt()
        x = x + torch.randn_like(x) * p * 10 ** (-snr / 20)
    if rng.random() < 0.3:                                    # band-limit like a narrow codec
        cutoff = rng.uniform(3500, 7500)
        spec = torch.fft.rfft(x)
        freqs = torch.linspace(0, sp.SR / 2, spec.shape[-1], device=x.device)
        spec = spec * torch.sigmoid((cutoff - freqs) / 150.0)
        x = torch.fft.irfft(spec, n=x.shape[-1])
    if rng.random() < 0.5:                                    # start offset, as when audio gets trimmed
        k = int(rng.integers(0, 4000))
        x = F.pad(x[:, k:], (0, k))
    return x


def cloak_voice(audio: np.ndarray, sr: int, params: VoiceCloakParams | None = None,
                progress: Progress | None = None) -> VoiceCloakResult:
    p = params or VoiceCloakParams()
    t0 = time.time()
    dev = sp._dev()
    if audio.ndim > 1:
        audio = audio.mean(0)
    audio = audio.astype(np.float32)
    if len(audio) < sr * 1.0:
        raise ValueError("Recording is too short: give at least 1 second of speech.")
    if float(np.sqrt(np.mean(audio ** 2))) < 1e-4:
        raise ValueError("Recording is silent.")

    x16 = _resample(audio, sr, sp.SR)
    n_cap = int(p.max_seconds * sp.SR)
    delta_total = np.zeros_like(x16)
    chunks = [(a, min(a + n_cap, len(x16))) for a in range(0, len(x16), n_cap)]
    chunks = [c for c in chunks if c[1] - c[0] >= sp.SR]           # a tail shorter than 1 s is left as is

    rng = np.random.default_rng(p.seed)
    for ci, (a, b) in enumerate(chunks):
        seg = x16[a:b]
        xn = sp.normalise_volume(seg)
        gain = float(np.sqrt(np.mean(xn ** 2)) / (np.sqrt(np.mean(seg ** 2)) + 1e-12))
        xt = torch.from_numpy(xn)[None].to(dev)

        with torch.no_grad():
            wins = sp.window_embeddings(xt)
            weights = torch.from_numpy(_window_weights(xn, len(wins))).to(dev)
            e0 = sp.utterance_embedding(xt, weights)

        env = _envelope(xn, sp.SR)
        shape = np.clip(env / (env.max() + 1e-9), 0.04, 1.0)
        rms = float(np.sqrt(np.mean(xn ** 2)))
        # Peak bound that, when saturated, lands on the SNR target (post-scaling enforces it as a floor).
        bound_peak = rms * 10 ** (-p.snr_db / 20) / float(np.sqrt(np.mean(shape ** 2)))
        bound = torch.from_numpy((shape * bound_peak).astype(np.float32))[None].to(dev)
        alpha = 2.5 * bound / p.steps

        delta = (torch.rand_like(xt) * 2 - 1) * bound * 0.1
        mom = torch.zeros_like(xt)
        for step in range(p.steps):
            delta.requires_grad_(True)
            xa = _eot(xt + delta, rng)
            e = sp.utterance_embedding(xa, weights if xa.shape == xt.shape and len(weights) == len(sp.window_embeddings(xa)) else None)
            loss = F.cosine_similarity(e[None], e0[None]).mean()
            loss.backward()
            with torch.no_grad():
                g = delta.grad
                mom = p.momentum * mom + g / (g.abs().mean() + 1e-12)
                delta = delta.detach() - alpha * torch.sign(mom)
                delta = torch.max(torch.min(delta, bound), -bound)
            if progress:
                frac = (ci + (step + 1) / p.steps) / len(chunks)
                progress(0.05 + 0.9 * frac, f"Optimising voice cloak, step {step + 1}/{p.steps} (similarity {float(loss):+.2f})")
        delta_total[a:b] = delta.detach().cpu().numpy()[0] / max(gain, 1e-6)

    # Enforce the SNR floor on the real signal, then bring the perturbation to the file's sample rate.
    cur = snr_db(x16, delta_total)
    if cur < p.snr_db:
        delta_total *= 10 ** ((cur - p.snr_db) / 20)
    d_native = _resample(delta_total, sp.SR, sr)
    d_native = d_native[:len(audio)] if len(d_native) >= len(audio) else np.pad(d_native, (0, len(audio) - len(d_native)))
    out = np.clip(audio + d_native, -1.0, 1.0)
    final = snr_db(audio, out - audio)
    if progress:
        progress(1.0, "Done")
    return VoiceCloakResult(audio=out.astype(np.float32), sr=sr, snr_db=round(final, 1),
                            seconds=round(time.time() - t0, 1),
                            info={"chunks": len(chunks), "target_snr_db": p.snr_db})
