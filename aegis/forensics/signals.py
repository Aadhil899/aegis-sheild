"""Signal-processing primitives for the forensic cues (pure NumPy/SciPy, unit-testable).

* ``pos_pulse``      - Plane-Orthogonal-to-Skin remote PPG (Wang et al., IEEE TBME 2017)
* ``spectral_peak``  - dominant pulse frequency and its SNR (de Haan & Jeanne style: fundamental + 2nd harmonic)
* ``blinks``         - blink events from an eye-aspect-ratio series
* ``av_correlation`` - lip-sync: mouth opening vs. speech energy, with a shifted-null z-score
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Linearly resample irregular samples x(t) (any number of columns) onto a uniform grid."""
    t = np.asarray(t, dtype=np.float64)
    if len(t) < 2:
        return t, np.asarray(x, dtype=np.float64)
    grid = np.arange(t[0], t[-1], 1.0 / fs)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return grid, np.interp(grid, t, x)
    return grid, np.stack([np.interp(grid, t, x[:, i]) for i in range(x.shape[1])], 1)


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 3) -> np.ndarray:
    nyq = fs / 2
    hi = min(hi, nyq * 0.95)
    b, a = butter(order, [lo / nyq, hi / nyq], btype="band")
    if len(x) <= 3 * max(len(a), len(b)):
        return x - np.mean(x)
    return filtfilt(b, a, x)


def pos_pulse(rgb: np.ndarray, fs: float, win_s: float = 1.6) -> np.ndarray:
    """POS pulse signal from mean skin RGB over time. rgb: (N, 3) uniformly sampled at fs."""
    n = len(rgb)
    win = max(8, int(round(win_s * fs)))
    h = np.zeros(n)
    proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    for t in range(0, n - win + 1):
        c = rgb[t:t + win].T                                       # 3 x win
        cn = c / (c.mean(axis=1, keepdims=True) + 1e-9)
        s = proj @ cn
        sd1, sd2 = s[0].std(), s[1].std()
        p = s[0] + (sd1 / (sd2 + 1e-9)) * s[1]
        h[t:t + win] += p - p.mean()
    return h


def spectral_peak(x: np.ndarray, fs: float, lo: float = 0.7, hi: float = 3.0) -> dict:
    """Dominant frequency (as bpm) in [lo, hi] Hz and SNR (dB) of fundamental + 2nd harmonic vs. the rest."""
    n = len(x)
    if n < int(fs * 4):
        return {"bpm": float("nan"), "snr_db": float("nan")}
    x = (x - x.mean()) * np.hanning(n)
    nfft = 1 << int(np.ceil(np.log2(n * 8)))
    spec = np.abs(np.fft.rfft(x, nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    band = (f >= lo) & (f <= hi)
    if not band.any():
        return {"bpm": float("nan"), "snr_db": float("nan")}
    f0 = f[band][np.argmax(spec[band])]
    tol = 0.12
    sig = (np.abs(f - f0) <= tol) | (np.abs(f - 2 * f0) <= tol)
    total = (f >= lo) & (f <= min(2 * hi, fs / 2 * 0.95))
    s_pow, n_pow = spec[sig & total].sum(), spec[~sig & total].sum()
    return {"bpm": float(f0 * 60.0), "snr_db": float(10 * np.log10((s_pow + 1e-12) / (n_pow + 1e-12)))}


def rppg_estimate(t: np.ndarray, rois: np.ndarray, fs: float = 10.0) -> dict:
    """rois: (N, n_roi, 3) mean skin RGB per ROI. Returns per-ROI and combined pulse estimates."""
    grid, uni = resample_uniform(t, rois.reshape(len(t), -1), fs)
    if len(grid) < int(fs * 5):
        return {"ok": False}
    uni = uni.reshape(len(grid), rois.shape[1], 3)
    per, sigs = [], []
    for i in range(uni.shape[1]):
        h = bandpass(pos_pulse(uni[:, i], fs), fs, 0.7, 3.0)
        sigs.append(h / (h.std() + 1e-9))
        per.append(spectral_peak(h, fs))
    comb = np.mean(sigs, axis=0)
    cp = spectral_peak(comb, fs)
    bpms = np.array([p["bpm"] for p in per])
    agree = float(np.mean(np.abs(bpms - np.nanmedian(bpms)) <= 6.0)) if np.isfinite(bpms).any() else 0.0
    return {"ok": True, "bpm": cp["bpm"], "snr_db": cp["snr_db"], "agree": agree,
            "roi_bpm": [round(float(b), 1) for b in bpms], "signal": comb, "grid": grid}


def blinks(t: np.ndarray, ear: np.ndarray, min_fs: float = 4.0) -> dict:
    """Blink events from an EAR series, accounting for irregular and sparse frame samples."""
    t, ear = np.asarray(t, float), np.asarray(ear, float)
    if len(t) != len(ear) or len(t) < 8 or not np.isfinite(t).all() or not np.isfinite(ear).all():
        return {"ok": False, "reason": "insufficient_samples"}
    dt = np.diff(t)
    if np.any(dt <= 0):
        return {"ok": False, "reason": "invalid_timestamps"}
    median_dt = float(np.median(dt))
    fs = 1.0 / median_dt
    max_gap = max(0.35, 2.5 * median_dt)
    coverage = float(np.mean(dt <= max_gap))
    if fs < min_fs:
        return {"ok": False, "reason": "sampling_rate_low", "sample_rate_hz": fs, "coverage": coverage}
    open_level = float(np.percentile(ear, 80))
    if open_level <= 0:
        return {"ok": False, "reason": "eyes_not_visible", "sample_rate_hz": fs, "coverage": coverage}
    closed = ear < 0.72 * open_level
    events, i = [], 0
    while i < len(closed):
        if closed[i]:
            j = i
            while j + 1 < len(closed) and closed[j + 1] and t[j + 1] - t[j] <= max_gap:
                j += 1
            events.append((float(t[i]), float(t[j] - t[i] + median_dt)))
            i = j + 1
        else:
            i += 1
    dur = float(t[-1] - t[0])
    events = [e for e in events if 0.05 <= e[1] <= 0.8]
    return {"ok": True, "count": len(events), "rate_per_min": 60.0 * len(events) / max(dur, 1e-6),
            "open_level": open_level, "events": events, "duration": dur,
            "sample_rate_hz": fs, "coverage": coverage}


def speech_activity(x: np.ndarray, sr: int = 16000, fs: float = 50.0) -> dict:
    """Estimate voice-like active frames; this lightweight spectral gate is not speech recognition.

    The gate rejects silence and strongly tonal audio such as a steady music note. Music can still resemble
    speech, so callers should treat this as an evidence-quality filter rather than a definitive voice detector.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    hop = max(1, int(round(sr / fs)))
    n = len(x) // hop
    if n < 1:
        return {"active": np.zeros(0, dtype=bool), "active_fraction": 0.0, "active_s": 0.0}
    frames = x[:n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-12)
    power = np.abs(np.fft.rfft(frames * np.hanning(hop), axis=1)) ** 2
    freqs = np.fft.rfftfreq(hop, 1.0 / sr)
    total = (freqs >= 80) & (freqs <= min(7500, sr / 2))
    voice = (freqs >= 250) & (freqs <= min(4000, sr / 2))
    total_power = power[:, total].sum(axis=1) + 1e-12
    voice_ratio = power[:, voice].sum(axis=1) / total_power
    voice_power = power[:, voice] + 1e-12
    flatness = np.exp(np.mean(np.log(voice_power), axis=1)) / (np.mean(voice_power, axis=1) + 1e-12)
    floor = float(np.percentile(db, 20))
    active = (db >= max(-42.0, floor + 8.0)) & (voice_ratio >= 0.45) & (flatness >= 0.002)
    return {"active": active, "active_fraction": float(active.mean()),
            "active_s": float(active.sum() / fs), "floor_db": floor}


def av_correlation(t_vid: np.ndarray, mouth: np.ndarray, t_aud: np.ndarray, env: np.ndarray,
                   fs: float = 15.0, max_lag_s: float = 0.75,
                   activity: np.ndarray | None = None) -> dict:
    """Correlate mouth motion with active audio across realistic A/V offsets and interrupted speech."""
    if len(t_vid) < 8 or len(t_aud) < 8:
        return {"ok": False, "reason": "insufficient_samples"}
    lo, hi = max(t_vid[0], t_aud[0]), min(t_vid[-1], t_aud[-1])
    if hi - lo < 3.0:
        return {"ok": False, "reason": "insufficient_overlap"}
    grid = np.arange(lo, hi, 1.0 / fs)
    m = np.interp(grid, t_vid, mouth)
    a = np.interp(grid, t_aud, env)
    active = np.ones(len(grid), dtype=bool) if activity is None else (
        np.interp(grid, t_aud, np.asarray(activity, dtype=float)) >= 0.5)
    active_s = float(active.sum() / fs)
    if active_s < 2.0:
        return {"ok": False, "reason": "insufficient_speech_activity", "speech_s": active_s}
    m = (m - m.mean()) / (m.std() + 1e-9)
    a = (a - a.mean()) / (a.std() + 1e-9)
    max_lag = int(max_lag_s * fs)

    def peak(x, y, mask):
        best, lag = -1.0, 0
        for k in range(-max_lag, max_lag + 1):
            if k >= 0:
                xx, yy, valid = x[:len(x) - k], y[k:], mask[k:]
            else:
                xx, yy, valid = x[-k:], y[:len(y) + k], mask[:len(mask) + k]
            if int(valid.sum()) < int(fs):
                continue
            xx, yy = xx[valid], yy[valid]
            xx, yy = xx - xx.mean(), yy - yy.mean()
            denom = np.linalg.norm(xx) * np.linalg.norm(yy)
            c = float(np.dot(xx, yy) / denom) if denom > 1e-9 else 0.0
            if c > best:
                best, lag = c, k
        return best, lag

    c, lag = peak(m, a, active)
    if c < 0:
        return {"ok": False, "reason": "insufficient_aligned_activity", "speech_s": active_s}
    rng = np.random.default_rng(0)
    null = []
    for _ in range(24):
        lo_shift, hi_shift = int(2 * fs), len(a) - int(2 * fs)
        if hi_shift <= lo_shift:
            break
        sh = int(rng.integers(lo_shift, hi_shift))
        null.append(peak(m, np.roll(a, sh), np.roll(active, sh))[0])
    if len(null) < 3:
        return {"ok": False, "reason": "insufficient_null_window", "speech_s": active_s}
    z = (c - np.mean(null)) / (np.std(null) + 1e-6)
    return {"ok": True, "corr": float(c), "lag_s": lag / fs, "z": float(z), "null_mean": float(np.mean(null)),
            "speech_frac": float(active.mean()), "speech_s": active_s}
