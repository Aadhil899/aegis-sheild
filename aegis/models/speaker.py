"""Speaker encoders for the voice shield.

* GE2E (``ge2e``): the speaker encoder of the Real-Time-Voice-Cloning / Resemblyzer family, the kind of
  encoder zero-shot voice cloners condition on. Re-implemented in PyTorch so gradients flow through the
  mel front end. This is the attack target.
* ECAPA-TDNN (``ecapa``): a different architecture trained on different data, used only as a held-out
  judge. Its model code is downloaded from its publisher at first use (optional).
"""

from __future__ import annotations

import importlib.util
import threading
import urllib.request

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config
from . import registry

SR = 16000
_N_FFT, _HOP, _N_MELS = 400, 160, 40
PARTIAL_FRAMES = 160

_lock = threading.Lock()
_cache: dict = {}


class GE2E(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(_N_MELS, 256, 3, batch_first=True)
        self.linear = nn.Linear(256, 256)
        self.relu = nn.ReLU()

    def forward(self, mels: torch.Tensor) -> torch.Tensor:        # (B, T, 40)
        _, (hidden, _) = self.lstm(mels)
        e = self.relu(self.linear(hidden[-1]))
        return e / (torch.norm(e, dim=1, keepdim=True) + 1e-9)


def _dev() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ge2e() -> GE2E:
    with _lock:
        if "ge2e" not in _cache:
            m = GE2E()
            state = torch.load(str(registry.ensure("ge2e")), map_location="cpu")
            # The checkpoint also holds the GE2E *training loss* parameters (similarity_weight/bias).
            missing, unexpected = m.load_state_dict(state["model_state"], strict=False)
            assert not missing and set(unexpected) <= {"similarity_weight", "similarity_bias"}, (missing, unexpected)
            m = m.eval().to(_dev())
            for p in m.parameters():
                p.requires_grad_(False)
            _cache["ge2e"] = m
            _cache["mel_fb"] = torch.from_numpy(
                librosa.filters.mel(sr=SR, n_fft=_N_FFT, n_mels=_N_MELS)).float().to(_dev())
            _cache["win"] = torch.hann_window(_N_FFT).to(_dev())
        return _cache["ge2e"]


def mel_frames(wav16: torch.Tensor) -> torch.Tensor:
    """wav16: (B, N) at 16 kHz -> linear-power mel (B, T, 40), differentiable."""
    ge2e()
    spec = torch.stft(wav16, _N_FFT, _HOP, window=_cache["win"], center=True, pad_mode="reflect",
                      return_complex=True)
    power = spec.real ** 2 + spec.imag ** 2                       # (B, F, T)
    return torch.matmul(_cache["mel_fb"], power).transpose(1, 2)


def window_embeddings(wav16: torch.Tensor, stride: int = 80) -> torch.Tensor:
    """Embeddings of overlapping 1.6 s partial utterances: (n_windows, 256)."""
    mels = mel_frames(wav16)                                      # (1, T, 40)
    t = mels.shape[1]
    if t < PARTIAL_FRAMES:
        mels = F.pad(mels, (0, 0, 0, PARTIAL_FRAMES - t))
        t = PARTIAL_FRAMES
    starts = list(range(0, t - PARTIAL_FRAMES + 1, stride))
    batch = torch.cat([mels[:, s:s + PARTIAL_FRAMES] for s in starts], 0)
    return ge2e()(batch)


def utterance_embedding(wav16: torch.Tensor, window_weights: torch.Tensor | None = None) -> torch.Tensor:
    w = window_embeddings(wav16)
    if window_weights is not None and len(window_weights) == len(w) and window_weights.sum() > 0:
        e = (w * window_weights[:, None]).sum(0) / window_weights.sum()
    else:
        e = w.mean(0)
    return e / (torch.norm(e) + 1e-9)


def normalise_volume(wav: np.ndarray, target_dbfs: float = -30.0) -> np.ndarray:
    """Same step Resemblyzer applies before embedding (increase-only)."""
    rms = float(np.sqrt(np.mean(wav ** 2)) + 1e-9)
    gain_db = target_dbfs - 20 * np.log10(rms)
    return wav * (10 ** (max(gain_db, 0.0) / 20))


def embed_numpy(wav16: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        x = torch.from_numpy(normalise_volume(wav16).astype(np.float32))[None].to(_dev())
        return utterance_embedding(x).cpu().numpy()


# ---- ECAPA-TDNN (held-out, optional) ---------------------------------------------------------------
_ECAPA_URL = "https://raw.githubusercontent.com/TaoRuijie/ECAPA-TDNN/main/model.py"


def ecapa():
    with _lock:
        if "ecapa" not in _cache:
            src = config.MODELS_DIR / "ecapa_model_src.py"
            if not src.exists():
                config.ensure_dirs()
                urllib.request.urlretrieve(_ECAPA_URL, src)
            spec = importlib.util.spec_from_file_location("ecapa_model_src", src)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)                          # needs torchaudio
            m = mod.ECAPA_TDNN(C=1024)
            state = torch.load(str(registry.ensure("ecapa")), map_location="cpu")
            state = {k.replace("speaker_encoder.", ""): v for k, v in state.items() if k.startswith("speaker_encoder.")}
            m.load_state_dict(state)
            _cache["ecapa"] = m.eval().to(_dev())
        return _cache["ecapa"]


def ecapa_embed(wav16: np.ndarray) -> np.ndarray:
    m = ecapa()
    with torch.no_grad():
        x = torch.from_numpy(wav16.astype(np.float32))[None].to(_dev())
        e = m(x, aug=False)
        return F.normalize(e, dim=1)[0].cpu().numpy()


def cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.ravel(a), np.ravel(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
