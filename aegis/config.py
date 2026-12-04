"""Paths and runtime settings for AegisShield."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent

# Everything the app writes (keys, registry, downloaded weights) lives here.
HOME = Path(os.environ.get("AEGIS_HOME", Path.home() / ".aegisshield")).expanduser()
MODELS_DIR = HOME / "models"
KEYS_DIR = HOME / "keys"
DATA_DIR = HOME / "data"
JOBS_DIR = HOME / "jobs"

FRONTEND_DIR = ROOT_DIR / "frontend"
# Sample files offered as one-click "try a sample" buttons. Put your own demo photos, clips and videos here.
SAMPLES_DIRS = [ROOT_DIR / "samples", HOME / "samples"]

# Inference threads for onnxruntime / torch (0 = library default).
THREADS = int(os.environ.get("AEGIS_THREADS", "0"))


def ensure_dirs() -> None:
    for d in (HOME, MODELS_DIR, KEYS_DIR, DATA_DIR, JOBS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    try:  # keep private key material private on POSIX
        os.chmod(KEYS_DIR, 0o700)
    except OSError:
        pass
