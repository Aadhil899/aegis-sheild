"""Media I/O: decoding audio/video, transcoding for robustness tests. Uses ffmpeg when available
(system install, or the binary shipped by the ``imageio-ffmpeg`` package)."""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def ffmpeg_path() -> str | None:
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _run(args: list[str], timeout: int = 300) -> bytes:
    exe = ffmpeg_path()
    if not exe:
        raise RuntimeError("ffmpeg not found. Install ffmpeg or `pip install imageio-ffmpeg`.")
    r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", *args], capture_output=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace")[-400:] or "ffmpeg failed")
    return r.stdout


def decode_audio(path: str | Path, sr: int | None = None, mono: bool = True) -> tuple[np.ndarray, int]:
    """Any audio (or a video's audio track) -> float32 array in [-1, 1] and its sample rate."""
    path = str(path)
    if sr is None:
        try:
            import soundfile as sf
            data, rate = sf.read(path, dtype="float32", always_2d=True)
            data = data.mean(1) if mono else data.T
            return np.ascontiguousarray(data), int(rate)
        except Exception:
            sr = 44100
    ch = ["-ac", "1"] if mono else []
    raw = _run(["-i", path, "-vn", *ch, "-ar", str(sr), "-f", "f32le", "-"])
    arr = np.frombuffer(raw, dtype=np.float32)
    if not mono:
        arr = arr.reshape(-1, 2).T if len(arr) % 2 == 0 else arr[None]
    return arr.copy(), sr


def has_audio(path: str | Path) -> bool:
    try:
        raw = _run(["-i", str(path), "-vn", "-t", "0.2", "-ac", "1", "-ar", "8000", "-f", "f32le", "-"])
        return len(raw) > 0
    except Exception:
        return False


def write_wav(path: str | Path, audio: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    import soundfile as sf
    data = audio.T if audio.ndim == 2 else audio
    sf.write(str(path), np.clip(data, -1.0, 1.0), sr, subtype=subtype)


def wav_bytes(audio: np.ndarray, sr: int, subtype: str = "PCM_16") -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    data = audio.T if audio.ndim == 2 else audio
    sf.write(buf, np.clip(data, -1.0, 1.0), sr, format="WAV", subtype=subtype)
    return buf.getvalue()


CODECS = {
    "opus16": ("libopus", "16k", "ogg"),
    "opus24": ("libopus", "24k", "ogg"),
    "mp3_64": ("libmp3lame", "64k", "mp3"),
    "mp3_128": ("libmp3lame", "128k", "mp3"),
    "aac_64": ("aac", "64k", "m4a"),
}


def transcode(audio: np.ndarray, sr: int, codec: str) -> tuple[np.ndarray, int]:
    """Round-trip mono audio through a real lossy codec and decode it again (for robustness tests)."""
    enc, br, ext = CODECS[codec]
    with tempfile.TemporaryDirectory() as td:
        src, mid = Path(td) / "in.wav", Path(td) / f"mid.{ext}"
        write_wav(src, audio, sr)
        _run(["-y", "-i", str(src), "-c:a", enc, "-b:a", br, str(mid)])
        return decode_audio(mid, sr=sr, mono=True)


def video_info(path: str | Path) -> dict:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open this video.")
    info = {
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    info["duration"] = info["frames"] / info["fps"] if info["fps"] > 0 else 0.0
    return info
