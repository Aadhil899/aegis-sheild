"""Cryptographic and perceptual fingerprinting for registered images and videos.

Perceptual matching is deliberately limited to visual similarity between the same or transformed copies.
It does not infer authorship or authenticity.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import cv2
import numpy as np

from .. import config
from .registry import AssetRegistry, hamming, phash64, sha256_file

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}
MAX_FILE_SIZE = int(os.environ.get("AEGIS_FINGERPRINT_MAX_BYTES", str(600 * 1024 * 1024)))
VIDEO_INTERVAL_S = float(os.environ.get("AEGIS_FINGERPRINT_VIDEO_INTERVAL", "2.0"))
VIDEO_MAX_FRAMES = int(os.environ.get("AEGIS_FINGERPRINT_VIDEO_MAX_FRAMES", "300"))
STRONG_PHASH_DISTANCE = int(os.environ.get("AEGIS_FINGERPRINT_STRONG_DISTANCE", "8"))
PARTIAL_PHASH_DISTANCE = int(os.environ.get("AEGIS_FINGERPRINT_PARTIAL_DISTANCE", "14"))


def thresholds() -> dict:
    return {
        "strong_phash_distance": STRONG_PHASH_DISTANCE,
        "partial_phash_distance": PARTIAL_PHASH_DISTANCE,
        "video_frame_interval_s": VIDEO_INTERVAL_S,
        "video_max_frames": VIDEO_MAX_FRAMES,
    }


def validate_media(path: Path, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in IMAGE_EXTENSIONS and suffix not in VIDEO_EXTENSIONS:
        raise ValueError("Unsupported file type. Use JPG, PNG, WebP, MP4, MOV or WebM.")
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("The upload is empty.")
    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError(f"The upload exceeds the {MAX_FILE_SIZE // (1024 * 1024)} MB limit.")
    head = path.read_bytes()[:64]
    if suffix in IMAGE_EXTENSIONS:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The image is unreadable or its file signature is invalid.")
        if suffix in (".jpg", ".jpeg") and not head.startswith(b"\xff\xd8\xff"):
            raise ValueError("Invalid JPEG file signature.")
        if suffix == ".png" and not head.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Invalid PNG file signature.")
        if suffix == ".webp" and not (head.startswith(b"RIFF") and head[8:12] == b"WEBP"):
            raise ValueError("Invalid WebP file signature.")
        return "image"
    if suffix == ".webm" and not head.startswith(b"\x1a\x45\xdf\xa3"):
        raise ValueError("Invalid WebM file signature.")
    if suffix in (".mp4", ".mov"):
        if b"ftyp" not in head[:32]:
            raise ValueError("Invalid MP4/MOV file signature.")
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened()
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if not ok or fps <= 0 or frames <= 0:
        raise ValueError("The video is unreadable or contains no decodable frames.")
    return "video"


def _normalized_gray(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Frame dimensions are invalid.")
    scale = min(1.0, 4096.0 / max(h, w))
    if scale < 1.0:
        frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray


def image_phash(path: Path) -> int:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The image could not be decoded.")
    return phash64(_normalized_gray(image))


def video_fingerprint(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("The video could not be opened.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or frame_count <= 0:
        cap.release()
        raise ValueError("The video has no usable frame timing.")
    interval_frames = max(1, int(round(fps * VIDEO_INTERVAL_S)))
    duration = frame_count / fps
    frames: list[tuple[float, int]] = []
    i = 0
    examined = 0
    unreadable = 0
    while i < frame_count and len(frames) < VIDEO_MAX_FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        grabbed = cap.grab()
        ok, frame = cap.retrieve() if grabbed else (False, None)
        if not ok or frame is None:
            unreadable += 1
        else:
            examined += 1
            try:
                frames.append((round(i / fps, 3), phash64(_normalized_gray(frame))))
            except ValueError:
                unreadable += 1
        i += interval_frames
    cap.release()
    if not frames:
        raise ValueError("No readable frames could be extracted from the video.")
    return {"duration": round(duration, 3), "fps": round(fps, 3), "frame_count": frame_count,
            "frames_examined": examined, "unreadable_frames": unreadable,
            "frame_interval_s": round(interval_frames / fps, 3), "frame_hashes": frames}


def generate(path: Path, filename: str) -> dict:
    kind = validate_media(path, filename)
    sha = sha256_file(path)
    result = {"kind": kind, "sha256": sha}
    if kind == "image":
        result["perceptual_hash"] = image_phash(path)
        result["frame_hashes"] = []
        result["video_info"] = None
    else:
        video = video_fingerprint(path)
        result["perceptual_hash"] = None
        result["frame_hashes"] = video.pop("frame_hashes")
        result["video_info"] = video
    return result


def register(path: Path, filename: str, title: str = "", creator: str = "") -> dict:
    fingerprint = generate(path, filename)
    reg = AssetRegistry()
    registration_id = uuid.uuid4().hex
    store_dir = config.DATA_DIR / "fingerprints" / registration_id
    store_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"original{Path(filename).suffix.lower()[:8]}"
    stored_path = store_dir / stored_name
    stored_path.write_bytes(path.read_bytes())
    meta = {
        "perceptual_hash": None if fingerprint["perceptual_hash"] is None else f"{fingerprint['perceptual_hash']:016x}",
        "video_info": fingerprint["video_info"],
        "thresholds": thresholds(),
        "stored_name": stored_name,
    }
    record = reg.register_fingerprint(
        registration_id, fingerprint["kind"], fingerprint["sha256"],
        title or Path(filename).stem, creator or "AegisShield creator",
        Path(filename).name, meta, fingerprint["frame_hashes"])
    if record["duplicate"]:
        if stored_path.exists():
            stored_path.unlink()
        try:
            store_dir.rmdir()
        except OSError:
            pass
    return public_record(record)


def public_record(record: dict) -> dict:
    if not record:
        return record
    meta = dict(record.get("meta") or {})
    meta.pop("stored_name", None)
    out = dict(record)
    out["meta"] = meta
    out.pop("creator", None)
    return out


def records(limit: int = 100) -> list[dict]:
    return [public_record(r) for r in AssetRegistry().fingerprint_records(limit)]


def get_record(registration_id: str) -> dict | None:
    return public_record(AssetRegistry().fingerprint_record(registration_id))


def delete_record(registration_id: str) -> bool:
    reg = AssetRegistry()
    record = reg.fingerprint_record(registration_id)
    if not record:
        return False
    deleted = reg.delete_fingerprint(registration_id)
    if deleted:
        stored_name = (record.get("meta") or {}).get("stored_name")
        if stored_name:
            stored_dir = config.DATA_DIR / "fingerprints" / registration_id
            stored_path = stored_dir / stored_name
            if stored_path.exists():
                stored_path.unlink()
            try:
                stored_dir.rmdir()
            except OSError:
                pass
    return deleted


def compare_image(uploaded_sha: str, uploaded_hash: int, references: list[dict]) -> dict:
    candidates = []
    for ref in references:
        if ref["sha256"] == uploaded_sha:
            return {"category": "EXACT MATCH", "reference_registration_id": ref["registration_id"],
                    "exact_sha256": True, "perceptual_distance": 0,
                    "similarity": 1.0, "method": "SHA-256 exact byte comparison",
                    "limitations": ["Exact hash match proves byte identity, not provenance or authenticity.",
                                    "Perceptual similarity is not authorship evidence."]}
        phash_hex = (ref.get("meta") or {}).get("perceptual_hash")
        if not phash_hex:
            continue
        try:
            ref_hash = int(phash_hex, 16)
        except (TypeError, ValueError):
            continue
        distance = hamming(uploaded_hash, ref_hash)
        candidates.append((distance, ref))
    if not candidates:
        return {"category": "INCONCLUSIVE", "reference_registration_id": None,
                "exact_sha256": False, "perceptual_distance": None, "similarity": None,
                "method": "DCT 64-bit perceptual hash",
                "limitations": ["No comparable perceptual fingerprint was available."]}
    distance, ref = min(candidates, key=lambda x: x[0])
    similarity = round(float(1.0 - distance / 64.0), 3)
    if distance <= STRONG_PHASH_DISTANCE:
        category = "STRONG PERCEPTUAL MATCH"
    elif distance <= PARTIAL_PHASH_DISTANCE:
        category = "PARTIAL MATCH"
    else:
        category = "NO MATCH FOUND"
    return {"category": category, "reference_registration_id": ref["registration_id"],
            "exact_sha256": False, "perceptual_distance": distance, "similarity": similarity,
            "method": "DCT 64-bit perceptual hash; Hamming distance",
            "limitations": [
                f"Configured strong threshold is <= {STRONG_PHASH_DISTANCE} bits; partial threshold is <= {PARTIAL_PHASH_DISTANCE} bits.",
                "Perceptual similarity may come from common content or recompression and does not prove authorship.",
            ]}


def compare_video(uploaded_sha: str, uploaded_frames: list[tuple[float, int]],
                  references: list[dict]) -> dict:
    candidates = []
    for ref in references:
        if ref["sha256"] == uploaded_sha:
            return {"category": "EXACT MATCH", "reference_registration_id": ref["registration_id"],
                    "exact_sha256": True, "perceptual_distance": 0, "similarity": 1.0,
                    "matching_frames": [], "frames_examined": len(uploaded_frames),
                    "matching_frame_count": len(uploaded_frames),
                    "method": "SHA-256 exact byte comparison",
                    "limitations": ["Exact hash match proves byte identity, not provenance or authenticity.",
                                    "Exact byte matching may miss re-encoded or partially reused copies."]}
        ref_frames = [(float(f["timestamp"]), int(f["perceptual_hash"], 16))
                      for f in ref.get("frames", [])]
        if not uploaded_frames or not ref_frames:
            continue
        matches = []
        for timestamp, uploaded_hash in uploaded_frames:
            distance, ref_timestamp = min(
                ((hamming(uploaded_hash, rh), rt) for rt, rh in ref_frames),
                key=lambda x: x[0])
            if distance <= PARTIAL_PHASH_DISTANCE:
                matches.append({"uploaded_timestamp": round(timestamp, 3),
                                "reference_timestamp": round(ref_timestamp, 3),
                                "distance": distance})
        ratio = len(matches) / len(uploaded_frames)
        sustained = 0
        if matches:
            timestamps = sorted(m["uploaded_timestamp"] for m in matches)
            run = 1
            for a, b in zip(timestamps, timestamps[1:]):
                if b - a <= VIDEO_INTERVAL_S * 2.5:
                    run += 1
                else:
                    sustained = max(sustained, run)
                    run = 1
            sustained = max(sustained, run)
        candidates.append((ratio, sustained, len(matches), ref, matches))
    if not candidates:
        return {"category": "INCONCLUSIVE", "reference_registration_id": None,
                "exact_sha256": False, "perceptual_distance": None, "similarity": None,
                "matching_frames": [], "frames_examined": len(uploaded_frames),
                "matching_frame_count": 0, "method": "Video frame DCT perceptual hashes",
                "limitations": ["No comparable readable frame fingerprints were available.",
                                "A single frame match is not treated as evidence of a whole-video match."]}
    ratio, sustained, count, ref, matches = max(candidates, key=lambda x: (x[0], x[1], x[2]))
    strong_matches = [m for m in matches if m["distance"] <= STRONG_PHASH_DISTANCE]
    strong_ratio = len(strong_matches) / len(uploaded_frames)
    similarity = round(float(ratio), 3)
    if strong_ratio >= 0.50 and sustained >= 3:
        category = "STRONG PERCEPTUAL MATCH"
    elif count >= 2 and (ratio >= 0.20 or sustained >= 2):
        category = "PARTIAL MATCH"
    elif count == 1:
        category = "INCONCLUSIVE"
    else:
        category = "NO MATCH FOUND"
    return {"category": category, "reference_registration_id": ref["registration_id"],
            "exact_sha256": False,
            "perceptual_distance": round(float(sum(m["distance"] for m in matches) / len(matches)), 2) if matches else None,
            "similarity": similarity,
            "matching_frames": matches,
            "frames_examined": len(uploaded_frames),
            "matching_frame_count": count,
            "sustained_sequence_frames": sustained,
            "method": "Video sampled-frame DCT perceptual hashes; Hamming distance",
            "limitations": [
                f"Configured strong/partial frame thresholds are <= {STRONG_PHASH_DISTANCE}/<= {PARTIAL_PHASH_DISTANCE} bits.",
                "Frame sampling and compression may miss transformations or partial reuse.",
                "One matching frame is inconclusive and does not establish the whole video.",
                "Perceptual similarity does not prove authorship or authenticity.",
            ]}


def inspect(path: Path, filename: str) -> dict:
    fingerprint = generate(path, filename)
    references = records(500)
    uploaded_info = {
        "filename": Path(filename).name,
        "kind": fingerprint["kind"],
        "sha256": fingerprint["sha256"],
        "size_bytes": path.stat().st_size,
        "video": fingerprint["video_info"],
    }
    if fingerprint["kind"] == "image":
        comparison = compare_image(fingerprint["sha256"], fingerprint["perceptual_hash"], references)
    else:
        frames = fingerprint["frame_hashes"]
        # The public records omit absolute paths and frame tables; retrieve full frame rows for comparison.
        full_refs = [AssetRegistry().fingerprint_record(r["registration_id"]) for r in references]
        frame_tuples = [(t, h) for t, h in frames]
        comparison = compare_video(fingerprint["sha256"], frame_tuples, full_refs)
    uploaded_info["perceptual_hash"] = None if fingerprint["perceptual_hash"] is None else f"{fingerprint['perceptual_hash']:016x}"
    comparison["uploaded_media"] = uploaded_info
    comparison["thresholds"] = thresholds()
    return comparison
