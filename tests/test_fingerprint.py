import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from aegis import config
from aegis.provenance import fingerprint
from aegis.provenance.registry import AssetRegistry


@pytest.fixture()
def fingerprint_home(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    config.ensure_dirs()
    yield tmp_path


def write_image(path: Path, seed: int = 0, size=(320, 240)):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    cv2.imwrite(str(path), image)
    return path


def write_video(path: Path, frames=24, fps=12, seed=0, size=(160, 120)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened()
    rng = np.random.default_rng(seed)
    for i in range(frames):
        base = rng.integers(20, 236, (size[1], size[0], 3), dtype=np.uint8)
        cv2.circle(base, (int(size[0] * (i + 3) / (frames + 6)), size[1] // 2),
                   10 + i % 5, (240, 40, 40), -1)
        writer.write(base)
    writer.release()
    return path


def test_exact_resized_compressed_and_different_image(fingerprint_home):
    exact = write_image(fingerprint_home / "exact.png", 1)
    resized = fingerprint_home / "resized.png"
    im = cv2.imread(str(exact))
    cv2.imwrite(str(resized), cv2.resize(im, (160, 120), interpolation=cv2.INTER_AREA))
    compressed = fingerprint_home / "compressed.jpg"
    cv2.imwrite(str(compressed), im, [cv2.IMWRITE_JPEG_QUALITY, 55])
    different = write_image(fingerprint_home / "different.png", 999)

    exact_fp = fingerprint.generate(exact, exact.name)
    resized_fp = fingerprint.generate(resized, resized.name)
    compressed_fp = fingerprint.generate(compressed, compressed.name)
    different_fp = fingerprint.generate(different, different.name)

    refs = [fingerprint.register(exact, exact.name, "Original")]
    exact_result = fingerprint.compare_image(exact_fp["sha256"], exact_fp["perceptual_hash"], refs)
    resized_result = fingerprint.compare_image(resized_fp["sha256"], resized_fp["perceptual_hash"], refs)
    compressed_result = fingerprint.compare_image(compressed_fp["sha256"], compressed_fp["perceptual_hash"], refs)
    different_result = fingerprint.compare_image(different_fp["sha256"], different_fp["perceptual_hash"], refs)

    assert exact_result["category"] == "EXACT MATCH"
    assert resized_result["category"] in ("STRONG PERCEPTUAL MATCH", "PARTIAL MATCH")
    assert compressed_result["category"] in ("STRONG PERCEPTUAL MATCH", "PARTIAL MATCH")
    assert different_result["category"] in ("NO MATCH FOUND", "INCONCLUSIVE")
    json.dumps(exact_result)


def test_invalid_corrupted_and_empty_images(fingerprint_home):
    bad = fingerprint_home / "bad.jpg"
    bad.write_bytes(b"\xff\xd8\xffnot-a-real-jpeg")
    with pytest.raises(ValueError):
        fingerprint.generate(bad, bad.name)

    empty = fingerprint_home / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ValueError):
        fingerprint.generate(empty, empty.name)

    corrupt = fingerprint_home / "corrupt.png"
    corrupt.write_bytes(b"not png")
    with pytest.raises(ValueError):
        fingerprint.generate(corrupt, corrupt.name)


def test_exact_reencoded_and_partial_video(fingerprint_home):
    original = write_video(fingerprint_home / "original.mp4", frames=36, fps=12, seed=4)
    exact = fingerprint.generate(original, original.name)

    reencoded = fingerprint_home / "reencoded.mp4"
    cap = cv2.VideoCapture(str(original))
    fps = cap.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(str(reencoded), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    assert writer.isOpened()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (120, 90), interpolation=cv2.INTER_AREA)
        frame = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_CUBIC)
        writer.write(frame)
    writer.release()
    cap.release()
    reencoded_fp = fingerprint.generate(reencoded, reencoded.name)

    ref = fingerprint.register(original, original.name, "Video original")
    full_ref = AssetRegistry().fingerprint_record(ref["registration_id"])
    exact_result = fingerprint.compare_video(exact["sha256"], exact["frame_hashes"], [full_ref])
    reencoded_result = fingerprint.compare_video(reencoded_fp["sha256"], reencoded_fp["frame_hashes"], [full_ref])

    assert exact_result["category"] == "EXACT MATCH"
    assert reencoded_result["category"] in ("STRONG PERCEPTUAL MATCH", "PARTIAL MATCH")
    assert reencoded_result["frames_examined"] > 0
    json.dumps(reencoded_result)


def test_unreadable_invalid_and_partial_video(fingerprint_home):
    unreadable = fingerprint_home / "broken.mp4"
    unreadable.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\0" * 20)
    with pytest.raises(ValueError):
        fingerprint.generate(unreadable, unreadable.name)

    original = write_video(fingerprint_home / "base.mp4", frames=30, fps=10, seed=8)
    partial = write_video(fingerprint_home / "partial.mp4", frames=8, fps=10, seed=8)
    ref = fingerprint.register(original, original.name)
    full_ref = AssetRegistry().fingerprint_record(ref["registration_id"])
    pf = fingerprint.generate(partial, partial.name)
    result = fingerprint.compare_video(pf["sha256"], pf["frame_hashes"], [full_ref])
    assert result["category"] in ("INCONCLUSIVE", "NO MATCH FOUND", "PARTIAL MATCH")
    assert result["matching_frame_count"] <= len(pf["frame_hashes"])

    different = write_video(fingerprint_home / "different.mp4", frames=30, fps=10, seed=900)
    df = fingerprint.generate(different, different.name)
    different_result = fingerprint.compare_video(df["sha256"], df["frame_hashes"], [full_ref])
    assert different_result["category"] in ("NO MATCH FOUND", "INCONCLUSIVE")


def test_registry_duplicate_retrieval_and_deletion(fingerprint_home):
    image = write_image(fingerprint_home / "registry.png", 22)
    first = fingerprint.register(image, image.name, "One", "Creator")
    duplicate = fingerprint.register(image, image.name, "Duplicate", "Creator")

    assert first["registration_id"] == duplicate["registration_id"]
    assert duplicate["duplicate"] is True
    assert fingerprint.get_record(first["registration_id"]) is not None
    assert len(fingerprint.records()) == 1
    assert fingerprint.delete_record(first["registration_id"]) is True
    assert fingerprint.get_record(first["registration_id"]) is None
    assert fingerprint.delete_record(first["registration_id"]) is False


def test_api_register_inspect_list_get_delete_and_invalid_upload(fingerprint_home):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from aegis.server.app import app

    client = TestClient(app)
    image = write_image(fingerprint_home / "api.png", 31)
    with image.open("rb") as f:
        r = client.post("/api/fingerprint/register",
                        files={"file": ("api.png", f.read(), "image/png")},
                        data={"title": "API image", "creator": "Test"})
    assert r.status_code == 200
    registered = r.json()["registered"]
    rid = registered["registration_id"]

    with image.open("rb") as f:
        inspected = client.post("/api/fingerprint/inspect",
                                files={"file": ("api.png", f.read(), "image/png")})
    assert inspected.status_code == 200
    assert inspected.json()["comparison"]["category"] == "EXACT MATCH"

    listed = client.get("/api/fingerprint/records")
    assert listed.status_code == 200 and listed.json()["records"]
    fetched = client.get(f"/api/fingerprint/records/{rid}")
    assert fetched.status_code == 200
    missing = client.get("/api/fingerprint/records/not-found")
    assert missing.status_code == 404

    invalid = client.post("/api/fingerprint/inspect",
                          files={"file": ("bad.txt", b"not media", "text/plain")})
    assert invalid.status_code == 400
    empty = client.post("/api/fingerprint/register",
                        files={"file": ("empty.png", b"", "image/png")})
    assert empty.status_code == 400

    fingerprint.MAX_FILE_SIZE = 4
    oversized = client.post("/api/fingerprint/register",
                            files={"file": ("large.png", b"12345", "image/png")})
    assert oversized.status_code == 400
    fingerprint.MAX_FILE_SIZE = 600 * 1024 * 1024

    deleted = client.delete(f"/api/fingerprint/records/{rid}")
    assert deleted.status_code == 200 and deleted.json()["deleted"] is True
    json.dumps(deleted.json())
