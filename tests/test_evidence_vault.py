import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from aegis import config
from aegis.provenance import evidence_vault
from aegis.provenance.registry import AssetRegistry


@pytest.fixture()
def vault_home(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path / "jobs")
    config.ensure_dirs()
    yield tmp_path


def write_image(path: Path, seed=1):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    cv2.imwrite(str(path), image)
    return path


def test_preserve_image_integrity_json_and_pdf(vault_home):
    image = write_image(vault_home / "evidence.png", 5)
    record = evidence_vault.preserve(image, "evidence.png", "image/png",
                                     "Test preservation", None, "tester")
    evidence_id = record["evidence_id"]

    assert record["original_name"] == "evidence.png"
    assert record["media_type"] == "image"
    assert record["sha256"]
    assert record["meta"]["integrity"]["result"] == "INTACT"
    assert record["meta"]["fingerprint"]
    assert record["meta"]["c2pa"]["status"] in (
        "MISSING_CREDENTIAL", "VALID_CREDENTIAL", "INVALID_CREDENTIAL",
        "VERIFICATION_INCONCLUSIVE", "VERIFICATION_UNAVAILABLE")

    integrity = evidence_vault.verify_integrity(evidence_id)
    assert integrity["result"] == "INTACT"
    json_report = evidence_vault.json_report(evidence_id)
    assert json_report["evidence"]["evidence_id"] == evidence_id
    assert json_report["integrity"]["result"] == "INTACT"
    json.dumps(json_report)

    pdf = evidence_vault.pdf_report(evidence_id)
    assert pdf and pdf.startswith(b"%PDF")


def test_preserve_video_and_missing_optional_results(vault_home):
    video = vault_home / "evidence.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    assert writer.isOpened()
    for i in range(20):
        frame = np.full((120, 160, 3), 40 + i, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    record = evidence_vault.preserve(video, "evidence.mp4", "video/mp4",
                                     "Video evidence", None, None)

    assert record["media_type"] == "video"
    assert record["meta"]["detection"] is None
    assert record["meta"]["fingerprint"]
    assert record["meta"]["c2pa"]


def test_modified_missing_and_inconclusive_integrity(vault_home):
    image = write_image(vault_home / "integrity.png", 7)
    record = evidence_vault.preserve(image, "integrity.png", "image/png")
    evidence_id = record["evidence_id"]
    stored = evidence_vault._stored_original(record)

    assert evidence_vault.integrity(record)["result"] == "INTACT"
    stored.write_bytes(stored.read_bytes() + b"modified")
    assert evidence_vault.verify_integrity(evidence_id)["result"] == "MODIFIED"

    stored.unlink()
    missing = evidence_vault.verify_integrity(evidence_id)
    assert missing["result"] == "UNAVAILABLE"
    assert missing["current_sha256"] is None


def test_chain_first_multiple_events_valid_and_broken(vault_home):
    image = write_image(vault_home / "chain.png", 9)
    record = evidence_vault.preserve(image, "chain.png", "image/png")
    evidence_id = record["evidence_id"]

    timeline = evidence_vault.timeline(evidence_id)
    assert timeline["chain"]["event_count"] >= 3
    assert timeline["chain"]["valid"] is True

    evidence_vault.verify_integrity(evidence_id)
    second_chain = evidence_vault.verify_chain(evidence_id)
    assert second_chain["valid"] is True

    reg = AssetRegistry()
    events = reg.evidence_events(evidence_id)
    event = events[-1]
    with reg._conn() as c:
        c.execute("UPDATE evidence_events SET description=? WHERE event_id=?",
                  ("tampered description", event["event_id"]))
    broken = evidence_vault.verify_chain(evidence_id)
    assert broken["valid"] is False
    assert broken["status"] == "BROKEN"
    assert broken["failures"]


def test_empty_timeline_and_missing_evidence(vault_home):
    assert evidence_vault.verify_chain("missing-id")["status"] == "EMPTY"
    assert evidence_vault.get_record("missing-id") is None
    assert evidence_vault.json_report("missing-id") is None
    assert evidence_vault.pdf_report("missing-id") is None


def test_duplicate_delete_and_api_routes(vault_home):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from aegis.server.app import app

    client = TestClient(app)
    image = write_image(vault_home / "api.png", 15)
    first = client.post("/api/evidence/preserve",
                        files={"file": ("api.png", image.read_bytes(), "image/png")},
                        data={"description": "API evidence"})
    second = client.post("/api/evidence/preserve",
                         files={"file": ("api.png", image.read_bytes(), "image/png")},
                         data={"description": "Duplicate upload"})
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["evidence"]["evidence_id"] != second.json()["evidence"]["evidence_id"]

    evidence_id = first.json()["evidence"]["evidence_id"]
    listed = client.get("/api/evidence")
    assert listed.status_code == 200 and listed.json()["stats"]["total"] >= 2

    detail = client.get(f"/api/evidence/{evidence_id}")
    assert detail.status_code == 200
    integrity = client.get(f"/api/evidence/{evidence_id}/integrity")
    assert integrity.status_code == 200
    timeline = client.get(f"/api/evidence/{evidence_id}/timeline")
    assert timeline.status_code == 200
    pdf = client.get(f"/api/evidence/{evidence_id}/report")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"].startswith("application/pdf")
    assert pdf.content.startswith(b"%PDF")
    report = client.get(f"/api/evidence/{evidence_id}/report/json")
    assert report.status_code == 200
    json.dumps(report.json())

    deleted = client.delete(f"/api/evidence/{evidence_id}")
    assert deleted.status_code == 200
    assert client.delete(f"/api/evidence/{evidence_id}").status_code == 404
    missing = client.get("/api/evidence/not-found")
    assert missing.status_code == 404

    invalid = client.post("/api/evidence/preserve",
                          files={"file": ("bad.txt", b"not media", "text/plain")})
    assert invalid.status_code == 400
    empty = client.post("/api/evidence/preserve",
                        files={"file": ("empty.png", b"", "image/png")})
    assert empty.status_code == 400
