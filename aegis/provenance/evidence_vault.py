"""Evidence preservation, integrity, chain-of-custody and report generation.

This module stores real uploaded bytes and actual analysis/credential comparisons. It never substitutes
missing values with fake probabilities or authenticity claims.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

from .. import config
from .c2pa_sign import mime_for, read_credentials
from .fingerprint import validate_media
from .registry import AssetRegistry, sha256_file

MAX_EVIDENCE_SIZE = int(os.environ.get("AEGIS_EVIDENCE_MAX_BYTES", str(600 * 1024 * 1024)))
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}
GENESIS_HASH = "0" * 64


def _utc(timestamp: float | None = None) -> str:
    value = datetime.now(timezone.utc) if timestamp is None else datetime.fromtimestamp(timestamp, timezone.utc)
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def _canonical_event(event: dict) -> bytes:
    payload = {
        "event_id": event["event_id"],
        "evidence_id": event["evidence_id"],
        "event_type": event["event_type"],
        "timestamp": event["timestamp"],
        "actor": event["actor"],
        "description": event["description"],
        "previous_hash": event["previous_hash"],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _add_event(reg: AssetRegistry, evidence_id: str, event_type: str, description: str,
               actor: str | None = None) -> dict:
    events = reg.evidence_events(evidence_id)
    previous = events[-1]["current_hash"] if events else GENESIS_HASH
    timestamp = __import__("time").time()
    event = {
        "event_id": uuid.uuid4().hex,
        "evidence_id": evidence_id,
        "event_type": event_type,
        "timestamp": timestamp,
        "actor": actor,
        "description": description,
        "previous_hash": previous,
    }
    event["current_hash"] = hashlib.sha256(_canonical_event(event)).hexdigest()
    return reg.add_evidence_event(
        evidence_id, event["event_id"], event_type, timestamp, actor, description,
        previous, event["current_hash"])


def _storage_dir(evidence_id: str) -> Path:
    return config.DATA_DIR / "evidence" / evidence_id


def _stored_original(record: dict) -> Path | None:
    full = AssetRegistry().evidence_record(record["evidence_id"])
    if not full:
        return None
    stored_name = (full.get("meta") or {}).get("stored_name")
    if not stored_name:
        return None
    path = _storage_dir(record["evidence_id"]) / stored_name
    return path if path.is_file() else None


def _safe_detection(job: Any) -> dict | None:
    if not job or job.kind != "scan" or job.status != "done" or not isinstance(job.result, dict):
        return None
    result = job.result
    verdict = result.get("verdict") or {}
    cues = {c.get("name"): c for c in (result.get("cues") or []) if isinstance(c, dict)}
    neural = cues.get("neural") or {}
    blink = cues.get("blink") or {}
    lipsync = cues.get("lipsync") or {}
    fake_probability = None
    value = neural.get("value")
    if isinstance(value, dict) and value.get("fake_probability") is not None:
        fake_probability = value["fake_probability"]
    return {
        "scan_id": getattr(job, "id", None),
        "verdict": verdict,
        "fake_probability": fake_probability,
        "evidence_quality": verdict.get("evidence"),
        "neural_inference_status": "NOT_ANALYSED" if not neural else
            ("FAILED" if neural.get("value", {}).get("failed_frames") else
             "AVAILABLE" if neural.get("counted") else "NOT_ANALYSED"),
        "blink": blink,
        "lipsync": lipsync,
        "counted_evidence": [c for c in result.get("cues", []) if c.get("counted")],
        "excluded_evidence": [c for c in result.get("cues", []) if not c.get("counted")],
        "analysis_status": result.get("analysis", {}).get("status") if isinstance(result.get("analysis"), dict) else None,
        "inconclusive_explanation": verdict.get("caveats") or [],
    }


def _safe_c2pa(path: Path) -> dict:
    try:
        result = read_credentials(path)
    except Exception as e:
        return {"status": "VERIFICATION_UNAVAILABLE", "present": False,
                "manifest": None, "issuer": None, "errors": [f"{type(e).__name__}: verification unavailable"],
                "summary": "C2PA verification could not be performed."}
    status = result.get("status")
    if status == "none":
        normalized = "MISSING_CREDENTIAL"
    elif status in ("valid_trusted", "valid_untrusted"):
        normalized = "VALID_CREDENTIAL"
    elif status in ("tampered", "invalid"):
        normalized = "INVALID_CREDENTIAL"
    else:
        normalized = "VERIFICATION_INCONCLUSIVE"
    return {
        "status": normalized,
        "present": bool(result.get("present")),
        "manifest": result.get("summary"),
        "issuer": result.get("signer"),
        "signed_at": result.get("signed_at"),
        "algorithm": result.get("algorithm"),
        "validation_codes": result.get("validation_codes") or [],
        "errors": [] if normalized == "VALID_CREDENTIAL" else ([result.get("summary")] if result.get("summary") else []),
        "summary": result.get("summary"),
    }


def preserve(path: Path, filename: str, mime_type: str = "", description: str = "",
             scan_id: str | None = None, actor: str | None = None) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("The upload is empty.")
    if path.stat().st_size > MAX_EVIDENCE_SIZE:
        raise ValueError(f"The upload exceeds the {MAX_EVIDENCE_SIZE // (1024 * 1024)} MB limit.")
    kind = validate_media(path, filename)
    suffix = Path(filename).suffix.lower()[:8]
    if suffix not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
        raise ValueError("Unsupported file type.")
    sha = sha256_file(path)
    evidence_id = uuid.uuid4().hex
    storage = _storage_dir(evidence_id)
    storage.mkdir(parents=True, exist_ok=True)
    stored_name = f"original{suffix}"
    stored_path = storage / stored_name
    stored_path.write_bytes(path.read_bytes())

    fingerprint_result = None
    try:
        from .fingerprint import inspect as inspect_fingerprint
        fingerprint_result = inspect_fingerprint(path, filename)
    except Exception as e:
        fingerprint_result = {"status": "NOT_ANALYSED",
                              "limitations": [f"Fingerprint analysis unavailable: {type(e).__name__}"]}

    detection = None
    if scan_id:
        from ..server import jobs
        detection = _safe_detection(jobs.get(scan_id))

    c2pa_result = _safe_c2pa(path)

    from .fingerprint import generate
    perceptual = None
    try:
        fp = generate(path, filename)
        if fp["kind"] == "image":
            perceptual = f"{fp['perceptual_hash']:016x}"
    except Exception:
        perceptual = None

    meta = {
        "description": description.strip(),
        "stored_name": stored_name,
        "scan_id": scan_id,
        "detection": detection,
        "fingerprint": fingerprint_result,
        "perceptual_fingerprint": perceptual,
        "c2pa": c2pa_result,
        "integrity": None,
    }
    reg = AssetRegistry()
    record = reg.create_evidence(
        evidence_id, Path(filename).name, kind,
        mime_type or mime_for(stored_path), path.stat().st_size, sha, meta)
    _add_event(reg, evidence_id, "EVIDENCE_CREATED",
               "Original media submitted and evidence record created.", actor)
    _add_event(reg, evidence_id, "ORIGINAL_FILE_STORED",
               "Original uploaded bytes stored under the evidence record.", actor)
    if detection:
        _add_event(reg, evidence_id, "DETECTION_COMPLETED",
                   "Associated detection job result was attached to the evidence record.", actor)
    if fingerprint_result:
        _add_event(reg, evidence_id, "FINGERPRINT_INSPECTED",
                   "Fingerprint comparison was attempted and the real result or unavailable status was recorded.", actor)
    _add_event(reg, evidence_id, "C2PA_VERIFIED",
               "C2PA credential verification was attempted.", actor)
    verify_integrity(evidence_id)
    return public_record(reg.evidence_record(evidence_id))


def public_record(record: dict | None) -> dict | None:
    if not record:
        return None
    out = dict(record)
    meta = dict(out.get("meta") or {})
    meta.pop("stored_name", None)
    out["meta"] = meta
    return out


def list_records(limit: int = 200) -> dict:
    reg = AssetRegistry()
    records = reg.evidence_records(limit)
    public = [public_record(r) for r in records]
    intact = sum(1 for r in records if integrity(r)["result"] == "INTACT")
    modified = sum(1 for r in records if integrity(r)["result"] == "MODIFIED")
    inconclusive = sum(1 for r in records if integrity(r)["result"] in ("INCONCLUSIVE", "UNAVAILABLE"))
    recent = []
    for r in records[:10]:
        events = reg.evidence_events(r["evidence_id"])
        if events:
            recent.append(events[-1])
    return {"ok": True, "records": public,
            "stats": {"total": len(public), "intact": intact, "modified": modified,
                      "inconclusive": inconclusive, "recent_activity": recent}}


def get_record(evidence_id: str) -> dict | None:
    record = AssetRegistry().evidence_record(evidence_id)
    if not record:
        return None
    out = public_record(record)
    out["integrity"] = integrity(record)
    out["timeline"] = AssetRegistry().evidence_events(evidence_id)
    out["chain"] = verify_chain(evidence_id)
    return out


def integrity(record: dict) -> dict:
    checked = __import__("time").time()
    path = _stored_original(record)
    if path is None:
        result = "UNAVAILABLE"
        current = None
    else:
        try:
            current = sha256_file(path)
            result = "INTACT" if current == record["sha256"] else "MODIFIED"
        except Exception:
            result = "INCONCLUSIVE"
            current = None
    return {
        "result": result,
        "original_sha256": record["sha256"],
        "current_sha256": current,
        "verification_timestamp": _utc(checked),
        "method": "SHA-256 byte comparison against the preserved original",
        "limitations": ["A matching SHA-256 confirms byte identity only; it does not prove authenticity, authorship, or media truth."],
    }


def verify_integrity(evidence_id: str) -> dict | None:
    record = AssetRegistry().evidence_record(evidence_id)
    if not record:
        return None
    result = integrity(record)
    reg = AssetRegistry()
    reg.update_evidence(evidence_id, meta={"integrity": result})
    _add_event(reg, evidence_id, "INTEGRITY_CHECKED",
               f"SHA-256 integrity verification returned {result['result']}.")
    return result


def verify_chain(evidence_id: str) -> dict:
    reg = AssetRegistry()
    events = reg.evidence_events(evidence_id)
    if not events:
        return {"valid": True, "status": "EMPTY", "event_count": 0,
                "failures": ["No chain-of-custody events exist."]}
    failures = []
    previous = GENESIS_HASH
    for event in events:
        if event["previous_hash"] != previous:
            failures.append(f"Previous hash mismatch at event {event['event_id']}.")
        canonical = dict(event)
        expected = hashlib.sha256(_canonical_event(canonical)).hexdigest()
        if event["current_hash"] != expected:
            failures.append(f"Current hash mismatch at event {event['event_id']}.")
        previous = event["current_hash"]
    return {"valid": not failures, "status": "VALID" if not failures else "BROKEN",
            "event_count": len(events), "failures": failures}


def timeline(evidence_id: str) -> dict | None:
    if not AssetRegistry().evidence_record(evidence_id):
        return None
    events = AssetRegistry().evidence_events(evidence_id)
    return {"ok": True, "evidence_id": evidence_id, "events": events,
            "chain": verify_chain(evidence_id)}


def delete_record(evidence_id: str) -> bool:
    reg = AssetRegistry()
    record = reg.evidence_record(evidence_id)
    if not record:
        return False
    if record["status"] == "DELETED":
        return False
    path = _stored_original(record)
    if path:
        path.unlink(missing_ok=True)
    try:
        path.parent.rmdir()
    except (OSError, AttributeError):
        pass
    reg.update_evidence(evidence_id, status="DELETED")
    _add_event(reg, evidence_id, "EVIDENCE_DELETED",
               "Original bytes removed. The metadata and append-only custody timeline are retained.")
    return True


def json_report(evidence_id: str) -> dict | None:
    record = AssetRegistry().evidence_record(evidence_id)
    if not record:
        return None
    meta = record["meta"]
    report_id = uuid.uuid4().hex
    report = {
        "report_metadata": {
            "report_id": report_id,
            "generated_at": _utc(),
            "report_type": "AEGIS EVIDENCE VAULT FORENSIC REPORT",
            "version": "1.0",
        },
        "evidence": public_record(record),
        "integrity": integrity(record),
        "detection": meta.get("detection"),
        "fingerprint": meta.get("fingerprint") or {"status": "NOT_ANALYSED",
                                                    "limitations": ["Fingerprint analysis was not performed or is unavailable."]},
        "c2pa": meta.get("c2pa") or {"status": "VERIFICATION_UNAVAILABLE",
                                     "present": False, "manifest": None, "issuer": None,
                                     "errors": ["C2PA result unavailable"], "summary": "UNAVAILABLE"},
        "chain_of_custody": {
            "events": AssetRegistry().evidence_events(evidence_id),
            "verification": verify_chain(evidence_id),
        },
        "limitations": [
            "Preservation establishes storage and integrity of uploaded bytes, not media truth.",
            "Detection scores describe forensic cues and do not prove authenticity.",
            "Fingerprint similarity does not prove authorship or distribution.",
            "C2PA validation does not establish the truth of all media content.",
        ],
        "disclaimer": "AEGIS evidence is a tamper-evident record system, not tamper-proof storage or legal certification.",
    }
    reg = AssetRegistry()
    reg.update_evidence(evidence_id, meta={"last_json_report_id": report_id})
    _add_event(reg, evidence_id, "REPORT_GENERATED",
               "A structured JSON evidence report was generated.")
    return report


def pdf_report(evidence_id: str) -> bytes | None:
    report = json_report(evidence_id)
    if not report:
        return None
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    except ImportError:
        raise RuntimeError("PDF report generation requires the reportlab package.")

    output = io.BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title="AEGIS Evidence Vault Report")
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("VaultTitle", parent=styles["Title"], alignment=TA_CENTER,
                                 textColor=colors.HexColor("#0A6F80"), fontSize=22)
    normal = styles["BodyText"]
    small = styles["BodyText"]
    small.fontSize = 9
    content = []
    evidence = report["evidence"]
    meta = evidence["meta"]
    integrity_info = report["integrity"]

    def heading(text):
        content.append(Paragraph(text, styles["Heading1"]))
        content.append(Spacer(1, 4 * mm))

    def kv(rows):
        table = Table([[Paragraph(str(a), small), Paragraph(str(b), small)] for a, b in rows],
                      colWidths=[45 * mm, 125 * mm])
        table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#C2C8CD")),
                                   ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#434B52"))]))
        content.append(table)

    content.append(Paragraph("AEGIS SHIELD", title_style))
    content.append(Paragraph("Evidence Vault &amp; Forensic Report", styles["Heading2"]))
    kv([("Evidence ID", evidence["evidence_id"]), ("Report ID", report["report_metadata"]["report_id"]),
        ("Generated", report["report_metadata"]["generated_at"]), ("Media filename", evidence["original_name"]),
        ("Media type", evidence["media_type"]), ("Status", evidence["status"])])
    content.append(PageBreak())

    heading("Executive Summary")
    content.append(Paragraph("Purpose: preserve an original upload and document available cryptographic, forensic, fingerprint, and credential evidence.", normal))
    content.append(Spacer(1, 3 * mm))
    kv([("Evidence ID", evidence["evidence_id"]), ("SHA-256", evidence["sha256"]),
        ("File size", f"{evidence['file_size']} bytes"), ("User description", meta.get("description") or "NOT ANALYSED")])
    content.append(PageBreak())

    heading("Integrity and Original File")
    kv([("Integrity result", integrity_info["result"]),
        ("Original SHA-256", integrity_info["original_sha256"]),
        ("Current SHA-256", integrity_info["current_sha256"] or "UNAVAILABLE"),
        ("Verification timestamp", integrity_info["verification_timestamp"]),
        ("Verification method", integrity_info["method"])])
    content.append(Spacer(1, 3 * mm))
    content.append(Paragraph("A matching SHA-256 confirms byte identity only. It does not prove authenticity or authorship.", normal))
    content.append(PageBreak())

    heading("Detection Analysis")
    detection = meta.get("detection")
    if detection:
        verdict = detection.get("verdict") or {}
        kv([("Scan ID", detection.get("scan_id") or "UNAVAILABLE"),
            ("Detection verdict", verdict.get("band") or "UNAVAILABLE"),
            ("Fake probability", "NOT ANALYSED" if detection.get("fake_probability") is None else str(detection["fake_probability"])),
            ("Evidence quality", "NOT ANALYSED" if detection.get("evidence_quality") is None else str(detection["evidence_quality"])),
            ("Neural inference", detection.get("neural_inference_status") or "NOT ANALYSED"),
            ("Blink analysis", json.dumps(detection.get("blink") or "NOT ANALYSED")),
            ("Lip-sync analysis", json.dumps(detection.get("lipsync") or "NOT ANALYSED"))])
    else:
        content.append(Paragraph("NOT ANALYSED: No completed detection scan was associated with this evidence record.", normal))
    content.append(PageBreak())

    heading("Forensic Fingerprint")
    fingerprint = report["fingerprint"]
    if isinstance(fingerprint, dict):
        kv([("Category/status", fingerprint.get("category") or fingerprint.get("status") or "NOT ANALYSED"),
            ("Registration ID", fingerprint.get("reference_registration_id") or "NOT ANALYSED"),
            ("Exact SHA-256", str(fingerprint.get("exact_sha256") if fingerprint.get("exact_sha256") is not None else "NOT ANALYSED")),
            ("Perceptual distance", str(fingerprint.get("perceptual_distance") if fingerprint.get("perceptual_distance") is not None else "NOT ANALYSED")),
            ("Method", fingerprint.get("method") or "NOT ANALYSED")])
        if fingerprint.get("matching_frames"):
            content.append(Spacer(1, 3 * mm))
            content.append(Paragraph("Matching frame timestamps:", normal))
            for match in fingerprint["matching_frames"][:30]:
                content.append(Paragraph(str(match), small))
    content.append(PageBreak())

    heading("C2PA Verification")
    c2pa = report["c2pa"]
    kv([("Status", c2pa.get("status") or "UNAVAILABLE"),
        ("Credential present", str(c2pa.get("present"))),
        ("Issuer", c2pa.get("issuer") or "UNAVAILABLE"),
        ("Signed at", c2pa.get("signed_at") or "UNAVAILABLE"),
        ("Manifest", c2pa.get("manifest") or "UNAVAILABLE")])
    content.append(Spacer(1, 3 * mm))
    content.append(Paragraph("C2PA validation does not establish the truth of all media content.", normal))
    content.append(PageBreak())

    heading("Chain of Custody")
    events = report["chain_of_custody"]["events"]
    chain = report["chain_of_custody"]["verification"]
    kv([("Event count", str(chain["event_count"])),
        ("Chain status", chain["status"]),
        ("Verification", "VALID" if chain["valid"] else "BROKEN")])
    for event in events:
        content.append(Paragraph(
            f"{event['event_id']} — {_utc(event['timestamp'])} — {event['event_type']} — {event['description']}", small))
        content.append(Spacer(1, 1 * mm))
    content.append(PageBreak())

    heading("Overall Findings and Limitations")
    content.append(Paragraph("Overall findings must be read together with the actual integrity, detection, fingerprint, C2PA, and custody fields above.", normal))
    for limitation in report["limitations"]:
        content.append(Paragraph("• " + limitation, normal))
    content.append(Spacer(1, 4 * mm))
    content.append(Paragraph(report["disclaimer"], normal))

    doc.build(content)
    pdf_bytes = output.getvalue()
    reg = AssetRegistry()
    _add_event(reg, evidence_id, "EVIDENCE_EXPORTED",
               "A PDF evidence report was downloaded.")
    return pdf_bytes
