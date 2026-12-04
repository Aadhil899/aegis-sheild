"""Real C2PA Content Credentials: sign media and read/validate manifests (via c2pa-python / c2pa-rs)."""

from __future__ import annotations

import json
import mimetypes
import tempfile
from pathlib import Path

import c2pa

from .. import __version__
from .certs import Identity, load_identity

SUPPORTED = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
             ".wav": "audio/wav", ".mp3": "audio/mpeg", ".mp4": "video/mp4", ".m4a": "audio/mp4",
             ".mov": "video/quicktime", ".avi": "video/msvideo", ".tif": "image/tiff", ".tiff": "image/tiff"}

SOURCE_TYPES = {
    "capture": "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
    "creation": "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCreation",
}


def mime_for(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    return SUPPORTED.get(ext) or mimetypes.guess_type(str(path))[0] or "application/octet-stream"


def sign_file(src: str | Path, dst: str | Path, *, title: str | None = None, identity: Identity | None = None,
              source_type: str = "capture", protection: dict | None = None, do_not_train: bool = True) -> dict:
    """Embed a signed Content Credential into ``dst`` (a copy of ``src``)."""
    ident = identity or load_identity()
    actions = [{"action": "c2pa.created", "digitalSourceType": SOURCE_TYPES.get(source_type, SOURCE_TYPES["capture"])}]
    assertions: list[dict] = []
    if protection:
        actions.append({"action": "c2pa.edited", "softwareAgent": {"name": "AegisShield", "version": __version__},
                        "description": protection.get("summary", "Anti-impersonation protection applied")})
        assertions.append({"label": "com.aegisshield.protection", "data": protection})
    assertions.insert(0, {"label": "c2pa.actions", "data": {"actions": actions}})
    if do_not_train:
        assertions.append({"label": "c2pa.training-mining", "data": {"entries": {
            "c2pa.ai_generative_training": {"use": "notAllowed"},
            "c2pa.ai_training": {"use": "notAllowed"},
            "c2pa.data_mining": {"use": "notAllowed"},
            "c2pa.ai_inference": {"use": "notAllowed"}}}})
    manifest = {"claim_generator_info": [{"name": "AegisShield", "version": __version__}],
                "title": title or Path(dst).name, "format": mime_for(dst), "assertions": assertions}
    info = c2pa.C2paSignerInfo(alg=c2pa.C2paSigningAlg.ES256, sign_cert=ident.chain_pem,
                               private_key=ident.key_pem, ta_url=None)
    with c2pa.Signer.from_info(info) as signer, c2pa.Builder(json.dumps(manifest)) as builder:
        builder.sign_file(str(src), str(dst), signer)
    return {"signer": ident.name, "fingerprint": ident.fingerprint, "assertions": [a["label"] for a in assertions]}


def read_credentials(path: str | Path) -> dict:
    """Read and validate Content Credentials. Never raises for 'no credentials' or 'invalid'."""
    p = str(path)
    try:
        with c2pa.Reader(p) as reader:
            store = json.loads(reader.json())
    except Exception as e:  # no manifest, unsupported type, or a corrupt store
        msg = str(e)
        if "ManifestNotFound" in msg or "no JUMBF" in msg.lower() or "No manifest" in msg or "jumbf" in msg.lower():
            return {"present": False, "status": "none", "summary": "No Content Credentials found in this file."}
        return {"present": False, "status": "unreadable", "summary": f"Could not read credentials: {msg[:160]}"}
    active = store.get("active_manifest")
    m = (store.get("manifests") or {}).get(active, {}) if active else {}
    failures = [v for v in (store.get("validation_status") or [])]
    codes = [v.get("code", "") for v in failures]
    state = store.get("validation_state") or ("Valid" if not failures else "Invalid")
    tamper = [c for c in codes if "mismatch" in c.lower() or "hash" in c.lower() and "mismatch" in c.lower()]
    untrusted = [c for c in codes if "untrusted" in c.lower() or "unrecognized" in c.lower()]
    other_fail = [c for c in codes if c not in tamper and c not in untrusted]
    sig = m.get("signature_info") or {}

    if tamper:
        status, summary = "tampered", "The file was changed after it was signed."
    elif other_fail:
        status, summary = "invalid", "The credential is present but failed validation."
    elif untrusted:
        status, summary = "valid_untrusted", ("The signature is cryptographically valid and the file is unmodified, "
                                              "but the signer is not on a recognised trust list.")
    else:
        status, summary = "valid_trusted", "The signature is valid, the file is unmodified, and the signer is trusted."

    actions = []
    assertion_labels = []
    for a in m.get("assertions", []) or []:
        label = a.get("label", "")
        assertion_labels.append(label)
        if label.startswith("c2pa.actions"):
            for act in (a.get("data") or {}).get("actions", []):
                actions.append({"action": act.get("action"), "description": act.get("description"),
                                "source": act.get("digitalSourceType")})
    protection = next((a.get("data") for a in m.get("assertions", []) or []
                       if a.get("label") == "com.aegisshield.protection"), None)
    return {
        "present": True, "status": status, "summary": summary, "state": state,
        "signer": sig.get("issuer") or sig.get("common_name"), "signed_at": sig.get("time"),
        "algorithm": sig.get("alg"), "title": m.get("title"),
        "generator": (m.get("claim_generator_info") or [{}])[0].get("name"),
        "actions": actions, "assertions": assertion_labels, "protection": protection,
        "validation_codes": codes, "ingredients": len(m.get("ingredients", []) or []),
    }
