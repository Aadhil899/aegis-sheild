"""Evidence locker: a signed, self-verifying bundle of a scan result.

A bundle is a zip with ``report.json``, the flagged frames as JPEGs, and ``manifest.json`` listing the SHA-256 of
every file plus the SHA-256 of the analysed media. The manifest is signed with an Ed25519 key kept on this
machine; the public key travels in the bundle. Anyone can run ``verify_bundle`` to confirm that no file was
altered after export. The signature proves *integrity and origin on this machine*, not that the analysis is right.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.exceptions import InvalidSignature

from .. import __version__, config

KEY_PATH = config.KEYS_DIR / "evidence_ed25519.pem"


def _key() -> Ed25519PrivateKey:
    config.ensure_dirs()
    if KEY_PATH.is_file():
        return serialization.load_pem_private_key(KEY_PATH.read_bytes(), password=None)  # type: ignore[return-value]
    k = Ed25519PrivateKey.generate()
    KEY_PATH.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                         serialization.NoEncryption()))
    KEY_PATH.chmod(0o600)
    return k


def _pub_hex(k: Ed25519PrivateKey) -> str:
    return k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _canon(d: dict) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


def build_bundle(report: dict, media_sha256: str | None, media_name: str | None,
                 frames: list[tuple[str, np.ndarray]] | None = None, notes: str = "") -> bytes:
    """Return the zip bytes. ``frames`` is a list of (label, BGR image) to include as JPEG stills."""
    k = _key()
    files: dict[str, bytes] = {"report.json": json.dumps(report, indent=2).encode()}
    for label, img in (frames or [])[:24]:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            files[f"frames/{label}.jpg"] = buf.tobytes()
    manifest = {
        "format": "aegisshield-evidence/1", "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "software": f"AegisShield {__version__}", "media_name": media_name, "media_sha256": media_sha256,
        "notes": notes, "files": {n: _sha(b) for n, b in files.items()}, "public_key": _pub_hex(k),
    }
    sig = k.sign(_canon(manifest)).hex()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
        z.writestr("manifest.sig", sig)
        z.writestr("README.txt", "Verify with: python -m aegis.evidence.locker verify <this.zip>\n"
                                 "The signature covers manifest.json, which lists the SHA-256 of every file here.\n")
    return buf.getvalue()


def verify_bundle(data: bytes) -> dict:
    """Check the signature and every file hash. Never raises for malformed input."""
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        manifest = json.loads(z.read("manifest.json"))
        sig = bytes.fromhex(z.read("manifest.sig").decode().strip())
    except Exception as e:
        return {"ok": False, "reason": f"Not a valid evidence bundle ({type(e).__name__})."}
    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(manifest["public_key"]))
        pub.verify(sig, _canon(manifest))
    except (InvalidSignature, Exception):
        return {"ok": False, "reason": "The manifest signature does not match. The bundle was altered."}
    bad, missing = [], []
    for name, digest in manifest.get("files", {}).items():
        try:
            if _sha(z.read(name)) != digest:
                bad.append(name)
        except KeyError:
            missing.append(name)
    extra = [n for n in z.namelist() if n not in manifest.get("files", {}) and n not in
             ("manifest.json", "manifest.sig", "README.txt")]
    ok = not (bad or missing or extra)
    same_machine = False
    if KEY_PATH.is_file():
        same_machine = _pub_hex(_key()) == manifest["public_key"]
    return {"ok": ok, "reason": "Signature and all file hashes verify." if ok else
            "Files differ from the signed manifest.", "changed": bad, "missing": missing, "unexpected": extra,
            "created": manifest.get("created"), "media_sha256": manifest.get("media_sha256"),
            "media_name": manifest.get("media_name"), "public_key": manifest["public_key"],
            "signed_by_this_machine": same_machine}


if __name__ == "__main__":  # pragma: no cover
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "verify":
        print(json.dumps(verify_bundle(Path(sys.argv[2]).read_bytes()), indent=2))
    else:
        print("usage: python -m aegis.evidence.locker verify <bundle.zip>")
