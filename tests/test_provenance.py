import io
import json
import shutil
import zipfile

import cv2
import numpy as np
import pytest

from aegis.evidence import locker
from aegis.provenance import c2pa_sign, certs
from aegis.provenance.registry import AssetRegistry, hamming, phash64


@pytest.fixture()
def png(tmp_path):
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur((rng.random((128, 160, 3)) * 255).astype("uint8"), (0, 0), 2)
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), img)
    return p


def test_sign_read_and_tamper(png, tmp_path):
    out = tmp_path / "signed.png"
    c2pa_sign.sign_file(png, out, title="t", identity=certs.load_identity("Test Creator"),
                        protection={"summary": "test", "method": "x"})
    r = c2pa_sign.read_credentials(out)
    assert r["status"] == "valid_untrusted" and r["signer"] and r["protection"]["summary"] == "test"
    assert "c2pa.training-mining" in r["assertions"]
    # flip one byte inside the pixel data: the credential must report tampering
    b = bytearray(out.read_bytes()); b[len(b) // 3] ^= 0xFF
    bad = tmp_path / "bad.png"; bad.write_bytes(bytes(b))
    assert c2pa_sign.read_credentials(bad)["status"] in ("tampered", "invalid", "unreadable")
    # unsigned file: no credentials, not an error
    assert c2pa_sign.read_credentials(png)["status"] == "none"


def test_registry_recognises_recompressed_copy(tmp_path):
    from skimage import data
    g = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2GRAY)
    ok, enc = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 40])
    re = cv2.imdecode(enc, 0)
    other = cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2GRAY)
    assert hamming(phash64(g), phash64(re)) <= 6
    assert hamming(phash64(g), phash64(other)) > 12
    reg = AssetRegistry(tmp_path / "r.db")
    reg.add("image", "ab" * 32, "t", "me", phash64(g))
    assert reg.find_face(phash64(re), 10) and not reg.find_face(phash64(other), 10)
    assert reg.find_exact("ab" * 32)["title"] == "t"


def test_evidence_bundle_signature():
    img = (np.random.default_rng(0).random((32, 32, 3)) * 255).astype("uint8")
    data = locker.build_bundle({"verdict": {"band": "suspicious"}}, "cd" * 32, "x.mp4", [("t1", img)])
    v = locker.verify_bundle(data)
    assert v["ok"] and v["signed_by_this_machine"]
    z = zipfile.ZipFile(io.BytesIO(data)); out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as w:
        for n in z.namelist():
            d = z.read(n)
            w.writestr(n, d.replace(b"suspicious", b"clear......") if n == "report.json" else d)
    assert not locker.verify_bundle(out.getvalue())["ok"]
    assert not locker.verify_bundle(b"not a zip")["ok"]
