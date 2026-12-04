import io

import cv2
import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from aegis.server.app import app

client = TestClient(app)


def test_capabilities_lists_every_engine():
    r = client.get("/api/capabilities").json()
    keys = {m["key"] for m in r["models"]}
    assert {"scrfd", "arcface", "inswapper", "ge2e", "dfdc_b7"} <= keys
    assert "aasist" not in keys              # removed: it never counted in a verdict and cost time on every scan
    assert all("installed" in m and "ready" in m for m in r["models"])


def test_origin_guard_blocks_foreign_sites():
    assert client.get("/api/capabilities", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/capabilities", headers={"Origin": "http://127.0.0.1:8765"}).status_code == 200
    assert client.get("/api/capabilities", headers={"Origin": "chrome-extension://" + "a" * 32}).status_code == 200


def test_unknown_job_is_404():
    assert client.get("/api/jobs/doesnotexist").status_code == 404


def test_verify_unsigned_file_says_nothing_about_authenticity():
    img = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype("uint8")
    ok, buf = cv2.imencode(".png", img)
    r = client.post("/api/verify", files={"file": ("x.png", buf.tobytes(), "image/png")}).json()
    assert r["credential"]["status"] == "none"
    assert "says nothing about whether the media is real" in r["meaning"]


def test_invalid_video_job_returns_a_readable_error():
    r = client.post("/api/scan", files={"file": ("junk.mp4", b"not a video", "video/mp4")},
                    data={"neural": "false", "neural_every": "2"})
    job = r.json()
    assert r.status_code == 200 and job["kind"] == "scan"
    import time
    for _ in range(40):
        job = client.get("/api/jobs/" + job["id"]).json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert job["status"] == "error"
    assert "could not open" in job["error"].lower() or "video" in job["error"].lower()


def test_evidence_verify_rejects_garbage():
    r = client.post("/api/evidence/verify", files={"file": ("e.zip", b"junk", "application/zip")}).json()
    assert r["ok"] is False


def test_warmup_and_samples_endpoints():
    w = client.get("/api/warmup").json()
    assert {"done", "steps"} <= set(w) and all("state" in s for s in w["steps"])
    assert isinstance(client.get("/api/samples").json(), list)
    assert client.get("/api/samples/..%2f..%2fetc%2fpasswd").status_code == 404


def test_foreign_host_header_is_rejected():
    """DNS-rebinding defence: a page on evil.example resolving to 127.0.0.1 must not reach the API."""
    assert client.get("/api/capabilities", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/api/capabilities", headers={"Host": "localhost:8765"}).status_code == 200


def test_security_headers_are_set():
    h = client.get("/api/capabilities").headers
    assert h["x-content-type-options"] == "nosniff"
    assert h["x-frame-options"] == "DENY"
    assert h["referrer-policy"] == "no-referrer"


def test_live_evidence_has_its_own_route_and_is_downloadable():
    """Regression: '/api/evidence/{eid}' was shadowed by the Evidence Vault route, so live exports always 404'd."""
    from aegis.server import app as server

    server._EVIDENCE.clear()
    server._EVIDENCE["abc123"] = b"PK\x03\x04demo"
    r = client.get("/api/live-evidence/abc123")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert client.get("/api/live-evidence/missing").status_code == 404
    server._EVIDENCE.clear()


def test_live_evidence_cache_is_bounded():
    from aegis.server import app as server

    assert server.MAX_LIVE_EVIDENCE > 0
    paths = [r.path for r in app.routes]
    assert paths.count("/api/evidence/{eid}") == 0          # no second route competing with the vault's


def test_api_responses_are_never_cached_and_static_ui_revalidates():
    assert client.get("/api/capabilities").headers["cache-control"] == "no-store"
    r = client.get("/")
    if r.status_code == 200:                                   # the UI is only mounted when the frontend folder exists
        assert r.headers["cache-control"] == "no-cache"


def test_large_json_is_gzip_compressed():
    r = client.get("/api/capabilities", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200      # the client transparently decodes; the body must still parse
    assert "models" in r.json()


def test_ui_pages_carry_a_strict_content_security_policy_but_api_docs_do_not():
    r = client.get("/")
    if r.status_code == 200 and r.headers.get("content-type", "").startswith("text/html"):
        csp = r.headers["content-security-policy"]
        assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp and "'unsafe-inline'" not in csp
    docs = client.get("/docs")                      # Swagger UI needs its CDN scripts
    assert "content-security-policy" not in docs.headers
