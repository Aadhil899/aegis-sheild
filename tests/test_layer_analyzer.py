"""The analysis layer driving the real Analyzer cue code (pulse, blink, sharpness, neural summary) on synthetic frame
records. No face model runs here: records are built the way ``Analyzer.push_frame`` builds them, so this exercises
``Analyzer.readings`` and the layer together without weights."""
import numpy as np

from aegis.forensics.analyzer import Analyzer, FrameRec
from aegis.forensics.layer import AnalysisLayer

FPS = 8.0


def make_rec(t, rng, face_w=180.0, fake=False, with_neural=False):
    bpm = 72.0
    pulse = 0.005 * np.sin(2 * np.pi * bpm / 60 * t)
    base = np.array([180.0, 130.0, 110.0])
    rois = np.stack([base * (1 + pulse * np.array([0.3, 1.0, 0.5])) + rng.normal(0, 0.15, 3) for _ in range(3)])
    blink = any(b < t < b + 0.3 for b in (3, 7, 11, 15, 19, 23, 27))
    r = FrameRec(t=t, ok=True)
    r.bbox = np.array([100, 80, 100 + face_w, 80 + face_w * 1.2], dtype=np.float32)
    r.face_w = face_w
    r.ear = 0.08 if blink else 0.30
    r.mouth = 0.03
    r.rois = rois
    r.skin_frac = 0.8
    if face_w >= 100:
        r.spatial = ({"softness": 0.7, "band_ratio": 0.2} if fake else {"softness": 0.0, "band_ratio": -0.1})
    if with_neural and face_w >= 70:          # push_frame never runs the neural check on a face under 70 px
        r.neural = 0.85 if fake else 0.2
    return r


def drive(face_w=180.0, fake=False, seconds=30.0, seed=0):
    rng = np.random.default_rng(seed)
    an = Analyzer(live=False, use_neural=False, registry_check=False)
    an.use_neural = True                     # records carry their own neural spot checks
    layer = AnalysisLayer(an)
    rounds, last_neural, t = [], -1e9, 0.0
    while t < seconds:
        rec = make_rec(t, rng, face_w, fake, with_neural=(t - last_neural >= 2.0))
        if rec.neural is not None:
            last_neural = t
        an.frames.append(rec)
        e = layer.observe(rec)
        if e:
            rounds.append(e)
        t += 1.0 / FPS
    return layer, rounds


def test_real_cue_code_publishes_after_collection_and_keeps_refining():
    layer, rounds = drive(fake=False)
    assert rounds and rounds[0]["t"] >= 8.0 - 1e-6          # nothing before eight seconds of usable footage
    assert len(rounds) >= 3                                  # and it keeps analysing while the clip runs
    assert rounds[-1]["evidence"] >= rounds[0]["evidence"]   # blinking joins once it has twelve seconds of footage
    p = layer.public()
    assert p["verdict"]["band"] in ("clear", "inconclusive")  # a clean clip is never flagged
    assert "authentic" not in p["verdict"]["headline"].lower()


def test_real_cue_code_flags_a_soft_swapped_face_and_agrees_with_itself():
    layer, rounds = drive(fake=True)
    assert layer.public()["verdict"]["band"] in ("suspicious", "strong")
    assert rounds[-1]["status"] in ("settled", "provisional")   # cues agree, so it is never "conflicting"
    assert all(r["status"] != "conflicting" for r in rounds)


def test_small_face_is_reported_as_thin_with_a_reason():
    layer, rounds = drive(face_w=55.0, fake=True, seconds=14.0)
    p = layer.public()
    assert p["status"] == "needs_more" and p["verdict"]["band"] == "inconclusive"
    assert any("px wide" in why for why in p["blocked_by"])
