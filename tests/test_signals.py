import numpy as np

from aegis.forensics import signals as S
from aegis.forensics.fusion import CueReading, fuse


def _pulse_rgb(bpm, fs=10.0, seconds=20, amp=0.005, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / fs)
    p = amp * np.sin(2 * np.pi * bpm / 60 * t)
    base = np.array([180.0, 130.0, 110.0])
    rgb = base[None] * (1 + p[:, None] * np.array([0.3, 1.0, 0.5])[None]) + rng.normal(0, noise, (len(t), 3))
    return t, rgb


def test_rppg_recovers_known_pulse():
    for bpm in (55, 72, 110):
        t, rgb = _pulse_rgb(bpm)
        est = S.rppg_estimate(t, np.stack([rgb] * 3, 1), fs=10)
        assert est["ok"] and abs(est["bpm"] - bpm) < 3 and est["snr_db"] > 3


def test_rppg_no_pulse_has_low_snr():
    rng = np.random.default_rng(1)
    t = np.arange(0, 20, 0.1)
    rgb = np.array([180.0, 130.0, 110.0])[None] + rng.normal(0, 0.15, (len(t), 3))
    est = S.rppg_estimate(t, np.stack([rgb] * 3, 1), fs=10)
    assert est["snr_db"] < 2


def test_blink_detection():
    t = np.arange(0, 20, 1 / 15)
    ear = np.full_like(t, 0.30)
    for b in (3, 7, 11, 15, 18):
        ear[(t > b) & (t < b + 0.2)] = 0.08
    r = S.blinks(t, ear)
    assert r["count"] == 5
    assert S.blinks(t, np.full_like(t, 0.3))["count"] == 0


def test_lipsync_matched_vs_shuffled():
    rng = np.random.default_rng(3)
    t = np.arange(0, 30, 1 / 25)
    drive = np.convolve(rng.normal(size=len(t)), np.ones(6) / 6, mode="same")
    mouth = np.clip(drive, 0, None) + 0.02
    env = np.log(np.clip(drive + 0.05 * rng.normal(size=len(t)), 0, None) + 0.1)
    matched = S.av_correlation(t, mouth, t, env)
    shuffled = S.av_correlation(t, mouth, t, np.roll(env, 400))
    assert matched["z"] > 4 and matched["corr"] > 0.5
    assert shuffled["z"] < matched["z"] - 3


def test_blink_sparse_and_missing_eye_data_is_unusable():
    sparse_t = np.arange(0, 20, 0.5)
    sparse_ear = np.full_like(sparse_t, 0.30)
    sparse_ear[10:12] = 0.08
    assert not S.blinks(sparse_t, sparse_ear)["ok"]
    assert not S.blinks(np.arange(20), np.full(19, 0.30))["ok"]
    assert not S.blinks(np.arange(20), np.array([np.nan] * 20))["ok"]


def test_no_blink_is_not_suspicion():
    t = np.arange(0, 20, 1 / 15)
    ear = np.full_like(t, 0.30)
    r = S.blinks(t, ear)
    assert r["ok"] and r["count"] == 0


def test_lipsync_requires_active_speech_and_reports_offset():
    rng = np.random.default_rng(4)
    t = np.arange(0, 20, 1 / 25)
    # 4 s of strongly voiced activity followed by silence and interruptions.
    x = rng.normal(0, 0.02, len(t) * 160)
    active = np.ones(len(t), dtype=bool)
    active[100:200] = False
    matched = S.av_correlation(t, np.clip(np.sin(2 * np.pi * 2 * t) * 0.02 + 0.03, 0, None),
                               t, rng.normal(size=len(t)), activity=active)
    assert matched["ok"]
    assert abs(matched["lag_s"]) <= 0.75
    quiet = np.zeros(16000 * 10, dtype=np.float32)
    activity = S.speech_activity(quiet)
    assert activity["active_s"] == 0


def test_fusion_never_claims_authentic_and_gates():
    assert fuse({})["band"] == "inconclusive"
    quiet = {"neural": CueReading("neural", -1.0, 1.0), "resolution": CueReading("resolution", -1.0, 0.7),
             "blink": CueReading("blink", -0.3, 1.0), "pulse": CueReading("pulse", -0.6, 1.0), "lipsync": CueReading("lipsync", -0.5, 1.0)}
    v = fuse(quiet)
    assert v["band"] == "clear" and "never proves" in " ".join(v["caveats"])
    # one loud cue can raise suspicion but cannot reach "strong" alone
    one = {"neural": CueReading("neural", 1.0, 1.0)}
    assert fuse(one)["band"] in ("suspicious", "inconclusive")
    two = {"neural": CueReading("neural", 1.0, 1.0), "resolution": CueReading("resolution", 1.0, 0.7), "blink": CueReading("blink", 0.5, 1.0)}
    assert fuse(two)["band"] == "strong"
    # a cue with no usable data contributes nothing, however suspicious it claims to be
    dead = {"neural": CueReading("neural", 1.0, 0.0), "pulse": CueReading("pulse", 1.0, 0.0)}
    assert fuse(dead)["band"] == "inconclusive" and fuse(dead)["score"] == 0
    # an unknown cue name has no weight, so it can never move a verdict
    assert fuse({"voice": CueReading("voice", 1.0, 1.0)})["score"] == 0


def test_cue_reading_is_json_serializable_when_values_are_missing():
    import json
    nan = CueReading("neural", float("nan"), float("nan"), "inference unavailable",
                     {"checks": 0, "frame": np.array([np.nan])})
    encoded = json.dumps(nan.to_dict())
    decoded = json.loads(encoded)
    assert decoded["counted"] is False
    assert decoded["suspicion"] is None and decoded["reliability"] is None


def test_early_warning_needs_sharpness_or_agreement():
    from aegis.forensics.fusion import CueReading, early_warning
    soft = {"resolution": CueReading("resolution", 0.67, 0.7), "neural": CueReading("neural", -0.8, 0.9)}
    assert early_warning(soft)["active"]                       # sharpness alone can raise it
    alone = {"resolution": CueReading("resolution", 0.0, 0.7), "neural": CueReading("neural", 0.9, 1.0)}
    assert not early_warning(alone)["active"]                  # the neural check alone cannot (it misfires on real faces)
    thin = {"resolution": CueReading("resolution", 0.9, 0.1)}
    assert not early_warning(thin)["active"]                   # too little clean data


def test_early_warning_escalates_only_when_held():
    from aegis.forensics import analyzer
    assert analyzer.ESCALATE_AFTER_S >= 3          # a heads-up must persist before it is called suspicious
