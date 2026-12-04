"""The analysis layer decides when a reading may become a result. It needs no model weights: the tests feed it
scripted cue readings through a stand-in analyser and check the publishing rules."""
from dataclasses import dataclass

from aegis.forensics.fusion import CueReading
from aegis.forensics.layer import AnalysisLayer, LayerConfig


@dataclass
class Rec:
    t: float
    ok: bool = True
    face_w: float = 180.0
    yaw: float = 0.0


class Script:
    """Stand-in analyser: returns whatever cue readings the test sets."""

    def __init__(self) -> None:
        self.cues: dict = {}
        self.calls = 0

    def readings(self, tail_s=None):
        self.calls += 1
        return dict(self.cues)


def cues(neural=(0.0, 0.0), resolution=(0.0, 0.0), pulse=(0.0, 0.0), blink=(0.0, 0.0), lipsync=(0.0, 0.0)):
    """Each argument is (suspicion, reliability)."""
    return {k: CueReading(k, *v) for k, v in dict(neural=neural, resolution=resolution, pulse=pulse, blink=blink,
                                                  lipsync=lipsync).items()}


QUIET = dict(neural=(-0.8, 1.0), resolution=(-0.6, 0.7), pulse=(-0.6, 1.0), blink=(-0.3, 1.0), lipsync=(-0.5, 1.0))
LOUD = dict(neural=(0.9, 1.0), resolution=(0.8, 0.7), pulse=(0.2, 1.0), blink=(0.5, 1.0), lipsync=(0.4, 1.0))
THIN = dict(neural=(0.5, 0.1), resolution=(0.5, 0.0))


def run(layer, an, seconds, start=0.0, fps=4, **rec_kw):
    """Feed frames and return the rounds published (in order)."""
    out, t = [], start
    while t < start + seconds - 1e-9:
        e = layer.observe(Rec(t, **rec_kw))
        if e:
            out.append(e)
        t += 1.0 / fps
    return out


def test_nothing_is_published_while_collecting():
    an = Script(); an.cues = cues(**QUIET)
    layer = AnalysisLayer(an)
    assert run(layer, an, 7.0) == []                      # 7 s < 8 s of usable footage
    p = layer.public()
    assert p["phase"] == "collecting" and p["verdict"]["band"] == "waiting" and p["round"] == 0
    assert "of 8 s" in p["message"] and an.calls == 0     # no analysis is run, and no verdict is shown, yet
    rounds = run(layer, an, 2.0, start=7.0)
    assert [r["round"] for r in rounds] == [1] and layer.public()["phase"] == "running"


def test_first_result_then_refreshes_on_a_schedule():
    an = Script(); an.cues = cues(**QUIET)
    layer = AnalysisLayer(an, LayerConfig(interval_s=6.0, retry_s=3.0))
    rounds = run(layer, an, 40.0)
    assert len(rounds) >= 5                               # it keeps analysing and publishing during the clip
    gaps = [b["t"] - a["t"] for a, b in zip(rounds, rounds[1:])]
    assert min(gaps) >= 3.0 - 1e-6
    assert rounds[0]["status"] == "provisional"           # one round is not yet "settled"
    assert rounds[-1]["status"] == "settled" and layer.public()["settled"]
    assert layer.public()["verdict"]["band"] == "clear"
    assert max(gaps[1:]) <= 6.5                           # settled results refresh at the slow cadence, not never


def test_thin_evidence_retries_soon_and_explains_why():
    an = Script(); an.cues = cues(**THIN)
    layer = AnalysisLayer(an)
    rounds = run(layer, an, 8.5, face_w=55.0)
    assert rounds and rounds[0]["status"] == "needs_more"
    p = layer.public()
    assert p["verdict"]["band"] == "inconclusive" and p["status"] == "needs_more"
    assert any("px wide" in why for why in p["blocked_by"])
    more = run(layer, an, 3.5, start=8.5, face_w=55.0)
    assert more and more[0]["t"] - rounds[-1]["t"] <= 3.3        # retried after retry_s, not after the slow interval


def test_placeholder_is_replaced_at_once_when_evidence_arrives():
    an = Script(); an.cues = cues(**THIN)
    layer = AnalysisLayer(an)
    run(layer, an, 9.0)
    assert layer.public()["status"] == "needs_more"
    an.cues = cues(**QUIET)
    run(layer, an, 3.5, start=9.0)
    p = layer.public()
    assert p["verdict"]["band"] == "clear"                # no two-round confirmation: the old "result" was no result
    assert p["status"] in ("provisional", "settled")


def test_no_face_still_publishes_after_the_deadline_and_says_so():
    an = Script(); an.cues = cues()
    layer = AnalysisLayer(an, LayerConfig(first_deadline_s=20.0))
    assert run(layer, an, 19.0, ok=False) == []
    rounds = run(layer, an, 2.0, start=19.0, ok=False)
    assert rounds and rounds[0]["status"] == "needs_more"
    assert any("only 0%" in why for why in layer.public()["blocked_by"])


def test_one_noisy_round_cannot_flip_the_published_band():
    an = Script(); an.cues = cues(**QUIET)
    layer = AnalysisLayer(an)
    run(layer, an, 20.0)
    assert layer.public()["verdict"]["band"] == "clear"
    an.cues = cues(**LOUD)
    t = 20.0
    first = None
    while first is None and t < 40:                       # wait for exactly one round on the new readings
        t += 0.25
        first = layer.observe(Rec(t))
    p = layer.public()
    assert p["verdict"]["band"] == "clear"                # still the confirmed band
    assert p["pending"] and p["pending"]["band"] in ("suspicious", "strong") and p["pending"]["seen"] == 1
    assert p["status"] == "provisional" and not p["settled"]
    run(layer, an, 8.0, start=t)
    after = layer.public()
    assert after["verdict"]["band"] in ("suspicious", "strong") and after["pending"] is None


def test_back_to_back_agreement_changes_the_band_in_two_rounds():
    an = Script(); an.cues = cues(**QUIET)
    layer = AnalysisLayer(an, LayerConfig(confirm_rounds=2))
    run(layer, an, 20.0)
    an.cues = cues(**LOUD)
    rounds = run(layer, an, 12.0, start=20.0)
    changed = [r for r in rounds if r["changed"]]
    assert len(changed) == 1 and changed[0]["band"] in ("suspicious", "strong")
    # raw bands already moved one round earlier than the published one
    i = rounds.index(changed[0])
    assert rounds[i - 1]["raw_band"] in ("suspicious", "strong") and rounds[i - 1]["band"] == "clear"


def test_disagreeing_cues_are_never_settled():
    an = Script()
    # the neural check leans fake; pulse and sharpness look live; the two sides carry about the same weight
    an.cues = cues(neural=(0.6, 1.0), pulse=(-0.8, 1.0), resolution=(-0.6, 0.7))
    layer = AnalysisLayer(an)
    rounds = run(layer, an, 40.0)
    assert rounds and all(r["status"] == "conflicting" for r in rounds)
    p = layer.public()
    assert "leans synthetic" in p["message"] and "Still collecting" in p["message"]
    gaps = [b["t"] - a["t"] for a, b in zip(rounds, rounds[1:])]
    assert max(gaps) <= 3.5                               # it keeps looking at the short cadence while cues disagree


def test_one_weak_dissenting_cue_is_not_a_conflict():
    an = Script()
    an.cues = cues(neural=(0.9, 1.0), resolution=(0.8, 0.7), pulse=(-0.6, 1.0))   # fake 1.5 against live 0.3
    layer = AnalysisLayer(an)
    rounds = run(layer, an, 30.0)
    assert rounds[-1]["status"] == "settled" and layer.public()["verdict"]["band"] in ("suspicious", "strong")


def test_readings_that_swing_between_rounds_are_conflicting():
    an = Script()
    layer = AnalysisLayer(an)
    seq = [QUIET, LOUD, QUIET]
    t, i, seen = 0.0, 0, []
    an.cues = cues(**seq[0])
    while len(seen) < 3 and t < 80:
        e = layer.observe(Rec(t))
        t += 0.25
        if e:
            seen.append(e)
            i += 1
            an.cues = cues(**seq[i % 3])
    assert seen[-1]["status"] == "conflicting"            # clear -> suspicious/strong -> clear within three rounds


def test_history_is_compact_and_capped():
    an = Script(); an.cues = cues(**QUIET)
    layer = AnalysisLayer(an, LayerConfig(max_history=5))
    run(layer, an, 80.0)
    f = layer.final()
    assert len(f["history"]) == 5 and f["rounds"] > 5
    assert set(f["history"][0]) == {"round", "t", "good_s", "window_s", "raw_band", "band", "status", "evidence", "score", "changed"}
    assert layer.public(with_history=3)["history"] == layer.history[-3:]


def test_settled_inconclusive_is_not_described_as_verified_authentic():
    an = Script(); an.cues = cues(neural=(0.0, 0.8), resolution=(0.0, 0.8), pulse=(0.0, 0.8))
    layer = AnalysisLayer(an, LayerConfig(settle_evidence=0.20, settle_rounds=2))
    rounds = run(layer, an, 40.0)
    p = layer.public()
    assert p["status"] in ("settled", "provisional")
    assert p["verdict"]["band"] == "inconclusive"
    assert "does not verify authenticity" in p["message"].lower() or "authentic" not in p["message"].lower()
    assert p["verdict"]["evidence_quality"] == p["verdict"]["evidence"]


def test_missing_neural_model_never_creates_a_prediction():
    an = Script(); an.cues = cues(neural=(float("nan"), 0.0), resolution=(0.0, 0.8))
    layer = AnalysisLayer(an)
    rounds = run(layer, an, 30.0)
    cue = next(c for c in an.cues.values() if c.name == "neural")
    assert not cue.to_dict()["counted"]
    assert cue.to_dict()["suspicion"] is None
    assert rounds


def test_a_failed_round_is_not_retried_on_every_frame():
    class Broken(Script):
        def readings(self, tail_s=None):
            self.calls += 1
            raise RuntimeError("boom")
    an = Broken()
    layer = AnalysisLayer(an)
    errors, t = 0, 0.0
    while t < 14.0:
        try:
            layer.observe(Rec(t))
        except RuntimeError:
            errors += 1
        t += 0.25
    assert 1 <= errors <= 3 and layer.round == 0          # retried at the retry cadence, state untouched
