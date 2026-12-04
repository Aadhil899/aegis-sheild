"""Analysis layer: collect evidence, analyse it, publish a result, then keep re-analysing and publishing.

Raw cue readings change with every frame and, early on, rest on very little data. Publishing them directly makes the
verdict flicker, or sit on "inconclusive" without saying why. This layer sits between the analyser and anything that
shows a result (the scan progress panel, the browser extension):

1. COLLECT  No verdict is published until ``collect_s`` seconds of footage with a usable face have been seen. The
            state only reports how far collection has got. If a face never shows up, a result is still published after
            ``first_deadline_s``, and it says why there was not enough to go on.
2. PUBLISH  The cues are read once over the evidence so far, fused, and the result is published as round 1.
3. REFINE   Footage keeps arriving and a new round is analysed and published every ``interval_s`` seconds of footage.
            While the last result cannot be trusted (too little evidence, or the cues disagree) rounds come sooner
            (``retry_s``), so the result never sits on thin or conflicting evidence waiting for the next slow tick.

Every published round carries a status:

* ``settled``      enough evidence, no disagreement, and the last ``settle_rounds`` rounds agree with the result
* ``provisional``  published, but still thin or still moving: more rounds are coming
* ``needs_more``   not enough usable evidence yet; ``blocked_by`` says what is missing (face too small, turned away ...)
* ``conflicting``  usable cues point in opposite directions, or the readings swing up and back between rounds

The published band changes only after ``confirm_rounds`` consecutive rounds agree on the new band, so one noisy round
cannot flip it. The one exception is a "not enough evidence" placeholder: it is replaced at once by the first round that
has enough evidence, because the placeholder was never a real result.

The layer is deliberately thin. It does not compute cues or change how they are fused (see ``fusion.py``); it decides
*when* a reading is allowed to become a result, and how sure the interface should sound about it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .fusion import LABELS, MIN_RELIABILITY, WEIGHTS, fuse

BAND_RANK = {"clear": 0, "inconclusive": 1, "suspicious": 2, "strong": 3}
SPEAKS = MIN_RELIABILITY
CONTRIB = 0.2            # each side of a disagreement must add up to at least this much weighted evidence
OPPOSE = 0.4             # ... and at least this fraction of the other side


@dataclass
class LayerConfig:
    collect_s: float = 8.0           # seconds of footage with a usable face before the first result
    min_frames: int = 16             # and at least this many frames with a face
    first_deadline_s: float = 20.0   # publish anyway after this long, so a missing face is reported, not waited on
    interval_s: float = 6.0          # seconds of footage between rounds once a result is settled
    retry_s: float = 3.0             # seconds between rounds while the result is thin, conflicting or still moving
    max_window_s: float = 24.0       # the evidence window each round reads, at most
    min_evidence: float = 0.25       # below this the round is "not enough evidence" (same line fusion.py draws)
    settle_evidence: float = 0.45    # a result needs at least this much usable evidence to be called settled
    confirm_rounds: int = 2          # consecutive rounds that must agree on a new band before it is published
    settle_rounds: int = 2           # consecutive rounds that must agree with the result for it to be settled
    max_history: int = 300
    diag_window_s: float = 20.0      # how far back to look when explaining why evidence is thin


STATUS_TEXT = {
    "settled": "Settled: {n} consecutive published readings agree.",
    "provisional": "Preliminary: based on {g:.0f} s of usable footage. A new reading follows in a few seconds.",
    "needs_more": "Not enough usable evidence yet ({pct}% of what a result needs). Still collecting.",
    "conflicting": "The cues do not agree yet. Still collecting before this is called either way.",
}


class AnalysisLayer:
    """Feed it every frame record with ``observe``; read the current result with ``public``.

    ``analyzer`` only needs a ``readings(tail_s)`` method returning ``{cue name: CueReading}``.
    """

    def __init__(self, analyzer, cfg: LayerConfig | None = None) -> None:
        self.an = analyzer
        self.cfg = cfg or LayerConfig()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.t0: float | None = None
        self.t_last: float = 0.0
        self._prev_t: float | None = None
        self.good_s = 0.0
        self.n_good = 0
        self._recent: deque = deque()
        self.round = 0
        self.history: list[dict] = []
        self.pub_band: str | None = None
        self._pub_verdict: dict | None = None
        self._placeholder = False
        self._pending_band: str | None = None
        self._pending_n = 0
        self._agree_run = 0
        self._raw_bands: deque = deque(maxlen=3)
        self._next_t = 0.0
        self._pub_t = 0.0
        self._ev = 0.0
        self.status = "collecting"
        self.message = ""
        self.blocked_by: list[str] = []
        self.conflict_note = ""

    # ------------------------------------------------------------------ input
    def observe(self, rec) -> dict | None:
        """Note one analysed frame. Returns the newly published round when this frame completed one, else None."""
        cfg = self.cfg
        t = float(rec.t)
        if self.t0 is None:
            self.t0 = t
        dt = 0.0 if self._prev_t is None else min(max(t - self._prev_t, 0.0), 1.0)
        self._prev_t = self.t_last = t
        if rec.ok:
            self.good_s += dt
            self.n_good += 1
        self._recent.append((t, bool(rec.ok), float(getattr(rec, "face_w", 0.0)),
                             float(getattr(rec, "yaw", 0.0)), float(getattr(rec, "eye_visibility", 0.0))))
        cut = t - cfg.diag_window_s
        while self._recent and self._recent[0][0] < cut:
            self._recent.popleft()
        if t < self._next_t:                  # not due yet (also set after a failed round, so it is not retried per frame)
            return None
        if self.round == 0:
            ready = self.good_s >= cfg.collect_s and self.n_good >= cfg.min_frames
            late = t - self.t0 >= cfg.first_deadline_s
            if not (ready or late):
                return None
        return self._publish(t)

    # ------------------------------------------------------------------ one round
    def _publish(self, t: float) -> dict:
        cfg = self.cfg
        try:
            cues = self.an.readings(cfg.max_window_s)
        except Exception:
            self._next_t = t + cfg.retry_s
            raise
        raw = fuse(cues)
        ev = float(raw["evidence"])
        thin = ev < cfg.min_evidence
        self.round += 1
        self._raw_bands.append(raw["band"])
        prev_band = self.pub_band
        self._step_band(raw, thin)
        conflict = self._conflict(cues)
        self._ev, self._pub_t = ev, t

        if thin:
            status = "needs_more"
        elif conflict:
            status = "conflicting"
        elif self._agree_run >= cfg.settle_rounds and ev >= cfg.settle_evidence:
            status = "settled"
        else:
            status = "provisional"
        self.status = status
        self.blocked_by = self._diagnose() if thin else []
        self.message = STATUS_TEXT[status].format(n=self._agree_run, g=self.good_s, pct=round(100 * ev / cfg.min_evidence))
        if status == "conflicting" and self.conflict_note:
            self.message = f"{self.conflict_note} Still collecting before this is called either way."
        self._next_t = t + (cfg.interval_s if status == "settled" else cfg.retry_s)

        entry = {"round": self.round, "t": round(t, 2), "good_s": round(self.good_s, 1),
                 "window_s": round(min(cfg.max_window_s, t - (self.t0 if self.t0 is not None else t)), 1), "raw_band": raw["band"],
                 "band": self.pub_band, "status": status, "evidence": round(ev, 2), "score": raw["score"],
                 "changed": prev_band is not None and prev_band != self.pub_band}
        self.history.append(entry)
        if len(self.history) > cfg.max_history:
            del self.history[: len(self.history) - cfg.max_history]
        return entry

    def _step_band(self, raw: dict, thin: bool) -> None:
        """Update the published band with hysteresis."""
        band, cfg = raw["band"], self.cfg
        if self.pub_band is None or (self._placeholder and not thin):
            # first round, or the previous "result" was only "not enough evidence": publish what we have now
            self.pub_band, self._pub_verdict, self._placeholder = band, raw, thin
            self._agree_run, self._pending_band, self._pending_n = 1, None, 0
        elif band == self.pub_band:
            self._pub_verdict = raw
            self._agree_run += 1
            self._pending_band, self._pending_n = None, 0
        else:
            self._agree_run = 0
            if band == self._pending_band:
                self._pending_n += 1
            else:
                self._pending_band, self._pending_n = band, 1
            if self._pending_n >= cfg.confirm_rounds:
                self.pub_band, self._pub_verdict, self._placeholder = band, raw, thin
                self._agree_run = 1
                self._pending_band, self._pending_n = None, 0

    def _conflict(self, cues: dict) -> bool:
        """True when counted cues pull in opposite directions with comparable weight, or the reading has swung back and forth.

        One weak cue disagreeing with a lopsided majority (say a faint pulse against two strong fake cues) is ordinary
        noise, not a conflict: the smaller side must reach ``CONTRIB`` and at least ``OPPOSE`` of the larger side.
        """
        pos, neg = [], []
        for c in cues.values():
            if c is None:
                continue
            w = WEIGHTS.get(c.name, 0.0)
            if w <= 0 or not np.isfinite(c.reliability) or c.reliability <= SPEAKS:
                continue
            x = w * c.reliability * c.suspicion
            if x >= 0.05:
                pos.append((x, c.name))
            elif x <= -0.05:
                neg.append((x, c.name))
        self.conflict_note = ""
        up, down = sum(x for x, _ in pos), -sum(x for x, _ in neg)
        if min(up, down) >= CONTRIB and min(up, down) >= OPPOSE * max(up, down):
            a, b = max(pos)[1], min(neg)[1]
            self.conflict_note = (f"{LABELS.get(a, a)} leans synthetic while {LABELS.get(b, b).lower()} "
                                  f"looks like a live person.")
            return True
        # A swing is a reversal (up then down, or down then up) of at least two bands within three rounds. A one-way
        # step, such as a swap starting part-way through, is a change in the footage and is handled by confirmation.
        r = [BAND_RANK.get(b, 1) for b in self._raw_bands]
        if len(r) == 3:
            d1, d2 = r[1] - r[0], r[2] - r[1]
            if d1 * d2 < 0 and max(abs(d1), abs(d2)) >= 2:
                self.conflict_note = "The reading has swung up and back between rounds."
                return True
        return False

    def _diagnose(self) -> list[str]:
        """Plain-language reasons the recent footage cannot support a result."""
        rows = list(self._recent)
        if not rows:
            return ["No frames have been analysed yet."]
        ok = [r for r in rows if r[1]]
        span = max(1.0, rows[-1][0] - rows[0][0])
        why: list[str] = []
        vis = len(ok) / len(rows)
        if vis < 0.5:
            why.append(f"A face was found in only {vis * 100:.0f}% of the last {span:.0f} s.")
        if ok:
            w = float(np.median([r[2] for r in ok]))
            eye_visibility = float(np.mean([r[4] for r in ok]))
            if w < 70:
                why.append(f"The face is only about {w:.0f} px wide. The neural check needs about 70 px and the "
                           f"sharpness cue about 110 px.")
            if np.mean([abs(r[3]) > 35 for r in ok]) > 0.4:
                why.append("The person is turned away from the camera in most frames.")
            if eye_visibility < 0.5:
                why.append("The eyes are too small, turned away, or otherwise insufficiently visible for blink analysis.")
        if not why:
            why.append("The cues need more footage: blinking needs about 12 s, pulse and lip-sync 6 to 10 s.")
        return why

    # ------------------------------------------------------------------ output
    def public(self, with_history: int = 12) -> dict:
        """Everything a client needs: the published verdict (same shape as ``fuse``) plus how far to trust it."""
        cfg = self.cfg
        if self.round == 0:
            have = min(self.good_s, cfg.collect_s)
            head = f"Collecting evidence: {have:.0f} of {cfg.collect_s:.0f} s of usable face footage."
            verdict = {"band": "waiting", "headline": head, "score": 0.0,
                       "score_kind": "weighted_cue_score_not_probability", "evidence": 0.0,
                       "evidence_quality": 0.0, "reasons": [],
                       "caveats": ["No result is published until enough usable footage has been seen."]}
            return {"phase": "collecting", "status": "collecting", "settled": False, "round": 0,
                    "collected_s": round(self.good_s, 1), "needed_s": cfg.collect_s, "message": head,
                    "blocked_by": [], "pending": None, "next_in_s": None, "age_s": None,
                    "verdict": verdict, "history": []}
        v = dict(self._pub_verdict or {})
        v["band"] = self.pub_band
        v["evidence"] = round(self._ev, 2)
        v["evidence_quality"] = round(self._ev, 2)
        message = self.message
        if self.status == "settled" and self.pub_band == "inconclusive":
            message = ("Settled: evidence quality is sufficient and the inconclusive cues are stable. "
                       "This does not verify authenticity.")
        elif self.status == "settled":
            message = STATUS_TEXT["settled"].format(n=self._agree_run)
        pending = None
        if self._pending_band:
            pending = {"band": self._pending_band, "seen": self._pending_n, "need": cfg.confirm_rounds}
        return {"phase": "running", "status": self.status, "settled": self.status == "settled", "round": self.round,
                "collected_s": round(self.good_s, 1), "needed_s": cfg.collect_s, "message": message,
                "blocked_by": list(self.blocked_by), "pending": pending,
                "next_in_s": round(max(0.0, self._next_t - self.t_last), 1),
                "age_s": round(max(0.0, self.t_last - self._pub_t), 1),
                "verdict": v, "history": self.history[-with_history:] if with_history else []}

    def final(self) -> dict:
        """The last state plus every round, for a finished scan's report."""
        out = self.public(with_history=0)
        out["history"] = list(self.history)
        out["rounds"] = self.round
        return out
