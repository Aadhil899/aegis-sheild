"""Evidence fusion: a transparent weighted sum in log-odds units, gated by each cue's reliability.

No cue is allowed to speak without clean data (reliability 0 contributes nothing), no result is ever
"authentic" (only "no synthetic cues found"), and the verdict states how much usable evidence stood behind it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Log-odds weight at full suspicion and full reliability. Informed by the measured separability of each cue
# (see docs/EVALUATION.md); "strong" needs two independent cues; the pulse cue stays small because it fails on compressed or moving video.
WEIGHTS = {"neural": 1.2, "resolution": 0.8, "lipsync": 0.6, "blink": 0.6, "pulse": 0.5}

LABELS = {
    "pulse": "Skin-colour pulse", "blink": "Blinking", "lipsync": "Lip-sync", "resolution": "Face vs. scene detail",
    "neural": "Neural face check",
}
MIN_RELIABILITY = 0.15


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


@dataclass
class CueReading:
    name: str
    suspicion: float = 0.0          # -1 (consistent with a live person) .. +1 (synthetic-looking)
    reliability: float = 0.0        # 0 (no usable data) .. 1
    note: str = ""
    value: dict | float | None = None

    def to_dict(self) -> dict:
        w = WEIGHTS.get(self.name, 0.0)
        usable = (np.isfinite(self.reliability) and np.isfinite(self.suspicion) and
                  self.reliability > MIN_RELIABILITY and w > 0)
        if w <= 0:
            excluded = "No fusion weight is defined for this cue."
        elif not np.isfinite(self.reliability):
            excluded = "Reliability is unavailable."
        elif not np.isfinite(self.suspicion):
            excluded = "Suspicion reading is unavailable."
        elif self.reliability <= MIN_RELIABILITY:
            excluded = f"Reliability is at or below the {MIN_RELIABILITY:.0%} fusion threshold."
        else:
            excluded = None
        suspicion = round(float(self.suspicion), 3) if np.isfinite(self.suspicion) else None
        reliability = round(float(self.reliability), 3) if np.isfinite(self.reliability) else None
        return {"name": self.name, "label": LABELS.get(self.name, self.name),
                "suspicion": suspicion, "reliability": reliability,
                "weight": w, "counted": bool(usable), "exclusion_reason": excluded,
                "contribution": round(float(w * self.reliability * self.suspicion), 3) if usable else 0.0,
                "note": self.note, "value": _json_safe(self.value)}


def _score(cues: dict) -> tuple[float, float]:
    total_w = sum(w for w in WEIGHTS.values())
    s = ev = 0.0
    for k, c in cues.items():
        if (c is None or not np.isfinite(c.reliability) or not np.isfinite(c.suspicion) or
                c.reliability <= MIN_RELIABILITY):
            continue
        w = WEIGHTS.get(k, 0.0)
        s += w * c.reliability * c.suspicion
        ev += w * c.reliability
    return s, ev / total_w


def fuse(cues: dict, quick: bool = False):
    """quick=True -> a single number in [-1, 1] for the timeline. Otherwise the verdict dictionary."""
    s, evidence = _score(cues)
    if quick:
        return float(np.tanh(s / 2.0))
    if evidence < 0.25:
        band, headline = "inconclusive", "Not enough clean evidence to say either way."
    elif s >= 1.6 and sum(1 for c in cues.values() if c is not None and np.isfinite(c.suspicion) and
                          np.isfinite(c.reliability) and c.reliability > MIN_RELIABILITY and
                          WEIGHTS.get(c.name, 0) * c.reliability * c.suspicion >= 0.2) >= 2:
        band, headline = "strong", "Several independent cues point to synthetic or manipulated media."
    elif s >= 0.6:
        band, headline = "suspicious", "Some cues are consistent with synthetic or manipulated media."
    elif s <= -0.6 and evidence >= 0.5:
        band, headline = "clear", "No synthetic cues found."
    else:
        band, headline = "inconclusive", "The cues do not agree strongly enough to call it either way."

    items = [c for c in cues.values() if c is not None]
    counted = [c for c in items if WEIGHTS.get(c.name, 0) > 0 and np.isfinite(c.suspicion) and np.isfinite(c.reliability) and
               c.reliability > MIN_RELIABILITY]
    top = sorted(counted, key=lambda c: -abs(WEIGHTS[c.name] * c.reliability * c.suspicion))
    reasons = [f"{LABELS.get(c.name, c.name)}: {c.note}" for c in top[:3] if abs(c.suspicion) > 0.2]
    caveats = ["A clean result never proves a video is authentic. Verify through a second channel before acting on anything high-stakes."]
    if evidence < 0.5:
        caveats.append("Evidence quality is low: face too small, too short, too compressed, or turned away.")
    dead = [LABELS[c.name] for c in items if WEIGHTS.get(c.name, 0) > 0 and
            (not np.isfinite(c.reliability) or c.reliability <= MIN_RELIABILITY)]
    if dead:
        caveats.append("Not usable here: " + ", ".join(dead) + ".")
    return {"band": band, "headline": headline, "score": round(float(s), 2),
            "score_kind": "weighted_cue_score_not_probability", "evidence": round(float(evidence), 2),
            "evidence_quality": round(float(evidence), 2), "reasons": reasons, "caveats": caveats}


def early_warning(cues: dict) -> dict:
    """A quick, clearly labelled heads-up from the first clean readings, before a full verdict is possible.

    It uses only the two cues that speak within a few seconds. Sharpness can raise it alone (on the one clip
    pair measured it separated swapped from real faces at 140 px and wider); the neural check, which also
    scored real large faces high, needs sharpness to agree. It is never a verdict and never changes the band.
    """
    def part(name):
        c = cues.get(name)
        return 0.0 if c is None or c.reliability <= MIN_RELIABILITY else WEIGHTS[name] * c.reliability * c.suspicion
    r, n = part("resolution"), part("neural")
    if r >= 0.3 or (n >= 0.5 and r >= 0.1):
        what = "the face looks softer than the scene around it" if r >= 0.3 else "the neural check leans fake"
        if r >= 0.3 and n >= 0.3:
            what += ", and the neural check leans fake too"
        return {"active": True, "text": f"Early warning: {what}. Evidence is still thin, so keep watching.", "basis": round(r + n, 2)}
    return {"active": False, "text": "", "basis": round(r + n, 2)}
