"""Random-challenge liveness: ask the other person to do something unpredictable and check the video follows.

This raises the cost of a *replayed* or badly driven fake; it does not prove a person is real. Real-time
swappers can follow head turns, blinks and an open mouth, so a completed challenge is reported as "completed",
never as proof. Turns to a wide profile are included because swappers trained on frontal faces degrade there.

Directions are in the *viewer's* terms of the person on screen: "turn to your left" means the person's own left,
which appears on the image-right side of an unmirrored frame (``turn`` > 0).
"""

from __future__ import annotations

import secrets
import time

import numpy as np

from . import signals as S

ACTIONS = {
    "turn_left": "Turn your head to your left, as far as is comfortable",
    "turn_right": "Turn your head to your right, as far as is comfortable",
    "blink_twice": "Close your eyes for a moment, twice",
    "open_mouth": "Open your mouth wide, then close it",
    "look_up": "Tilt your head up, then look back at the camera",
}


class Challenge:
    def __init__(self, n_steps: int = 3, step_timeout: float = 6.0, rng: secrets.SystemRandom | None = None) -> None:
        r = rng or secrets.SystemRandom()
        pool = list(ACTIONS)
        r.shuffle(pool)
        self.steps = pool[:n_steps]
        self.nonce = secrets.token_hex(4)
        self.timeout = step_timeout
        self.idx = 0
        self.step_started: float | None = None
        self.results: list[dict] = []
        self.done = False

    def prompt(self) -> dict:
        if self.done:
            return {"nonce": self.nonce, "done": True, "results": self.results}
        a = self.steps[self.idx]
        return {"nonce": self.nonce, "done": False, "step": self.idx + 1, "of": len(self.steps), "action": a,
                "text": ACTIONS[a], "results": self.results,
                "remaining": None if self.step_started is None else max(0.0, self.timeout - (time.time() - self.step_started))}

    # recs: Analyzer.frames (FrameRec list). Uses recs with t >= step start; baseline from earlier frames.
    def update(self, recs: list, now_t: float) -> dict:
        if self.done:
            return self.prompt()
        if self.step_started is None:
            self.step_started = time.time()
            self._t0 = now_t
            return self.prompt()
        action = self.steps[self.idx]
        base = [f for f in recs if f.ok and f.t < self._t0][-30:]
        cur = [f for f in recs if f.ok and f.t >= self._t0]
        passed = self._check(action, base, cur)
        timed_out = time.time() - self.step_started > self.timeout
        if passed or timed_out:
            self.results.append({"action": action, "passed": bool(passed)})
            self.idx += 1
            if self.idx >= len(self.steps):
                self.done = True
            else:
                self.step_started = time.time()
                self._t0 = now_t
        return self.prompt()

    @staticmethod
    def _check(action: str, base: list, cur: list) -> bool:
        if len(cur) < 3:
            return False
        if action in ("turn_left", "turn_right"):
            b = float(np.median([f.turn for f in base])) if base else 0.0
            d = np.array([f.turn for f in cur]) - b
            return bool(d.max() >= 0.22) if action == "turn_left" else bool(d.min() <= -0.22)
        if action == "look_up":
            b = float(np.median([f.pitch for f in base])) if base else 0.0
            d = np.array([f.pitch for f in cur]) - b
            return bool(np.abs(d).max() >= 14.0)
        if action == "open_mouth":
            b = float(np.median([f.mouth for f in base])) if base else 0.02
            m = np.array([f.mouth for f in cur])
            return bool(m.max() >= max(0.08, b + 0.06))
        if action == "blink_twice":
            history = [f for f in base + cur if np.isfinite(f.ear) and
                       getattr(f, "eye_visibility", 0.0) >= 0.5 and abs(getattr(f, "yaw", 0.0)) < 40]
            if len(history) < 8:
                return False
            result = S.blinks(np.array([f.t for f in history]), np.array([f.ear for f in history]))
            if not result["ok"] or result["coverage"] < 0.8:
                return False
            current_start = cur[0].t
            return sum(start >= current_start for start, _ in result["events"]) >= 2
        return False
