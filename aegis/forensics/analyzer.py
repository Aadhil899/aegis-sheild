"""Streaming forensic analyser shared by the file scanner and the live monitor.

Frames and audio are pushed in with timestamps; ``snapshot()`` computes windowed cue readings over what has
been seen so far and fuses them (see ``fusion.py``). File scanning is simply "replay the file through the
live analyser", so both paths behave identically.

Every cue reports a *suspicion* in [-1, 1] (positive = synthetic-looking, negative = consistent with a live
person) and a *reliability* in [0, 1] (is there enough clean data for the cue to mean anything). Unreliable
cues are shown but contribute nothing.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..models import registry
from ..models.faces import (IDX_JAW, IDX_L_BROW, IDX_L_EYE, IDX_MOUTH_INNER, IDX_R_BROW, IDX_R_EYE, Face,
                            get_analyzer)
from . import signals as S
from .fusion import early_warning, CueReading, fuse
from .spatial import SpatialModel, face_masks, spatial_features

MIN_FACE_PX = 48
AUDIO_SR = 16000


# ---- geometry helpers ------------------------------------------------------------------------------
def _ear(p: np.ndarray, idx: list[int]) -> float:
    a, b, c, d, e, f = p[idx, :2]
    return float((np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * np.linalg.norm(a - d) + 1e-9))


def bbox_from_landmarks(l: np.ndarray) -> np.ndarray:
    brow = l[17:27, 1].min()
    chin = l[8, 1]
    h = chin - brow
    return np.array([l[:, 0].min() - 0.03 * (l[:, 0].max() - l[:, 0].min()), brow - 0.35 * h,
                     l[:, 0].max() + 0.03 * (l[:, 0].max() - l[:, 0].min()), chin + 0.02 * h], dtype=np.float32)


_MODEL_PTS = np.array([[0, 0, 0], [0, -330, -65], [-225, 170, -135], [225, 170, -135],
                       [-150, -150, -125], [150, -150, -125]], dtype=np.float64)


def head_pose(l: np.ndarray, w: int, h: int) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees from 6 landmarks via solvePnP. Sign: yaw>0 = subject turns toward image right."""
    pts = l[[30, 8, 45, 36, 54, 48], :2].astype(np.float64)
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(_MODEL_PTS, pts, cam, np.zeros(4), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    ang, *_ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = ang
    # RQDecomp returns angles about a frame whose pitch wraps near +-180 for a frontal face
    pitch = ((pitch + 180) % 360) - 180
    if abs(pitch) > 90:
        pitch = pitch - np.sign(pitch) * 180
    return float(-yaw), float(pitch), float(((roll + 180) % 360) - 180)


def _skin_mean(frame: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, float]:
    x1, y1, x2, y2 = box
    roi = frame[max(0, y1):y2, max(0, x1):x2]
    if roi.size == 0 or roi.shape[0] < 3 or roi.shape[1] < 3:
        return np.full(3, np.nan), 0.0
    ycc = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    m = (ycc[..., 1] > 133) & (ycc[..., 1] < 173) & (ycc[..., 2] > 77) & (ycc[..., 2] < 127)
    frac = float(m.mean())
    if m.sum() < 12:
        return np.full(3, np.nan), frac
    return roi[m].mean(axis=0)[::-1], frac                       # RGB


def roi_boxes(l: np.ndarray) -> list[tuple[int, int, int, int]]:
    w = l[:, 0].max() - l[:, 0].min()
    brow = l[17:27, 1].min()
    hgt = l[8, 1] - brow
    fore = (int(l[18, 0]), int(brow - 0.30 * hgt), int(l[25, 0]), int(brow - 0.06 * hgt))
    lc = (int(l[3, 0] + 0.02 * w), int(l[29, 1]), int(l[31, 0] - 0.03 * w), int(l[48, 1]))
    rc = (int(l[35, 0] + 0.03 * w), int(l[29, 1]), int(l[13, 0] - 0.02 * w), int(l[54, 1]))
    return [fore, lc, rc]


# ---- per-frame record ------------------------------------------------------------------------------
@dataclass
class FrameRec:
    t: float
    ok: bool = False
    bbox: np.ndarray | None = None
    hull: np.ndarray | None = None        # normalised hull polygon
    ear: float = np.nan
    eye_visibility: float = 0.0
    mouth: float = np.nan
    yaw: float = 0.0
    pitch: float = 0.0
    turn: float = 0.0                     # nose offset from the eye midpoint / eye distance; >0 = toward image right
    rois: np.ndarray | None = None        # (3, 3) RGB means
    skin_frac: float = 0.0
    spatial: dict | None = None
    neural: float | None = None
    neural_attempted: bool = False
    neural_error: str | None = None
    face_w: float = 0.0
    reuse: dict | None = None


ESCALATE_AFTER_S = 4.0     # seconds the early warning must hold before it is shown as Suspicious (preliminary)


class Analyzer:
    def __init__(self, live: bool = False, use_neural: bool = True, neural_every_s: float | None = None,
                 det_every: int = 3, max_history_s: float = 120.0, registry_check: bool = True) -> None:
        self.live = live
        self.fa = get_analyzer()
        self.frames: list[FrameRec] = []
        self.audio = np.zeros(0, dtype=np.float32)
        self.audio_t0: float | None = None
        self.det_every = det_every
        self.max_history_s = max_history_s
        self._track: np.ndarray | None = None
        self._since_det = 999
        self._misses = 0
        self.neural_model_ready = registry.is_installed("dfdc_b7") and registry._have("timm")
        self.neural_requested = use_neural
        self.use_neural = use_neural and self.neural_model_ready
        self.neural_every = neural_every_s if neural_every_s is not None else (4.0 if live else 1.0)
        self._last_neural_t = -1e9
        self.neural_error: str | None = None
        self._pool = ThreadPoolExecutor(max_workers=1) if live else None
        self._pending = None
        self.spatial_model = SpatialModel()
        self._registry = None
        self._reuse_every = 2.0
        self._last_reuse_t = -1e9
        self.registry_check = registry_check
        self.warnings: list[str] = []
        self.size = (1, 1)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ frames
    def _select(self, faces: list[Face]) -> Face | None:
        if not faces:
            return None
        if self._track is not None:
            def iou(a, b):
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                inter = ix * iy
                return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)
            best = max(faces, key=lambda f: iou(f.bbox, self._track))
            if iou(best.bbox, self._track) > 0.2:
                return best
        return max(faces, key=lambda f: f.width * f.height)

    def push_frame(self, t: float, frame: np.ndarray) -> FrameRec:
        h, w = frame.shape[:2]
        self.size = (w, h)
        rec = FrameRec(t=t)
        face = None
        if self._track is None or self._since_det >= self.det_every or self._misses:
            face = self._select(self.fa.detect(frame, thresh=0.5, max_faces=6))
            self._since_det = 0
        else:
            self._since_det += 1
            face = Face(bbox=self._track.copy(), score=1.0, kps=np.zeros((5, 2), np.float32))
        if face is None or min(face.width, face.height) < MIN_FACE_PX:
            self._misses += 1
            if self._misses > 2:
                self._track = None
            self.frames.append(rec)
            return rec
        l = self.fa.landmarks(frame, face)
        nb = bbox_from_landmarks(l)
        if self._track is not None and not self._misses and abs((nb[2] - nb[0]) / max(1, self._track[2] - self._track[0]) - 1) > 0.5:
            self._misses = 1                                       # tracking drifted: re-detect next frame
            self.frames.append(rec)
            return rec
        self._misses = 0
        self._track = nb
        rec.ok = True
        rec.bbox = nb
        rec.face_w = float(nb[2] - nb[0])
        rec.ear = 0.5 * (_ear(l, IDX_R_EYE) + _ear(l, IDX_L_EYE))
        eye_widths = [float(np.linalg.norm(l[idx[0], :2] - l[idx[3], :2])) for idx in (IDX_R_EYE, IDX_L_EYE)]
        rec.eye_visibility = float(np.clip(min(eye_widths) / 12.0, 0.0, 1.0) *
                                   np.clip(min(eye_widths) / max(max(eye_widths), 1e-6) / 0.55, 0.0, 1.0))
        inner = l[IDX_MOUTH_INNER, :2]
        rec.mouth = float(np.mean([np.linalg.norm(inner[2] - inner[6]), np.linalg.norm(inner[1] - inner[7]),
                                   np.linalg.norm(inner[3] - inner[5])]) / (rec.face_w + 1e-9))
        rec.yaw, rec.pitch, _ = head_pose(l, w, h)
        eye_r, eye_l = l[IDX_R_EYE, :2].mean(0), l[IDX_L_EYE, :2].mean(0)
        rec.turn = float((l[30, 0] - (eye_r[0] + eye_l[0]) / 2) / (np.linalg.norm(eye_l - eye_r) + 1e-9))
        boxes = roi_boxes(l)
        vals, fracs = zip(*[_skin_mean(frame, b) for b in boxes])
        rec.rois = np.stack(vals)
        rec.skin_frac = float(np.mean(fracs))
        masks = face_masks(l, frame.shape[:2])
        rec.hull = (masks["hull_pts"] / np.array([w, h], dtype=np.float32)).astype(np.float32)
        if rec.face_w >= 100:
            rec.spatial = spatial_features(frame, masks)
        # neural spot-check (background in live mode)
        neural_face = rec.face_w >= 70 and abs(rec.yaw) <= 45
        if self.use_neural and neural_face and t - self._last_neural_t >= self.neural_every:
            if self._pool is None:
                self._run_neural(frame, nb, rec)
                self._last_neural_t = t
            elif self._pending is None or self._pending[0].done():
                if self._pending is not None:
                    self._harvest()
                if self._pending is None:
                    rec.neural_attempted = True
                    self._pending = (self._pool.submit(self._predict_neural, frame.copy(), nb.copy()), rec)
                    self._last_neural_t = t
        # replay of a registered (protected) face
        if self.registry_check and t - self._last_reuse_t >= self._reuse_every and registry.is_installed("arcface"):
            self._last_reuse_t = t
            rec.reuse = self._check_reuse(frame, nb, l)
        self.frames.append(rec)
        if self.live:
            self._trim()
        return rec

    def _harvest(self) -> None:
        if self._pending and self._pending[0].done():
            fut, rec = self._pending
            try:
                values = fut.result()
                if len(values) != 1 or not np.isfinite(values[0]):
                    raise ValueError("inference returned no finite prediction")
                rec.neural = float(values[0])
            except Exception as e:
                rec.neural_error = f"{type(e).__name__}: {e}"[:200]
                self.neural_error = rec.neural_error
                self.warnings.append(f"Neural check failed: {rec.neural_error}")
            self._pending = None

    @staticmethod
    def _predict_neural(frame: np.ndarray, bbox: np.ndarray) -> list[float]:
        from ..models import dfdc
        return dfdc.fake_probability(frame, [bbox])

    def _run_neural(self, frame: np.ndarray, bbox: np.ndarray, rec: FrameRec) -> None:
        rec.neural_attempted = True
        try:
            values = self._predict_neural(frame, bbox)
            if len(values) != 1 or not np.isfinite(values[0]):
                raise ValueError("inference returned no finite prediction")
            rec.neural = float(values[0])
        except Exception as e:
            rec.neural_error = f"{type(e).__name__}: {e}"[:200]
            self.neural_error = rec.neural_error
            self.warnings.append(f"Neural check failed: {rec.neural_error}")

    def _check_reuse(self, frame: np.ndarray, bbox: np.ndarray, l: np.ndarray) -> dict | None:
        try:
            from ..provenance.registry import AssetRegistry, face_hash
            if self._registry is None:
                self._registry = AssetRegistry()
            face = Face(bbox=bbox, score=1.0, kps=np.stack([l[36:42, :2].mean(0), l[42:48, :2].mean(0), l[30, :2],
                                                              l[48, :2], l[54, :2]]).astype(np.float32))
            hits = self._registry.find_face(face_hash(frame, face), max_distance=8)
            return {"title": hits[0]["title"], "distance": hits[0]["distance"], "id": hits[0]["id"]} if hits else None
        except Exception:
            return None

    def _trim(self) -> None:
        if self.frames and self.frames[-1].t - self.frames[0].t > self.max_history_s:
            cut = self.frames[-1].t - self.max_history_s
            self.frames = [f for f in self.frames if f.t >= cut]
        if self.audio_t0 is not None and len(self.audio) > self.max_history_s * AUDIO_SR:
            drop = len(self.audio) - int(self.max_history_s * AUDIO_SR)
            self.audio = self.audio[drop:]
            self.audio_t0 += drop / AUDIO_SR

    # ------------------------------------------------------------------ audio
    def push_audio(self, t0: float, pcm16k: np.ndarray) -> None:
        with self._lock:
            if self.audio_t0 is None:
                self.audio_t0 = t0
                self.audio = pcm16k.astype(np.float32)
            else:
                expect = self.audio_t0 + len(self.audio) / AUDIO_SR
                gap = int(round((t0 - expect) * AUDIO_SR))
                if gap > 0:
                    self.audio = np.concatenate([self.audio, np.zeros(min(gap, AUDIO_SR * 5), np.float32)])
                self.audio = np.concatenate([self.audio, pcm16k.astype(np.float32)])

    # ------------------------------------------------------------------ cue readings
    def _good(self, a: float, b: float) -> list[FrameRec]:
        return [f for f in self.frames if f.ok and a <= f.t <= b]

    def _fs(self, recs: list[FrameRec]) -> float:
        if len(recs) < 3:
            return 0.0
        return (len(recs) - 1) / max(1e-6, recs[-1].t - recs[0].t)

    def cue_rppg(self, a: float, b: float) -> CueReading:
        recs = self._good(a, b)
        r = CueReading("pulse", 0.0, 0.0, "Not enough steady, well-lit face data for a pulse estimate.")
        if len(recs) < 20 or b - a < 6:
            return r
        fs = self._fs(recs)
        yaw_ok = np.mean([abs(f.yaw) < 35 for f in recs])
        skin_ok = np.mean([f.skin_frac > 0.35 and np.isfinite(f.rois).all() for f in recs])
        cx = np.array([[(f.bbox[0] + f.bbox[2]) / 2, (f.bbox[1] + f.bbox[3]) / 2] for f in recs])
        motion = float(np.mean(np.std(cx, axis=0)) / np.mean([f.face_w for f in recs]))
        size_ok = np.mean([f.face_w for f in recs]) >= 80
        good = [f for f in recs if np.isfinite(f.rois).all()]
        if fs < 6 or len(good) < 20:
            r.note = "Frame rate or skin visibility too low for a pulse estimate."
            return r
        est = S.rppg_estimate(np.array([f.t for f in good]), np.stack([f.rois for f in good]), fs=min(10.0, fs))
        if not est["ok"]:
            return r
        rel = float(np.clip(1.0 - motion / 0.12, 0, 1) * yaw_ok * skin_ok * (1.0 if size_ok else 0.4))
        snr, agree = est["snr_db"], est["agree"]
        r.value = {"bpm": round(est["bpm"], 1), "snr_db": round(snr, 1), "agree": round(agree, 2),
                   "roi_bpm": est["roi_bpm"], "motion": round(motion, 3)}
        r.reliability = rel
        if snr >= 3 and agree >= 0.66:
            r.suspicion = -0.6
            r.note = f"A steady {est['bpm']:.0f} bpm skin-colour pulse is present in all regions."
        elif snr < 0:
            r.suspicion = 0.15
            r.note = "No clear pulse found. Noisy or compressed video hides it even on real faces, so this is weak."
        else:
            r.note = "A faint periodic signal is present but too weak to count either way."
        return r

    def cue_blink(self, a: float, b: float) -> CueReading:
        recs = self._good(a, b)
        r = CueReading("blink", 0.0, 0.0, "Needs at least 12 s with visible eyes and adequate frame sampling.")
        if b - a < 12 or len(recs) < 30:
            r.value = {"frames": len(recs), "window_s": round(max(0.0, b - a), 1)}
            return r
        fs = self._fs(recs)
        ears = np.array([f.ear for f in recs])
        if not np.isfinite(ears).all():
            r.note = "Eye landmarks were unavailable in some frames; blinking was excluded."
            return r
        res = S.blinks(np.array([f.t for f in recs]), ears)
        if not res["ok"]:
            r.value = {"frames": len(recs), "fps": round(fs, 1),
                       "coverage": round(float(res.get("coverage", 0.0)), 2)}
            if res.get("reason") == "sampling_rate_low":
                r.note = "Frame sampling is too sparse to reliably observe short blinks."
            elif res.get("reason") == "invalid_timestamps":
                r.note = "Frame timestamps are not increasing; blinking was excluded."
            else:
                r.note = "Eye visibility or sampling is insufficient; blinking was excluded."
            return r
        frontal = float(np.mean([abs(f.yaw) < 40 for f in recs]))
        eye_visibility = float(np.mean([f.eye_visibility for f in recs]))
        sampling = float(np.clip((res["sample_rate_hz"] - 4.0) / 4.0, 0.0, 1.0))
        r.value = {"count": res["count"], "rate_per_min": round(res["rate_per_min"], 1), "fps": round(fs, 1),
                   "sample_rate_hz": round(res["sample_rate_hz"], 1), "sample_coverage": round(res["coverage"], 2),
                   "eye_visibility": round(eye_visibility, 2)}
        r.reliability = float(sampling * res["coverage"] * frontal * eye_visibility *
                              (0.4 <= res["open_level"] / 0.3 <= 1.6))
        rate = res["rate_per_min"]
        if res["count"] == 0:
            r.suspicion = 0.0
            r.note = "No blink was observed. Absence of a detected blink is not evidence of manipulation."
        elif rate > 50:
            r.suspicion, r.note = 0.3, f"Unusually frequent blinking ({rate:.0f}/min)."
        elif 6 <= rate <= 40:
            r.suspicion, r.note = -0.3, f"Natural blink rate ({rate:.0f}/min)."
        else:
            r.note = f"Blink rate {rate:.0f}/min is outside the typical range but not conclusive."
        return r

    def _audio_slice(self, a: float, b: float) -> tuple[np.ndarray, float]:
        if self.audio_t0 is None or len(self.audio) < AUDIO_SR:
            return np.zeros(0), 0.0
        i0 = max(0, int((a - self.audio_t0) * AUDIO_SR)); i1 = min(len(self.audio), int((b - self.audio_t0) * AUDIO_SR))
        return self.audio[i0:i1], self.audio_t0 + i0 / AUDIO_SR

    def _audio_env(self, a: float, b: float, fs: float = 50.0) -> tuple[np.ndarray, np.ndarray]:
        x, t0 = self._audio_slice(a, b)
        if len(x) < AUDIO_SR:
            return np.zeros(0), np.zeros(0)
        hop = AUDIO_SR // int(fs)
        n = len(x) // hop
        if n < 10:
            return np.zeros(0), np.zeros(0)
        env = np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
        return t0 + hop * (np.arange(n) + 0.5) / AUDIO_SR, np.log(env + 1e-5)

    def cue_lipsync(self, a: float, b: float) -> CueReading:
        r = CueReading("lipsync", 0.0, 0.0,
                       "Needs at least 6 s of voice-like audio activity with the speaker's mouth visible.")
        recs = self._good(a, b)
        ta, env = self._audio_env(a, b)
        if len(recs) < 20 or len(ta) == 0 or b - a < 6:
            r.value = {"video_frames": len(recs), "audio_frames": len(ta)}
            return r
        mouth = np.array([f.mouth for f in recs])
        if not np.isfinite(mouth).all():
            r.note = "Mouth landmarks are unavailable; lip-sync was excluded."
            return r
        audio, _ = self._audio_slice(a, b)
        activity = S.speech_activity(audio, AUDIO_SR, fs=50.0)
        r.value = {"video_frames": len(recs), "audio_frames": len(ta),
                   "voice_activity_s": round(activity["active_s"], 2),
                   "voice_activity_fraction": round(activity["active_fraction"], 2),
                   "max_sync_offset_ms": 750}
        if activity["active_s"] < 2.0:
            r.note = "Insufficient voice-like speech activity; silence and strongly tonal audio were excluded."
            return r
        res = S.av_correlation(np.array([f.t for f in recs]), mouth, ta, env, activity=activity["active"])
        if not res["ok"]:
            r.note = "Insufficient aligned speech activity or overlap; lip-sync was excluded."
            return r
        moving = float(np.std(mouth) / (np.mean(mouth) + 1e-6)) > 0.25
        r.value.update({"corr": round(res["corr"], 2), "lag_ms": round(res["lag_s"] * 1000),
                        "z": round(res["z"], 1), "voice_activity_s": round(res["speech_s"], 2)})
        active_fraction = activity["active_fraction"]
        speech_coverage = float(np.clip(active_fraction / 0.35, 0.0, 1.0))
        r.reliability = float(speech_coverage * (1.0 if moving else 0.3) *
                              (1.0 if len(self._faces_in(a, b)) <= 1 else 0.5))
        if res["z"] >= 4 and res["corr"] >= 0.3:
            r.suspicion, r.note = -0.5, "Mouth movement follows the detected voice-like audio activity."
        elif res["z"] < 1.5:
            r.suspicion, r.note = 0.4, "Mouth movement does not follow the detected audio activity. Music, dubbing, interruptions, or an off-screen speaker can also cause this."
        else:
            r.note = "Weak match between mouth motion and voice-like audio; not conclusive."
        return r

    def _faces_in(self, a: float, b: float) -> list[FrameRec]:
        return self._good(a, b)

    def cue_spatial(self, a: float, b: float) -> CueReading:
        """Face softer than its surroundings. A 128 px swap pasted into a larger face is softer; at 70-100 px faces the
        measured effect vanished, so this cue only speaks for faces >= ~110 px wide (full reliability at 160 px)."""
        recs = [f for f in self._good(a, b) if f.spatial is not None]
        r = CueReading("resolution", 0.0, 0.0, "Needs a face at least 110 px wide; swapped faces only look soft against a sharper scene.")
        if len(recs) < 3:
            return r
        vals = np.array([self.spatial_model.score(f.spatial) for f in recs])
        r.value = {"softer_than_scene": round(float(np.exp(np.median([f.spatial["softness"] for f in recs]))), 2),
                   "rim_softness": round(float(np.median([f.spatial["band_ratio"] for f in recs])), 2),
                   "face_px": round(float(np.mean([f.face_w for f in recs])), 0), "frames": len(recs)}
        r.suspicion = float(np.clip(np.median(vals), -1, 1))
        size = float(np.clip((np.mean([f.face_w for f in recs]) - 110.0) / 50.0, 0.0, 1.0))
        r.reliability = 0.7 * size * float(np.clip(len(recs) / 6, 0, 1))
        r.note = ("The face is much softer than its surroundings and has a soft rim, as a low-resolution swap pasted into a sharper frame would. Preliminary cue."
                  if r.suspicion > 0.25 else
                  "Face and surroundings have matching sharpness." if r.suspicion < -0.25 else "No clear sharpness mismatch between face and surroundings.")
        return r

    def cue_neural(self, a: float, b: float) -> CueReading:
        self._harvest()
        window = [f for f in self.frames if a <= f.t <= b]
        eligible = [f for f in window if f.ok and f.face_w >= 70 and abs(f.yaw) <= 45]
        attempted = [f for f in window if f.neural_attempted]
        ps = [f.neural for f in window if f.neural is not None]
        failed = [f for f in attempted if f.neural_error is not None]
        value = {"checks": len(ps), "analysed_frames": len(ps), "attempted_frames": len(attempted),
                 "failed_frames": len(failed), "eligible_frames": len(eligible),
                 "sampling_interval_s": round(self.neural_every, 2)}
        r = CueReading("neural", 0.0, 0.0, "Neural check unavailable; no prediction was used.", value)
        if ps:
            p = float(np.median(ps))
            r.value["fake_probability"] = round(p, 3)
            r.suspicion = float(np.clip((p - 0.5) * 2.0, -1, 1))
            success = len(ps) / max(1, len(attempted) if attempted else len(ps))
            r.reliability = float(np.clip(len(ps) / 3, 0.0, 1.0) * success)
            suffix = f"; {len(failed)} sampled frame(s) failed" if failed else ""
            r.note = f"DFDC-trained classifier median P(fake) = {p:.2f} over {len(ps)} analysed frame(s){suffix}."
            return r
        if not self.neural_model_ready:
            r.note = "DFDC model or timm runtime is missing; no neural prediction was made."
            return r
        if not self.neural_requested:
            r.note = "Neural check was disabled for this scan; no prediction was made."
            return r
        if not self.use_neural:
            r.note = "Neural check is unavailable; no prediction was made."
            return r
        if not eligible:
            r.note = "No sufficiently large, near-frontal face frames were available for the neural check."
            return r
        if failed:
            r.note = f"Inference failed on {len(failed)} sampled frame(s); no neural prediction was used."
        else:
            r.note = "No neural spot-check result is available yet; no prediction was used."
        return r

    def readings(self, tail_s: float | None = None) -> dict[str, CueReading]:
        """One reading per cue over the most recent footage (each cue keeps its own window, capped at ``tail_s``).

        This is what the analysis layer asks for each round. It is cheap: the neural cue only summarises the spot
        checks already made while frames were pushed, it does not run the model again.
        """
        self._harvest()
        a0, b0 = self._span()
        if tail_s is not None:
            a0 = max(a0, b0 - tail_s)
        return {"pulse": self.cue_rppg(max(a0, b0 - 10), b0), "blink": self.cue_blink(max(a0, b0 - 20), b0),
                "lipsync": self.cue_lipsync(max(a0, b0 - 10), b0), "resolution": self.cue_spatial(max(a0, b0 - 6), b0),
                "neural": self.cue_neural(max(a0, b0 - 20), b0)}

    # ------------------------------------------------------------------ report
    def _span(self) -> tuple[float, float]:
        if not self.frames:
            return 0.0, 0.0
        return self.frames[0].t, self.frames[-1].t

    def snapshot(self, timeline: bool = True, tail_s: float | None = None) -> dict:
        self._harvest()
        a0, b0 = self._span()
        if tail_s is not None:
            a0 = max(a0, b0 - tail_s)
        dur = b0 - a0
        if self.live:
            agg = self.readings(tail_s)
            series = None
        else:
            # whole-file aggregate over sliding windows
            agg, series = self._windowed(a0, b0)
        verdict = fuse(agg)
        out = {
            "duration": round(dur, 2), "frames": len(self.frames),
            "face_visible_pct": round(100 * float(np.mean([f.ok for f in self.frames])) if self.frames else 0.0, 1),
            "verdict": verdict, "cues": [c.to_dict() for c in agg.values() if c is not None],
            "warnings": list(self.warnings),
        }
        reuse = [f.reuse for f in self.frames if f.reuse]
        if reuse:
            out["reuse"] = {"title": reuse[0]["title"], "distance": reuse[0]["distance"], "frames": len(reuse)}
        if series is not None and timeline:
            out["timeline"] = series
            out["flagged"] = self._flag(series)
            if out["flagged"] and verdict["band"] in ("inconclusive", "clear"):
                spans = ", ".join(f"{int(s['start'] // 60)}:{int(s['start'] % 60):02d} to {int((s['end'] + 1) // 60)}:{int((s['end'] + 1) % 60):02d}" for s in out["flagged"][:4])
                verdict["band"] = "inconclusive"
                verdict["headline"] = f"No overall call, but {len(out['flagged'])} stretch{'es' if len(out['flagged']) > 1 else ''} show suspicious cues ({spans})."
        if self.live:
            e = early_warning(agg)
            if e["active"]:
                self._early_t0 = b0 if getattr(self, "_early_t0", None) is None else self._early_t0
                self._early_seen = b0
            elif getattr(self, "_early_t0", None) is not None and b0 - getattr(self, "_early_seen", b0) > 1.5:
                self._early_t0 = None                      # quiet for 1.5 s: start counting again
            held = (b0 - self._early_t0) if (e["active"] and self._early_t0 is not None) else 0.0
            e["held_s"] = round(held, 1)
            e["escalated"] = bool(e["active"] and held >= ESCALATE_AFTER_S)     # sustained, so show it as Suspicious (preliminary)
            if e["escalated"]:
                e["text"] = f"Suspicious (preliminary): the face has stayed much softer than the scene for {held:.0f} s. Evidence is still thin, so verify another way."
            out["early"] = e
        out["faces"] = self._faces_track()
        return out

    def _windowed(self, a0: float, b0: float) -> tuple[dict, dict]:
        """Per-second cue readings (for the timeline) and their reliability-weighted aggregate."""
        steps = np.arange(np.ceil(a0 + 1), b0 + 1e-6, 1.0)
        if len(steps) == 0:
            steps = np.array([b0])
        fns = {"pulse": (self.cue_rppg, 10.0), "blink": (self.cue_blink, 16.0), "lipsync": (self.cue_lipsync, 10.0),
               "resolution": (self.cue_spatial, 4.0), "neural": (self.cue_neural, 4.0)}
        rows: dict[str, list[CueReading]] = {k: [] for k in fns}
        for tau in steps:
            for k, (fn, win) in fns.items():
                rows[k].append(fn(max(a0, tau - win), tau))
        series = {"t": [round(float(t), 2) for t in steps], "suspicion": {}, "reliability": {}}
        agg: dict[str, CueReading] = {}
        for k, lst in rows.items():
            sus = np.array([c.suspicion for c in lst]); rel = np.array([c.reliability for c in lst])
            series["suspicion"][k] = [round(float(v), 3) for v in sus]
            series["reliability"][k] = [round(float(v), 3) for v in rel]
            if rel.sum() > 0:
                best = lst[int(np.argmax(rel))]
                m = CueReading(k, float((sus * rel).sum() / rel.sum()), float(np.clip(rel.mean() * 1.0, 0, 1)), best.note, best.value)
                if np.sign(best.suspicion) != np.sign(m.suspicion) and abs(m.suspicion) > 0.1:
                    m.note = "Readings change across the clip; see the timeline."
                elif abs(m.suspicion) < 0.1:
                    m.note = "Nothing consistent either way."
                else:
                    m.note = best.note
            else:
                m = lst[-1]
            agg[k] = m
        # per-second fused suspicion for the timeline
        fused = []
        for i in range(len(steps)):
            fused.append(fuse({k: rows[k][i] for k in rows}, quick=True))
        series["fused"] = [round(float(v), 3) for v in fused]
        return agg, series

    def _flag(self, series: dict, thr: float = 0.25, min_len: int = 2) -> list[dict]:
        t, f = np.array(series["t"]), np.array(series["fused"])
        out, i = [], 0
        while i < len(f):
            if f[i] >= thr:
                j = i
                while j + 1 < len(f) and f[j + 1] >= thr:
                    j += 1
                if j - i + 1 >= min_len:
                    contrib = {k: float(np.mean(np.array(series["suspicion"][k][i:j + 1]) * np.array(series["reliability"][k][i:j + 1])))
                               for k in series["suspicion"]}
                    top = [k for k, v in sorted(contrib.items(), key=lambda kv: -kv[1]) if v > 0.05][:3]
                    out.append({"start": float(t[i]), "end": float(t[j]), "peak": round(float(f[i:j + 1].max()), 2), "cues": top})
                i = j + 1
            else:
                i += 1
        return out

    def _faces_track(self, every_s: float = 0.5) -> list[dict]:
        out, last = [], -1e9
        for f in self.frames:
            if not f.ok or f.t - last < every_s:
                continue
            last = f.t
            sp = self.spatial_model.score(f.spatial) if f.spatial else None
            W, H = self.size
            out.append({"t": round(f.t, 2), "box": [round(float(f.bbox[0] / W), 4), round(float(f.bbox[1] / H), 4), round(float(f.bbox[2] / W), 4), round(float(f.bbox[3] / H), 4)],
                        "hull": [[round(float(x), 4), round(float(y), 4)] for x, y in f.hull] if f.hull is not None else None,
                        "local": None if sp is None else round(float(sp), 2), "yaw": round(f.yaw, 1)})
        return out
