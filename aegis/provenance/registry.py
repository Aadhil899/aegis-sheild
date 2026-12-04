"""Local registry of the media you protected: exact hash + perceptual face hash (soft binding).

Content Credentials live inside the file, so re-encoding or a screenshot strips them. The registry is the
fallback: it recognises *your* registered photo again by content, so a replayed or re-uploaded copy can be
linked back to the signed original. It recognises reuse of a registered file; it cannot recognise a face
that a generator re-synthesised.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .. import config
from ..models.faces import Face, norm_crop

_lock = threading.Lock()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def phash64(gray: np.ndarray) -> int:
    """64-bit DCT perceptual hash of a grayscale image."""
    g = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    med = np.median(d[1:])
    bits = (d > med).astype(np.uint8)
    return int("".join(map(str, bits)), 2)


def face_hash(img_bgr: np.ndarray, face: Face) -> int:
    crop, _ = norm_crop(img_bgr, face.kps, 112)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return phash64(gray)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class AssetRegistry:
    def __init__(self, path: Path | None = None) -> None:
        config.ensure_dirs()
        self.path = path or (config.DATA_DIR / "registry.db")
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS assets (
                id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, sha256 TEXT, face_hash TEXT,
                title TEXT, creator TEXT, created REAL, meta TEXT)""")
            c.execute("CREATE INDEX IF NOT EXISTS i_sha ON assets(sha256)")
            c.execute("""CREATE TABLE IF NOT EXISTS fingerprint_records (
                registration_id TEXT PRIMARY KEY, kind TEXT, sha256 TEXT, title TEXT, creator TEXT,
                created REAL, original_name TEXT, meta TEXT)""")
            c.execute("CREATE INDEX IF NOT EXISTS i_fingerprint_sha ON fingerprint_records(sha256)")
            c.execute("""CREATE TABLE IF NOT EXISTS fingerprint_frames (
                registration_id TEXT, timestamp REAL, perceptual_hash TEXT,
                PRIMARY KEY(registration_id, timestamp),
                FOREIGN KEY(registration_id) REFERENCES fingerprint_records(registration_id) ON DELETE CASCADE)""")
            c.execute("""CREATE TABLE IF NOT EXISTS evidence_records (
                evidence_id TEXT PRIMARY KEY, original_name TEXT, media_type TEXT, mime_type TEXT,
                file_size INTEGER, sha256 TEXT, created REAL, status TEXT, meta TEXT)""")
            c.execute("CREATE INDEX IF NOT EXISTS i_evidence_sha ON evidence_records(sha256)")
            c.execute("CREATE INDEX IF NOT EXISTS i_evidence_created ON evidence_records(created)")
            c.execute("""CREATE TABLE IF NOT EXISTS evidence_events (
                event_id TEXT PRIMARY KEY, evidence_id TEXT, event_type TEXT, timestamp REAL,
                actor TEXT, description TEXT, previous_hash TEXT, current_hash TEXT,
                FOREIGN KEY(evidence_id) REFERENCES evidence_records(evidence_id))""")
            c.execute("CREATE INDEX IF NOT EXISTS i_evidence_event_id ON evidence_events(evidence_id,timestamp)")

    def _conn(self):
        return sqlite3.connect(self.path, timeout=10)

    def add(self, kind: str, sha256: str, title: str, creator: str, face_hash_value: int | None = None,
            meta: dict | None = None) -> int:
        with _lock, self._conn() as c:
            cur = c.execute("INSERT INTO assets(kind,sha256,face_hash,title,creator,created,meta) VALUES (?,?,?,?,?,?,?)",
                            (kind, sha256, None if face_hash_value is None else f"{face_hash_value:016x}",
                             title, creator, time.time(), json.dumps(meta or {})))
            return int(cur.lastrowid)

    def _row(self, r) -> dict:
        return {"id": r[0], "kind": r[1], "sha256": r[2], "title": r[4], "creator": r[5],
                "created": r[6], "meta": json.loads(r[7] or "{}")}

    def find_exact(self, sha256: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM assets WHERE sha256=? ORDER BY id DESC LIMIT 1", (sha256,)).fetchone()
        return self._row(r) if r else None

    def find_face(self, h: int, max_distance: int = 10) -> list[dict]:
        out = []
        with self._conn() as c:
            for r in c.execute("SELECT * FROM assets WHERE face_hash IS NOT NULL"):
                d = hamming(h, int(r[3], 16))
                if d <= max_distance:
                    out.append({**self._row(r), "distance": d})
        return sorted(out, key=lambda x: x["distance"])

    def list(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            return [self._row(r) for r in c.execute("SELECT * FROM assets ORDER BY id DESC LIMIT ?", (limit,))]

    def face_hashes(self) -> list[tuple[dict, int]]:
        with self._conn() as c:
            return [(self._row(r), int(r[3], 16)) for r in c.execute("SELECT * FROM assets WHERE face_hash IS NOT NULL")]

    # ---------------------------------------------------------------- forensic fingerprints
    def register_fingerprint(self, registration_id: str, kind: str, sha256: str, title: str,
                             creator: str, original_name: str, meta: dict,
                             frame_hashes: list[tuple[float, int]] | None = None) -> dict:
        """Insert or return an exact-SHA duplicate from the existing local registry."""
        with _lock, self._conn() as c:
            existing = c.execute(
                "SELECT registration_id,kind,sha256,title,creator,created,original_name,meta "
                "FROM fingerprint_records WHERE sha256=? ORDER BY created DESC LIMIT 1",
                (sha256,)).fetchone()
            if existing:
                return {**self._fingerprint_row(existing), "duplicate": True}
            c.execute("""INSERT INTO fingerprint_records
                (registration_id,kind,sha256,title,creator,created,original_name,meta)
                VALUES (?,?,?,?,?,?,?,?)""",
                (registration_id, kind, sha256, title, creator, time.time(), original_name,
                 json.dumps(meta or {})))
            c.executemany(
                "INSERT OR REPLACE INTO fingerprint_frames(registration_id,timestamp,perceptual_hash) VALUES (?,?,?)",
                [(registration_id, float(t), f"{h:016x}") for t, h in (frame_hashes or [])])
            r = c.execute(
                "SELECT registration_id,kind,sha256,title,creator,created,original_name,meta "
                "FROM fingerprint_records WHERE registration_id=?", (registration_id,)).fetchone()
        return {**self._fingerprint_row(r), "duplicate": False}

    def _fingerprint_row(self, r) -> dict:
        meta = json.loads(r[7] or "{}")
        return {"registration_id": r[0], "kind": r[1], "sha256": r[2], "title": r[3],
                "creator": r[4], "created": r[5], "original_name": r[6],
                "meta": meta}

    def fingerprint_record(self, registration_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute(
                "SELECT registration_id,kind,sha256,title,creator,created,original_name,meta "
                "FROM fingerprint_records WHERE registration_id=?", (registration_id,)).fetchone()
            if not r:
                return None
            frames = c.execute(
                "SELECT timestamp,perceptual_hash FROM fingerprint_frames "
                "WHERE registration_id=? ORDER BY timestamp", (registration_id,)).fetchall()
        out = self._fingerprint_row(r)
        out["frames"] = [{"timestamp": float(t), "perceptual_hash": h} for t, h in frames]
        return out

    def fingerprint_records(self, limit: int = 100) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT registration_id,kind,sha256,title,creator,created,original_name,meta "
                "FROM fingerprint_records ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [self._fingerprint_row(r) for r in rows]

    def delete_fingerprint(self, registration_id: str) -> bool:
        with _lock, self._conn() as c:
            r = c.execute(
                "SELECT registration_id FROM fingerprint_records WHERE registration_id=?",
                (registration_id,)).fetchone()
            if not r:
                return False
            c.execute("DELETE FROM fingerprint_frames WHERE registration_id=?", (registration_id,))
            c.execute("DELETE FROM fingerprint_records WHERE registration_id=?", (registration_id,))
        return True

    # ---------------------------------------------------------------- evidence vault
    def create_evidence(self, evidence_id: str, original_name: str, media_type: str, mime_type: str,
                        file_size: int, sha256: str, meta: dict | None = None) -> dict:
        with _lock, self._conn() as c:
            c.execute("""INSERT OR IGNORE INTO evidence_records
                (evidence_id,original_name,media_type,mime_type,file_size,sha256,created,status,meta)
                VALUES (?,?,?,?,?,?,?,?,?)""",
                (evidence_id, original_name, media_type, mime_type, int(file_size), sha256, time.time(),
                 "PRESERVED", json.dumps(meta or {})))
        return self.evidence_record(evidence_id)

    def evidence_record(self, evidence_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("""SELECT evidence_id,original_name,media_type,mime_type,file_size,sha256,
                            created,status,meta FROM evidence_records WHERE evidence_id=?""",
                          (evidence_id,)).fetchone()
        if not r:
            return None
        return {"evidence_id": r[0], "original_name": r[1], "media_type": r[2], "mime_type": r[3],
                "file_size": r[4], "sha256": r[5], "created": r[6], "status": r[7],
                "meta": json.loads(r[8] or "{}")}

    def evidence_records(self, limit: int = 200) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("""SELECT evidence_id,original_name,media_type,mime_type,file_size,sha256,
                               created,status,meta FROM evidence_records
                               WHERE status!='DELETED' ORDER BY created DESC LIMIT ?""", (limit,)).fetchall()
        return [{"evidence_id": r[0], "original_name": r[1], "media_type": r[2], "mime_type": r[3],
                 "file_size": r[4], "sha256": r[5], "created": r[6], "status": r[7],
                 "meta": json.loads(r[8] or "{}")} for r in rows]

    def update_evidence(self, evidence_id: str, status: str | None = None, meta: dict | None = None) -> dict | None:
        with _lock, self._conn() as c:
            r = c.execute("SELECT meta FROM evidence_records WHERE evidence_id=?", (evidence_id,)).fetchone()
            if not r:
                return None
            merged = json.loads(r[0] or "{}")
            if meta:
                merged.update(meta)
            c.execute("UPDATE evidence_records SET status=COALESCE(?,status),meta=? WHERE evidence_id=?",
                      (status, json.dumps(merged), evidence_id))
        return self.evidence_record(evidence_id)

    def add_evidence_event(self, evidence_id: str, event_id: str, event_type: str, timestamp: float,
                           actor: str | None, description: str, previous_hash: str, current_hash: str) -> dict:
        with _lock, self._conn() as c:
            c.execute("""INSERT INTO evidence_events
                (event_id,evidence_id,event_type,timestamp,actor,description,previous_hash,current_hash)
                VALUES (?,?,?,?,?,?,?,?)""",
                (event_id, evidence_id, event_type, timestamp, actor, description, previous_hash, current_hash))
        return {"event_id": event_id, "evidence_id": evidence_id, "event_type": event_type,
                "timestamp": timestamp, "actor": actor, "description": description,
                "previous_hash": previous_hash, "current_hash": current_hash}

    def evidence_events(self, evidence_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("""SELECT event_id,evidence_id,event_type,timestamp,actor,description,
                               previous_hash,current_hash FROM evidence_events
                               WHERE evidence_id=? ORDER BY timestamp ASC,rowid ASC""",
                             (evidence_id,)).fetchall()
        return [{"event_id": r[0], "evidence_id": r[1], "event_type": r[2], "timestamp": r[3],
                 "actor": r[4], "description": r[5], "previous_hash": r[6], "current_hash": r[7]}
                for r in rows]
