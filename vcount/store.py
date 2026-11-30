"""Everything written to --out: visitors.db, events.jsonl, events.log and the face crops."""
import json
import logging
import os
import sqlite3
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL,
    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT);
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.out / "visitors.db")
        self.db.execute("PRAGMA journal_mode = WAL;")
        self.db.execute("PRAGMA synchronous = NORMAL;")
        self.db.executescript(SCHEMA)

        # Logging setup
        self.log = logging.getLogger(f"vcount.{self.out.resolve()}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        # Remove any existing handlers for this logger to prevent duplicate handlers
        for h in list(self.log.handlers):
            self.log.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
        self._handler = logging.FileHandler(self.out / "events.log", encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.log.addHandler(self._handler)

        # Recovery & reconciliation
        self._reconcile_storage()
        self.jsonl = open(self.out / "events.jsonl", "a", encoding="utf-8")

    def _reconcile_storage(self):
        """Run complete post-crash consistency reconciliation:
        1. Clean up temporary files (.tmp) left by interrupted atomic writes.
        2. Detect and purge orphaned crops (crops on disk not referenced by committed DB events).
        3. Reconcile events.jsonl against committed DB events (drop partial lines, append missing records).
        4. Reconcile events.log against committed DB events.
        """
        # 1. Clean temporary files in out directory
        for pattern in ("*.tmp*", "*.tmp"):
            for tmp_file in self.out.rglob(pattern):
                try:
                    tmp_file.unlink()
                except OSError:
                    pass

        # Query committed events
        rows = self.db.execute(
            "SELECT id, face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at FROM events ORDER BY id"
        ).fetchall()
        committed_crops = {r[8] for r in rows if r[8]}

        # 2. Detect & clean orphaned crops
        logs_dir = self.out / "logs"
        if logs_dir.exists():
            for crop_path in logs_dir.rglob("*.jpg"):
                try:
                    rel_path = crop_path.relative_to(self.out).as_posix()
                    if rel_path not in committed_crops:
                        crop_path.unlink()
                except OSError:
                    pass

        # 3. Reconcile events.jsonl
        jsonl_path = self.out / "events.jsonl"
        valid_lines = []
        if jsonl_path.exists():
            try:
                raw_text = jsonl_path.read_text(encoding="utf-8")
                for raw in raw_text.splitlines(keepends=True):
                    if not raw.endswith("\n"):
                        continue
                    try:
                        valid_lines.append((raw, json.loads(raw)))
                    except json.JSONDecodeError:
                        continue
            except OSError:
                pass

        have_jsonl = Counter((d.get("face_id"), d.get("event"), d.get("video_time_s")) for _, d in valid_lines)
        missing_jsonl = []
        for _, face_id, event, t, x1, y1, x2, y2, crop, _ in rows:
            key = (face_id, event, t)
            if have_jsonl[key] > 0:
                have_jsonl[key] -= 1
            else:
                line = {"face_id": face_id, "event": event, "video_time_s": t, "bbox": [x1, y1, x2, y2], "crop": crop}
                missing_jsonl.append(json.dumps(line) + "\n")

        tmp_jsonl = jsonl_path.with_name("events.jsonl.tmp")
        with open(tmp_jsonl, "w", encoding="utf-8") as f:
            f.write("".join(raw for raw, _ in valid_lines) + "".join(missing_jsonl))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_jsonl, jsonl_path)

        # 4. Reconcile events.log
        log_path = self.out / "events.log"
        logged_crops = set()
        if log_path.exists():
            try:
                log_text = log_path.read_text(encoding="utf-8")
                for line in log_text.splitlines():
                    if "crop=" in line:
                        crop_val = line.split("crop=")[-1].strip()
                        logged_crops.add(crop_val)
            except OSError:
                pass

        for _, face_id, event, t, x1, y1, x2, y2, crop, _ in rows:
            if crop and crop not in logged_crops:
                self.log.info("t=%.2f %s face_id=%d bbox=%s crop=%s", t, event, face_id, [x1, y1, x2, y2], crop)
        self._handler.flush()

    def load_faces(self):
        rows = self.db.execute("SELECT face_id, embedding FROM faces ORDER BY face_id").fetchall()
        return [(fid, np.frombuffer(blob, dtype=np.float32).copy()) for fid, blob in rows]

    def add_face(self, emb, video_s):
        cur = self.db.execute(
            "INSERT INTO faces(created_video_s, created_at, embedding) VALUES (?, ?, ?)",
            (round(video_s, 2), now_iso(), emb.astype(np.float32).tobytes()),
        )
        self.db.commit()
        return cur.lastrowid

    def add_event(self, ev):
        t = round(float(ev.video_time_s), 2)
        bbox = [int(round(v)) for v in ev.bbox]
        folder = "entries" if ev.event == "entry" else "exits"
        rel = f"logs/{folder}/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{t:.2f}.jpg"
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)

        # Atomic write of crop image: write to temporary file first, check return value, then rename
        tmp_crop = path.with_name(f"{path.stem}.tmp.jpg")
        ok = cv2.imwrite(str(tmp_crop), ev.crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            if tmp_crop.exists():
                tmp_crop.unlink()
            raise IOError(f"Failed to write face crop image to {tmp_crop}")
        os.replace(tmp_crop, path)

        # Insert and commit to SQLite
        self.db.execute(
            "INSERT INTO events(face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ev.face_id, ev.event, t, *bbox, rel, now_iso()),
        )
        self.db.commit()

        # Append to JSONL and flush
        line = {"face_id": ev.face_id, "event": ev.event, "video_time_s": t, "bbox": bbox, "crop": rel}
        self.jsonl.write(json.dumps(line) + "\n")
        self.jsonl.flush()

        # Log event and flush handler
        self.log.info("t=%.2f %s face_id=%d bbox=%s crop=%s", t, ev.event, ev.face_id, bbox, rel)
        self._handler.flush()

    def flush(self):
        """Flush DB and file buffers."""
        if self.db.in_transaction:
            self.db.commit()
        self.jsonl.flush()

    def close(self):
        self.flush()
        self.db.close()
        self.jsonl.close()
        self.log.removeHandler(self._handler)
        self._handler.close()

    def save_frame(self, frame, ev):
        pass
