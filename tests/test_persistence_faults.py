import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from vcount.store import Store
from vcount.visits import Event


def make_dummy_event(face_id=1, event_type="entry", t=1.23):
    crop = np.zeros((40, 40, 3), dtype=np.uint8)
    return Event(
        face_id=face_id,
        event=event_type,
        video_time_s=t,
        bbox=np.array([10, 10, 50, 50]),
        crop=crop,
    )


def test_interrupted_crop_tmp_cleaned(tmp_path):
    """Simulate crash during crop creation: leftover .tmp file is purged on Store init."""
    store = Store(tmp_path)
    store.close()

    # Inject leftover .tmp file
    orphan_tmp = tmp_path / "logs" / "entries" / "2026-11-29" / "temp_crop.tmp.jpg"
    orphan_tmp.parent.mkdir(parents=True, exist_ok=True)
    orphan_tmp.write_bytes(b"partial-data")
    assert orphan_tmp.exists()

    # Reopen store
    store2 = Store(tmp_path)
    store2.close()

    assert not orphan_tmp.exists(), "Leftover .tmp file should have been cleaned up by Store reconciliation"


def test_orphaned_crop_purged(tmp_path):
    """Simulate crash after crop write but before DB commit: uncommitted crop is purged."""
    store = Store(tmp_path)
    ev = make_dummy_event(face_id=1, event_type="entry", t=2.0)
    store.add_event(ev)
    store.close()

    # Inject an orphaned crop that exists on disk but has no row in SQLite
    orphan_jpg = tmp_path / "logs" / "entries" / "2026-11-29" / "99_entry_99.00.jpg"
    orphan_jpg.parent.mkdir(parents=True, exist_ok=True)
    orphan_jpg.write_bytes(b"uncommitted-crop-bytes")
    assert orphan_jpg.exists()

    # Reopen Store
    store2 = Store(tmp_path)
    store2.close()

    assert not orphan_jpg.exists(), "Orphaned crop not referenced in DB must be purged on reconciliation"


def test_missing_jsonl_recovered_from_db(tmp_path):
    """Simulate crash after DB commit but before JSONL write: JSONL is reconciled from DB."""
    store = Store(tmp_path)
    ev1 = make_dummy_event(face_id=1, event_type="entry", t=1.0)
    ev2 = make_dummy_event(face_id=2, event_type="entry", t=2.0)
    store.add_event(ev1)
    store.add_event(ev2)
    store.close()

    # Wipe events.jsonl to simulate missing write
    jsonl_file = tmp_path / "events.jsonl"
    jsonl_file.write_text("", encoding="utf-8")

    # Reopen Store
    store2 = Store(tmp_path)
    store2.close()

    lines = [json.loads(line) for line in jsonl_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["face_id"] == 1
    assert lines[1]["face_id"] == 2


def test_torn_jsonl_line_recovered(tmp_path):
    """Simulate crash during JSONL write: torn line is dropped and missing record appended."""
    store = Store(tmp_path)
    ev1 = make_dummy_event(face_id=1, event_type="entry", t=1.0)
    ev2 = make_dummy_event(face_id=2, event_type="entry", t=2.0)
    store.add_event(ev1)
    store.add_event(ev2)
    store.close()

    # Truncate the second line in JSONL
    jsonl_file = tmp_path / "events.jsonl"
    lines = jsonl_file.read_text(encoding="utf-8").splitlines(keepends=True)
    corrupted_content = lines[0] + '{"face_id": 2, "event": "en'  # torn line, no closing quote/brace/newline
    jsonl_file.write_text(corrupted_content, encoding="utf-8")

    # Reopen Store
    store2 = Store(tmp_path)
    store2.close()

    repaired_lines = [json.loads(l) for l in jsonl_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(repaired_lines) == 2
    assert repaired_lines[0]["face_id"] == 1
    assert repaired_lines[1]["face_id"] == 2


def test_missing_events_log_reconciled(tmp_path):
    """Simulate crash after JSONL write but before events.log write: missing log line is appended."""
    store = Store(tmp_path)
    ev = make_dummy_event(face_id=1, event_type="entry", t=3.5)
    store.add_event(ev)
    store.close()

    # Clear events.log
    log_file = tmp_path / "events.log"
    log_file.write_text("", encoding="utf-8")

    # Reopen Store
    store2 = Store(tmp_path)
    store2.close()

    log_content = log_file.read_text(encoding="utf-8")
    assert "t=3.50 entry face_id=1" in log_content
    assert "crop=logs/entries/" in log_content


def test_idempotent_multi_run(tmp_path):
    """Running Store across multiple sessions preserves existing data without duplication."""
    store1 = Store(tmp_path)
    store1.add_event(make_dummy_event(face_id=1, event_type="entry", t=1.0))
    store1.close()

    store2 = Store(tmp_path)
    store2.add_event(make_dummy_event(face_id=1, event_type="exit", t=5.0))
    store2.close()

    store3 = Store(tmp_path)
    rows = store3.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    store3.close()

    jsonl_lines = [l for l in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert rows == 2
    assert len(jsonl_lines) == 2
