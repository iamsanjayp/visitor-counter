import numpy as np
import pytest
from vcount.align import ARCFACE_DST, align_face, frontalness, sharpness, face_quality, similarity_transform
from vcount.detector import Detection, STRIDES
from vcount.recognition import Gallery
from vcount.tracker import Tracker, iou
from vcount.visits import Visits, Event
from vcount.store import Store


def test_similarity_transform():
    src = np.array([[30, 50], [70, 50], [50, 70], [40, 90], [60, 90]], dtype=np.float32)
    m = similarity_transform(src, ARCFACE_DST)
    assert m.shape == (2, 3)
    pts = np.hstack([src, np.ones((5, 1))]) @ m.T
    diff = np.linalg.norm(pts - ARCFACE_DST)
    assert diff < 20.0


def test_frontalness_and_sharpness():
    # Perfectly centered nose
    kps = np.array([[30, 50], [70, 50], [50, 70], [40, 90], [60, 90]], dtype=np.float32)
    f = frontalness(kps)
    assert 0.9 <= f <= 1.0

    dummy_face = np.full((112, 112, 3), 128, dtype=np.uint8)
    s = sharpness(dummy_face)
    assert s >= 0.0


def test_tracker_iou():
    box_a = np.array([0, 0, 10, 10])
    box_b = np.array([0, 0, 10, 10])
    mat = iou(box_a, box_b)
    assert np.isclose(mat[0, 0], 1.0)

    box_c = np.array([20, 20, 30, 30])
    mat2 = iou(box_a, box_c)
    assert np.isclose(mat2[0, 0], 0.0)


def test_tracker_update():
    tracker = Tracker(max_age_s=1.0)
    det1 = Detection(bbox=np.array([10, 10, 50, 50]), score=0.9, kps=np.zeros((5, 2)))
    matched, new, removed = tracker.update([det1], t=0.0)
    assert len(new) == 1
    assert len(matched) == 0

    # Next frame slightly moved
    det2 = Detection(bbox=np.array([12, 12, 52, 52]), score=0.92, kps=np.zeros((5, 2)))
    matched, new, removed = tracker.update([det2], t=0.1)
    assert len(matched) == 1
    assert len(new) == 0

    # Expire track
    matched, new, removed = tracker.update([], t=2.0)
    assert len(removed) == 1


def test_gallery_matching():
    gallery = Gallery(threshold=0.4, max_per_id=4)
    emb1 = np.random.randn(512).astype(np.float32)
    emb1 /= np.linalg.norm(emb1)

    gallery.add(1, emb1)
    assert gallery.similarity(1, emb1) >= 0.999

    best_id, sim = gallery.match(emb1)
    assert best_id == 1
    assert sim >= 0.999

    # Unrelated embedding
    emb2 = np.random.randn(512).astype(np.float32)
    emb2 /= np.linalg.norm(emb2)
    best_id2, sim2 = gallery.match(emb2)
    if sim2 < 0.4:
        assert best_id2 is None


def test_visits_lifecycle():
    visits = Visits(exit_grace_s=1.0)
    crop = np.zeros((20, 20, 3), dtype=np.uint8)
    bbox = np.array([10, 10, 30, 30])

    ev = visits.seen(
        face_id=1, t=0.0, bbox=bbox, crop=crop,
        entry_t=0.0, entry_bbox=bbox, entry_crop=crop
    )
    assert ev is not None
    assert ev.event == "entry"

    # Second sighting in same visit
    ev2 = visits.seen(
        face_id=1, t=0.5, bbox=bbox, crop=crop,
        entry_t=0.0, entry_bbox=bbox, entry_crop=crop
    )
    assert ev2 is None

    # Expiration
    expired = visits.expire(t=2.0)
    assert len(expired) == 1
    assert expired[0].event == "exit"
    assert expired[0].face_id == 1
    assert expired[0].video_time_s == 0.5


def test_store_operations(tmp_path):
    store = Store(tmp_path)
    emb = np.ones(512, dtype=np.float32) / np.sqrt(512)
    face_id = store.add_face(emb, 1.23)
    assert face_id == 1

    crop = np.zeros((50, 50, 3), dtype=np.uint8)
    ev = Event(face_id=1, event="entry", video_time_s=1.23, bbox=np.array([10, 10, 40, 40]), crop=crop)
    store.add_event(ev)
    store.flush()
    store.close()

    # Re-open and check reconciliation
    store2 = Store(tmp_path)
    faces = store2.load_faces()
    assert len(faces) == 1
    assert faces[0][0] == 1
    store2.close()
