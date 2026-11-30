"""Per-frame processing: detect -> track -> recognise/register -> entry/exit events."""
import json
import os
import queue
import threading
import time

import cv2
import numpy as np

from .align import align_face, face_quality
from .detector import Detection
from .recognition import Gallery
from .tracker import Tracker
from .visits import Visits


def crop_face(frame, bbox, margin=0.25):
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    h, w = frame.shape[:2]
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    return frame[y1:y2, x1:x2].copy()


def unmirror(dets, width):
    """Detections found on a horizontally flipped frame, in the original frame's coordinates."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        kps = d.kps[[1, 0, 2, 4, 3]].copy()  # left and right swap in a mirror image
        kps[:, 0] = width - kps[:, 0]
        out.append(Detection(np.array([width - x2, y1, width - x1, y2], np.float32), d.score, kps))
    return out


class Pipeline:
    def __init__(self, cfg, detector, embedder, store):
        self.detector = detector
        self.embedder = embedder
        self.store = store
        self.log = store.log
        self.skip = max(1, int(cfg["detection_frame_skip"]))
        self.min_face_px = cfg["min_face_px"]
        self.registration_min_quality = cfg["registration_min_quality"]
        self.gallery = Gallery(cfg["match_threshold"])
        for face_id, emb in store.load_faces():
            self.gallery.add(face_id, emb)
        self.tracker = Tracker(cfg["track_max_age_s"])
        self.visits = Visits(cfg["exit_grace_s"])
        self.frame_idx = 0
        self.log.info("start: %d known faces", len(self.gallery.embs))

    def process(self, frame, t):
        self.frame_idx += 1
        if (self.frame_idx - 1) % self.skip:
            return  # detection runs on every `detection_frame_skip`-th frame

        dets = self.detector.detect(frame)
        dets = [d for d in dets if d.size >= self.min_face_px]
        matched, new, removed = self.tracker.update(dets, t)
        for tr in new:
            tr.first_crop = crop_face(frame, tr.det.bbox)
            self.log.info("t=%.2f tracking start track=%d bbox=%s", t, tr.track_id, tr.det.bbox.astype(int).tolist())
        for tr in removed:
            self.log.info("t=%.2f tracking lost track=%d face_id=%s", t, tr.track_id, tr.face_id)

        for tr in matched + new:
            self._recognise(tr, frame, t)
            if tr.face_id is None:
                continue
            ev = self.visits.seen(
                tr.face_id, t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox), tr.first_t, tr.first_bbox, tr.first_crop
            )
            if ev:
                self.store.add_event(ev)
                self.store.save_frame(frame, ev)
        for ev in self.visits.expire(t):
            self.store.add_event(ev)
            self.store.save_frame(frame, ev)
        self.store.flush()

    def _is_crossing(self, tr):
        """Check if track bounding box overlaps with any other track (crossing paths)."""
        b = tr.det.bbox
        for other in self.tracker.tracks:
            if other is not tr:
                ob = other.det.bbox
                ix1, iy1 = max(b[0], ob[0]), max(b[1], ob[1])
                ix2, iy2 = min(b[2], ob[2]), min(b[3], ob[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    tr_area = (b[2] - b[0]) * (b[3] - b[1])
                    if inter_area / (tr_area + 1e-9) > 0.15:
                        return True
        return False

    def _recognise(self, tr, frame, t):
        # Quick quality check on face detection score and size before expensive warping & embedding
        if min(tr.det.score, tr.det.size / 80.0) < self.registration_min_quality:
            return

        # For an already established track, avoid redundant embeddings on every cycle, UNLESS:
        # 1. Visitor gallery has fewer than 3 embeddings (buildup phase for pose/expression diversity)
        # 2. Or the person is currently crossing paths with another tracked person (instant swap check)
        if tr.face_id is not None:
            num_embs = len(self.gallery.embs.get(tr.face_id, []))
            is_crossing = self._is_crossing(tr)
            last_emb_t = getattr(tr, "_last_emb_t", 0.0)
            if num_embs >= 3 and not is_crossing and (t - last_emb_t < 0.5):
                return

        aligned = align_face(frame, tr.det)
        quality = face_quality(tr.det, aligned)
        if quality < self.registration_min_quality:
            return  # blurry, small or side-on: wait for a better crop
        emb = self.embedder.embed(aligned)
        tr._last_emb_t = t
        best_id, sim = self.gallery.match(emb)
        self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.3f", t, tr.track_id, quality, best_id, sim)

        if tr.face_id is None:
            if best_id is not None:
                tr.face_id = best_id
                self.log.info("t=%.2f recognition track=%d face_id=%d sim=%.3f", t, tr.track_id, best_id, sim)
            else:
                tr.face_id = self.store.add_face(emb, t)
                self.gallery.add(tr.face_id, emb)
                self.log.info("t=%.2f registration face_id=%d track=%d quality=%.2f", t, tr.face_id, tr.track_id, quality)
            return

        own = sim if best_id == tr.face_id else self.gallery.similarity(tr.face_id, emb)
        if best_id is not None and best_id != tr.face_id and own < self.gallery.threshold:
            # The tracker followed the wrong face (people crossing): switch identity from here on.
            self.log.info("t=%.2f recognition track=%d face_id=%d->%d sim=%.3f", t, tr.track_id, tr.face_id, best_id, sim)
            tr.face_id = best_id
            tr.first_t, tr.first_bbox, tr.first_crop = t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox)
        elif own >= self.gallery.threshold:
            self.gallery.add(tr.face_id, emb)

    def finish(self):
        """End of a file: close every open visit."""
        for ev in self.visits.close_all():
            self.store.add_event(ev)
        self.store.flush()


PREFETCH_FRAMES = 4  # small buffer so slow frames do not stall decoder without queue latency or memory bloat
END = object()


class Prefetcher:
    """Reads the source on a background thread, up to `depth` frames ahead of the frame loop."""

    def __init__(self, source, depth=PREFETCH_FRAMES):
        self.source = source
        self.queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        while not self._stop.is_set():
            item = self.source.read(timeout=0.5)
            if item is None and self.source.ended:
                item = END
            while not self._stop.is_set():
                try:
                    self.queue.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass
            if item is END:
                return

    def get(self, timeout=0.5):
        """Next (frame, video_time_s, read_time), END after the last frame, or None if nothing came in time."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)


def update_live_status(pipeline, source, latencies, start, video_t=0.0, frame=None, status="running"):
    out_dir = pipeline.store.out
    now = time.perf_counter()
    wall = max(now - start, 1e-6)
    recent_lat = latencies[-50:] if latencies else [0.0]
    payload = {
        "status": status,
        "pid": os.getpid(),
        "frames_processed": len(latencies),
        "frames_read": getattr(source, "frames_read", 0),
        "video_time_s": round(video_t, 2),
        "wall_s": round(wall, 2),
        "fps": round(len(latencies) / wall, 2),
        "latency_ms_p50": round(float(np.percentile(recent_lat, 50)), 1) if recent_lat else 0.0,
        "latency_ms_curr": round(latencies[-1], 1) if latencies else 0.0,
        "active_tracks": len(pipeline.tracker.tracks),
        "unique_visitors": len(pipeline.gallery.embs),
        "updated_at": round(time.time(), 2),
    }
    status_file = out_dir / ".live_status.json"
    tmp_file = out_dir / ".live_status.json.tmp"
    try:
        tmp_file.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_file, status_file)
    except OSError:
        pass

    if frame is not None:
        try:
            h, w = frame.shape[:2]
            scale = 640.0 / max(w, 1)
            preview = cv2.resize(frame, (640, int(h * scale)))
            for tr in pipeline.tracker.tracks:
                b = (tr.det.bbox * scale).astype(int)
                color = (0, 255, 127) if tr.face_id else (0, 165, 255)
                cv2.rectangle(preview, (b[0], b[1]), (b[2], b[3]), color, 2)
                label = f"ID: {tr.face_id}" if tr.face_id else f"Track #{tr.track_id}"
                cv2.putText(preview, label, (b[0], max(15, b[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            frame_file = out_dir / ".live_frame.jpg"
            frame_tmp = out_dir / ".live_frame.tmp.jpg"
            if cv2.imwrite(str(frame_tmp), preview, [cv2.IMWRITE_JPEG_QUALITY, 80]):
                os.replace(frame_tmp, frame_file)
        except Exception:
            pass


def run(pipeline, source, stop):
    """Frame loop. Returns the metrics.json dict."""
    latencies, done = [], []  # per frame: read-to-finished in ms, finish time in s since start
    frames = Prefetcher(source)
    ended = False
    start = time.perf_counter()
    last_video_t = 0.0
    try:
        while not stop.is_set():
            item = frames.get()
            if item is END:
                ended = True
                break
            if item is None:
                continue
            frame, video_t, read_t = item
            last_video_t = video_t
            pipeline.process(frame, video_t)
            now = time.perf_counter()
            latencies.append((now - read_t) * 1000.0)
            done.append(now - start)

            # Emit live monitoring telemetry and preview frame periodically (every 10 frames)
            if len(latencies) % 10 == 0:
                update_live_status(pipeline, source, latencies, start, video_t, frame=frame, status="running")
    finally:
        frames.close()
    wall = time.perf_counter() - start
    if ended:
        pipeline.finish()

    update_live_status(pipeline, source, latencies, start, last_video_t, frame=None, status="completed")

    lat = np.array(latencies) if latencies else np.zeros(1)
    return {
        "frames_read": source.frames_read,
        "frames_processed": len(latencies),
        "wall_s": round(wall, 2),
        "fps": round(len(latencies) / wall, 2) if wall > 0 else 0.0,
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        "latency_ms_max": round(float(lat.max()), 1),
        "fps_by_tenth": fps_by_tenth(done),
    }


def fps_by_tenth(done):
    """Throughput over each tenth of the run (equal frame counts): shows a pipeline that slows down as it runs."""
    if len(done) < 20:
        return []
    edges = np.linspace(0, len(done), 11).astype(int)
    t = np.concatenate([[0.0], done])
    return [round(float((b - a) / max(t[b] - t[a], 1e-9)), 2) for a, b in zip(edges[:-1], edges[1:])]
