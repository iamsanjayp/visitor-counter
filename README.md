# Katomaran Visitor Counter — High-Performance CPU Pipeline & VISION Analytics

Optimized unique visitor counting, face analytics, and monitoring pipeline for the **Katomaran AI & Video Analytics Hackathon**.

The system counts unique visitors in surveillance video files or live RTSP camera streams using lightweight face detection, facial landmark alignment, deep ArcFace embeddings, multi-frame IoU tracking, visitor entry/exit event state management, crash-resilient SQLite + JSONL persistence, and a real-time dark graphite enterprise monitoring dashboard (**VISION**).

---

## 1. Project Title & Overview

**Katomaran Visitor Counter (VISION Pipeline)**

This project delivers a production-grade, CPU-optimized computer vision system for tracking and counting unique human visitors across indoor and outdoor security cameras. The pipeline processes video streams frame-by-frame, identifies human faces, tracks individual trajectories across time, aligns facial geometry, computes discriminative feature vectors, matches against a dynamic visitor gallery, and persists structured entry/exit logs while providing complete visibility via the VISION dashboard.

---

## 2. Problem Statement

Automated unique visitor counting from surveillance footage on edge or commodity server hardware presents major computational and reliability hurdles:
- **CPU Bottlenecks:** Modern deep neural networks for face detection and feature embedding are computationally heavy, often requiring expensive dedicated GPUs.
- **Latency & Queue Bloat:** Inefficient frame queuing leads to multi-second delays and excessive memory consumption.
- **Occlusions & Crossings:** Pedestrians frequently cross paths, turn away, or experience temporary occlusion, risking identity fragmentation and erroneous double-counting.
- **Persistence Failure & Crash Vulnerability:** Sudden power failure, process termination (`SIGKILL`), or unhandled exceptions can leave databases corrupted, JSON logs torn, and image crop files orphaned.

This project addresses these challenges by achieving a **4.27x throughput improvement** on CPU hardware while guaranteeing **100% baseline event matching** and crash-consistent persistence.

---

## 3. System Architecture

The pipeline processes video streams through an orchestrated sequence of decoupled, high-performance stages:

```
Video File / RTSP Stream
          │
          ▼
┌──────────────────┐
│  Prefetcher      │  Bounded concurrent frame decoding buffer (depth: 4 frames)
└─────────┬────────┘
          │
          ▼
┌──────────────────┐
│  YOLOv8n-Face    │  ONNX Runtime CPU detector with 5 facial landmarks & logit pre-filtering
└─────────┬────────┘
          │
          ▼
┌──────────────────┐
│  IoU Tracker     │  Greedy IoU association & track lifetime management
└─────────┬────────┘
          │
          ▼
┌──────────────────┐
│  Face Alignment  │  Least-squares similarity transform to 112x112 ArcFace template
└─────────┬────────┘
          │
          ▼
┌──────────────────┐
│  Face Quality    │  Combined detector confidence, pixel size, sharpness & frontalness
└─────────┬────────┘
          │
          ▼
┌──────────────────┐
│  ArcFace Embed   │  InsightFace MobileFaceNet 512-D L2-normalized embeddings
└─────────┬────────┘
          │
          ▼
┌──────────────────┐
│  Gallery Match   │  Cosine similarity matrix matching & visitor registration
└─────────┬────────┘
          │
          ▼
┌──────────────────┐
│  Visits State    │  Entry / Exit event dispatching with grace period expiration
└─────────┬────────┘
          │
          ▼
┌──────────────────┐
│  Crash-Safe      │  Atomic face crops (.tmp.jpg), SQLite WAL mode, and fsynced JSONL logs
│  Persistence     │
└──────────────────┘
```

---

## 4. Technology Stack

- **Core Runtime:** Python 3.14.6 (AMD64)
- **Computer Vision & Decoding:** OpenCV (`opencv-python-headless 4.14.0.94`)
- **Deep Learning Inference:** ONNX Runtime (`onnxruntime 1.31.1`) with `CPUExecutionProvider`
- **Numerical Computing:** NumPy (`numpy 2.3.5`)
- **Persistence:** SQLite3 (WAL journal mode, busy timeout 5000ms), JSONL, and JPEG crop storage
- **System Telemetry:** `psutil 7.2.2`
- **Dashboard & API:** Python `http.server.ThreadingHTTPServer` (zero external web framework dependencies, fully offline)
- **Automated Testing:** `pytest 9.1.1`

---

## 5. Model Information

The pipeline strictly preserves the required hackathon model weights and expected formats:

1. **Face Detector: YOLOv8n-Face**
   - File: `models/yolov8n-face.onnx`
   - Architecture: YOLOv8-nano with 5 landmark regression heads
   - Input: `[1, 3, 640, 640]` normalized float32 tensor
   - Output: `[1, 16, 8400]` (bounding box coordinates, detection confidence, and 5 facial landmark points)
   - SHA256 Checksum: `fbd0207cf2e43bc37dbe1e1bfdbcfc4ca34ca5fae44f8490a786ea3316bf0ef0`

2. **Face Feature Embedder: ArcFace MobileFaceNet**
   - File: `models/w600k_mbf.onnx`
   - Architecture: MobileFaceNet trained on WebFace600K dataset
   - Input: `[1, 3, 112, 112]` aligned facial crop tensor
   - Output: `[1, 512]` L2-normalized deep facial feature embedding
   - SHA256 Checksum: `dfc5f0a04ce4e75d5e3efea66a3d90cb0667a421b539fa99df35eecb2d2db7aa`

---

## 6. Performance Optimisation Details

Through extensive engineering profiling, the following architectural optimizations were implemented:
1. **Inference Session Lifecycle:** Pre-allocated single `ort.InferenceSession` instances for detector and embedder at startup, eliminating the ~40ms session compilation overhead per frame.
2. **ORT Sequential Execution:** Configured `ORT_SEQUENTIAL` execution mode with `ORT_ENABLE_ALL` graph optimization, eliminating multi-threading lock contention on CPU.
3. **Logit Pre-filtering:** Inspected raw logit channel 64 (`p[:, 64] >= conf_logit`) before computing exponential sigmoid activations or coordinate math, discarding >98% of empty candidate anchors.
4. **Pre-allocated Preprocessing Canvas:** Reusable pre-allocated letterbox canvas buffer (`self._canvas`) avoids dynamic image memory allocation on every cycle.
5. **Adaptive ArcFace Throttling with Crossing Protection:** Throttles embedding extraction to 2 Hz (0.5s intervals) for steady tracks, but automatically bypasses throttling during:
   - Initial gallery registration (`< 3` embeddings captured).
   - Track crossing events (IoU overlap `> 15%`) to prevent track-swapping.
6. **Bounded Prefetch Queue Depth:** Prefetch queue depth bounded to 4 frames (`PREFETCH_FRAMES = 4`), slashing queue latency from 10.2 seconds down to 229 ms and freeing 512 MB of RAM.
7. **Single-Frame RTSP Buffer:** Live video sources maintain a single-frame buffer (`self._latest`) that immediately discards stale frames to prevent stream lag.

---

## 7. Persistence & Crash Recovery Design

The storage layer (`vcount/store.py`) ensures total consistency across hardware crashes or sudden termination:
- **Atomic Image Writes:** Face crops are written to temporary files (`*.tmp.jpg`), verified via `cv2.imwrite` return codes, and atomically renamed using `os.replace()`.
- **SQLite WAL Mode:** SQLite is configured with Write-Ahead Logging (`PRAGMA journal_mode=WAL;`), synchronous normal, and foreign key enforcement.
- **Automated Startup Reconciliation:** On initialization, `vcount/store.py` runs `_reconcile_storage()`:
  - Scans for and removes leftover `*.tmp*` files.
  - Queries SQLite and purges uncommitted orphaned face crop files.
  - Verifies `events.jsonl` against SQLite rows; repairs missing or torn trailing lines atomically.
  - Verifies and reconciles missing records in the text audit log `events.log`.

---

## 8. Project Directory Structure

```
visitor-counter/
├── config.json                     # Primary runtime configuration parameters
├── requirements.txt               # Pinned Python package dependencies
├── pytest.ini                      # Test runner configuration
├── run.py                          # Main visitor counter CLI entrypoint
├── eval.py                         # Evaluation and scorecard benchmark tool
├── dashboard.py                    # VISION surveillance analytics server
├── README.md                       # Comprehensive system documentation
├── RESULTS.md                      # Verified empirical benchmark results
├── DEMO_GUIDE.md                   # Step-by-step hackathon demonstration guide
├── models/
│   ├── yolov8n-face.onnx          # Pinned YOLOv8n-face ONNX model
│   └── w600k_mbf.onnx             # Pinned ArcFace MobileFaceNet ONNX model
├── vcount/                         # Core computer vision pipeline package
│   ├── __init__.py
│   ├── align.py                   # Facial landmark alignment & Umeyama transform
│   ├── detector.py                # YOLOv8n-face detection & anchor decoding
│   ├── models.py                  # ONNX Runtime model session manager
│   ├── pipeline.py                # End-to-end frame processing orchestrator
│   ├── quality.py                 # Multi-metric face quality assessor
│   ├── recognition.py             # ArcFace embedder & gallery matcher
│   ├── source.py                  # File and RTSP video stream decoders
│   ├── store.py                   # Crash-consistent persistence & reconciliation
│   ├── tracker.py                 # Multi-frame IoU tracking & association
│   └── visits.py                  # Visitor entry/exit event state machine
├── tests/                          # Automated test suite
│   ├── test_pipeline.py           # Core unit tests (alignment, tracking, gallery)
│   └── test_persistence_faults.py # Fault-injection persistence recovery tests
├── scripts/
│   ├── download_models.py         # Model downloader with SHA256 verification
│   └── capture_screenshots.py     # Automated headless dashboard screenshot utility
├── sample_output/                  # Complete verified sample run output
└── screenshots/                    # High-resolution screenshots of VISION views
```

---

## 9. Python Environment Setup

> [!IMPORTANT]
> **Environment Verification Notice:** This system was locally tested and empirically verified under **Python 3.14.6 (64-bit)** on Windows 11 with 12 logical CPU cores. Python 3.11 and Python 3.12 compatibility was analyzed via Stable ABI and syntax conformance, but was **not independently tested** on this machine as those versions are not locally installed.

### Setup using Windows PowerShell:
```powershell
# 1. Create isolated virtual environment
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1
```

### Setup using Linux / macOS Bash:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 10. Dependency Installation

Ensure your virtual environment is active, then run:

```powershell
pip install --upgrade pip
pip install -r requirements.txt
pip check
```

---

## 11. Model Setup

The required ONNX models are stored in `models/`. To verify their integrity or download them if missing:

```powershell
python scripts/download_models.py
```
This utility validates SHA256 checksums for both `yolov8n-face.onnx` and `w600k_mbf.onnx`.

---

## 12. Dataset Setup

The Katomaran Hackathon dataset consists of 23 video recordings.
1. Download footage from the official hackathon Google Drive link: https://drive.google.com/drive/folders/1ItGjsE9Txn2nJzQ8VAMUNOMkwaDMzCw8
2. Place the video files into a local `data/` folder:
   - `data/record_20250620_190324.mp4` (Primary 2.6K benchmark video)
   - `data/record_20250620_183903.mp4` (Crowded benchmark video)
   - `data/video_sample1.mp4` (4K dense scene video)

---

## 13. How to Run the Visitor Counter

### Standard Video File Processing:
```powershell
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```
- Processes the video, displays a live progress bar, outputs final speed statistics, persists visitor events, and exits with code 0.
- Running repeatedly into an existing `--out` directory automatically re-identifies returning visitors using gallery embeddings stored in `visitors.db`.

### Live RTSP Camera Stream:
```powershell
python run.py --source rtsp://admin:password@192.168.1.100:554/stream1 --config config.json --out out/
```
- Operates indefinitely with automatic reconnects on network loss. Press `Ctrl+C` to gracefully terminate.

---

## 14. How to Launch VISION (Surveillance Analytics Dashboard)

The **VISION** dashboard provides complete operational observability into the running or completed pipeline:

```powershell
python dashboard.py --out sample_output/ --port 8000
```
Open `http://localhost:8000` in any web browser.

### Six Dedicated Operational Views:
1. **Overview Dashboard (`#overview`):** High-level KPIs (Throughput FPS, speedup factor, unique visitors, total events, P50 latency, worker CPU/RAM) and live activity feed.
2. **Live Monitoring (`#live`):** Live surveillance camera preview (`/api/live_frame`), stream decoder state, frames processed, current latency, and active tracking count.
3. **Visitor Analytics (`#visitors`):** Unique visitor gallery cards with enrolled face crops, total visit count, dwell duration, and search by ID.
4. **Event History (`#events`):** Filterable table of all entry/exit events, click-to-enlarge crop modal, and one-click export to CSV (`/api/export/csv`) and JSONL (`/api/export/jsonl`).
5. **System Performance (`#performance`):** Real-time FPS timeline chart by run tenth, P50/P95/Max latency gauges, and worker process memory footprint.
6. **System Health (`#health`):** Model SHA256 checksum validation, SQLite database integrity check (`PRAGMA integrity_check`), and WAL status.

---

## 15. How to Run the Benchmark Evaluator

Run `eval.py` to measure throughput, latency percentiles, memory usage, and event accuracy:

```powershell
# Evaluate video run and generate scorecard
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/

# Evaluate and compare against baseline
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --baseline baseline.json

# Test mid-run crash recovery (abrupt kill after 10 writes)
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_kill/ --kill-after 10
```

---

## 16. How to Run Automated Tests

Execute the complete test suite with `pytest`:

```powershell
# Run all tests (unit tests and persistence fault-injection tests)
pytest -v

# Run persistence fault-injection tests specifically
pytest tests/test_persistence_faults.py -v
```
All 19 automated tests (13 core unit tests + 6 fault-injection tests) pass cleanly in ~1.2 seconds.

---

## 17. Sample Results

Verified empirical results measured on Windows 11 (Python 3.14.6, 12 logical CPU cores):

| Dataset Video | Resolution | Frames | Duration | FPS | Real-Time Factor | Unique Visitors | Total Events | Baseline Match |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `record_20250620_190324.mp4` | 2688 × 1520 | 1,502 | 60.0 s | **22.84 FPS** | 0.91x | 3 | 6 | **6/6 (100%)** |
| `record_20250620_183903.mp4` | 2688 × 1520 | 1,502 | 60.0 s | **15.59 FPS** | 0.62x | 6 | 12 | **Clean pairs** |
| `video_sample1.mp4` | 3840 × 2160 (4K) | 240 | 8.0 s | **13.08 FPS** | 0.44x | 6 | 12 | **Clean pairs** |
| Crash Recovery (`--kill-after 10`) | 2688 × 1520 | 1,502 | 60.0 s | **20.93 FPS** | 0.84x | 3 | 8* | **0 DB corruption** |

*\*Note:* The kill test replays from frame 0, causing visits open at kill time to re-enter upon restart. A dedicated clean recovery run achieved 22.14 FPS with 3 visitors and 6 events.

---

## 18. Known Limitations

In the interest of rigorous engineering transparency:
1. **CPU Real-Time Boundary:** On CPU, throughput does not universally exceed source video frame rates across all resolutions. 2.6K footage processes at 22.84 FPS (source is 25.03 FPS); 4K footage processes at 13.08 FPS (source is 29.97 FPS). True >30 FPS real-time operation on 4K footage requires GPU acceleration or downscaled input resolution.
2. **CPU Thread Saturation:** The multi-threaded ONNX pipeline consumes approximately 10.8 to 11.0 of 12 logical cores during active processing.
3. **Event Matching Scope:** "100% baseline event matching" denotes exact reproduction of the 6 baseline entry/exit events within 0.25 seconds on the reference dataset video. It is not an unconstrained guarantee of 100% face recognition accuracy across extreme camera angles or severe occlusions.
4. **Python Version Scope:** Verified locally under Python 3.14.6. Python 3.11 and 3.12 compatibility was validated via Stable ABI specifications and syntax checks, but not independently verified on this machine.

---

## 19. Hackathon Attribution

This project is a part of a hackathon run by https://katomaran.com