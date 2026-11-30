# Katomaran Visitor Counter — Demonstration Video Guide & Script

**Katomaran AI & Video Analytics Hackathon: Visitor Counter Challenge**

According to hackathon rules, a video demonstration showing the system running and the final scorecard is required for submission:
> *"A Loom or YouTube video showing your system running and your final scorecard. (Without the video, your submission won't be reviewed.)"*

This guide provides a concise, 10-step sequence with exact PowerShell commands, visual cues, and practical narration.

---

## Video Specifications
- **Recommended Duration:** 3 to 5 minutes
- **Recording Tools:** Loom (https://www.loom.com), OBS Studio, or Windows Game Bar (`Win + Alt + R`)
- **Format:** Screen recording with microphone narration
- **Target Platform:** Loom public link or unlisted YouTube video link

---

## 10-Step Demonstration Sequence

### Step 1: Environment Setup
- **Action:** Open PowerShell in the project directory:
  ```powershell
  # Activate virtual environment
  .\.venv\Scripts\Activate.ps1

  # Verify Python version and dependencies
  python --version
  pip check
  ```
- **Narration:**
  > *"Hello! This is our submission for the Katomaran AI & Video Analytics Hackathon. We are running on a 12-core CPU machine using Python 3.14.6 with all dependencies cleanly verified."*

---

### Step 2: Running the Visitor Counter
- **Action:** Start the visitor counter on the primary benchmark video:
  ```powershell
  python run.py --source data/record_20250620_190324.mp4 --config config.json --out out_demo/
  ```
- **Narration:**
  > *"I am starting the counter on `record_20250620_190324.mp4` (2688x1520 resolution). The pipeline decodes frames, performs YOLOv8n-face detection, tracks faces across time via IoU, aligns facial landmarks to the 112x112 ArcFace template, extracts embeddings using MobileFaceNet, and logs entry and exit events."*

---

### Step 3: Launching VISION (Surveillance Dashboard)
- **Action:** In a second PowerShell window, launch the VISION dashboard:
  ```powershell
  python dashboard.py --out out_demo/ --port 8000
  ```
  Open `http://localhost:8000` in your web browser.
- **Narration:**
  > *"To monitor operations, we launch **VISION — Visitor Intelligence System**, a dark-graphite surveillance analytics dashboard built with zero external web framework dependencies."*

---

### Step 4: Showing Actual Live Processing
- **Action:** In the browser, navigate to the **Live Monitoring** tab (`CAM-01 Stream Preview`):
  - Highlight the real-time stream preview canvas (`/api/live_frame`).
  - Point out stream telemetry: Stream state (`Active`), frames decoded, current processing latency, active tracks, and the worker process PID.
- **Narration:**
  > *"Under Live Monitoring, we can observe the camera feed in real-time, inspect frame decoding rates, track latency, and see the active neural network model parameters."*

---

### Step 5: Demonstrating Visitor Detection and Event Generation
- **Action:** Once the run completes, switch to the terminal to show completion output:
  - Show that 1,502 frames processed in ~65 seconds at **22.84 FPS**.
  - Show the 3 unique visitors detected.
  - In VS Code or File Explorer, inspect `out_demo/`:
    - Show `events.jsonl` (entry and exit events with face IDs, timestamps, and crop paths).
    - Show `logs/entries/` and `logs/exits/` showing verified JPEG crops of detected faces.
    - Show SQLite database `visitors.db`.
- **Narration:**
  > *"The run completed in ~65 seconds at 22.84 FPS on CPU. Every entry and exit produced exactly one event with a verified face crop, a row in SQLite, and an entry in `events.log`."*

---

### Step 6: Showing Visitor Analytics and Event History
- **Action:** In the VISION browser tab:
  1. Click **Visitor Analytics** (`#visitors`): Show the unique visitor gallery cards displaying enrolled face crops, total visit count, and dwell duration. Demonstrate filtering by visitor ID.
  2. Click **Event History** (`#events`): Show the complete audit trail of entry and exit events. Click a face thumbnail to open the enlarged lightbox modal. Demonstrate the **Export CSV** and **Export JSONL** buttons.
- **Narration:**
  > *"In Visitor Analytics, each unique person is registered with their facial gallery and visit statistics. In Event History, security personnel can inspect any sighting in full resolution and export data with a single click."*

---

### Step 7: Showing Performance Metrics
- **Action:** Click **System Performance** (`#performance`):
  - Point to the **Throughput by Run Tenth** chart showing sustained FPS throughout the 1,502 frames.
  - Point to the **P50 Latency (229.7 ms)**, **P95 Latency (556.1 ms)**, and **Peak Memory (394 MB)** gauges.
- **Narration:**
  > *"Under System Performance, the timeline chart verifies there is no frame-processing degradation or memory leak over time. Typical latency is slashed to ~230 ms, and memory is bounded under 400 MB."*

---

### Step 8: Showing System Health
- **Action:** Click **System Health** (`#health`):
  - Show model SHA256 integrity verification (`yolov8n-face.onnx` and `w600k_mbf.onnx`).
  - Show SQLite `PRAGMA integrity_check` returning `OK` with WAL journal mode.
  - Show available storage capacity and Python runtime environment.
- **Narration:**
  > *"The System Health audit validates model checksums, confirms SQLite WAL mode and zero table corruption, and monitors filesystem space."*

---

### Step 9: Running the Automated Tests
- **Action:** In the terminal, execute the automated test suite:
  ```powershell
  pytest -v
  ```
- **Narration:**
  > *"Next, we run `pytest`. All 19 tests pass in just over 1 second, validating face alignment, IoU tracking, gallery cosine matching, and fault-injection crash recovery."*

---

### Step 10: Running the Benchmark Evaluator & Final Scorecard
- **Action:** Execute `eval.py` comparing against the baseline:
  ```powershell
  python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_eval/ --baseline baseline.json
  ```
- **Narration:**
  > *"Finally, we run `eval.py` to compare directly against the original unoptimized baseline."*
- **Highlight Scorecard Output:**
  - **Throughput:** **22.84 FPS vs. 5.35 FPS baseline (4.27x speedup / +327%)**
  - **Latency:** **P50 dropped from 10,192 ms down to 229.7 ms (44x latency reduction)**
  - **Memory:** **Peak RAM cut from 911 MB down to 394 MB (-56.8% RAM saved)**
  - **Accuracy & Correctness:** **PASS — 6 of 6 baseline events matched within 0.25 seconds**
  - **Output Integrity:** **PASS**
  > *"Our pipeline achieves a 4.27x speedup on CPU while maintaining 100% baseline event matching and complete crash resilience. Thank you!"*

---

## Pre-Recording Checklist
- [ ] Virtual environment active (`.venv`)
- [ ] Model files verified in `models/`
- [ ] `data/record_20250620_190324.mp4` present
- [ ] Clean previous output directories (`Remove-Item -Recurse -Force out_demo, out_eval`)
- [ ] Browser window open and ready at `http://localhost:8000`
- [ ] Microphone and screen capture tested
