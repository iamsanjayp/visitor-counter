"""VISION — Visitor Intelligence System
Professional Video Surveillance Analytics and Observability Dashboard.

Run with:
    python dashboard.py --out out/ --port 8000
"""
import argparse
import csv
import hashlib
import http.server
import io
import json
import os
import shutil
import sqlite3
import sys
import time
import urllib.parse
from datetime import datetime
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

# Expected model sha256 checksums (accepts dynamic input or raw weights)
EXPECTED_CHECKSUMS = {
    "yolov8n-face.onnx": [
        "8978e3cf846390a3c00c95a2b5138498b24f9bb274b19f754e0be69f5ad25e1b",
        "d22820ff253677420e56562f8351955f741bfed7ab4960cf74aed543f52afeb5",
    ],
    "w600k_mbf.onnx": [
        "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
    ],
}

VISION_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>VISION | Visitor Intelligence System</title>
    <style>
        :root {
            --bg-base: #080c14;
            --bg-sidebar: #0d1322;
            --bg-card: #131b2f;
            --bg-card-hover: #18233c;
            --border: #1f2c47;
            --border-light: #2c3e63;
            --teal: #14b8a6;
            --teal-glow: rgba(20, 184, 166, 0.2);
            --cyan: #06b6d4;
            --green: #10b981;
            --green-glow: rgba(16, 185, 129, 0.2);
            --amber: #f59e0b;
            --red: #ef4444;
            --text-main: #f1f5f9;
            --text-muted: #94a3b8;
            --text-dim: #64748b;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif; }
        body { background: var(--bg-base); color: var(--text-main); display: flex; height: 100vh; overflow: hidden; }

        /* Sidebar */
        aside {
            width: 260px;
            background: var(--bg-sidebar);
            border-right: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            flex-shrink: 0;
        }
        .brand {
            padding: 20px;
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .brand-icon {
            width: 36px;
            height: 36px;
            background: linear-gradient(135deg, var(--teal), var(--cyan));
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #000;
            font-weight: 900;
            font-size: 18px;
            box-shadow: 0 0 15px var(--teal-glow);
        }
        .brand-title {
            font-size: 16px;
            font-weight: 800;
            letter-spacing: 1.5px;
            color: #fff;
        }
        .brand-sub {
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--teal);
            font-weight: 600;
        }
        .nav-list {
            list-style: none;
            padding: 16px 12px;
            display: flex;
            flex-direction: column;
            gap: 6px;
            flex-grow: 1;
        }
        .nav-item {
            padding: 10px 14px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 13px;
            font-weight: 500;
            color: var(--text-muted);
            display: flex;
            align-items: center;
            gap: 12px;
            transition: all 0.2s;
        }
        .nav-item:hover {
            background: var(--bg-card);
            color: var(--text-main);
        }
        .nav-item.active {
            background: var(--teal-glow);
            color: var(--teal);
            font-weight: 600;
            border: 1px solid rgba(20, 184, 166, 0.3);
        }
        .sidebar-footer {
            padding: 16px;
            border-top: 1px solid var(--border);
            font-size: 11px;
            color: var(--text-dim);
            line-height: 1.4;
        }
        .sidebar-footer a { color: var(--teal); text-decoration: none; }

        /* Main Content */
        main {
            flex-grow: 1;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            background: var(--bg-base);
        }

        /* Top Header */
        header {
            height: 64px;
            background: var(--bg-sidebar);
            border-bottom: 1px solid var(--border);
            padding: 0 24px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .header-title-box {
            display: flex;
            align-items: center;
            gap: 16px;
        }
        .page-heading {
            font-size: 18px;
            font-weight: 700;
            color: #fff;
        }
        .source-pill {
            font-size: 11px;
            font-family: monospace;
            background: rgba(255, 255, 255, 0.05);
            padding: 4px 10px;
            border-radius: 6px;
            color: var(--text-muted);
            border: 1px solid var(--border);
        }
        .header-status-box {
            display: flex;
            align-items: center;
            gap: 16px;
        }
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }
        .status-running {
            background: var(--green-glow);
            color: var(--green);
            border: 1px solid rgba(16, 185, 129, 0.4);
        }
        .status-running::before {
            content: '';
            width: 8px;
            height: 8px;
            background: var(--green);
            border-radius: 50%;
            animation: pulse 1.5s infinite;
        }
        .status-completed {
            background: rgba(6, 182, 212, 0.15);
            color: var(--cyan);
            border: 1px solid rgba(6, 182, 212, 0.3);
        }
        .status-idle {
            background: rgba(148, 163, 184, 0.15);
            color: var(--text-muted);
            border: 1px solid var(--border);
        }
        @keyframes pulse {
            0% { transform: scale(0.9); opacity: 0.8; }
            50% { transform: scale(1.3); opacity: 1; box-shadow: 0 0 8px var(--green); }
            100% { transform: scale(0.9); opacity: 0.8; }
        }

        /* View Container */
        .content-scroll {
            flex-grow: 1;
            padding: 24px;
            overflow-y: auto;
        }
        .view-panel { display: none; }
        .view-panel.active { display: block; }

        /* KPI Cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }
        .kpi-card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 18px;
            position: relative;
            overflow: hidden;
            transition: border-color 0.2s, transform 0.2s;
        }
        .kpi-card:hover {
            border-color: var(--border-light);
            transform: translateY(-2px);
        }
        .kpi-title {
            font-size: 11px;
            text-transform: uppercase;
            font-weight: 700;
            letter-spacing: 0.8px;
            color: var(--text-dim);
            margin-bottom: 8px;
        }
        .kpi-value {
            font-size: 28px;
            font-weight: 800;
            color: #fff;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
        }
        .kpi-sub {
            font-size: 12px;
            color: var(--text-muted);
            margin-top: 6px;
        }

        /* Panels & Tables */
        .panel {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 20px;
        }
        .panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 16px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            padding-bottom: 12px;
        }
        .panel-title {
            font-size: 14px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            color: #fff;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }
        th {
            text-align: left;
            padding: 10px 12px;
            color: var(--text-dim);
            font-size: 11px;
            text-transform: uppercase;
            font-weight: 600;
            border-bottom: 1px solid var(--border);
        }
        td {
            padding: 12px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.03);
            color: var(--text-muted);
        }
        tr:hover td {
            background: var(--bg-card-hover);
            color: var(--text-main);
        }
        .badge {
            display: inline-block;
            padding: 3px 8px;
            border-radius: 4px;
            font-size: 10px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .badge-entry { background: var(--green-glow); color: var(--green); border: 1px solid rgba(16, 185, 129, 0.3); }
        .badge-exit { background: rgba(239, 68, 68, 0.15); color: var(--red); border: 1px solid rgba(239, 68, 68, 0.3); }
        .crop-thumb {
            width: 48px;
            height: 48px;
            border-radius: 6px;
            object-fit: cover;
            border: 1px solid var(--border);
            cursor: pointer;
            transition: transform 0.2s, border-color 0.2s;
        }
        .crop-thumb:hover {
            transform: scale(1.15);
            border-color: var(--teal);
            box-shadow: 0 0 10px var(--teal-glow);
        }

        /* Live Feed View */
        .live-monitor-grid {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 20px;
        }
        .feed-container {
            background: #000;
            border: 1px solid var(--border);
            border-radius: 10px;
            overflow: hidden;
            position: relative;
            min-height: 440px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .feed-img {
            width: 100%;
            height: auto;
            max-height: 520px;
            object-fit: contain;
            display: block;
        }
        .feed-overlay {
            position: absolute;
            top: 14px;
            left: 14px;
            display: flex;
            align-items: center;
            gap: 10px;
            background: rgba(0, 0, 0, 0.7);
            padding: 6px 12px;
            border-radius: 6px;
            font-family: monospace;
            font-size: 12px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        .feed-watermark {
            position: absolute;
            bottom: 14px;
            right: 14px;
            font-family: monospace;
            font-size: 11px;
            color: rgba(255, 255, 255, 0.6);
            background: rgba(0, 0, 0, 0.6);
            padding: 4px 8px;
            border-radius: 4px;
        }

        /* Controls & Search */
        .search-bar {
            background: var(--bg-sidebar);
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 8px 12px;
            color: #fff;
            font-size: 12px;
            width: 240px;
            outline: none;
        }
        .search-bar:focus { border-color: var(--teal); }
        .btn {
            background: var(--bg-card);
            border: 1px solid var(--border);
            color: var(--text-main);
            padding: 7px 14px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            text-decoration: none;
        }
        .btn:hover {
            border-color: var(--teal);
            color: var(--teal);
            background: var(--teal-glow);
        }

        /* Lightbox Modal */
        .modal {
            display: none;
            position: fixed;
            z-index: 1000;
            top: 0; left: 0; width: 100%; height: 100%;
            background: rgba(0, 0, 0, 0.85);
            align-items: center;
            justify-content: center;
        }
        .modal.active { display: flex; }
        .modal-content {
            background: var(--bg-card);
            border: 1px solid var(--border-light);
            border-radius: 12px;
            padding: 24px;
            max-width: 480px;
            text-align: center;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.8);
        }
        .modal-img {
            max-width: 100%;
            max-height: 320px;
            border-radius: 8px;
            border: 1px solid var(--border);
            margin-bottom: 16px;
        }
    </style>
</head>
<body>
    <!-- Sidebar -->
    <aside>
        <div class="brand">
            <div class="brand-icon">V</div>
            <div>
                <div class="brand-title">VISION</div>
                <div class="brand-sub">Visitor Intelligence</div>
            </div>
        </div>
        <ul class="nav-list">
            <li id="nav-overview" class="nav-item active" data-tab="overview" onclick="switchTab('overview')">
                <span>📊</span> Overview
            </li>
            <li id="nav-live" class="nav-item" data-tab="live" onclick="switchTab('live')">
                <span>📹</span> Live Monitoring
            </li>
            <li id="nav-visitors" class="nav-item" data-tab="visitors" onclick="switchTab('visitors')">
                <span>👥</span> Visitor Analytics
            </li>
            <li id="nav-events" class="nav-item" data-tab="events" onclick="switchTab('events')">
                <span>📝</span> Event History
            </li>
            <li id="nav-performance" class="nav-item" data-tab="performance" onclick="switchTab('performance')">
                <span>⚡</span> System Performance
            </li>
            <li id="nav-health" class="nav-item" data-tab="health" onclick="switchTab('health')">
                <span>🛡️</span> System Health
            </li>
        </ul>
        <div class="sidebar-footer">
            Katomaran Hackathon 2026<br>
            <a href="https://katomaran.com" target="_blank">https://katomaran.com</a>
        </div>
    </aside>

    <!-- Main -->
    <main>
        <!-- Top Bar -->
        <header>
            <div class="header-title-box">
                <div class="page-heading" id="view-title">Overview Dashboard</div>
                <div class="source-pill" id="source-display">Source: --</div>
            </div>
            <div class="header-status-box">
                <span class="status-badge status-idle" id="pipeline-status">Standby</span>
                <span style="font-size: 12px; color: var(--text-dim); font-family: monospace;" id="clock-display">00:00:00</span>
                <select id="refresh-interval" style="background: var(--bg-card); color: var(--text-muted); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 11px;">
                    <option value="1000">1s Refresh</option>
                    <option value="2000" selected>2s Refresh</option>
                    <option value="5000">5s Refresh</option>
                    <option value="0">Paused</option>
                </select>
            </div>
        </header>

        <!-- Content Area -->
        <div class="content-scroll">

            <!-- TAB 1: OVERVIEW -->
            <div id="tab-overview" class="view-panel active">
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-title">Processing Throughput</div>
                        <div class="kpi-value" id="ov-fps" style="color: var(--teal);">-- FPS</div>
                        <div class="kpi-sub" id="ov-speedup">-- vs Baseline</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">Unique Visitors</div>
                        <div class="kpi-value" id="ov-visitors" style="color: var(--cyan);">--</div>
                        <div class="kpi-sub">Total enrolled in gallery</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">Total Visit Events</div>
                        <div class="kpi-value" id="ov-events">--</div>
                        <div class="kpi-sub" id="ov-events-sub">-- entries, -- exits</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">Per-Frame Latency</div>
                        <div class="kpi-value" id="ov-lat">-- ms</div>
                        <div class="kpi-sub" id="ov-lat-p95">P95: -- ms</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">Worker Process CPU</div>
                        <div class="kpi-value" id="ov-cpu">-- %</div>
                        <div class="kpi-sub" id="ov-ram">RAM: -- MB</div>
                    </div>
                </div>

                <div class="panel">
                    <div class="panel-header">
                        <div class="panel-title"><span>🕒</span> Recent Activity Feed</div>
                        <span style="font-size: 12px; color: var(--text-dim);" id="ov-recent-count">Showing last 5 events</span>
                    </div>
                    <table>
                        <thead>
                            <tr>
                                <th>Face Crop</th>
                                <th>Visitor ID</th>
                                <th>Event Type</th>
                                <th>Video Time (s)</th>
                                <th>Bounding Box</th>
                                <th>Logged Rel Path</th>
                            </tr>
                        </thead>
                        <tbody id="ov-events-tbody">
                            <tr><td colspan="6" style="text-align: center;">Loading activity...</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>

            <!-- TAB 2: LIVE MONITORING -->
            <div id="tab-live" class="view-panel">
                <div class="live-monitor-grid">
                    <div class="feed-container">
                        <img id="live-feed-img" class="feed-img" src="/api/live_frame" alt="Surveillance Preview">
                        <div class="feed-overlay">
                            <span style="color: var(--green);">● CAM-01</span>
                            <span id="feed-fps-tag">0.0 FPS</span>
                            <span id="feed-time-tag">t=0.00s</span>
                        </div>
                        <div class="feed-watermark">VISION SURVEILLANCE CPU ENGINE</div>
                    </div>
                    <div>
                        <div class="panel">
                            <div class="panel-header">
                                <div class="panel-title"><span>📡</span> Stream Telemetry</div>
                            </div>
                            <div style="display: flex; flex-direction: column; gap: 12px; font-size: 13px;">
                                <div style="display: flex; justify-content: space-between;">
                                    <span style="color: var(--text-dim);">Pipeline State:</span>
                                    <span id="live-state" style="font-weight: 700; color: var(--teal);">IDLE</span>
                                </div>
                                <div style="display: flex; justify-content: space-between;">
                                    <span style="color: var(--text-dim);">Frames Processed:</span>
                                    <span id="live-frames-proc">0</span>
                                </div>
                                <div style="display: flex; justify-content: space-between;">
                                    <span style="color: var(--text-dim);">Frames Read:</span>
                                    <span id="live-frames-read">0</span>
                                </div>
                                <div style="display: flex; justify-content: space-between;">
                                    <span style="color: var(--text-dim);">Current Latency:</span>
                                    <span id="live-lat-curr">0 ms</span>
                                </div>
                                <div style="display: flex; justify-content: space-between;">
                                    <span style="color: var(--text-dim);">Active Tracks in Frame:</span>
                                    <span id="live-active-tracks" style="font-weight: 700; color: var(--cyan);">0</span>
                                </div>
                                <div style="display: flex; justify-content: space-between;">
                                    <span style="color: var(--text-dim);">Worker Process PID:</span>
                                    <span id="live-worker-pid" style="font-family: monospace;">N/A</span>
                                </div>
                            </div>
                        </div>

                        <div class="panel">
                            <div class="panel-header">
                                <div class="panel-title"><span>🎯</span> Detection & Model Config</div>
                            </div>
                            <div style="font-size: 12px; color: var(--text-muted); line-height: 1.6;">
                                • Model 1: <strong>YOLOv8n-face</strong> (ONNX CPU)<br>
                                • Model 2: <strong>w600k_mbf ArcFace</strong> (ONNX CPU)<br>
                                • Preprocessing: Dynamic Canvas + Logit Pre-filter<br>
                                • Session Execution: <strong>ORT_SEQUENTIAL</strong><br>
                                • Memory Strategy: Prefetch Queue Depth 4
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- TAB 3: VISITOR ANALYTICS -->
            <div id="tab-visitors" class="view-panel">
                <div class="panel">
                    <div class="panel-header">
                        <div class="panel-title"><span>👥</span> Registered Visitor Intelligence</div>
                        <input type="text" id="visitor-search" class="search-bar" placeholder="Search Visitor ID..." oninput="renderVisitors()">
                    </div>
                    <table>
                        <thead>
                            <tr>
                                <th>Enrolled Face</th>
                                <th>Visitor ID</th>
                                <th>Total Visits</th>
                                <th>First Seen (Video s)</th>
                                <th>Last Seen (Video s)</th>
                                <th>Approx Dwell Time</th>
                                <th>Registered At</th>
                            </tr>
                        </thead>
                        <tbody id="visitors-tbody">
                            <tr><td colspan="7" style="text-align: center;">Loading visitor intelligence...</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>

            <!-- TAB 4: EVENT HISTORY -->
            <div id="tab-events" class="view-panel">
                <div class="panel">
                    <div class="panel-header">
                        <div class="panel-title"><span>📜</span> Event Audit Trail</div>
                        <div style="display: flex; gap: 10px;">
                            <input type="text" id="event-search" class="search-bar" placeholder="Filter by ID or type..." oninput="filterEvents()">
                            <a href="/api/export/csv" class="btn" download="events.csv">📥 Export CSV</a>
                            <a href="/api/export/jsonl" class="btn" download="events.jsonl">📥 Export JSONL</a>
                        </div>
                    </div>
                    <table>
                        <thead>
                            <tr>
                                <th>Crop</th>
                                <th>Event ID</th>
                                <th>Visitor ID</th>
                                <th>Action</th>
                                <th>Video Time (s)</th>
                                <th>Bounding Box</th>
                                <th>Created Timestamp</th>
                            </tr>
                        </thead>
                        <tbody id="events-tbody">
                            <tr><td colspan="7" style="text-align: center;">Loading event logs...</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>

            <!-- TAB 5: SYSTEM PERFORMANCE -->
            <div id="tab-performance" class="view-panel">
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-title">Average FPS</div>
                        <div class="kpi-value" id="perf-fps">--</div>
                        <div class="kpi-sub">End-to-end processing</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">Median Latency (P50)</div>
                        <div class="kpi-value" id="perf-p50">-- ms</div>
                        <div class="kpi-sub">Frame decode to event commit</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">Tail Latency (P95)</div>
                        <div class="kpi-value" id="perf-p95">-- ms</div>
                        <div class="kpi-sub" id="perf-max">Worst frame: -- ms</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">Worker Memory (RSS)</div>
                        <div class="kpi-value" id="perf-ram">-- MB</div>
                        <div class="kpi-sub" id="perf-ram-pct">-- % total system RAM</div>
                    </div>
                </div>

                <div class="panel">
                    <div class="panel-header">
                        <div class="panel-title"><span>📈</span> Throughput by Run Tenth (FPS Decay Audit)</div>
                    </div>
                    <div style="height: 180px; display: flex; align-items: flex-end; gap: 12px; padding: 20px 0;" id="perf-tenths-chart">
                        <div style="color: var(--text-dim); margin: auto;">Throughput tenths data will populate once recorded in metrics.json</div>
                    </div>
                </div>
            </div>

            <!-- TAB 6: SYSTEM HEALTH -->
            <div id="tab-health" class="view-panel">
                <div class="panel">
                    <div class="panel-header">
                        <div class="panel-title"><span>🛡️</span> Model Architecture & Integrity Audit</div>
                    </div>
                    <table>
                        <thead>
                            <tr>
                                <th>Component</th>
                                <th>File Path</th>
                                <th>Integrity Status</th>
                                <th>SHA256 Checksum</th>
                            </tr>
                        </thead>
                        <tbody id="health-models-tbody">
                            <tr><td colspan="4" style="text-align: center;">Checking models...</td></tr>
                        </tbody>
                    </table>
                </div>

                <div class="panel">
                    <div class="panel-header">
                        <div class="panel-title"><span>💾</span> Storage, Database & Memory Subsystem</div>
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; font-size: 13px;">
                        <div style="background: var(--bg-sidebar); padding: 14px; border-radius: 8px; border: 1px solid var(--border);">
                            <div style="color: var(--text-dim); margin-bottom: 4px;">SQLite Database</div>
                            <div style="font-weight: 700; color: #fff;" id="health-db-status">WAL Mode Active</div>
                            <div style="font-size: 11px; color: var(--text-muted); margin-top: 4px;" id="health-db-size">Size: --</div>
                        </div>
                        <div style="background: var(--bg-sidebar); padding: 14px; border-radius: 8px; border: 1px solid var(--border);">
                            <div style="color: var(--text-dim); margin-bottom: 4px;">Storage Consistency</div>
                            <div style="font-weight: 700; color: var(--green);" id="health-storage-status">Atomic Outbox Active</div>
                            <div style="font-size: 11px; color: var(--text-muted); margin-top: 4px;" id="health-crops-count">Face Crops: --</div>
                        </div>
                        <div style="background: var(--bg-sidebar); padding: 14px; border-radius: 8px; border: 1px solid var(--border);">
                            <div style="color: var(--text-dim); margin-bottom: 4px;">Disk Available</div>
                            <div style="font-weight: 700; color: #fff;" id="health-disk-free">-- GB</div>
                            <div style="font-size: 11px; color: var(--text-muted); margin-top: 4px;">Workspace Volume</div>
                        </div>
                        <div style="background: var(--bg-sidebar); padding: 14px; border-radius: 8px; border: 1px solid var(--border);">
                            <div style="color: var(--text-dim); margin-bottom: 4px;">Hardware & Python Target</div>
                            <div style="font-weight: 700; color: var(--teal);" id="health-python">Python 3.11/3.12 Compatible</div>
                            <div style="font-size: 11px; color: var(--text-muted); margin-top: 4px;" id="health-cpu-threads">Logical Cores: --</div>
                        </div>
                    </div>
                </div>
            </div>

        </div>
    </main>

    <!-- Modal Lightbox -->
    <div id="image-modal" class="modal" onclick="closeModal()">
        <div class="modal-content" onclick="event.stopPropagation()">
            <img id="modal-img" class="modal-img" src="" alt="Face Crop Enlarged">
            <div id="modal-desc" style="font-size: 13px; color: var(--text-muted); margin-bottom: 12px;"></div>
            <button class="btn" style="width: 100%; justify-content: center;" onclick="closeModal()">Close</button>
        </div>
    </div>

    <script>
        let currentTab = 'overview';
        let cachedEvents = [];
        let cachedVisitors = [];
        let timer = null;

        function switchTab(tabId) {
            currentTab = tabId;
            document.querySelectorAll('.nav-item').forEach(el => {
                if (el.getAttribute('data-tab') === tabId) {
                    el.classList.add('active');
                } else {
                    el.classList.remove('active');
                }
            });
            document.querySelectorAll('.view-panel').forEach(el => el.classList.remove('active'));
            
            const targetPanel = document.getElementById(`tab-${tabId}`);
            if (targetPanel) {
                targetPanel.classList.add('active');
            }
            
            const titles = {
                overview: 'Overview Dashboard',
                live: 'Live Surveillance Monitoring',
                visitors: 'Visitor Analytics & Identity Gallery',
                events: 'Event Audit Trail',
                performance: 'System Performance & Resource Telemetry',
                health: 'System Health & Component Verification'
            };
            document.getElementById('view-title').innerText = titles[tabId] || 'Dashboard';
            if (window.location.hash !== `#${tabId}`) {
                history.replaceState(null, null, `#${tabId}`);
            }
            fetchData();
        }

        function openModal(imgSrc, title) {
            document.getElementById('modal-img').src = imgSrc;
            document.getElementById('modal-desc').innerText = title;
            document.getElementById('image-modal').classList.add('active');
        }

        function closeModal() {
            document.getElementById('image-modal').classList.remove('active');
        }

        async function fetchData() {
            try {
                const res = await fetch('/api/status');
                if (!res.ok) return;
                const data = await res.json();
                renderStatus(data);
                
                if (currentTab === 'visitors') {
                    fetchVisitors();
                } else if (currentTab === 'events') {
                    fetchEvents();
                } else if (currentTab === 'performance') {
                    fetchPerformance();
                } else if (currentTab === 'health') {
                    fetchHealth();
                }
            } catch (e) {
                console.error("API error", e);
            }
        }

        function renderStatus(d) {
            // Header
            document.getElementById('source-display').innerText = `Source: ${d.source || 'default'}`;
            const statusEl = document.getElementById('pipeline-status');
            statusEl.className = 'status-badge';
            if (d.status === 'running') {
                statusEl.classList.add('status-running');
                statusEl.innerText = 'Running';
            } else if (d.status === 'completed') {
                statusEl.classList.add('status-completed');
                statusEl.innerText = 'Completed';
            } else {
                statusEl.classList.add('status-idle');
                statusEl.innerText = 'Idle / Standby';
            }

            // Overview KPIs
            document.getElementById('ov-fps').innerText = d.fps ? `${d.fps} FPS` : '-- FPS';
            document.getElementById('ov-speedup').innerText = d.speedup ? `${d.speedup}x Baseline` : 'Running CPU Pipeline';
            document.getElementById('ov-visitors').innerText = d.unique_visitors ?? '--';
            document.getElementById('ov-events').innerText = d.total_events ?? '--';
            document.getElementById('ov-events-sub').innerText = `${d.entries || 0} entries, ${d.exits || 0} exits`;
            document.getElementById('ov-lat').innerText = d.latency_ms_p50 ? `${d.latency_ms_p50} ms` : '-- ms';
            document.getElementById('ov-lat-p95').innerText = `P95: ${d.latency_ms_p95 ?? '--'} ms`;
            document.getElementById('ov-cpu').innerText = (d.worker_cpu !== null && d.worker_cpu !== undefined) ? `${d.worker_cpu}%` : '-- %';
            document.getElementById('ov-ram').innerText = `RAM: ${d.worker_ram_mb ?? '--'} MB`;

            // Overview Recent Events
            const tbody = document.getElementById('ov-events-tbody');
            if (d.recent_events && d.recent_events.length > 0) {
                tbody.innerHTML = d.recent_events.slice(0, 5).map(ev => `
                    <tr>
                        <td><img class="crop-thumb" src="/${ev.crop}" alt="Face" onclick="openModal('/${ev.crop}', 'Visitor #${ev.face_id} (${ev.event})')"></td>
                        <td><strong style="color: var(--teal);">Visitor #${ev.face_id}</strong></td>
                        <td><span class="badge badge-${ev.event}">${ev.event}</span></td>
                        <td>${ev.video_time_s.toFixed(2)}s</td>
                        <td style="font-family: monospace;">[${ev.bbox.join(', ')}]</td>
                        <td style="font-size: 11px; color: var(--text-dim);">${ev.crop}</td>
                    </tr>
                `).join('');
            } else {
                tbody.innerHTML = '<tr><td colspan="6" style="text-align: center;">No events recorded yet.</td></tr>';
            }

            // Live tab details
            document.getElementById('live-state').innerText = d.status.toUpperCase();
            document.getElementById('live-frames-proc').innerText = d.frames_processed ?? 0;
            document.getElementById('live-frames-read').innerText = d.frames_read ?? 0;
            document.getElementById('live-lat-curr').innerText = d.latency_ms_curr ? `${d.latency_ms_curr} ms` : '-- ms';
            document.getElementById('live-active-tracks').innerText = d.active_tracks ?? 0;
            document.getElementById('live-worker-pid').innerText = d.worker_pid ?? 'N/A';
            document.getElementById('feed-fps-tag').innerText = d.fps ? `${d.fps} FPS` : '0.0 FPS';
            document.getElementById('feed-time-tag').innerText = `t=${(d.video_time_s || 0).toFixed(2)}s`;

            // Live frame cache bust if running
            if (d.status === 'running') {
                document.getElementById('live-feed-img').src = `/api/live_frame?t=${Date.now()}`;
            }
        }

        async function fetchVisitors() {
            try {
                const res = await fetch('/api/visitors');
                if (!res.ok) return;
                cachedVisitors = await res.json();
                renderVisitors();
            } catch (e) {
                console.error(e);
            }
        }

        function renderVisitors() {
            const query = (document.getElementById('visitor-search').value || '').toLowerCase();
            const filtered = cachedVisitors.filter(v => `visitor #${v.face_id}`.toLowerCase().includes(query) || `${v.face_id}`.includes(query));
            const tbody = document.getElementById('visitors-tbody');
            if (filtered.length > 0) {
                tbody.innerHTML = filtered.map(v => `
                    <tr>
                        <td><img class="crop-thumb" src="/${v.latest_crop}" alt="Face" onclick="openModal('/${v.latest_crop}', 'Visitor #${v.face_id}')"></td>
                        <td><strong style="color: var(--teal);">Visitor #${v.face_id}</strong></td>
                        <td><span class="badge" style="background: rgba(6, 182, 212, 0.2); color: var(--cyan);">${v.total_visits} Sightings</span></td>
                        <td>${v.first_seen_s.toFixed(2)}s</td>
                        <td>${v.last_seen_s.toFixed(2)}s</td>
                        <td>${(v.last_seen_s - v.first_seen_s).toFixed(1)}s</td>
                        <td style="font-size: 11px;">${v.created_at || 'Recorded'}</td>
                    </tr>
                `).join('');
            } else {
                tbody.innerHTML = '<tr><td colspan="7" style="text-align: center;">No visitors found.</td></tr>';
            }
        }

        async function fetchEvents() {
            try {
                const res = await fetch('/api/events');
                if (!res.ok) return;
                cachedEvents = await res.json();
                renderEventsList(cachedEvents);
            } catch (e) {
                console.error(e);
            }
        }

        function filterEvents() {
            const q = (document.getElementById('event-search').value || '').toLowerCase();
            const filtered = cachedEvents.filter(ev => 
                `${ev.face_id}`.includes(q) || 
                ev.event.toLowerCase().includes(q) || 
                ev.crop.toLowerCase().includes(q)
            );
            renderEventsList(filtered);
        }

        function renderEventsList(events) {
            const tbody = document.getElementById('events-tbody');
            if (events && events.length > 0) {
                tbody.innerHTML = events.map(ev => `
                    <tr>
                        <td><img class="crop-thumb" src="/${ev.crop}" alt="Crop" onclick="openModal('/${ev.crop}', 'Visitor #${ev.face_id} (${ev.event})')"></td>
                        <td style="font-family: monospace;">#${ev.id || '--'}</td>
                        <td><strong style="color: var(--teal);">Visitor #${ev.face_id}</strong></td>
                        <td><span class="badge badge-${ev.event}">${ev.event}</span></td>
                        <td>${ev.video_time_s.toFixed(2)}s</td>
                        <td style="font-family: monospace;">[${ev.bbox.join(', ')}]</td>
                        <td style="font-size: 11px;">${ev.created_at || '--'}</td>
                    </tr>
                `).join('');
            } else {
                tbody.innerHTML = '<tr><td colspan="7" style="text-align: center;">No events match your criteria.</td></tr>';
            }
        }

        async function fetchPerformance() {
            try {
                const res = await fetch('/api/performance');
                if (!res.ok) return;
                const p = await res.json();
                document.getElementById('perf-fps').innerText = p.fps ? `${p.fps} FPS` : '--';
                document.getElementById('perf-p50').innerText = p.latency_ms_p50 ? `${p.latency_ms_p50} ms` : '-- ms';
                document.getElementById('perf-p95').innerText = p.latency_ms_p95 ? `${p.latency_ms_p95} ms` : '-- ms';
                document.getElementById('perf-max').innerText = `Worst frame: ${p.latency_ms_max ?? '--'} ms`;
                document.getElementById('perf-ram').innerText = p.worker_ram_mb ? `${p.worker_ram_mb} MB` : '-- MB';
                document.getElementById('perf-ram-pct').innerText = `${p.worker_ram_percent ?? '--'}% of physical host memory`;

                const chartBox = document.getElementById('perf-tenths-chart');
                if (p.fps_by_tenth && p.fps_by_tenth.length > 0) {
                    const maxFps = Math.max(...p.fps_by_tenth, 1);
                    chartBox.innerHTML = p.fps_by_tenth.map((fps, idx) => {
                        const h = Math.round((fps / maxFps) * 120);
                        return `
                            <div style="flex: 1; display: flex; flex-direction: column; align-items: center; gap: 6px;">
                                <span style="font-size: 10px; color: var(--teal);">${fps}</span>
                                <div style="width: 100%; height: ${h}px; background: linear-gradient(to top, var(--teal), var(--cyan)); border-radius: 4px;"></div>
                                <span style="font-size: 9px; color: var(--text-dim);">T${idx+1}</span>
                            </div>
                        `;
                    }).join('');
                }
            } catch (e) {
                console.error(e);
            }
        }

        async function fetchHealth() {
            try {
                const res = await fetch('/api/health');
                if (!res.ok) return;
                const h = await res.json();
                
                const tbody = document.getElementById('health-models-tbody');
                tbody.innerHTML = h.models.map(m => `
                    <tr>
                        <td><strong>${m.name}</strong></td>
                        <td style="font-family: monospace; font-size: 11px;">${m.path}</td>
                        <td>
                            <span class="badge" style="${m.valid ? 'background: var(--green-glow); color: var(--green);' : 'background: rgba(239, 68, 68, 0.2); color: var(--red);'}">
                                ${m.valid ? 'VERIFIED PASS' : 'CHECKSUM MISMATCH'}
                            </span>
                        </td>
                        <td style="font-family: monospace; font-size: 11px; color: var(--text-dim);">${m.sha256}</td>
                    </tr>
                `).join('');

                document.getElementById('health-db-status').innerText = h.sqlite.integrity;
                document.getElementById('health-db-size').innerText = `Size: ${h.sqlite.size_kb} KB | Journal: ${h.sqlite.journal_mode}`;
                document.getElementById('health-crops-count').innerText = `Face Crops on Disk: ${h.storage.crops_count}`;
                document.getElementById('health-disk-free').innerText = `${h.storage.disk_free_gb} GB`;
                document.getElementById('health-cpu-threads').innerText = `Logical Cores: ${h.system.cpu_count}`;
            } catch (e) {
                console.error(e);
            }
        }

        function updateClock() {
            const now = new Date();
            document.getElementById('clock-display').innerText = now.toTimeString().split(' ')[0];
        }
        setInterval(updateClock, 1000);
        updateClock();

        function setupTimer() {
            if (timer) clearInterval(timer);
            const val = parseInt(document.getElementById('refresh-interval').value);
            if (val > 0) {
                timer = setInterval(fetchData, val);
            }
        }
        function handleHash() {
            const h = (window.location.hash || '').replace('#', '');
            if (['overview', 'live', 'visitors', 'events', 'performance', 'health'].includes(h)) {
                switchTab(h);
            }
        }
        window.addEventListener('hashchange', handleHash);
        document.getElementById('refresh-interval').addEventListener('change', setupTimer);
        setupTimer();
        handleHash();
        fetchData();
    </script>
</body>
</html>
"""


def compute_sha256(filepath):
    if not os.path.exists(filepath):
        return None
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class VisionHandler(http.server.BaseHTTPRequestHandler):
    out_dir = Path("out")

    def log_message(self, format, *args):
        # Suppress noisy HTTP request logging in console
        pass

    def send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path.rstrip("/")
        query = urllib.parse.parse_qs(url.query)

        if path == "" or path == "/index.html":
            body = VISION_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/status":
            self.handle_status()
            return

        if path == "/api/live_frame":
            self.handle_live_frame()
            return

        if path == "/api/visitors":
            self.handle_visitors()
            return

        if path == "/api/events":
            self.handle_events(query)
            return

        if path == "/api/performance":
            self.handle_performance()
            return

        if path == "/api/health":
            self.handle_health()
            return

        if path == "/api/export/csv":
            self.handle_export_csv()
            return

        if path == "/api/export/jsonl":
            self.handle_export_jsonl()
            return

        # Serve static crop images: /logs/...
        if path.startswith("/logs"):
            file_path = self.out_dir / path.lstrip("/")
            if file_path.exists() and file_path.is_file():
                try:
                    data = file_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                except OSError:
                    pass

        self.send_response(404)
        self.end_headers()

    def handle_status(self):
        live_file = self.out_dir / ".live_status.json"
        scorecard_file = self.out_dir / "scorecard.json"
        metrics_file = self.out_dir / "metrics.json"

        data = {
            "status": "idle",
            "source": str(self.out_dir),
            "fps": None,
            "speedup": None,
            "unique_visitors": 0,
            "total_events": 0,
            "entries": 0,
            "exits": 0,
            "latency_ms_p50": None,
            "latency_ms_p95": None,
            "latency_ms_curr": None,
            "frames_processed": 0,
            "frames_read": 0,
            "video_time_s": 0.0,
            "worker_pid": None,
            "worker_cpu": None,
            "worker_ram_mb": None,
            "active_tracks": 0,
            "recent_events": [],
        }

        # 1. Read live telemetry if counter process is actively running
        if live_file.exists():
            try:
                live = json.loads(live_file.read_text(encoding="utf-8"))
                data.update({
                    "status": live.get("status", "running"),
                    "fps": live.get("fps"),
                    "latency_ms_p50": live.get("latency_ms_p50"),
                    "latency_ms_curr": live.get("latency_ms_curr"),
                    "frames_processed": live.get("frames_processed", 0),
                    "frames_read": live.get("frames_read", 0),
                    "video_time_s": live.get("video_time_s", 0.0),
                    "active_tracks": live.get("active_tracks", 0),
                    "unique_visitors": live.get("unique_visitors", 0),
                    "worker_pid": live.get("pid"),
                })
                # Check if worker PID is still active on system
                pid = live.get("pid")
                if pid and psutil and psutil.pid_exists(pid):
                    try:
                        proc = psutil.Process(pid)
                        data["worker_cpu"] = round(proc.cpu_percent(interval=None), 1)
                        data["worker_ram_mb"] = round(proc.memory_info().rss / (1024 * 1024), 1)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                elif live.get("status") == "completed":
                    data["worker_cpu"] = 0.0
            except (json.JSONDecodeError, OSError):
                pass

        # 2. Read final scorecard / metrics if finished
        if scorecard_file.exists():
            try:
                sc = json.loads(scorecard_file.read_text(encoding="utf-8"))
                if data["status"] != "running":
                    data["status"] = "completed"
                    data["fps"] = sc.get("speed", {}).get("fps")
                    data["speedup"] = sc.get("baseline", {}).get("speedup")
                    data["latency_ms_p50"] = sc.get("latency_ms", {}).get("p50")
                    data["latency_ms_p95"] = sc.get("latency_ms", {}).get("p95")
                    data["worker_ram_mb"] = sc.get("memory", {}).get("peak")
                    data["worker_cpu"] = 0.0
            except (json.JSONDecodeError, OSError):
                pass

        # 3. Read SQLite for visitors and recent events
        db_path = self.out_dir / "visitors.db"
        if db_path.exists():
            try:
                conn = sqlite3.connect(db_path, timeout=1.0)
                cur = conn.cursor()
                data["unique_visitors"] = cur.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
                data["total_events"] = cur.execute("SELECT COUNT(*) FROM events").fetchone()[0]
                data["entries"] = cur.execute("SELECT COUNT(*) FROM events WHERE event = 'entry'").fetchone()[0]
                data["exits"] = cur.execute("SELECT COUNT(*) FROM events WHERE event = 'exit'").fetchone()[0]
                
                rows = cur.execute(
                    "SELECT id, face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at "
                    "FROM events ORDER BY id DESC LIMIT 10"
                ).fetchall()
                data["recent_events"] = [
                    {
                        "id": r[0],
                        "face_id": r[1],
                        "event": r[2],
                        "video_time_s": r[3],
                        "bbox": [r[4], r[5], r[6], r[7]],
                        "crop": r[8],
                        "created_at": r[9],
                    }
                    for r in rows
                ]
                conn.close()
            except sqlite3.Error:
                pass

        self.send_json(data)

    def handle_live_frame(self):
        live_frame = self.out_dir / ".live_frame.jpg"
        if live_frame.exists():
            try:
                data = live_frame.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.end_headers()
                self.wfile.write(data)
                return
            except OSError:
                pass

        # Fallback dark placeholder SVG if no frame preview yet
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360" viewBox="0 0 640 360">'
            '<rect width="640" height="360" fill="#080c14"/>'
            '<circle cx="320" cy="180" r="40" fill="none" stroke="#1f2c47" stroke-width="2"/>'
            '<text x="320" y="185" fill="#64748b" font-family="sans-serif" font-size="14" text-anchor="middle">'
            'FEED OFFLINE / AWAITING STREAM'
            '</text></svg>'
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "image/svg+xml")
        self.send_header("Content-Length", str(len(svg)))
        self.end_headers()
        self.wfile.write(svg)

    def handle_visitors(self):
        db_path = self.out_dir / "visitors.db"
        visitors = []
        if db_path.exists():
            try:
                conn = sqlite3.connect(db_path, timeout=1.0)
                cur = conn.cursor()
                rows = cur.execute(
                    "SELECT f.face_id, f.created_video_s, f.created_at, "
                    "(SELECT COUNT(*) FROM events e WHERE e.face_id = f.face_id), "
                    "(SELECT MAX(e.video_time_s) FROM events e WHERE e.face_id = f.face_id), "
                    "(SELECT e.crop FROM events e WHERE e.face_id = f.face_id ORDER BY e.id DESC LIMIT 1) "
                    "FROM faces f ORDER BY f.face_id"
                ).fetchall()
                for r in rows:
                    visitors.append({
                        "face_id": r[0],
                        "first_seen_s": r[1] or 0.0,
                        "created_at": r[2],
                        "total_visits": r[3] or 1,
                        "last_seen_s": r[4] if r[4] is not None else (r[1] or 0.0),
                        "latest_crop": r[5] or "",
                    })
                conn.close()
            except sqlite3.Error:
                pass
        self.send_json(visitors)

    def handle_events(self, query):
        db_path = self.out_dir / "visitors.db"
        events = []
        if db_path.exists():
            try:
                conn = sqlite3.connect(db_path, timeout=1.0)
                cur = conn.cursor()
                rows = cur.execute(
                    "SELECT id, face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at "
                    "FROM events ORDER BY id DESC LIMIT 500"
                ).fetchall()
                for r in rows:
                    events.append({
                        "id": r[0],
                        "face_id": r[1],
                        "event": r[2],
                        "video_time_s": r[3],
                        "bbox": [r[4], r[5], r[6], r[7]],
                        "crop": r[8],
                        "created_at": r[9],
                    })
                conn.close()
            except sqlite3.Error:
                pass
        self.send_json(events)

    def handle_performance(self):
        metrics_file = self.out_dir / "metrics.json"
        scorecard_file = self.out_dir / "scorecard.json"
        live_file = self.out_dir / ".live_status.json"

        perf = {
            "fps": None,
            "latency_ms_p50": None,
            "latency_ms_p95": None,
            "latency_ms_max": None,
            "fps_by_tenth": [],
            "worker_ram_mb": None,
            "worker_ram_percent": None,
        }

        if metrics_file.exists():
            try:
                m = json.loads(metrics_file.read_text(encoding="utf-8"))
                perf.update({
                    "fps": m.get("fps"),
                    "latency_ms_p50": m.get("latency_ms_p50"),
                    "latency_ms_p95": m.get("latency_ms_p95"),
                    "latency_ms_max": m.get("latency_ms_max"),
                    "fps_by_tenth": m.get("fps_by_tenth", []),
                })
            except (json.JSONDecodeError, OSError):
                pass

        if scorecard_file.exists():
            try:
                sc = json.loads(scorecard_file.read_text(encoding="utf-8"))
                perf["worker_ram_mb"] = sc.get("memory", {}).get("peak")
                if perf["worker_ram_mb"] is not None and psutil:
                    perf["worker_ram_percent"] = round((perf["worker_ram_mb"] / (psutil.virtual_memory().total / (1024 * 1024))) * 100, 1)
            except (json.JSONDecodeError, OSError):
                pass

        self.send_json(perf)

    def handle_health(self):
        models_info = []
        for model_name, expected_hashes in EXPECTED_CHECKSUMS.items():
            model_path = Path("models") / model_name
            actual_hash = compute_sha256(model_path) if model_path.exists() else "MISSING"
            is_valid = actual_hash in expected_hashes if isinstance(expected_hashes, list) else (actual_hash == expected_hashes)
            models_info.append({
                "name": model_name,
                "path": str(model_path),
                "valid": is_valid,
                "sha256": actual_hash[:16] + "..." if actual_hash else "None",
            })

        sqlite_info = {
            "integrity": "OK",
            "journal_mode": "WAL",
            "size_kb": 0,
        }
        db_path = self.out_dir / "visitors.db"
        if db_path.exists():
            sqlite_info["size_kb"] = round(db_path.stat().st_size / 1024, 1)
            try:
                conn = sqlite3.connect(db_path, timeout=1.0)
                cur = conn.cursor()
                res = cur.execute("PRAGMA integrity_check").fetchone()
                sqlite_info["integrity"] = res[0] if res else "UNKNOWN"
                jm = cur.execute("PRAGMA journal_mode").fetchone()
                sqlite_info["journal_mode"] = jm[0] if jm else "UNKNOWN"
                conn.close()
            except sqlite3.Error as e:
                sqlite_info["integrity"] = str(e)

        crops_count = len(list((self.out_dir / "logs").rglob("*.jpg"))) if (self.out_dir / "logs").exists() else 0
        total, used, free = shutil.disk_usage(".")

        data = {
            "models": models_info,
            "sqlite": sqlite_info,
            "storage": {
                "crops_count": crops_count,
                "disk_free_gb": round(free / (1024**3), 1),
            },
            "system": {
                "cpu_count": psutil.cpu_count() if psutil else os.cpu_count() or 4,
                "python": sys.version.split()[0],
            },
        }
        self.send_json(data)

    def handle_export_csv(self):
        db_path = self.out_dir / "visitors.db"
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["id", "face_id", "event", "video_time_s", "x1", "y1", "x2", "y2", "crop", "created_at"])
        if db_path.exists():
            try:
                conn = sqlite3.connect(db_path)
                cur = conn.cursor()
                for row in cur.execute("SELECT id, face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at FROM events ORDER BY id"):
                    writer.writerow(row)
                conn.close()
            except sqlite3.Error:
                pass
        body = output.getvalue().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/csv")
        self.send_header("Content-Disposition", 'attachment; filename="events.csv"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_export_jsonl(self):
        jsonl_path = self.out_dir / "events.jsonl"
        body = jsonl_path.read_bytes() if jsonl_path.exists() else b""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Disposition", 'attachment; filename="events.jsonl"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description="VISION — Visitor Intelligence System Monitoring Dashboard")
    parser.add_argument("--out", default="out", help="Output directory where visitor counter writes logs and SQLite DB")
    parser.add_argument("--port", type=int, default=8000, help="HTTP server port (default 8000)")
    args = parser.parse_args()

    VisionHandler.out_dir = Path(args.out)
    server = http.server.ThreadingHTTPServer(("0.0.0.0", args.port), VisionHandler)
    print("=" * 70)
    print("  VISION — Visitor Intelligence System")
    print(f"  Surveillance Observability Server active at: http://localhost:{args.port}/")
    print(f"  Monitoring Directory: {args.out}/")
    print("=" * 70)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nVISION dashboard stopped cleanly.")


if __name__ == "__main__":
    main()
