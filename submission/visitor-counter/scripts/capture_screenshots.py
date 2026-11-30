"""Capture pixel-perfect screenshots of all six VISION operational views."""
import os
import subprocess
import time
from pathlib import Path

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE_DIR = Path(__file__).resolve().parents[1]
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
SCREENSHOTS_DIR.mkdir(exist_ok=True)

VIEWS = [
    ("vision_overview.png", "http://localhost:8000/#overview"),
    ("vision_live.png", "http://localhost:8000/#live"),
    ("vision_visitors.png", "http://localhost:8000/#visitors"),
    ("vision_events.png", "http://localhost:8000/#events"),
    ("vision_performance.png", "http://localhost:8000/#performance"),
    ("vision_health.png", "http://localhost:8000/#health"),
]

def main():
    for filename, url in VIEWS:
        out_file = SCREENSHOTS_DIR / filename
        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--window-size=1600,1050",
            "--virtual-time-budget=4000",
            f"--screenshot={out_file}",
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(f"Captured {filename}: {out_file.stat().st_size if out_file.exists() else 'FAILED'} bytes | {res.stderr.strip()}")

if __name__ == "__main__":
    main()
