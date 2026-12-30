"""HawkSight Live — real camera + YOLO detection + Sanad AI.

Modes:
    python demo_app.py              # real camera + YOLO (default)
    python demo_app.py --demo       # simulated (no camera/YOLO needed)
    python demo_app.py --source 1   # camera index 1
    python demo_app.py --source path/to/video.mp4

Then open http://localhost:5000 in your browser.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

# ── Sanad agent ──────────────────────────────────────────────────
from sanad.agent import SanadAgent

app = Flask(__name__, template_folder="demo/templates",
            static_folder="demo/static")

# ── Globals ──────────────────────────────────────────────────────
agent: SanadAgent | None = None
camera_lock = threading.Lock()
cap: cv2.VideoCapture | None = None
detection_model = None
tracker = None
latest_detections: list[dict] = []
demo_mode = False
video_source = 0  # camera index or file path

# Incident state
incident_state = {
    "cylinders_total": 0,
    "scan_count": 0,
    "alerts": [],
    "start_time": None,
}


# ── Setup ────────────────────────────────────────────────────────

def load_yolo():
    """Load the HawkSight YOLO model."""
    global detection_model, tracker
    try:
        from src.core import DEFAULT_MODEL, DetectionModel, ObjectTracker
        detection_model = DetectionModel(str(DEFAULT_MODEL.path), conf=0.65)
        detection_model.load()
        tracker = ObjectTracker()
        print("[+] YOLO model loaded:", DEFAULT_MODEL.path)
        return True
    except Exception as e:
        print(f"[!] Cannot load YOLO: {e}")
        print("    Run with --demo for simulated mode")
        return False


def open_camera(source=0):
    """Open the camera or video file."""
    global cap
    import sys
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, backend)
    else:
        cap = cv2.VideoCapture(source)

    if cap and cap.isOpened():
        # Try to set a reasonable resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[+] Camera opened: {w}x{h}")
        return True
    else:
        print(f"[!] Cannot open camera/source: {source}")
        return False


def get_agent() -> SanadAgent:
    global agent
    if agent is None:
        agent = SanadAgent(voice=False, demo=demo_mode)
        agent.setup()
        incident_state["start_time"] = time.time()
    return agent


# ── Detection + Drawing ─────────────────────────────────────────

def draw_detections(frame, boxes, confidences):
    """Draw HawkSight-style bounding boxes on the frame."""
    for box, conf in zip(boxes, confidences):
        x1, y1, x2, y2 = [int(v) for v in box]
        # Color based on confidence
        color = (60, 76, 231) if conf > 0.85 else (53, 107, 255)  # BGR: red or orange

        # Main box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Corner marks
        cl = 15
        cv2.line(frame, (x1, y1), (x1 + cl, y1), color, 3)
        cv2.line(frame, (x1, y1), (x1, y1 + cl), color, 3)
        cv2.line(frame, (x2, y1), (x2 - cl, y1), color, 3)
        cv2.line(frame, (x2, y1), (x2, y1 + cl), color, 3)
        cv2.line(frame, (x1, y2), (x1 + cl, y2), color, 3)
        cv2.line(frame, (x1, y2), (x1, y2 - cl), color, 3)
        cv2.line(frame, (x2, y2), (x2 - cl, y2), color, 3)
        cv2.line(frame, (x2, y2), (x2, y2 - cl), color, 3)

        # Label background + text
        label = f"Gas Cylinder {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
        cv2.putText(frame, label, (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return frame


def add_hud(frame):
    """Add heads-up-display overlay (crosshair, timestamp, label)."""
    h, w = frame.shape[:2]

    # Crosshair
    cv2.line(frame, (w // 2 - 30, h // 2), (w // 2 + 30, h // 2),
             (160, 185, 29), 1)  # BGR teal
    cv2.line(frame, (w // 2, h // 2 - 30), (w // 2, h // 2 + 30),
             (160, 185, 29), 1)

    # Top-left: HawkSight label
    cv2.putText(frame, "HAWKSIGHT", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 185, 29), 1)

    # Timestamp
    ts = datetime.now().strftime("%H:%M:%S")
    cv2.putText(frame, ts, (w - 100, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 185, 29), 1)

    # REC indicator
    cv2.circle(frame, (12, 44), 5, (0, 0, 230), -1)
    cv2.putText(frame, "REC", (24, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 230), 1)

    return frame


def generate_frames():
    """Generator: read camera, run YOLO, yield MJPEG frames."""
    global latest_detections
    import random

    frame_count = 0

    while True:
        with camera_lock:
            if cap is None or not cap.isOpened():
                # Yield a black frame with error text
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "No camera feed", (180, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 255), 2)
                _, buf = cv2.imencode('.jpg', blank)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' +
                       buf.tobytes() + b'\r\n')
                time.sleep(0.5)
                continue

            ret, frame = cap.read()

        if not ret:
            # For video files, loop back
            if cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            time.sleep(0.03)
            continue

        frame_count += 1

        # Run detection every 3rd frame to save CPU
        if detection_model and tracker and frame_count % 3 == 0:
            try:
                raw_result = detection_model.predict(frame)
                tracked = tracker.update(raw_result)

                # Store for Sanad and dashboard
                latest_detections = [
                    {"confidence": round(c, 3), "box": b}
                    for b, c in zip(tracked.boxes, tracked.confidences)
                ]

                # Draw boxes on frame
                if tracked.count > 0:
                    frame = draw_detections(
                        frame, tracked.boxes, tracked.confidences)

            except Exception as e:
                cv2.putText(frame, f"Detection error: {e}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        elif demo_mode and frame_count % 90 == 0:
            # Demo mode: add random fake boxes to real camera feed
            h, w = frame.shape[:2]
            count = random.choice([0, 0, 0, 1, 1, 2])
            latest_detections = []
            for _ in range(count):
                x1 = random.randint(50, w - 200)
                y1 = random.randint(50, h - 200)
                x2 = x1 + random.randint(80, 150)
                y2 = y1 + random.randint(80, 150)
                conf = round(random.uniform(0.70, 0.98), 3)
                latest_detections.append(
                    {"confidence": conf, "box": (x1, y1, x2, y2)})

        # Draw any active detections (including from previous frames)
        if demo_mode and latest_detections:
            boxes = [d["box"] for d in latest_detections]
            confs = [d["confidence"] for d in latest_detections]
            frame = draw_detections(frame, boxes, confs)

        # HUD overlay
        frame = add_hud(frame)

        # Encode to JPEG
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               buffer.tobytes() + b'\r\n')

        time.sleep(0.03)  # ~30 fps cap


# ── Routes ───────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", demo_mode=demo_mode)


@app.route("/video_feed")
def video_feed():
    """MJPEG video stream — real camera with YOLO overlays."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/api/chat", methods=["POST"])
def chat():
    """Send a text command to Sanad, get a response."""
    data = request.get_json(force=True)
    text = data.get("message", "").strip()
    if not text:
        return jsonify({"error": "Empty message"}), 400

    a = get_agent()

    # For detection commands, use the real latest_detections if available
    if not demo_mode and detection_model and latest_detections:
        # Override Sanad's response with real detection data
        keywords = {"scan", "check", "detect", "cylinder", "look", "see"}
        if any(k in text.lower() for k in keywords):
            count = len(latest_detections)
            incident_state["scan_count"] += 1
            incident_state["cylinders_total"] += count
            if count > 0:
                confs = [d["confidence"] for d in latest_detections]
                avg_conf = sum(confs) / len(confs)
                response = (f"Live scan complete. {count} gas cylinder(s) "
                            f"detected in the camera feed "
                            f"(avg confidence: {avg_conf:.0%}).")
                incident_state["alerts"].append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "message": f"{count} cylinder(s) detected — LIVE",
                    "severity": "high" if count >= 2 else "medium",
                })
            else:
                response = "Live scan complete. No gas cylinders in view."
            return jsonify({
                "response": response,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            })

    # Fall through to Sanad agent for other queries
    response = a.process(text)

    # Update incident state if detection was run via Sanad
    if "detected" in response.lower():
        incident_state["scan_count"] += 1
        m = re.search(r"(\d+)\s+gas\s+cyl", response)
        if m:
            count = int(m.group(1))
            incident_state["cylinders_total"] += count
            if count > 0:
                incident_state["alerts"].append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "message": f"{count} cylinder(s) detected",
                    "severity": "high" if count >= 2 else "medium",
                })

    return jsonify({
        "response": response,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    })


@app.route("/api/status")
def status():
    """Return current incident state for the dashboard."""
    a = get_agent()
    uptime = 0
    if incident_state["start_time"]:
        uptime = int(time.time() - incident_state["start_time"])

    return jsonify({
        "cylinders_total": incident_state["cylinders_total"],
        "scan_count": incident_state["scan_count"],
        "alerts": incident_state["alerts"][-10:],
        "uptime_seconds": uptime,
        "tools_online": a._registry.count,
        "live_detections": len(latest_detections),
        "mode": "demo" if demo_mode else "live",
    })


@app.route("/api/detections")
def current_detections():
    """Return current frame detections for the dashboard."""
    return jsonify({
        "detections": latest_detections,
        "count": len(latest_detections),
        "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
    })


@app.route("/api/audit")
def audit_log():
    """Return the last N audit entries."""
    log_path = Path("logs/sanad_audit.jsonl")
    entries = []
    if log_path.exists():
        lines = log_path.read_text().strip().split("\n")
        for line in lines[-20:]:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return jsonify({"entries": entries})


# ── Main ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HawkSight Live Demo")
    parser.add_argument("--demo", action="store_true",
                        help="Run with simulated detections (no YOLO needed)")
    parser.add_argument("--source", default="0",
                        help="Camera index or video file path (default: 0)")
    parser.add_argument("--port", type=int, default=5000,
                        help="Server port (default: 5000)")
    args = parser.parse_args()

    # Parse source
    try:
        video_source = int(args.source)
    except ValueError:
        video_source = args.source

    demo_mode = args.demo

    print("\n" + "=" * 50)
    print("  HAWKSIGHT LIVE")
    print("=" * 50)

    if not demo_mode:
        # Load YOLO
        if not load_yolo():
            print("\n[!] Falling back to demo mode")
            demo_mode = True

    # Open camera
    if open_camera(video_source):
        print(f"[+] Video source: {video_source}")
    else:
        print(f"[!] No camera at index {video_source}")
        print("    The video panel will show 'No camera feed'")
        print("    Sanad chat still works\n")

    mode_label = "DEMO (simulated detections)" if demo_mode else "LIVE (real YOLO)"
    print(f"[+] Mode: {mode_label}")
    print(f"\n  Open http://localhost:{args.port}\n")
    print("=" * 50 + "\n")

    get_agent()  # pre-load
    app.run(debug=False, host="0.0.0.0", port=args.port, threaded=True)
