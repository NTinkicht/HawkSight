"""HawkSight Live Demo — web-based demo of Sanad + detection.

Run:
    python demo_app.py

Then open http://localhost:5000 in your browser.
"""

from __future__ import annotations

import json
import random
import time
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request

# ── Sanad agent (demo mode) ──────────────────────────────────────
from sanad.agent import SanadAgent

app = Flask(__name__, template_folder="demo/templates",
            static_folder="demo/static")

# Global agent instance (demo mode — no YOLO needed)
agent: SanadAgent | None = None

# Simulated incident state
incident_state = {
    "cylinders_total": 0,
    "scan_count": 0,
    "alerts": [],
    "start_time": None,
}


def get_agent() -> SanadAgent:
    global agent
    if agent is None:
        agent = SanadAgent(voice=False, demo=True)
        agent.setup()
        incident_state["start_time"] = time.time()
    return agent


# ── Routes ────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """Send a text command to Sanad, get a response."""
    data = request.get_json(force=True)
    text = data.get("message", "").strip()
    if not text:
        return jsonify({"error": "Empty message"}), 400

    a = get_agent()
    response = a.process(text)

    # Update incident state if detection was run
    if "detected" in response.lower():
        incident_state["scan_count"] += 1
        # Parse cylinder count from response
        import re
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
        elif "no gas" in response.lower():
            incident_state["scan_count"] += 0  # already counted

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
        "alerts": incident_state["alerts"][-10:],  # last 10
        "uptime_seconds": uptime,
        "tools_online": a._registry.count,
    })


@app.route("/api/simulate-frame")
def simulate_frame():
    """Return a simulated detection frame for the video feed panel."""
    # Simulate a frame with random detections
    detections = []
    count = random.choices([0, 0, 1, 1, 2, 3], weights=[30, 30, 20, 10, 7, 3])[0]
    for _ in range(count):
        detections.append({
            "x": random.randint(80, 560),
            "y": random.randint(60, 340),
            "w": random.randint(60, 120),
            "h": random.randint(60, 120),
            "confidence": round(random.uniform(0.70, 0.98), 2),
            "label": "Gas Cylinder",
        })
    return jsonify({
        "detections": detections,
        "frame_id": random.randint(1000, 9999),
        "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
    })


@app.route("/api/audit")
def audit_log():
    """Return the last N audit entries."""
    log_path = Path("logs/sanad_audit.jsonl")
    entries = []
    if log_path.exists():
        lines = log_path.read_text().strip().split("\n")
        for line in lines[-20:]:  # last 20
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return jsonify({"entries": entries})


# ── Main ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🦅 HawkSight Live Demo")
    print("=" * 40)
    print("Open http://localhost:5000 in your browser")
    print("=" * 40, "\n")
    get_agent()  # pre-load
    app.run(debug=True, host="0.0.0.0", port=5000)
