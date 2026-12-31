"""SanadAppAgent — lightweight agent for the tkinter GUI.

Unlike the full SanadAgent, this version:
- Takes text input only (no microphone)
- Reads detection results from the existing SystemController
  instead of opening its own camera
- Runs process() on a background thread so the UI stays responsive
"""

from __future__ import annotations

import time
import threading
from datetime import datetime
from typing import Callable, Optional

from sanad.audit import AuditEntry, AuditLogger
from sanad.intent import parse


class SanadAppAgent:
    """Sanad companion wired into the running HawkSight app."""

    def __init__(self):
        try:
            self._audit = AuditLogger()
        except Exception:
            self._audit = None
        self._controller = None          # set via attach()
        self._last_count: int = 0        # fed by the app's poll loop
        self._last_conf: float = 0.0
        self._camera_running: bool = False

    # ── Attach to the running detection pipeline ──────────────────────

    def attach(self, controller) -> None:
        """Bind to a running SystemController so Sanad can read its data."""
        self._controller = controller

    def feed_detection(self, count: int, best_confidence: float) -> None:
        """Called by the app every frame so Sanad always has fresh data."""
        self._last_count = count
        self._last_conf = best_confidence

    def set_camera_running(self, running: bool) -> None:
        self._camera_running = running

    # ── Process a text command ────────────────────────────────────────

    def process(self, text: str) -> str:
        """Interpret *text* and return a natural-language response."""
        start = time.time()
        intent = parse(text)

        # Status query
        if intent.tool_id == "_status":
            response = self._handle_status()
        elif intent.tool_id is None:
            response = self._handle_chat(text)
        elif intent.tool_id == "vision.yolo_detect":
            response = self._handle_detect()
        else:
            response = f"Tool {intent.tool_id} is not wired up yet."

        elapsed = (time.time() - start) * 1000
        if self._audit:
            try:
                self._audit.log(AuditEntry(
                    timestamp=start,
                    query=text,
                    intent=intent.tool_id,
                    tool_used=intent.tool_id if intent.tool_id else None,
                    response=response,
                    duration_ms=elapsed,
                ))
            except Exception:
                pass  # audit is best-effort
        return response

    def process_async(self, text: str, callback: Callable[[str], None]) -> None:
        """Run process() on a background thread, then call *callback* on result."""
        def _work():
            try:
                result = self.process(text)
            except Exception as exc:
                result = f"Sanad error: {exc}"
            callback(result)
        threading.Thread(target=_work, daemon=True).start()

    # ── Handlers ──────────────────────────────────────────────────────

    def _handle_detect(self) -> str:
        """Read the latest detection from the fed data."""
        if not self._camera_running:
            return ("The camera is off. Press Start to begin detection, "
                    "then ask me again.")

        count = self._last_count
        conf = self._last_conf

        if count == 0:
            return "All clear — no gas cylinders detected right now."
        elif count == 1:
            return (f"Alert: 1 gas cylinder detected "
                    f"({conf:.0%} confidence).")
        else:
            return (f"Alert: {count} gas cylinders detected. "
                    f"Highest confidence: {conf:.0%}.")

    def _handle_status(self) -> str:
        """Report system status."""
        cam = "active" if self._camera_running else "off"
        parts = [f"Camera: {cam}"]
        if self._camera_running and self._controller:
            fps = self._controller.fps
            parts.append(f"FPS: {fps:.1f}")
        parts.append("Vision tool: online")
        return " · ".join(parts)

    def _handle_chat(self, text: str) -> str:
        """Respond to general conversation."""
        low = text.lower().strip()

        # Greetings
        greetings = {"hi", "hello", "hey", "marhaba", "ahlan", "salam",
                     "السلام عليكم", "مرحبا", "اهلا"}
        if low in greetings or low.startswith(("hi ", "hello ", "hey ")):
            return ("Hello! I'm Sanad, your HawkSight companion. "
                    "Ask me to scan for cylinders or check status.")

        # Help
        if low in ("help", "?", "مساعدة"):
            return ("I can help with:\n"
                    "• \"scan\" or \"check\" — look for gas cylinders\n"
                    "• \"status\" — system status\n"
                    "• \"help\" — this message")

        return ("I'm not sure what you mean. Try \"scan\" to check "
                "for cylinders, or \"help\" to see what I can do.")
