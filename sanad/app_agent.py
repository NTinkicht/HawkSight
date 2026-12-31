"""SanadAppAgent — lightweight agent for the tkinter GUI.

Unlike the full SanadAgent, this version:
- Takes text input only (no microphone)
- Reads detection results from the existing SystemController
  instead of opening its own camera
- Answers with a local AI model (sanad/brain.py), falling back to keywords
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Callable, Optional

from sanad.audit import AuditEntry, AuditLogger
from sanad.brain import DEFAULT_MODEL, BrainUnavailable, SanadBrain
from sanad.intent import parse


class SanadAppAgent:
    """Sanad companion wired into the running HawkSight app."""

    def __init__(self):
        try:
            self._audit = AuditLogger()
        except Exception:
            self._audit = None
        self._brain = SanadBrain()
        self._told_offline = False
        self.basic_detector = False      # True: stock model, spots bottles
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

    @property
    def latest(self) -> tuple[int, float]:
        return self._last_count, self._last_conf

    def set_camera_running(self, running: bool) -> None:
        self._camera_running = running
        self.feed_detection(0, 0.0)      # never report an old session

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

        self._record(start, text, intent.tool_id, intent.tool_id, response)
        return response

    def answer(self, text: str, facts: Callable[[], str],
               press: Callable[[str], str]) -> str:
        """Answer with the local AI model, or with the simple keyword replies
        when it isn't available. Slow: call it from a background thread."""
        start = time.time()
        try:
            response = self._brain.ask(text, facts, press)
        except BrainUnavailable as exc:
            response = self.process(text)
            if not self._told_offline:
                self._told_offline = True
                response += ("\n\n(Basic mode: my AI brain is not available. "
                             "Install Ollama, then run: "
                             f"ollama pull {DEFAULT_MODEL})\n[{exc}]")
            return response
        self._told_offline = False
        self._record(start, text, "ai_chat", None, response)
        return response

    def _record(self, start, text, intent, tool, response) -> None:
        if self._audit:
            try:
                self._audit.log(AuditEntry(
                    timestamp=start, query=text, intent=intent,
                    tool_used=tool, response=response,
                    duration_ms=(time.time() - start) * 1000))
            except Exception:
                pass  # audit is best-effort

    def record_action(self, name: str, result: str) -> None:
        self._record(time.time(), "", "button", name, result)

    # ── Handlers ──────────────────────────────────────────────────────

    def _handle_detect(self) -> str:
        """Read the latest detection from the fed data."""
        if not self._camera_running:
            return ("The camera is off. Press Start to begin detection, "
                    "then ask me again.")

        count = self._last_count
        conf = self._last_conf
        note = ("\nNote: the basic detector is in use. It spots bottles, "
                "not gas cylinders." if self.basic_detector else "")

        if count == 0:
            return ("No gas cylinders spotted in view right now. "
                    "That does not mean the area is safe." + note)
        elif count == 1:
            return (f"Alert: 1 gas cylinder detected "
                    f"({conf:.0%} confidence)." + note)
        else:
            return (f"Alert: {count} gas cylinders detected. "
                    f"Highest confidence: {conf:.0%}." + note)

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
