"""SanadAgent — the core agent loop.

Sanad listens, interprets, finds the right tool, calls it, and speaks
the result. This is the brain of the MVP.

Execution loop (simplified from the full 7-step architecture):
  1. Interpret the request (intent parsing)
  2. Inspect tools (look up in registry)
  3. Assess risk (check tier — MVP: all OBSERVE, auto-approved)
  4. Execute via adapter
  5. Format and report back
  6. Log to audit trail
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Union

from sanad.audit import AuditEntry, AuditLogger
from sanad.intent import ParsedIntent, parse
from sanad.speech_input import SpeechRecognizer
from sanad.speech_output import ResponseSpeaker
from sanad.tool_registry import (
    Module, RiskTier, Tool, ToolRegistry, ToolStatus,
)
from tools.vision_adapter import VisionAdapter


class SanadAgent:
    """The Sanad agentic AI companion — MVP version.

    Supports voice or text input, invokes read-only tools, and responds
    with natural language (voice or text).
    """

    DEMO_VIDEO = "data/demo_video.mp4"

    def __init__(self, model_path: Optional[str] = None,
                 voice: bool = True, language: str = "en-US",
                 demo: bool = False):
        self._registry = ToolRegistry()
        self._audit = AuditLogger()
        self._voice = voice
        self._language = language
        self._demo = demo

        # Speech I/O (optional — falls back to text)
        self._ear = SpeechRecognizer(language=language)
        self._mouth = ResponseSpeaker()

        # Vision adapter
        self._vision = VisionAdapter(model_path=model_path, demo=demo)

    def setup(self) -> None:
        """Initialize all components. Call once before running."""
        # Load the vision model
        print("Loading detection model...")
        self._vision.load()
        print("Model loaded.")

        # Register the vision tool
        self._registry.register(Tool(
            id="vision.yolo_detect",
            name="Gas cylinder detection",
            module=Module.VISION,
            description="Detect gas cylinders in a camera feed or video "
                        "using the HawkSight YOLO model.",
            risk_tier=RiskTier.OBSERVE,
            adapter=self._vision.detect_from_source,
            status=ToolStatus.ONLINE,
        ))

        # Set up voice if requested
        if self._voice:
            if not self._ear.setup():
                print("Microphone not available — text input only.")
            if not self._mouth.setup():
                print("Speaker not available — text output only.")

        print(f"\nSanad is ready. {self._registry.count} tool(s) online.")

    def process(self, text: str) -> str:
        """Process a text command and return Sanad's response.

        This is the core agent loop — works with typed input.
        """
        start = time.time()

        # 1. Interpret
        intent = parse(text)

        # 2. Handle status queries
        if intent.tool_id == "_status":
            return self._handle_status()

        # 3. Handle unknown intent
        if intent.tool_id is None:
            response = ("I didn't understand that. Try asking me to "
                        "check for cylinders in the feed.")
            self._audit.log(AuditEntry(
                timestamp=start, query=text, response=response,
                duration_ms=(time.time() - start) * 1000,
            ))
            return response

        # 4. Look up the tool
        tool = self._registry.get(intent.tool_id)
        if tool is None or not tool.is_available():
            response = f"Tool {intent.tool_id} is not available right now."
            self._audit.log(AuditEntry(
                timestamp=start, query=text, intent=intent.tool_id,
                response=response,
                duration_ms=(time.time() - start) * 1000,
            ))
            return response

        # 5. Assess risk (MVP: everything is OBSERVE, auto-approved)
        # Future: check permissions and request approval for ACT tiers

        # 6. Execute
        try:
            # Resolve "demo" source to the demo video path
            params = dict(intent.params)
            if params.get("source") == "demo":
                params["source"] = self.DEMO_VIDEO

            result = self._registry.invoke(intent.tool_id, **params)
            response = result.get("summary", "Detection complete.")
        except Exception as e:
            response = f"Something went wrong: {e}"
            result = {"error": str(e)}

        # 7. Log
        elapsed = (time.time() - start) * 1000
        self._audit.log(AuditEntry(
            timestamp=start, query=text, intent=intent.tool_id,
            tool_used=intent.tool_id, result=result,
            response=response, duration_ms=elapsed,
        ))

        return response

    def listen_and_respond(self) -> Optional[str]:
        """One voice interaction cycle: listen → process → speak.

        Returns the response text, or None if nothing was heard.
        """
        text = self._ear.listen()
        if text is None:
            return None

        print(f"[You]: {text}")
        response = self.process(text)
        print(f"[Sanad]: {response}")
        self._mouth.speak(response)
        return response

    def run_voice_loop(self) -> None:
        """Continuous voice interaction loop. Ctrl+C to stop."""
        print("\nListening... (say 'stop' or press Ctrl+C to quit)\n")
        try:
            while True:
                result = self.listen_and_respond()
                if result and "stop" in (self._ear._language or ""):
                    break
        except KeyboardInterrupt:
            print("\nSanad signing off.")

    def _handle_status(self) -> str:
        tools = self._registry.list_tools()
        if not tools:
            return "No tools registered."
        lines = []
        for t in tools:
            status = "✓" if t.is_available() else "✗"
            lines.append(f"  {status} {t.name} ({t.id}) — {t.status.value}")
        return "Tools:\n" + "\n".join(lines)
