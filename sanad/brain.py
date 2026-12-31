"""SanadBrain — a local AI model (through Ollama) behind the Sanad chat.

Everything runs on this computer: the only address contacted is Ollama's
own local port. No extra Python packages are needed.

The model never sees the video. Before every answer it is given the live
facts from the detector, and it may ask the app to press a few buttons.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Callable

URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:4b-instruct"
MAX_HISTORY = 12     # messages remembered (6 questions and answers)
MAX_ROUNDS = 3       # model -> buttons -> model, at most this many times

# Skip any system proxy: this must stay on the local machine.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class BrainUnavailable(Exception):
    """Ollama isn't running, has no usable model, or failed to answer."""


SYSTEM_PROMPT = """You are Sanad (سند), the AI companion inside HawkSight, \
an app that spots gas cylinders in live camera or drone video for \
firefighters. You talk with the operator.

How to talk:
- Reply in the language of the operator's last message (Arabic or English).
- Be warm, natural and brief: one to three short sentences, plain text.
- You can also chat and answer general and fire-safety questions.

Rules that protect people:
- LIVE FACTS below are the only truth about the camera and detections. They \
override anything said earlier. Never guess or invent what the camera sees.
- You only get the number of cylinders and a confidence. You cannot see \
colours, people, fire, smoke, distance or position. Say so if asked.
- Zero detections means none was spotted in view, not that the area is safe. \
Never say a place is safe or clear to enter.
- Decisions belong to the incident commander and official procedures.
- Press a button (tool) only when the operator asks for that action, and \
never claim an action happened unless its tool result says so."""


def _tool(name: str, description: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {}}}}


TOOLS = {
    "start_camera": _tool("start_camera", "Turn the camera and detection on."),
    "stop_camera": _tool("stop_camera", "Turn the camera and detection off."),
    "take_screenshot": _tool("take_screenshot",
                             "Save a picture of the current camera view."),
}

# Losing the camera mid-incident is the costly mistake, so the model is only
# offered the stop button when the operator's own words ask for it.
_STOP_WORDS = re.compile(
    r"\b(stop|off|end|close|shut|pause|disable)\b"
    r"|وقف|اطف|أطف|طف|اغلق|أغلق|سكر", re.IGNORECASE)


def tools_for(text: str) -> dict:
    return {name: spec for name, spec in TOOLS.items()
            if name != "stop_camera" or _STOP_WORDS.search(text)}


class SanadBrain:
    def __init__(self, url: str = URL):
        self._url = url
        self._history: list[dict] = []

    # ── Talking to Ollama ─────────────────────────────────────────────

    def _call(self, path: str, body: dict | None = None,
              timeout: float = 120) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self._url + path, data=data,
            headers={"Content-Type": "application/json"})
        try:
            with _opener.open(request, timeout=timeout) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200]
            raise BrainUnavailable(f"Ollama said: {detail}") from exc
        except (OSError, ValueError) as exc:
            raise BrainUnavailable(str(exc)) from exc

    def find_model(self) -> str:
        """The recommended model if installed, else another Qwen model."""
        names = [m.get("name", "") for m in
                 self._call("/api/tags", timeout=3).get("models", [])]
        if DEFAULT_MODEL in names:
            return DEFAULT_MODEL
        for name in names:
            if name.startswith("qwen"):
                return name
        raise BrainUnavailable("no model installed")

    # ── One question, one answer ──────────────────────────────────────

    def ask(self, text: str, facts: Callable[[], str],
            press: Callable[[str], str]) -> str:
        """Answer *text*. `facts()` gives the live state as text; `press(name)`
        presses a button and says what happened. Both must be thread-safe."""
        model = self.find_model()
        tools = tools_for(text)
        turn = [{"role": "user", "content": text}]
        pressed: dict[str, str] = {}
        answer = ""
        for _ in range(MAX_ROUNDS):
            system = f"{SYSTEM_PROMPT}\n\nLIVE FACTS (right now):\n{facts()}"
            message = self._call("/api/chat", {
                "model": model,
                "messages": [{"role": "system", "content": system},
                             *self._history, *turn],
                "tools": list(tools.values()),
                "stream": False,
                "think": False,
                "keep_alive": "30m",
                "options": {"temperature": 0.3, "num_ctx": 4096,
                            "num_predict": 400},
            }).get("message", {})
            answer = self._clean(message.get("content") or "")
            calls = message.get("tool_calls") or []
            if not calls:
                break
            turn.append({"role": "assistant", "content": answer,
                         "tool_calls": calls})
            for call in calls:
                name = call.get("function", {}).get("name", "")
                if name not in tools:
                    result = "Not done: this button is not available."
                elif name in pressed:      # never press twice for one request
                    result = pressed[name]
                else:
                    result = pressed[name] = press(name)
                turn.append({"role": "tool", "tool_name": name,
                             "content": result})
            answer = ""
        if not answer:
            answer = " ".join(pressed.values())
        if not answer:
            raise BrainUnavailable("the model gave an empty answer")
        self._history += [{"role": "user", "content": text},
                          {"role": "assistant", "content": answer}]
        self._history = self._history[-MAX_HISTORY:]
        return answer

    @staticmethod
    def _clean(text: str) -> str:
        """Drop the model's private reasoning and Markdown stars."""
        text = re.sub(r"<think>.*?(</think>|\Z)", "", text, flags=re.DOTALL)
        return text.replace("**", "").strip()
