"""Speech Output — text to voice using pyttsx3 (offline TTS).

MVP version: works offline, no API keys needed.
Future: upgrade to a more natural voice engine.
"""

from __future__ import annotations

from typing import Optional


class ResponseSpeaker:
    """Speaks Sanad's responses out loud."""

    def __init__(self, rate: int = 170):
        """
        Args:
            rate: Words per minute (default 170, natural pace).
        """
        self._engine = None
        self._rate = rate

    def setup(self) -> bool:
        """Initialize the TTS engine. Returns True if ready."""
        try:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self._rate)
            return True
        except Exception as e:
            print(f"Speech output not available: {e}")
            return False

    def speak(self, text: str) -> None:
        """Say the text out loud. Falls back to print if TTS unavailable."""
        if self._engine is not None:
            self._engine.say(text)
            self._engine.runAndWait()
        else:
            print(f"[Sanad]: {text}")

    def set_rate(self, rate: int) -> None:
        """Change speaking speed."""
        self._rate = rate
        if self._engine:
            self._engine.setProperty("rate", rate)
