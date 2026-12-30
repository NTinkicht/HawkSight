"""Speech Input — microphone to text using Google Speech Recognition.

MVP version: uses the free google recognizer via SpeechRecognition lib.
Supports English and Arabic.
"""

from __future__ import annotations

from typing import Optional


class SpeechRecognizer:
    """Listens to the microphone and returns text."""

    def __init__(self, language: str = "en-US"):
        """
        Args:
            language: Recognition language code.
                      "en-US" for English, "ar-AE" for Arabic.
        """
        self._language = language
        self._recognizer = None
        self._microphone = None

    def setup(self) -> bool:
        """Initialize the recognizer and microphone. Returns True if ready."""
        try:
            import speech_recognition as sr
            self._recognizer = sr.Recognizer()
            self._microphone = sr.Microphone()
            # Adjust for ambient noise
            with self._microphone as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=1)
            return True
        except (ImportError, OSError) as e:
            print(f"Speech input not available: {e}")
            return False

    def listen(self, timeout: float = 5.0) -> Optional[str]:
        """Listen for speech and return the text, or None on failure.

        Args:
            timeout: Max seconds to wait for speech to start.
        """
        if self._recognizer is None or self._microphone is None:
            return None

        import speech_recognition as sr

        try:
            with self._microphone as source:
                audio = self._recognizer.listen(source, timeout=timeout,
                                                 phrase_time_limit=15)
            text = self._recognizer.recognize_google(audio,
                                                      language=self._language)
            return text.strip()
        except sr.WaitTimeoutError:
            return None
        except sr.UnknownValueError:
            return None
        except sr.RequestError as e:
            print(f"Speech recognition error: {e}")
            return None

    def set_language(self, language: str) -> None:
        """Switch recognition language (e.g. 'ar-AE' for Arabic)."""
        self._language = language
