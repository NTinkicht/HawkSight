"""Tests for Sanad's ears and mouth that need no microphone or model."""

import io
import unittest
import wave
from unittest import mock

import numpy as np

from sanad.voice import Ears, Mouth, is_arabic, read_wav, speakable


class FakeWhisper:
    def __init__(self, chances, *segments):
        self._chances, self._segments = chances, segments
        self.language = None

    def detect_language(self, audio):
        return self._chances[0][0], self._chances[0][1], self._chances

    def transcribe(self, audio, language, **_):
        self.language = language
        return iter(self._segments), None


def segment(text, no_speech=0.1):
    return mock.Mock(text=text, no_speech_prob=no_speech)


class EarsTest(unittest.TestCase):
    def transcribe(self, *args):
        ears = Ears()
        ears._model = FakeWhisper(*args)
        return ears.transcribe(np.zeros(16000, np.float32)), ears._model

    def test_arabic_taken_for_persian_is_still_arabic(self):
        text, model = self.transcribe(
            [("fa", 0.6), ("ar", 0.3), ("en", 0.05)], segment(" مرحبا "))
        self.assertEqual((text, model.language), ("مرحبا", "ar"))

    def test_segments_that_are_probably_noise_are_dropped(self):
        text, _ = self.transcribe(
            [("en", 0.9)], segment("start the camera"),
            segment("thanks for watching", 0.9))
        self.assertEqual(text, "start the camera")


class MouthTest(unittest.TestCase):
    def test_language_follows_the_first_letter(self):
        self.assertTrue(is_arabic("1. الكاميرا on"))
        self.assertFalse(is_arabic("Hi, I am سند"))

    def test_symbols_and_error_details_are_not_spoken(self):
        self.assertEqual(speakable("🎤 Camera: **on** [errno 5]\nOk"),
                         "Camera: on Ok")

    def test_read_wav(self):
        raw = io.BytesIO()
        with wave.open(raw, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(22050)
            out.writeframes(np.arange(5, dtype=np.int16).tobytes())
        samples, rate = read_wav(raw.getvalue())
        self.assertEqual((samples.shape, rate), ((5, 1), 22050))

    def test_only_the_newest_speech_is_played(self):
        mouth, device = Mouth(), mock.Mock()
        with mock.patch("sanad.voice._sounddevice", return_value=device), \
                mock.patch("threading.Thread") as thread, \
                mock.patch.object(mouth, "synthesize", lambda t: (t, 1)):
            mouth.say("old", print)
            mouth.say("new", print)
            for call in thread.call_args_list:
                call.kwargs["target"]()
        device.play.assert_called_once_with("new", 1)


if __name__ == "__main__":
    unittest.main()
