"""Sanad's ears and mouth. Speech is handled on this computer: no recording
is saved or sent anywhere.

Ears:  microphone -> Whisper (faster-whisper) -> text, Arabic or English.
Mouth: text -> the voices built into Windows -> speakers.

Setup and test:  python -m sanad.voice
"""

from __future__ import annotations

import io
import queue
import re
import threading
import time
import wave
from typing import Callable, Optional

import numpy as np

RATE = 16000              # what Whisper expects
WHISPER = "small"         # smallest size that is usable in Arabic (~480 MB)
MAX_SECONDS = 20          # longest single question
WAIT_SECONDS = 7          # give up if nobody starts talking
END_SILENCE = 1.0         # this much quiet means the question is over

SETUP_HINT = ("Voice is not set up yet. In the HawkSight folder, run:\n"
              "python -m pip install -r requirements-voice.txt\n"
              "python -m sanad.voice")


class VoiceUnavailable(Exception):
    """Voice can't be used; the message is meant for the user."""


def is_arabic(text: str) -> bool:
    """Decided by the first letter, so "Hi, I'm سند" counts as English."""
    first = next((c for c in text if c.isalpha()), "")
    return "\u0600" <= first <= "\u06ff"


def _sounddevice():
    try:
        import sounddevice
        return sounddevice
    except (ImportError, OSError) as exc:
        raise VoiceUnavailable(SETUP_HINT) from exc


# ─── Listening ───────────────────────────────────────────────────────────────

class Ears:
    def __init__(self):
        self._model = None
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def finish(self):
        """The user pressed the button again: use what was said so far."""
        self._stop.set()

    def load(self, download: bool = False):
        """Load Whisper. Only setup downloads; the app never goes online."""
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel
                self._model = WhisperModel(WHISPER, device="cpu",
                                           compute_type="int8",
                                           local_files_only=not download)
            except Exception as exc:
                if download:
                    raise
                raise VoiceUnavailable(SETUP_HINT) from exc
            return self._model

    def listen(self, on_state: Callable[[str], None] = lambda _: None) -> str:
        """Record one question and return it as text ("" if nothing heard).
        on_state gets "listening", then "writing"."""
        self._stop.clear()
        # Load meanwhile, so the user can talk at once.
        threading.Thread(target=self._preload, daemon=True).start()
        audio = self.record(lambda: on_state("listening"))
        if audio is None:
            return ""
        on_state("writing")
        return self.transcribe(audio)

    def _preload(self):
        try:
            self.load()
        except VoiceUnavailable:
            pass                      # reported when it is really needed

    def record(self, on_open: Callable[[], None] = lambda: None
               ) -> Optional[np.ndarray]:
        sd = _sounddevice()
        chunks: queue.Queue = queue.Queue()
        try:
            stream = sd.InputStream(
                samplerate=RATE, channels=1, dtype="float32",
                callback=lambda data, *_: chunks.put(data[:, 0].copy()))
            stream.start()
        except Exception as exc:
            raise VoiceUnavailable(
                "I can't open the microphone. Check that one is connected and "
                "allowed in Windows Settings › Privacy & security › "
                f"Microphone.\n[{exc}]") from exc
        try:
            on_open()
            return self._until_quiet(chunks)
        finally:
            stream.stop()
            stream.close()

    def _until_quiet(self, chunks: queue.Queue) -> Optional[np.ndarray]:
        """Collect sound until the speaker has finished. None = no speech."""
        audio = np.zeros(0, np.float32)
        checked, last_sound = 0.0, time.monotonic()
        speech = None
        while True:
            parts = []
            while not chunks.empty():
                parts.append(chunks.get())
            if parts:
                audio = np.concatenate([audio, *parts])
                last_sound = time.monotonic()
            elif time.monotonic() - last_sound > 5:
                raise VoiceUnavailable("The microphone stopped sending sound.")
            length = len(audio) / RATE
            pressed = self._stop.is_set()
            if pressed or length - checked >= 0.3:
                checked = length
                speech = self._speech_span(audio)
                if speech is None:
                    if pressed or length > WAIT_SECONDS:
                        return None
                elif (pressed or length > MAX_SECONDS
                        or length - speech[1] > END_SILENCE):
                    start = max(speech[0] - 0.3, 0)
                    end = speech[1] + 0.3
                    return audio[int(start * RATE):int(end * RATE)]
            time.sleep(0.03)

    @staticmethod
    def _speech_span(audio: np.ndarray) -> Optional[tuple[float, float]]:
        """(start, end) of the speech in seconds, ignoring other noise."""
        if len(audio) < RATE // 4:
            return None
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps
        except ImportError as exc:
            raise VoiceUnavailable(SETUP_HINT) from exc
        spans = get_speech_timestamps(audio, VadOptions(
            min_speech_duration_ms=200, min_silence_duration_ms=300,
            speech_pad_ms=0))
        if not spans:
            return None
        return spans[0]["start"] / RATE, spans[-1]["end"] / RATE

    def transcribe(self, audio: np.ndarray) -> str:
        model = self.load()
        # Only these two languages: short Arabic is easily taken for Persian.
        _, _, chances = model.detect_language(audio)
        chances = dict(chances)
        language = max(("ar", "en"), key=lambda code: chances.get(code, 0))
        # No hint text is given to Whisper: with noise it could repeat the
        # hint, and a made-up "stop the camera" must never be acted on.
        segments, _ = model.transcribe(audio, language=language, beam_size=5,
                                       condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segments
                        if s.no_speech_prob < 0.6).strip()


# ─── Speaking ────────────────────────────────────────────────────────────────

def speakable(text: str) -> str:
    """Drop what sounds wrong aloud: [error details] and symbols."""
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"[*_#`•●▶■]|[\U0001F000-\U0001FAFF\u2600-\u27BF]", "", text)
    return re.sub(r"\s+", " ", text).strip()


class Mouth:
    def __init__(self):
        self._turn = 0          # newest speech; older ones give up
        self._lock = threading.Lock()

    def stop(self):
        self._turn += 1
        try:
            _sounddevice().stop()
        except VoiceUnavailable:
            pass

    def say(self, text: str, on_problem: Callable[[str], None]):
        """Speak in the background, replacing anything being said."""
        self.stop()
        turn = self._turn

        def work():
            try:
                samples, rate = self.synthesize(speakable(text))
                with self._lock:
                    if turn == self._turn:
                        _sounddevice().play(samples, rate)
            except VoiceUnavailable as exc:
                on_problem(str(exc))
            except Exception as exc:
                on_problem(f"I can't speak out loud: {exc}")
        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def voices() -> list[tuple[str, str]]:
        """(language, name) of every voice installed in Windows."""
        return [(v.language, v.display_name) for v in Mouth._api().all_voices]

    @staticmethod
    def _api():
        try:
            from winrt.windows.media.speechsynthesis import SpeechSynthesizer
            return SpeechSynthesizer
        except ImportError as exc:
            raise VoiceUnavailable(SETUP_HINT) from exc

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        api = self._api()
        from winrt.windows.storage.streams import DataReader
        language = "ar" if is_arabic(text) else "en"
        voice = next((v for v in api.all_voices
                      if v.language.lower().startswith(language)), None)
        if voice is None:
            raise VoiceUnavailable(
                "Windows has no Arabic voice yet, so I can only write this "
                "answer. Add one in Settings › Time & language › Speech › "
                "Add voices › Arabic, then restart HawkSight."
                if language == "ar" else
                "Windows has no English voice. Add one in Settings › "
                "Time & language › Speech › Add voices.")
        speaker = api()
        speaker.voice = voice
        stream = speaker.synthesize_text_to_stream_async(text).get()
        data = bytearray(stream.size)
        reader = DataReader(stream.get_input_stream_at(0))
        reader.load_async(len(data)).get()
        reader.read_bytes(data)
        return read_wav(bytes(data))


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as sound:
        samples = np.frombuffer(sound.readframes(sound.getnframes()), np.int16)
        return samples.reshape(-1, sound.getnchannels()), sound.getframerate()


# ─── Setup and test ──────────────────────────────────────────────────────────

def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("1/4  Speech model (first time: about 480 MB download)…")
    ears, mouth = Ears(), Mouth()
    try:
        ears.load(download=True)
    except ImportError:
        print("     Missing packages.\n" + SETUP_HINT)
        return 1
    print("     OK")

    print("2/4  Windows voices:")
    try:
        found = mouth.voices()
        for language, name in found:
            if language.lower().startswith(("ar", "en")):
                print(f"     {language}  {name}")
        if not any(l.lower().startswith("ar") for l, _ in found):
            print("     No Arabic voice. Add one in Settings > Time & language"
                  " > Speech > Add voices > Arabic.")
        print("3/4  You should hear Sanad now…")
        samples, rate = mouth.synthesize(
            "Hello, I am Sanad. Please say something after this.")
        sd = _sounddevice()
        sd.play(samples, rate)
        sd.wait()
    except Exception as exc:
        print(f"     Problem: {exc}")

    print("4/4  Speak now, in Arabic or English. I stop when you stop.")
    try:
        started = ears.record(lambda: print("     Listening…"))
        if started is None:
            print("     I heard no speech. Check the microphone in Windows.")
            return 1
        begin = time.monotonic()
        print(f"     I heard: {ears.transcribe(started)}")
        print(f"     ({time.monotonic() - begin:.1f} seconds to understand)")
    except VoiceUnavailable as exc:
        print(f"     Problem: {exc}")
        return 1
    print("Done. Start HawkSight and press the microphone button.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
