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
TRY_OTHERS = 2.5          # nothing heard for this long: try other microphones
DEAD = 0.0005             # a peak below this is no signal at all
# Inputs that carry the computer's own sound, not a person.
_NOT_A_MIC = re.compile(r"stereo mix|loopback|what u hear|wave out|mapper|"
                        r"primary sound", re.IGNORECASE)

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

class Track:
    """The sound recorded so far from one microphone."""

    def __init__(self):
        self.chunks: queue.Queue = queue.Queue()
        self.audio = np.zeros(0, np.float32)

    def update(self) -> bool:
        parts = []
        while not self.chunks.empty():
            parts.append(self.chunks.get())
        if parts:
            self.audio = np.concatenate([self.audio, *parts])
        return bool(parts)

    @property
    def peak(self) -> float:
        return float(np.abs(self.audio).max()) if len(self.audio) else 0.0

    def louder(self) -> np.ndarray:
        """The sound turned up to a normal level (at most 40 times), so a
        quiet microphone works too."""
        peak = self.peak
        if peak < DEAD:
            return self.audio
        return self.audio * min(max(0.5 / peak, 1.0), 40.0)


class Ears:
    def __init__(self):
        self._model = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._device = None     # None = the Windows default microphone
        self.why = ""           # why the last listen() heard nothing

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

    @staticmethod
    def _open(sd, device, track: Track):
        stream = sd.InputStream(
            samplerate=RATE, channels=1, dtype="float32", device=device,
            callback=lambda data, *_: track.chunks.put(data[:, 0].copy()))
        stream.start()
        return stream

    def record(self, on_open: Callable[[], None] = lambda: None
               ) -> Optional[np.ndarray]:
        """Record one question. None = no speech; self.why says more."""
        self.why = ""
        sd = _sounddevice()
        streams = []
        track = Track()
        try:
            streams.append(self._open(sd, self._device, track))
        except Exception as exc:
            self._device = None
            raise VoiceUnavailable(
                "I can't open the microphone. Check that one is connected and "
                "allowed in Windows Settings › Privacy & security › "
                f"Microphone.\n[{exc}]") from exc

        def open_others() -> dict[int, Track]:
            others = {}
            for number, _ in other_microphones(sd, self._device):
                extra = Track()
                try:
                    streams.append(self._open(sd, number, extra))
                    others[number] = extra
                except Exception:
                    pass                # busy or unplugged: skip it
            return others

        try:
            on_open()
            audio, found = self._until_quiet(track, open_others)
            if found is not None:
                # Its first words were missed, and "don't stop the camera"
                # must not become "stop the camera": ask again instead.
                self._device = found
                self.why = ("I switched to the microphone "
                            f"“{sd.query_devices(found)['name']}”. "
                            "Please say that again.")
            elif audio is None:
                self.why = self._explain(sd, track.peak)
            return audio
        finally:
            for stream in streams:
                stream.stop()
                stream.close()

    def _explain(self, sd, peak: float) -> str:
        try:
            name = microphone_name(sd, self._device)
        except Exception:
            name = "unknown"
        if peak < DEAD:
            return (f"The microphone “{name}” is completely silent. Check that "
                    "it isn't muted, and that Windows Settings › Privacy & "
                    "security › Microphone allows desktop apps.")
        return (f"I didn't hear any words on the microphone “{name}” (loudest "
                f"sound {peak:.1%}). If that is the wrong microphone, change "
                "the input in Windows Settings › System › Sound.")

    def _until_quiet(self, track: Track, open_others=dict):
        """Collect sound until the speaker has finished.
        Returns (audio, None), (None, None) for no speech, or (None, number)
        when another microphone is the one that hears the speaker."""
        checked, last_sound = 0.0, time.monotonic()
        others = None
        while True:
            if track.update():
                last_sound = time.monotonic()
            elif time.monotonic() - last_sound > 5:
                raise VoiceUnavailable("The microphone stopped sending sound.")
            length = len(track.audio) / RATE
            pressed = self._stop.is_set()
            if pressed or length - checked >= 0.3:
                checked = length
                sound = track.louder()
                speech = self._speech_span(sound)
                if speech is None:
                    for number, extra in (others or {}).items():
                        extra.update()
                        if self._speech_span(extra.louder()):
                            return None, number
                    patience = 1.0 if track.peak < DEAD else TRY_OTHERS
                    if others is None and length > patience and not pressed:
                        others = open_others()
                        checked = 0.0          # look at them straight away
                    elif pressed or length > WAIT_SECONDS:
                        return None, None
                elif (pressed or length > MAX_SECONDS
                        or length - speech[1] > END_SILENCE):
                    start = max(speech[0] - 0.3, 0)
                    end = speech[1] + 0.3
                    return sound[int(start * RATE):int(end * RATE)], None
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


def microphone_name(sd, device) -> str:
    return sd.query_devices(device, "input")["name"]


def other_microphones(sd, current) -> list[tuple[int, str]]:
    """Every real microphone except the one in use. Windows lists each one
    once per sound system; only the default system's entries are kept."""
    main = sd.query_devices(current, "input")
    return [(number, d["name"]) for number, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0
            and d["hostapi"] == main["hostapi"]
            and d["name"] != main["name"]
            and not _NOT_A_MIC.search(d["name"])]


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

def test_microphones(sd):
    """Show how loud each microphone is, to find the one that works."""
    print("\nTesting every microphone. Keep talking until this ends…")
    default = sd.query_devices(None, "input")
    for number, name in [(None, default["name"]),
                         *other_microphones(sd, None)]:
        track = Track()
        try:
            stream = Ears._open(sd, number, track)
            time.sleep(3)
            stream.stop()
            stream.close()
            track.update()
            speech = Ears._speech_span(track.louder()) is not None
            result = ("HEARS YOU" if speech else
                      "silent" if track.peak < DEAD else "sound, but no words")
            print(f"     {name}: {result} (loudest {track.peak:.1%})")
        except Exception as exc:
            print(f"     {name}: can't be opened ({exc})")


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
        sd = _sounddevice()
        for _ in range(3):
            print(f"     Microphone: {microphone_name(sd, ears._device)}")
            audio = ears.record(lambda: print("     Listening…"))
            if audio is not None:
                break
            print("     " + ears.why)
        else:
            test_microphones(sd)
            return 1
        begin = time.monotonic()
        print(f"     I heard: {ears.transcribe(audio)}")
        print(f"     ({time.monotonic() - begin:.1f} seconds to understand)")
    except Exception as exc:
        print(f"     Problem: {exc}")
        return 1
    print("Done. Start HawkSight and press the microphone button.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
