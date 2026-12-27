"""HawkSight core: video capture, object detection, and frame processing."""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np


# ─── Models and defaults shared by the desktop app and the CLI ──────────────

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ModelChoice:
    """A weights file the user can pick. Stock weights are `downloadable`:
    ultralytics fetches them on first use, so they are offered even when
    the file isn't there yet."""
    label:        str
    path:         Path
    downloadable: bool = False

    @property
    def available(self) -> bool:
        return self.downloadable or self.path.exists()

    @property
    def needs_download(self) -> bool:
        return self.downloadable and not self.path.exists()


# In order of preference: the purpose-trained model first.
MODELS = (
    ModelChoice("HawkSight (best for cylinders)",
                ROOT / "hawksight_custom.pt"),
    ModelChoice("Basic YOLOv8n (spots bottles)",
                ROOT / "yolov8n.pt", downloadable=True),
)


def available_models() -> list[ModelChoice]:
    return [m for m in MODELS if m.available]


DEFAULT_MODEL = available_models()[0]
CONF_MIN, CONF_MAX = 0.05, 0.95
DEFAULT_CONF  = 0.65
MAX_CAMERAS   = 6      # camera indices 0..5 are checked when scanning
LABEL         = "Gas Cylinder"


# ─── Cameras ─────────────────────────────────────────────────────────────────

def _camera_backend() -> int:
    # On Windows, OpenCV's default camera driver (Media Foundation) takes
    # 16-21 s to open on the dev webcam; DirectShow takes 3-4 s.
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def list_cameras(max_index: int = MAX_CAMERAS,
                 assume_present: tuple = ()) -> list[int]:
    """Indices of the cameras that can be opened. OpenCV has no way to list
    devices, so each index is tried in turn. A camera that is already in use
    may refuse a second open, so indices in `assume_present` (e.g. the live
    feed) are listed without being opened. Slow: call off the UI thread."""
    found = []
    with _quiet_opencv():
        for i in range(max_index):
            if i in assume_present:
                found.append(i)
                continue
            cap = cv2.VideoCapture(i, _camera_backend())
            try:
                if cap.isOpened():
                    found.append(i)
            finally:
                cap.release()
    return found


@contextmanager
def _quiet_opencv():
    # A camera index that can't be opened makes OpenCV print a warning to the
    # console. The app reports camera problems itself, so hide them.
    log_level = cv2.utils.logging.getLogLevel()
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    try:
        yield
    finally:
        cv2.utils.logging.setLogLevel(log_level)


# ─── Data ────────────────────────────────────────────────────────────────────

@dataclass
class DetectionResult:
    boxes:       list = field(default_factory=list)   # (x1, y1, x2, y2)
    confidences: list = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.boxes)

    @property
    def best_confidence(self) -> float:
        return max(self.confidences, default=0.0)


# ─── Object Tracker (anti-flicker) ──────────────────────────────────────────

def _iou(a: tuple, b: tuple) -> float:
    """Intersection-over-Union of two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


@dataclass
class _TrackedObject:
    box: tuple          # smoothed (x1, y1, x2, y2)
    conf: float
    hits: int = 1       # detections in the sliding window
    misses: int = 0     # consecutive frames without a match
    confirmed: bool = False


class ObjectTracker:
    """Matches detections across frames with IoU, smooths box coordinates
    with an exponential moving average, and uses a sliding-window
    confirmation instead of a strict consecutive-frame streak.

    This eliminates the flicker caused by one missed detection resetting
    the entire streak counter to zero.
    """
    IOU_THRESHOLD  = 0.20   # min overlap to match a detection to a track
    CONFIRM_WINDOW = 5      # how many recent frames to look at
    CONFIRM_HITS   = 3      # detections needed in that window to confirm
    GRACE_FRAMES   = 8      # keep showing a confirmed object this long
    SMOOTH_ALPHA   = 0.85   # EMA weight for new box coordinates

    def __init__(self):
        self._tracks: list[_TrackedObject] = []

    def reset(self):
        self._tracks.clear()

    def update(self, result: DetectionResult) -> DetectionResult:
        """Accept raw per-frame detections, return stabilised output."""
        new_boxes = list(zip(result.boxes, result.confidences))
        matched_tracks: set[int] = set()
        matched_dets:   set[int] = set()

        # --- match detections to existing tracks (greedy, best IoU first) ---
        pairs = []
        for ti, trk in enumerate(self._tracks):
            for di, (box, _) in enumerate(new_boxes):
                score = _iou(trk.box, box)
                if score >= self.IOU_THRESHOLD:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)

        for _, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            trk = self._tracks[ti]
            box, conf = new_boxes[di]
            # smooth the box coordinates
            a = self.SMOOTH_ALPHA
            trk.box = tuple(
                int(a * n + (1 - a) * o)
                for n, o in zip(box, trk.box)
            )
            trk.conf = conf
            trk.hits = min(trk.hits + 1, self.CONFIRM_WINDOW)
            trk.misses = 0
            if trk.hits >= self.CONFIRM_HITS:
                trk.confirmed = True

        # --- age unmatched tracks ---
        for ti, trk in enumerate(self._tracks):
            if ti not in matched_tracks:
                trk.misses += 1
                trk.hits = max(trk.hits - 1, 0)

        # --- start new tracks for unmatched detections ---
        for di, (box, conf) in enumerate(new_boxes):
            if di not in matched_dets:
                self._tracks.append(_TrackedObject(box=box, conf=conf))

        # --- prune dead tracks ---
        self._tracks = [
            t for t in self._tracks
            if t.misses <= self.GRACE_FRAMES or not t.confirmed
            if t.misses <= 2 or t.confirmed   # kill unconfirmed fast
        ]

        # --- build output from confirmed, visible tracks ---
        out_boxes, out_confs = [], []
        for trk in self._tracks:
            if trk.confirmed and trk.misses <= self.GRACE_FRAMES:
                out_boxes.append(trk.box)
                out_confs.append(trk.conf)

        return DetectionResult(boxes=out_boxes, confidences=out_confs)


# ─── VideoSource ─────────────────────────────────────────────────────────────

class VideoSource:
    # A live camera is read nonstop on a background thread that keeps only the
    # newest frame. Otherwise, when detection is slower than the camera, the
    # driver's buffer fills and read() hands back frames that are seconds old.
    # Video files are read in order on the caller's thread (no frame skipping).
    READ_TIMEOUT = 2.0   # seconds without a new camera frame = stream ended

    def __init__(self, source: Union[int, str] = 0):
        self._source = source
        self._cap: Optional[cv2.VideoCapture] = None
        self._reader: Optional[threading.Thread] = None
        self._reading = False
        self._lock    = threading.Lock()
        self._fresh   = threading.Event()   # set when _latest holds a new frame
        self._latest: Optional[np.ndarray] = None

    def open(self) -> bool:
        is_camera = isinstance(self._source, int)
        # Some laptop cameras only work through Media Foundation, so on
        # Windows try it when DirectShow can't open the camera (slower start).
        backends  = [_camera_backend()] if is_camera else [cv2.CAP_ANY]
        if is_camera and backends[0] == cv2.CAP_DSHOW:
            backends.append(cv2.CAP_MSMF)
        with _quiet_opencv():
            for backend in backends:
                self._cap = cv2.VideoCapture(self._source, backend)
                if self._cap.isOpened():
                    break
                self._cap.release()
            else:
                self._cap = None
                return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if is_camera:
            self._latest  = None
            self._fresh.clear()
            self._reading = True
            self._reader  = threading.Thread(target=self._read_forever,
                                             daemon=True)
            self._reader.start()
        return True

    def _read_forever(self):
        while self._reading:
            ok, frame = self._cap.read()
            if not ok:
                break
            with self._lock:
                self._latest = frame
                self._fresh.set()
        self._reading = False
        self._fresh.set()   # wake read() so it sees the stream has ended

    def read(self) -> Optional[np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            return None
        if self._reader is None:
            ok, frame = self._cap.read()
            return frame if ok else None
        if not self._fresh.wait(self.READ_TIMEOUT):
            return None
        with self._lock:
            frame, self._latest = self._latest, None
            self._fresh.clear()
        return frame

    def release(self):
        self._reading = False
        if self._reader:
            self._reader.join(timeout=2)
            self._reader = None
        if self._cap:
            self._cap.release()
            self._cap = None

    @property
    def source(self) -> Union[int, str]:
        return self._source


# ─── DetectionModel ──────────────────────────────────────────────────────────

class DetectionModel:
    # Stock COCO models have no "gas cylinder" class, so with yolov8n.pt the
    # closest proxy ("bottle") is used.  The custom checkpoint
    # (hawksight_custom.pt) has a single gas_cylinder class, so every
    # detection from it is accepted.
    PROXY_CLASSES = {"bottle"}
    # A box covering almost the whole picture is a known false alarm of the
    # custom model (it has flagged a plain ceiling at 72-75 %). A real
    # cylinder only fills the frame when held against the lens.
    MAX_BOX_FRACTION = 0.9

    def __init__(self, model_path: Union[str, Path],
                 conf: float = DEFAULT_CONF):
        self._model_path = str(model_path)
        self.conf        = conf
        self._model      = None
        self._proxy      = False   # True for a stock COCO model

    @property
    def conf(self) -> float:
        return self._conf

    @conf.setter
    def conf(self, value: float):
        self._conf = max(CONF_MIN, min(CONF_MAX, float(value)))

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self):
        from ultralytics import YOLO
        self._model = YOLO(self._model_path)
        self._proxy = bool(self.PROXY_CLASSES & set(self._model.names.values()))

    def predict(self, frame: np.ndarray) -> DetectionResult:
        """Gas cylinders in `frame`. Call load() first."""
        results = self._model.predict(frame, conf=self._conf, imgsz=480, verbose=False)[0]
        frame_area = frame.shape[0] * frame.shape[1]
        boxes, confs = [], []
        for box in results.boxes:
            label = self._model.names[int(box.cls[0])]
            if self._proxy and label not in self.PROXY_CLASSES:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            if (x2 - x1) * (y2 - y1) > self.MAX_BOX_FRACTION * frame_area:
                continue
            boxes.append((x1, y1, x2, y2))
            confs.append(float(box.conf[0]))
        return DetectionResult(boxes=boxes, confidences=confs)


# ─── Drawing boxes ───────────────────────────────────────────────────────────

BOX_COLOR = (0, 220, 0)     # BGR green, bright enough to stand out
TEXT_BG   = (0, 130, 0)     # darker green so the white label text reads


def annotate(frame: np.ndarray, result: DetectionResult) -> np.ndarray:
    """A copy of `frame` with a labelled green box per detection."""
    out = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for (x1, y1, x2, y2), conf in zip(result.boxes, result.confidences):
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, 2)
        tag = f"{LABEL}  {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(tag, font, 0.55, 1)
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), TEXT_BG, -1)
        cv2.putText(out, tag, (x1 + 2, y1 - 4), font, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ─── ReplayBuffer ────────────────────────────────────────────────────────────

class ReplayBuffer:
    """The last `seconds` of frames, for the "Replay" button. Frames are
    stored as JPEGs at most MAX_WIDTH wide: 15 s of raw 720p video at 30 fps
    would take over 1 GB, compressed it is a few MB."""
    MAX_WIDTH = 960

    def __init__(self, seconds: float, quality: int = 80):
        self._quality = quality
        self._items: deque = deque()   # (timestamp, jpeg bytes)
        self.seconds  = seconds

    def add(self, frame: np.ndarray, t: Optional[float] = None):
        t = time.monotonic() if t is None else t
        h, w = frame.shape[:2]
        if w > self.MAX_WIDTH:
            frame = cv2.resize(frame, (self.MAX_WIDTH, h * self.MAX_WIDTH // w),
                               interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", frame,
                               [cv2.IMWRITE_JPEG_QUALITY, self._quality])
        if not ok:
            return
        self._items.append((t, jpg))
        self._trim()

    @property
    def seconds(self) -> float:
        return self._seconds

    @seconds.setter
    def seconds(self, value: float):
        """Takes effect at once: a shorter length drops the oldest frames now."""
        self._seconds = value
        self._trim()

    def _trim(self):
        while self._items and self._items[-1][0] - self._items[0][0] > self._seconds:
            self._items.popleft()

    def clear(self):
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    @property
    def duration(self) -> float:
        return self._items[-1][0] - self._items[0][0] if self._items else 0.0

    def frames(self) -> list:
        """[(seconds since the first frame, BGR frame), ...] oldest first."""
        if not self._items:
            return []
        t0 = self._items[0][0]
        return [(t - t0, cv2.imdecode(jpg, cv2.IMREAD_COLOR))
                for t, jpg in self._items]


# ─── SystemController ────────────────────────────────────────────────────────

class SystemController:
    """Runs detection on a background thread: read a frame, detect, draw the
    boxes, and queue (annotated frame, result) for the UI to poll."""
    # A cylinder must be seen in this many consecutive frames before it is
    # reported.  Filters out one-frame false alarms (chair legs, bottles …).
    MIN_CONSECUTIVE = 5
    QUEUE_SIZE = 2      # processed frames waiting for the UI
    FPS_WINDOW = 30     # frames the FPS figure is averaged over

    def __init__(self, stop_on_end: bool = False):
        # stop_on_end: stop when the source runs out of frames (end of a video
        # file, or a camera that stops sending). Otherwise keep waiting.
        self._stop_on_end = stop_on_end
        self._video:     Optional[VideoSource] = None
        self._running    = False
        self._thread:    Optional[threading.Thread] = None
        self._tracker    = ObjectTracker()
        # Replaced on every start(), so nothing from an earlier run (queued
        # frames, FPS samples) carries over.
        self._frame_q:   queue.Queue = queue.Queue(maxsize=self.QUEUE_SIZE)
        self._fps_times: deque       = deque(maxlen=self.FPS_WINDOW)

    def start(self, video: VideoSource, model: DetectionModel) -> bool:
        """Open `video` and start detecting with `model` (already loaded)."""
        if self._running:
            return False
        # stop() waits only so long; never let two runs share the model.
        if self._thread and self._thread.is_alive():
            self._thread.join()
        if not video.open():
            return False
        self._video     = video
        self._tracker.reset()
        self._frame_q   = frame_q = queue.Queue(maxsize=self.QUEUE_SIZE)
        self._fps_times = fps_times = deque(maxlen=self.FPS_WINDOW)
        self._running   = True
        self._thread    = threading.Thread(
            target=self._loop, args=(video, model, frame_q, fps_times),
            daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self._video:
            self._video.release()

    def _loop(self, video: VideoSource, model: DetectionModel,
              frame_q: queue.Queue, fps_times: deque):
        tracker = self._tracker
        try:
            while self._running and self._frame_q is frame_q:
                frame = video.read()
                if frame is None:
                    if self._stop_on_end:
                        break
                    time.sleep(0.05)
                    continue
                fps_times.append(time.monotonic())
                result = model.predict(frame)
                result = tracker.update(result)
                # Drop the oldest frame when the UI falls behind; the UI may
                # take it between full() and get_nowait().
                if frame_q.full():
                    try:
                        frame_q.get_nowait()
                    except queue.Empty:
                        pass
                frame_q.put((annotate(frame, result), result))
        finally:
            # However the loop ends (stream over, or an error), this run is
            # over, unless start() has already begun a newer one.
            if self._frame_q is frame_q:
                self._running = False

    def poll_frame(self):
        """The next (annotated frame, result), or None if none is ready."""
        try:
            return self._frame_q.get_nowait()
        except queue.Empty:
            return None

    @property
    def finished(self) -> bool:
        """Stopped, and every processed frame has been polled."""
        # Running is read first: the loop queues its last frame before it
        # clears _running, so an empty queue after that means no more frames.
        return not self._running and self._frame_q.empty()

    @property
    def source(self) -> Optional[Union[int, str]]:
        """The source being watched, or None when stopped."""
        return self._video.source if self._running else None

    @property
    def fps(self) -> float:
        t = list(self._fps_times)
        if len(t) < 2:
            return 0.0
        elapsed = t[-1] - t[0]
        return (len(t) - 1) / elapsed if elapsed > 0 else 0.0

    @property
    def is_running(self) -> bool:
        return self._running
