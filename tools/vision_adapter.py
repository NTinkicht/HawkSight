"""Vision Adapter — wraps the existing HawkSight YOLO pipeline as a Sanad tool.

This is the bridge between Sanad's tool registry and the existing
detection code. It creates a VideoSource, runs DetectionModel on it,
and returns structured results Sanad can speak back.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from src.core import (
    DEFAULT_CONF, DEFAULT_MODEL, DetectionModel, DetectionResult,
    ObjectTracker, VideoSource,
)


class VisionAdapter:
    """Wraps HawkSight's YOLO pipeline into a callable tool for Sanad."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None,
                 conf: float = DEFAULT_CONF):
        self._model_path = str(model_path or DEFAULT_MODEL.path)
        self._conf = conf
        self._model: Optional[DetectionModel] = None
        self._tracker = ObjectTracker()

    def load(self) -> None:
        """Load the YOLO model. Call once at startup."""
        self._model = DetectionModel(self._model_path, conf=self._conf)
        self._model.load()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._model.is_loaded

    def detect_from_source(self, source: Union[int, str] = 0,
                           num_frames: int = 5) -> dict:
        """Run detection on a video source and return a summary.

        Reads `num_frames` frames, runs YOLO on each, and aggregates
        the results through the tracker for stability.

        Args:
            source: Camera index (int) or path to a video file (str).
            num_frames: How many frames to sample for a stable result.

        Returns:
            A dict Sanad can turn into a spoken response:
            {
                "success": bool,
                "source": str,
                "cylinders_found": int,
                "detections": [{"confidence": float, "box": tuple}, ...],
                "summary": str   # human-readable one-liner
            }
        """
        if not self.is_loaded:
            return {
                "success": False,
                "source": str(source),
                "cylinders_found": 0,
                "detections": [],
                "summary": "Detection model is not loaded.",
            }

        video = VideoSource(source)
        if not video.open():
            return {
                "success": False,
                "source": str(source),
                "cylinders_found": 0,
                "detections": [],
                "summary": f"Cannot open video source: {source}",
            }

        self._tracker.reset()
        last_result = DetectionResult()

        try:
            for _ in range(num_frames):
                frame = video.read()
                if frame is None:
                    break
                raw = self._model.predict(frame)
                last_result = self._tracker.update(raw)
        finally:
            video.release()

        detections = [
            {"confidence": round(conf, 3), "box": box}
            for box, conf in zip(last_result.boxes, last_result.confidences)
        ]

        count = last_result.count
        if count == 0:
            summary = "No gas cylinders detected in the feed."
        elif count == 1:
            c = detections[0]["confidence"]
            summary = f"1 gas cylinder detected ({c:.0%} confidence)."
        else:
            high = sum(1 for d in detections if d["confidence"] >= 0.8)
            low = count - high
            parts = []
            if high:
                parts.append(f"{high} high confidence")
            if low:
                parts.append(f"{low} moderate confidence")
            summary = f"{count} gas cylinders detected — {', '.join(parts)}."

        return {
            "success": True,
            "source": str(source),
            "cylinders_found": count,
            "detections": detections,
            "summary": summary,
        }
