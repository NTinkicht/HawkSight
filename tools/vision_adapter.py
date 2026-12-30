"""Vision Adapter — wraps the existing HawkSight YOLO pipeline as a Sanad tool.

This is the bridge between Sanad's tool registry and the existing
detection code. It creates a VideoSource, runs DetectionModel on it,
and returns structured results Sanad can speak back.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Union


def _load_core():
    """Try to import the real HawkSight core. Returns None on failure."""
    try:
        from src.core import (
            DEFAULT_CONF, DEFAULT_MODEL, DetectionModel, DetectionResult,
            ObjectTracker, VideoSource,
        )
        return {
            "DEFAULT_CONF": DEFAULT_CONF,
            "DEFAULT_MODEL": DEFAULT_MODEL,
            "DetectionModel": DetectionModel,
            "DetectionResult": DetectionResult,
            "ObjectTracker": ObjectTracker,
            "VideoSource": VideoSource,
        }
    except ImportError:
        return None


_CORE = _load_core()


class VisionAdapter:
    """Wraps HawkSight's YOLO pipeline into a callable tool for Sanad.

    When ultralytics/YOLO is not installed, falls back to demo mode
    with simulated detections so the agent loop can still be tested.
    """

    def __init__(self, model_path: Optional[Union[str, Path]] = None,
                 conf: float = 0.65, demo: bool = False):
        self._demo = demo
        self._model = None
        self._loaded = False

        if not self._demo and _CORE is not None:
            self._model_path = str(model_path or _CORE["DEFAULT_MODEL"].path)
            self._conf = conf
            self._tracker = _CORE["ObjectTracker"]()
        else:
            # No YOLO available or demo requested — use simulated mode
            self._demo = True

    def load(self) -> None:
        """Load the YOLO model (or activate demo mode)."""
        if self._demo:
            self._loaded = True
            return
        self._model = _CORE["DetectionModel"](self._model_path, conf=self._conf)
        self._model.load()
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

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

        # --- Demo mode: return simulated detections ---
        if self._demo:
            return self._demo_detect(source)

        video = _CORE["VideoSource"](source)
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

    def _demo_detect(self, source) -> dict:
        """Simulated detection for demo/testing without YOLO installed."""
        count = random.choice([0, 1, 2, 3])
        detections = [
            {"confidence": round(random.uniform(0.70, 0.98), 3),
             "box": (random.randint(50, 400), random.randint(50, 300),
                     random.randint(80, 150), random.randint(80, 150))}
            for _ in range(count)
        ]
        if count == 0:
            summary = "[DEMO] No gas cylinders detected in the feed."
        elif count == 1:
            c = detections[0]["confidence"]
            summary = f"[DEMO] 1 gas cylinder detected ({c:.0%} confidence)."
        else:
            summary = f"[DEMO] {count} gas cylinders detected."
        return {
            "success": True,
            "source": str(source),
            "cylinders_found": count,
            "detections": detections,
            "summary": summary,
        }
