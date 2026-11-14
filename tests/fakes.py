"""Stand-ins for a camera and detections, shared by the tests."""

import time

import numpy as np

from src.core import DetectionResult

FRAME = np.zeros((20, 20, 3), dtype=np.uint8)
HIT   = DetectionResult(boxes=[(1, 1, 5, 5)], confidences=[0.9])


class FrameSource:
    """A video that yields `n` copies of `frame`, 10 ms apart, then ends."""
    def __init__(self, n, frame=FRAME):
        self._left  = n
        self._frame = frame

    def open(self):
        return True

    def read(self):
        if self._left == 0:
            return None
        self._left -= 1
        time.sleep(0.01)
        return self._frame

    def release(self):
        pass
