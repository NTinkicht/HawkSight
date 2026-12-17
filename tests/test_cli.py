"""Tests for the command-line tool, using a fake video source and model."""

import time
import unittest
from unittest import mock

import hawksight
from src.core import SystemController
from tests.fakes import HIT, FrameSource


class FakeModel:
    def __init__(self, *args, **kwargs):
        pass

    def load(self):
        pass

    def predict(self, frame):
        return HIT


class CliTest(unittest.TestCase):
    def run_cli(self, frames, wait_key=lambda _: -1):
        """Run the CLI on `frames` fake frames; the object counts it showed."""
        shown = []
        with mock.patch.object(hawksight, "VideoSource",
                               lambda src: FrameSource(frames)), \
             mock.patch.object(hawksight, "DetectionModel", FakeModel), \
             mock.patch.object(hawksight, "_draw_status",
                               lambda f, n, fps: shown.append(n)), \
             mock.patch.object(hawksight.cv2, "imshow"), \
             mock.patch.object(hawksight.cv2, "waitKey", side_effect=wait_key), \
             mock.patch.object(hawksight.cv2, "destroyAllWindows"):
            hawksight.run(source=0, model_path="fake.pt", conf=0.5)
        return shown

    def test_cli_reports_confirmed_detections(self):
        shown = self.run_cli(SystemController.MIN_CONSECUTIVE + 20)
        self.assertIn(1, shown)

    def test_frames_still_queued_when_the_video_ends_are_shown(self):
        # Display slower than the video: the stream ends while processed
        # frames are still waiting. They must be shown, not dropped.
        shown = self.run_cli(3, wait_key=lambda _: time.sleep(0.2) or -1)
        self.assertGreaterEqual(len(shown), 2, "queued frames were dropped")

    def test_number_is_a_camera_and_anything_else_a_file(self):
        self.assertEqual(hawksight.parse_args([]).source, 0)
        self.assertEqual(hawksight.parse_args(["--source", "2"]).source, 2)
        self.assertEqual(hawksight.parse_args(["--source", "clip.mp4"]).source,
                         "clip.mp4")


if __name__ == "__main__":
    unittest.main()
