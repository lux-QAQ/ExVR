import copy
import unittest

import utils.globals as g
from utils.tracking import Tracker


class TrackingPoseBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self._config = copy.deepcopy(g.config)

    def tearDown(self) -> None:
        g.config = self._config

    def test_maxine_pose_backend_does_not_need_python_detector(self) -> None:
        tracker = Tracker.__new__(Tracker)
        g.config["Tracking"]["Pose"]["enable"] = True
        g.config["Tracking"]["Pose"]["backend"] = "maxine"

        self.assertFalse(tracker._python_pose_needed())

    def test_onnx_pose_backend_needs_python_detector_when_enabled(self) -> None:
        tracker = Tracker.__new__(Tracker)
        g.config["Tracking"]["Pose"]["enable"] = True
        g.config["Tracking"]["Pose"]["backend"] = "onnx"

        self.assertTrue(tracker._python_pose_needed())


if __name__ == "__main__":
    unittest.main()
