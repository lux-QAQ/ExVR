from __future__ import annotations

import copy
import unittest
from unittest import mock

import utils.globals as g
import utils.tracking as tracking


class FakeClosable:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class TrackingMaxineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._config = copy.deepcopy(g.config)
        self._maxine_bridge = g.maxine_bridge
        self._pose_detector = g.pose_detector
        self._face_detector = g.face_detector
        self._tongue_model = g.tongue_model
        self.tracker = tracking.Tracker.__new__(tracking.Tracker)
        self.tracker.face_tongue_enabled = None
        self.tracker.face_output_mode = None

    def tearDown(self) -> None:
        g.config = self._config
        g.maxine_bridge = self._maxine_bridge
        g.pose_detector = self._pose_detector
        g.face_detector = self._face_detector
        g.tongue_model = self._tongue_model

    def test_ensure_maxine_initializes_bridge_for_maxine_face(self) -> None:
        g.maxine_bridge = None
        fake_bridge = FakeClosable()
        with mock.patch("utils.tracking.initialize_maxine_bridge", return_value=fake_bridge):
            self.tracker._ensure_maxine()
        self.assertIs(g.maxine_bridge, fake_bridge)

    def test_ensure_pose_closes_onnx_pose_when_backend_is_maxine(self) -> None:
        fake_pose = FakeClosable()
        g.pose_detector = fake_pose
        g.config["Tracking"]["Pose"]["backend"] = "maxine"
        g.config["Tracking"]["Pose"]["enable"] = True

        self.tracker._ensure_pose()

        self.assertTrue(fake_pose.closed)
        self.assertIsNone(g.pose_detector)

    def test_ensure_face_uses_tongue_only_with_maxine_face_and_mediapipe_tongue(self) -> None:
        g.face_detector = None
        g.tongue_model = object()
        g.config["Tracking"]["Face"]["backend"] = "maxine"
        g.config["Tracking"]["Head"]["backend"] = "maxine"
        g.config["Tracking"]["Tongue"]["backend"] = "mediapipe"
        g.config["Tracking"]["Tongue"]["enable"] = True
        fake_face = FakeClosable()

        with mock.patch("utils.tracking.initialize_face", return_value=fake_face) as init_face:
            self.tracker._ensure_face()

        self.assertIs(g.face_detector, fake_face)
        init_face.assert_called_once()
        self.assertEqual(init_face.call_args.kwargs["output_mode"], "tongue_only")


if __name__ == "__main__":
    unittest.main()
