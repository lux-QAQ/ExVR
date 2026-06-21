from __future__ import annotations

import copy
import unittest
from unittest import mock

import numpy as np

import utils.globals as g
import utils.tracking as tracking
from tracker.maxine import maxine_adapter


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
        self._hand_detector = g.hand_detector
        self._hand_feature_model = g.hand_feature_model
        self._hand_regression_model = g.hand_regression_model
        self._tongue_model = g.tongue_model
        self.tracker = tracking.Tracker.__new__(tracking.Tracker)
        self.tracker.face_tongue_enabled = None
        self.tracker.face_output_mode = None
        self.tracker.maxine_input_size = None

    def tearDown(self) -> None:
        g.config = self._config
        g.maxine_bridge = self._maxine_bridge
        g.pose_detector = self._pose_detector
        g.face_detector = self._face_detector
        g.hand_detector = self._hand_detector
        g.hand_feature_model = self._hand_feature_model
        g.hand_regression_model = self._hand_regression_model
        g.tongue_model = self._tongue_model

    def test_ensure_maxine_initializes_bridge_for_maxine_face(self) -> None:
        g.maxine_bridge = None
        fake_bridge = FakeClosable()
        with mock.patch("utils.tracking.initialize_maxine_bridge", return_value=fake_bridge):
            self.tracker._ensure_maxine()
        self.assertIs(g.maxine_bridge, fake_bridge)

    def test_process_frames_resizes_maxine_input_to_preserved_aspect_bound(self) -> None:
        class FakeBridge:
            def __init__(self) -> None:
                self.shape = None

            def process_rgb(self, image):
                self.shape = image.shape
                return object()

        g.maxine_bridge = None
        g.config["Tracking"]["Face"]["enable"] = True
        g.config["Tracking"]["Face"]["backend"] = "maxine"
        g.config["Tracking"]["Head"]["enable"] = False
        g.config["Tracking"]["Body"]["enable"] = False
        g.config["Tracking"]["Pose"]["enable"] = False
        g.config["Tracking"]["Hand"]["enable"] = False
        g.config["Tracking"]["Tongue"]["enable"] = False
        g.config["Model"]["Maxine"]["camera_width"] = 640
        g.config["Model"]["Maxine"]["camera_height"] = 480
        g.config["Model"]["Maxine"]["preserve_aspect"] = True
        fake_bridge = FakeBridge()

        with (
            mock.patch("utils.tracking.initialize_maxine_bridge", return_value=fake_bridge) as init_bridge,
            mock.patch("utils.tracking.apply_maxine_result") as apply_result,
        ):
            self.tracker.process_frames(np.zeros((1080, 1920, 3), dtype=np.uint8))

        init_bridge.assert_called_once_with(frame_size=(640, 360))
        self.assertEqual(fake_bridge.shape, (360, 640, 3))
        self.assertEqual(apply_result.call_args.args[1], (360, 640, 3))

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

    def test_ensure_face_skips_mediapipe_for_maxine_tongue_backend(self) -> None:
        fake_face = FakeClosable()
        g.face_detector = fake_face
        g.config["Tracking"]["Face"]["backend"] = "maxine"
        g.config["Tracking"]["Head"]["backend"] = "maxine"
        g.config["Tracking"]["Tongue"]["backend"] = "python_maxine_landmarks"
        g.config["Tracking"]["Tongue"]["enable"] = True

        self.tracker._ensure_face()

        self.assertTrue(fake_face.closed)
        self.assertIsNone(g.face_detector)

    def test_ensure_hand_falls_back_to_mediapipe_when_rtmpose_model_missing(self) -> None:
        g.hand_detector = None
        g.hand_feature_model = object()
        g.hand_regression_model = object()
        g.config["Tracking"]["Hand"]["enable"] = True
        g.config["Tracking"]["Hand"]["backend"] = "rtmpose"
        g.config["Tracking"]["Hand"]["fallback_to_mediapipe"] = True
        fake_hand = FakeClosable()

        with (
            mock.patch("utils.tracking.initialize_rtmpose_hand", side_effect=FileNotFoundError("missing")),
            mock.patch("utils.tracking.initialize_hand", return_value=fake_hand) as init_hand,
        ):
            self.tracker._ensure_hand()

        self.assertIs(g.hand_detector, fake_hand)
        self.assertEqual(g.config["Tracking"]["Hand"]["backend"], "mediapipe")
        init_hand.assert_called_once()

    def test_maxine_body_uses_body_specific_focal_length(self) -> None:
        class FakeBridgeConfig:
            def __init__(self) -> None:
                self.model_dir = ""
                self.width = 0
                self.height = 0
                self.enable_face = True
                self.enable_body = True
                self.face = mock.Mock(focal_length=0.0)
                self.body = mock.Mock(
                    mode=0,
                    temporal=True,
                    use_cuda_graph=True,
                    fullbody_only=False,
                    postprocess_joint_angle=True,
                    focal_length=800.0,
                )

        fake_module = mock.Mock(MaxineBridgeConfig=FakeBridgeConfig)
        g.config["Model"]["Maxine"]["model_dir"] = "."
        g.config["Model"]["Maxine"]["focal_length"] = 0.0
        g.config["Model"]["Maxine"]["body_focal_length"] = 800.0

        cfg = maxine_adapter.create_bridge_config(fake_module, frame_size=(640, 480))

        self.assertEqual(cfg.face.focal_length, 0.0)
        self.assertEqual(cfg.body.focal_length, 800.0)


if __name__ == "__main__":
    unittest.main()
