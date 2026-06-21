from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

import numpy as np

import utils.globals as g
from tracker.face.tongue import mouth_roi_on_image
from tracker.hand.hand import (
    hand_name_to_mediapipe_label,
    mediapipe_label_to_hand_name,
    reset_hand_output,
    reset_hand_side_resolver,
    resolve_hand_name,
    write_hand_output,
)
from tracker.hand.rtmpose_hand import build_hand_rois
from tracker.maxine.maxine_adapter import BodyTrackerState


def _point(x, y, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def _hand_landmarks(cx: float, cy: float):
    points = []
    for idx in range(21):
        x_offset = ((idx % 5) - 2) * 0.01
        y_offset = ((idx // 5) - 2) * 0.01
        points.append(_point(cx + x_offset, cy + y_offset))
    return SimpleNamespace(landmark=points)


class Phase567Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._config = copy.deepcopy(g.config)
        self._data = copy.deepcopy(g.data)
        self._latest_data = list(g.latest_data)
        self._maxine_body_trackers = copy.deepcopy(getattr(g, "maxine_body_trackers", {}))
        self._maxine_body_result = getattr(g, "maxine_body_result", None)
        self._maxine_body_image_shape = getattr(g, "maxine_body_image_shape", None)
        self._hand_landmarks = g.hand_landmarks
        self._handedness = g.handedness
        self._left_hand_enable = g.controller.left_hand.enable
        self._right_hand_enable = g.controller.right_hand.enable
        reset_hand_side_resolver()

    def tearDown(self) -> None:
        g.config = self._config
        g.data = self._data
        g.latest_data = self._latest_data
        g.maxine_body_trackers = self._maxine_body_trackers
        g.maxine_body_result = self._maxine_body_result
        g.maxine_body_image_shape = self._maxine_body_image_shape
        g.hand_landmarks = self._hand_landmarks
        g.handedness = self._handedness
        g.controller.left_hand.enable = self._left_hand_enable
        g.controller.right_hand.enable = self._right_hand_enable
        reset_hand_side_resolver()

    def test_reset_hand_preserves_position_and_enable_when_maxine_wrist_is_active(self) -> None:
        g.config["Smoothing"]["enable"] = False
        g.config["Tracking"]["Hand"]["use_maxine_wrist_position"] = True
        g.maxine_body_trackers = {
            "LeftWrist": BodyTrackerState(position=(0.2, -0.1, 0.05), enabled=True)
        }
        g.data["LeftHandPosition"][0]["v"] = 0.2
        g.data["LeftHandPosition"][1]["v"] = -0.1
        g.data["LeftHandPosition"][2]["v"] = 0.05

        reset_hand_output("Left")

        self.assertEqual([item["v"] for item in g.data["LeftHandPosition"]], [0.2, -0.1, 0.05])
        self.assertTrue(g.controller.left_hand.enable)

    def test_hand_output_only_overrides_maxine_wrist_when_fusion_forces_position(self) -> None:
        g.config["Smoothing"]["enable"] = False
        g.config["Tracking"]["Hand"]["use_maxine_wrist_position"] = True
        g.maxine_body_trackers = {
            "LeftWrist": BodyTrackerState(position=(0.2, -0.1, 0.05), enabled=True)
        }
        for idx, value in enumerate((0.2, -0.1, 0.05)):
            g.data["LeftHandPosition"][idx]["v"] = value

        write_hand_output(
            "Left",
            (0.0, 0.0, 0.0),
            (-0.4, 0.3, -0.7),
            (1.0, 1.0, 1.0, 1.0, 1.0),
            rotation_changed=False,
            position_changed=True,
            force_position_write=False,
        )
        self.assertEqual([item["v"] for item in g.data["LeftHandPosition"]], [0.2, -0.1, 0.05])

        write_hand_output(
            "Left",
            (0.0, 0.0, 0.0),
            (-0.4, 0.3, -0.7),
            (1.0, 1.0, 1.0, 1.0, 1.0),
            rotation_changed=False,
            position_changed=True,
            force_position_write=True,
        )
        self.assertEqual([item["v"] for item in g.data["LeftHandPosition"]], [-0.4, 0.3, -0.7])

    def test_rtmpose_roi_uses_maxine_wrist_when_available(self) -> None:
        keypoints = [_point(0.0, 0.0) for _ in range(34)]
        confidence = [0.0] * 34
        keypoints[22] = _point(90.0, 100.0)
        keypoints[24] = _point(120.0, 140.0)
        confidence[24] = 0.9
        g.maxine_body_result = SimpleNamespace(
            detected=True,
            keypoints2d=keypoints,
            confidence=confidence,
        )
        g.maxine_body_image_shape = (240, 320, 3)

        rois = build_hand_rois((240, 320, 3))

        self.assertEqual(len(rois), 1)
        self.assertEqual(rois[0].hand_name, "Left")
        self.assertLess(rois[0].x0, 120)
        self.assertGreater(rois[0].x1, 120)

    def test_rtmpose_roi_uses_maxine_right_wrist_side(self) -> None:
        keypoints = [_point(0.0, 0.0) for _ in range(34)]
        confidence = [0.0] * 34
        keypoints[23] = _point(220.0, 100.0)
        keypoints[25] = _point(200.0, 140.0)
        confidence[25] = 0.9
        g.maxine_body_result = SimpleNamespace(
            detected=True,
            keypoints2d=keypoints,
            confidence=confidence,
        )
        g.maxine_body_image_shape = (240, 320, 3)

        rois = build_hand_rois((240, 320, 3))

        self.assertEqual(len(rois), 1)
        self.assertEqual(rois[0].hand_name, "Right")
        self.assertLess(rois[0].x0, 200)
        self.assertGreater(rois[0].x1, 200)

    def test_hand_label_conversion_matches_original_exvr_semantics(self) -> None:
        self.assertEqual(mediapipe_label_to_hand_name("Left"), "Right")
        self.assertEqual(mediapipe_label_to_hand_name("Right"), "Left")
        self.assertEqual(hand_name_to_mediapipe_label("Left"), "Right")
        self.assertEqual(hand_name_to_mediapipe_label("Right"), "Left")

    def test_hand_side_resolver_uses_temporal_lock_for_single_hand(self) -> None:
        g.config["Tracking"]["Hand"]["side_resolver_use_maxine_wrist"] = False
        g.config["Tracking"]["Hand"]["side_resolver_use_temporal"] = True
        g.maxine_body_result = None

        self.assertEqual(resolve_hand_name("Left", _hand_landmarks(0.35, 0.45)), "Left")
        self.assertEqual(resolve_hand_name("Right", _hand_landmarks(0.352, 0.452)), "Left")

    def test_hand_side_resolver_uses_maxine_wrist_when_handedness_is_wrong(self) -> None:
        g.config["Tracking"]["Hand"]["side_resolver_use_maxine_wrist"] = True
        g.config["Tracking"]["Hand"]["side_resolver_use_temporal"] = False
        keypoints = [_point(0.0, 0.0) for _ in range(34)]
        confidence = [0.0] * 34
        keypoints[24] = _point(120.0, 140.0)
        confidence[24] = 0.9
        g.maxine_body_result = SimpleNamespace(
            detected=True,
            keypoints2d=keypoints,
            confidence=confidence,
        )
        g.maxine_body_image_shape = (240, 320, 3)

        resolved = resolve_hand_name("Right", _hand_landmarks(120.0 / 320.0, 140.0 / 240.0), update_temporal=False)

        self.assertEqual(resolved, "Left")

    def test_maxine_landmarks_can_drive_tongue_roi(self) -> None:
        landmarks = [_point(0.5, 0.5) for _ in range(126)]
        landmarks[98] = _point(0.35, 0.48)
        landmarks[104] = _point(0.65, 0.50)
        landmarks[101] = _point(0.50, 0.43)
        landmarks[107] = _point(0.50, 0.58)

        roi = mouth_roi_on_image(np.zeros((240, 320, 3), dtype=np.uint8), landmarks)

        self.assertIsNotNone(roi)
        self.assertEqual(roi.shape, (32, 32))


if __name__ == "__main__":
    unittest.main()
