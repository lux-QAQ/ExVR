from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

import numpy as np

import utils.globals as g
from tracker.hand.depth_fusion import estimate_hand_position, reset_hand_depth_fusion
from tracker.maxine.maxine_adapter import BodyTrackerState


def _point2(x: float, y: float):
    return SimpleNamespace(x=x, y=y)


def _point3(x: float, y: float, z: float):
    return SimpleNamespace(x=x, y=y, z=z)


def _hand_pose(scale: float = 1.0):
    points = np.zeros((21, 3), dtype=np.float64)
    points[0] = [0.50, 0.50, 0.0]
    points[5] = [0.46, 0.40, 0.0]
    points[9] = [0.50, 0.36, 0.0]
    points[13] = [0.54, 0.40, 0.0]
    points[17] = [0.58, 0.46, 0.0]
    center = points[0].copy()
    points[:, :2] = center[:2] + (points[:, :2] - center[:2]) * scale
    return points


def _body_result():
    keypoints2d = [_point2(0.0, 0.0) for _ in range(34)]
    keypoints3d = [_point3(0.0, 0.0, 0.0) for _ in range(34)]
    confidence = [0.0] * 34
    keypoints2d[20] = _point2(260.0, 250.0)
    keypoints2d[21] = _point2(380.0, 250.0)
    keypoints3d[20] = _point3(100.0, 50.0, 980.0)
    keypoints3d[21] = _point3(-100.0, 50.0, 980.0)
    keypoints3d[22] = _point3(200.0, 120.0, 950.0)
    keypoints3d[24] = _point3(250.0, 150.0, 940.0)
    for idx in (20, 21, 22, 24):
        confidence[idx] = 0.9
    return SimpleNamespace(detected=True, keypoints2d=keypoints2d, keypoints3d=keypoints3d, confidence=confidence)


class HandDepthFusionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._config = copy.deepcopy(g.config)
        self._body_trackers = copy.deepcopy(getattr(g, "maxine_body_trackers", {}))
        self._body_result = getattr(g, "maxine_body_result", None)
        self._body_shape = getattr(g, "maxine_body_image_shape", None)
        self._face_result = getattr(g, "maxine_face_result", None)
        self._face_shape = getattr(g, "maxine_face_image_shape", None)
        reset_hand_depth_fusion()
        g.config["Tracking"]["Hand"]["depth_model"] = "fusion"
        g.config["Tracking"]["Hand"]["depth_fusion"] = {
            "enable": True,
            "use_maxine_xy": True,
            "legacy_weight": 0.55,
            "maxine_weight": 0.25,
            "anthropometric_weight": 0.20,
            "maxine_z_gain": 3.0,
            "extension_forward_gain": 0.18,
            "temporal_alpha": 1.0,
            "min_depth": -1.2,
            "max_depth": 0.3,
            "body_confidence_min": 0.2,
        }

    def tearDown(self) -> None:
        g.config = self._config
        g.maxine_body_trackers = self._body_trackers
        g.maxine_body_result = self._body_result
        g.maxine_body_image_shape = self._body_shape
        g.maxine_face_result = self._face_result
        g.maxine_face_image_shape = self._face_shape
        reset_hand_depth_fusion()

    def test_fusion_keeps_maxine_xy_but_preserves_deeper_mediapipe_z(self) -> None:
        g.maxine_body_trackers = {
            "LeftWrist": BodyTrackerState(position=(-0.25, -0.15, -0.06), enabled=True)
        }
        g.maxine_body_result = _body_result()
        g.maxine_body_image_shape = (480, 640, 3)

        estimate = estimate_hand_position("Left", np.array([-0.05, 0.1, -0.55]), _hand_pose())

        self.assertTrue(estimate.used_maxine_xy)
        self.assertTrue(estimate.used_fused_depth)
        self.assertTrue(estimate.force_position_write)
        self.assertAlmostEqual(estimate.position[0], -0.25)
        self.assertAlmostEqual(estimate.position[1], -0.15)
        self.assertLess(estimate.position[2], -0.18)
        self.assertGreater(estimate.position[2], -0.75)

    def test_fusion_falls_back_to_legacy_position_without_body(self) -> None:
        g.maxine_body_trackers = {}
        g.maxine_body_result = None
        legacy = np.array([-0.05, 0.1, -0.55])

        estimate = estimate_hand_position("Left", legacy, _hand_pose())

        self.assertFalse(estimate.used_maxine_xy)
        self.assertTrue(estimate.used_fused_depth)
        self.assertAlmostEqual(estimate.position[0], legacy[0])
        self.assertAlmostEqual(estimate.position[1], legacy[1])
        self.assertAlmostEqual(estimate.position[2], legacy[2])


if __name__ == "__main__":
    unittest.main()
