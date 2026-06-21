from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

from scipy.spatial.transform import Rotation as R

import utils.globals as g
from tracker.maxine import maxine_adapter


def _point2(x: float, y: float):
    return SimpleNamespace(x=x, y=y)


def _point3(x: float, y: float, z: float):
    return SimpleNamespace(x=x, y=y, z=z)


class MaxineAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._config = copy.deepcopy(g.config)
        self._data = copy.deepcopy(g.data)
        self._latest_data = list(g.latest_data)
        self._face_version = g.face_version
        self._maxine_body_trackers = copy.deepcopy(getattr(g, "maxine_body_trackers", {}))
        self._maxine_body_result = getattr(g, "maxine_body_result", None)
        self._maxine_body_image_shape = getattr(g, "maxine_body_image_shape", None)
        self._pose_landmarks = getattr(g, "pose_landmarks", None)
        self._body_state = copy.deepcopy(maxine_adapter._body_state)
        maxine_adapter._face_mapper = None
        maxine_adapter._body_state.clear()

    def tearDown(self) -> None:
        g.config = self._config
        g.data = self._data
        g.latest_data = self._latest_data
        g.face_version = self._face_version
        g.maxine_face_result = None
        g.maxine_face_landmarks = None
        g.maxine_body_trackers = self._maxine_body_trackers
        g.maxine_body_result = self._maxine_body_result
        g.maxine_body_image_shape = self._maxine_body_image_shape
        g.pose_landmarks = self._pose_landmarks
        maxine_adapter._face_mapper = None
        maxine_adapter._body_state.clear()
        maxine_adapter._body_state.update(self._body_state)

    def _fake_face_result(self):
        expressions = [0.0] * 53
        expressions[0] = 0.25
        expressions[1] = 0.35
        expressions[6] = 0.2
        expressions[7] = 0.8
        expressions[12] = 0.6
        expressions[13] = 0.2
        expressions[14] = 0.8
        expressions[15] = 0.1
        expressions[16] = 0.2
        expressions[17] = 0.7
        expressions[18] = 0.1
        expressions[19] = 0.9
        expressions[26] = 0.65
        landmarks2d = [_point2(320.0, 240.0) for _ in range(126)]
        landmarks3d = [_point3(0.0, 0.0, 1.0) for _ in range(126)]
        return SimpleNamespace(
            detected=True,
            expressions=expressions,
            head_rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            head_translation=SimpleNamespace(x=2.0, y=3.0, z=-4.0),
            boxes=[SimpleNamespace(x=160.0, y=120.0, width=320.0, height=240.0)],
            landmarks2d=landmarks2d,
            landmarks3d=landmarks3d,
        )

    def _fake_face_result_with_rotation(self, xyz_degrees: tuple[float, float, float]):
        result = self._fake_face_result()
        qx, qy, qz, qw = R.from_euler("xyz", xyz_degrees, degrees=True).as_quat()
        result.head_rotation = SimpleNamespace(x=qx, y=qy, z=qz, w=qw)
        return result

    def _fake_body_result(self, confidence_value: float = 0.8, detected: bool = True):
        keypoints3d = [_point3(0.0, 0.0, 0.0) for _ in range(34)]
        keypoints2d = [_point2(0.0, 0.0) for _ in range(34)]
        joint_angles = [SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0) for _ in range(34)]
        confidence = [0.0] * 34
        keypoints3d[3] = _point3(0.0, 20.0, 990.0)
        keypoints3d[6] = _point3(0.0, 0.0, 1000.0)
        keypoints3d[20] = _point3(100.0, 50.0, 980.0)
        keypoints3d[21] = _point3(-100.0, 50.0, 980.0)
        keypoints3d[22] = _point3(200.0, 120.0, 950.0)
        keypoints3d[23] = _point3(-200.0, 120.0, 950.0)
        keypoints3d[24] = _point3(250.0, 150.0, 940.0)
        keypoints3d[25] = _point3(-250.0, 150.0, 940.0)
        for idx in (3, 20, 21, 22, 23, 24, 25):
            confidence[idx] = confidence_value
        return SimpleNamespace(
            detected=detected,
            num_keypoints=34,
            keypoints2d=keypoints2d,
            keypoints3d=keypoints3d,
            joint_angles=joint_angles,
            confidence=confidence,
        )

    def test_mapper_combines_multi_source_targets(self) -> None:
        mapper = maxine_adapter.MaxineFaceMapper()
        mapped = dict(mapper.map_expressions(self._fake_face_result().expressions))
        cheek_puff_idx = mapper.target_index["CheekPuff"]
        self.assertEqual(mapped[cheek_puff_idx], 0.8)

    def test_apply_maxine_face_writes_existing_state_without_smoothing(self) -> None:
        g.config["Smoothing"]["enable"] = False
        before_version = g.face_version

        maxine_adapter.apply_maxine_face(self._fake_face_result(), (480, 640, 3))

        self.assertEqual(g.data["BlendShapes"][1]["v"], 0.25)
        self.assertEqual(g.data["BlendShapes"][2]["v"], 0.35)
        self.assertEqual(g.data["BlendShapes"][6]["v"], 0.8)
        self.assertEqual(g.data["BlendShapes"][25]["v"], 0.65)
        self.assertAlmostEqual(g.data["HeadImagePosition"][0]["v"], 0.5)
        self.assertAlmostEqual(g.data["HeadImagePosition"][1]["v"], 0.5)
        self.assertAlmostEqual(g.data["BlendShapes"][56]["v"], 0.6)
        self.assertAlmostEqual(g.data["BlendShapes"][57]["v"], 0.5)
        self.assertAlmostEqual(g.data["BlendShapes"][59]["v"], 0.6)
        self.assertAlmostEqual(g.data["BlendShapes"][60]["v"], -0.7)
        self.assertGreater(g.face_version, before_version)
        self.assertIsNotNone(g.maxine_face_result)
        self.assertIsNotNone(g.maxine_face_landmarks)

    def test_apply_maxine_face_writes_latest_data_with_smoothing(self) -> None:
        g.config["Smoothing"]["enable"] = True

        maxine_adapter.apply_maxine_face(self._fake_face_result(), (480, 640, 3))

        self.assertEqual(g.latest_data[1], 0.25)
        self.assertEqual(g.latest_data[2], 0.35)
        self.assertEqual(g.latest_data[6], 0.8)
        self.assertEqual(g.latest_data[25], 0.65)
        self.assertAlmostEqual(g.latest_data[114], 0.5)
        self.assertAlmostEqual(g.latest_data[115], 0.5)

    def test_apply_maxine_face_uses_maxine_head_rotation_scale(self) -> None:
        g.config["Smoothing"]["enable"] = False
        g.config["Tracking"]["Head"]["enable"] = True
        g.config["Tracking"]["Head"]["yaw_rotation_scalar"] = 1.0
        g.config["Tracking"]["Head"]["pitch_rotation_scalar"] = 1.0
        g.config["Tracking"]["Head"]["roll_rotation_scalar"] = 1.0
        g.config["Model"]["Maxine"].setdefault("Head", {})["rotation_scale"] = [1.0, -1.0, -1.0]
        g.config["Model"]["Maxine"]["Head"]["rotation_offset"] = [0.0, 0.0, 0.0]

        maxine_adapter.apply_maxine_face(self._fake_face_result_with_rotation((10.0, 20.0, 30.0)), (480, 640, 3))

        self.assertAlmostEqual(g.data["Rotation"][0]["v"], 20.0)
        self.assertAlmostEqual(g.data["Rotation"][1]["v"], -10.0)
        self.assertAlmostEqual(g.data["Rotation"][2]["v"], -30.0)

    def test_apply_maxine_face_uses_fixed_head_coordinate_mapping(self) -> None:
        g.config["Smoothing"]["enable"] = False
        g.config["Tracking"]["Head"]["enable"] = True

        maxine_adapter.apply_maxine_face(self._fake_face_result(), (480, 640, 3))

        self.assertAlmostEqual(g.data["Position"][0]["v"], -2.0)
        self.assertAlmostEqual(g.data["Position"][1]["v"], 4.0)
        self.assertAlmostEqual(g.data["Position"][2]["v"], 3.0)

    def test_apply_maxine_body_writes_tracker_state_and_data(self) -> None:
        g.config["Tracking"].setdefault("Body", {})["enable"] = True
        g.config["Model"].setdefault("Maxine", {})["body_position_scale"] = [-0.001, -0.001, 0.001]
        g.config["Model"]["Maxine"]["body_position_offset"] = [0.0, 0.0, 0.0]

        maxine_adapter.apply_maxine_body(self._fake_body_result())

        left_shoulder = g.maxine_body_trackers["LeftShoulder"]
        self.assertTrue(left_shoulder.enabled)
        self.assertAlmostEqual(left_shoulder.position[0], -0.1)
        self.assertAlmostEqual(left_shoulder.position[1], -0.05)
        self.assertAlmostEqual(left_shoulder.position[2], -0.02)
        self.assertEqual(left_shoulder.rotation, (0.0, 0.0, 0.0, 1.0))
        self.assertAlmostEqual(g.data["LeftShoulderPosition"][0]["v"], -0.1)
        self.assertAlmostEqual(g.data["LeftShoulderRotation"][3]["v"], 1.0)
        self.assertIs(g.pose_landmarks, g.maxine_body_result)

    def test_apply_maxine_body_holds_then_disables_low_confidence(self) -> None:
        g.config["Tracking"].setdefault("Body", {})["enable"] = True
        g.config["Model"].setdefault("Maxine", {})["body_confidence_on"] = 0.35
        g.config["Model"]["Maxine"]["body_confidence_hold"] = 0.2
        g.config["Model"]["Maxine"]["body_hold_frames"] = 1

        maxine_adapter.apply_maxine_body(self._fake_body_result(confidence_value=0.8))
        maxine_adapter.apply_maxine_body(self._fake_body_result(confidence_value=0.1))
        self.assertTrue(g.maxine_body_trackers["LeftElbow"].enabled)
        self.assertEqual(g.maxine_body_trackers["LeftElbow"].hold_count, 1)

        maxine_adapter.apply_maxine_body(self._fake_body_result(confidence_value=0.1))
        self.assertFalse(g.maxine_body_trackers["LeftElbow"].enabled)

    def test_apply_maxine_body_writes_maxine_wrist_to_hand_position(self) -> None:
        g.config["Tracking"].setdefault("Body", {})["enable"] = True
        g.config["Tracking"]["Hand"]["use_maxine_wrist_position"] = True
        g.config["Smoothing"]["enable"] = False

        maxine_adapter.apply_maxine_body(self._fake_body_result())

        self.assertTrue(g.maxine_body_trackers["LeftWrist"].enabled)
        self.assertTrue(g.maxine_body_trackers["RightWrist"].enabled)
        self.assertAlmostEqual(g.data["LeftHandPosition"][0]["v"], -0.25)
        self.assertAlmostEqual(g.data["LeftHandPosition"][1]["v"], -0.15)
        self.assertAlmostEqual(g.data["LeftHandPosition"][2]["v"], -0.06)
        self.assertAlmostEqual(g.data["RightHandPosition"][0]["v"], 0.25)

    def test_maxine_body_x_axis_matches_original_mediapipe_hand_convention(self) -> None:
        g.config["Tracking"].setdefault("Body", {})["enable"] = True
        g.config["Tracking"]["Hand"]["use_maxine_wrist_position"] = True
        g.config["Smoothing"]["enable"] = False

        maxine_adapter.apply_maxine_body(self._fake_body_result())

        self.assertAlmostEqual(g.maxine_body_trackers["LeftShoulder"].position[0], -0.1)
        self.assertAlmostEqual(g.maxine_body_trackers["RightShoulder"].position[0], 0.1)
        self.assertAlmostEqual(g.data["LeftHandPosition"][0]["v"], -0.25)
        self.assertAlmostEqual(g.data["RightHandPosition"][0]["v"], 0.25)

    def test_apply_maxine_body_can_write_optional_chest_and_wrist_trackers(self) -> None:
        g.config["Tracking"].setdefault("Body", {})["enable"] = True
        g.config["Tracking"]["Body"]["send_chest"] = True
        g.config["Tracking"]["Body"]["send_wrists"] = True
        g.config["Model"].setdefault("Maxine", {})["body_position_scale"] = [-0.001, -0.001, -0.001]
        g.config["Model"]["Maxine"]["body_position_offset"] = [0.0, 0.0, 0.0]

        maxine_adapter.apply_maxine_body(self._fake_body_result())

        self.assertTrue(g.maxine_body_trackers["Chest"].enabled)
        self.assertTrue(g.maxine_body_trackers["LeftWrist"].enabled)
        self.assertTrue(g.maxine_body_trackers["RightWrist"].enabled)
        self.assertAlmostEqual(g.data["ChestPosition"][1]["v"], -0.02)
        self.assertAlmostEqual(g.data["LeftWristPosition"][0]["v"], -0.25)
        self.assertAlmostEqual(g.data["RightWristPosition"][0]["v"], 0.25)

    def test_flip_x_does_not_swap_maxine_body_semantic_sides(self) -> None:
        g.config["Setting"]["flip_x"] = True
        g.config["Tracking"].setdefault("Body", {})["enable"] = True
        g.config["Tracking"]["Body"]["send_wrists"] = True
        g.config["Model"].setdefault("Maxine", {})["body_position_scale"] = [-0.001, -0.001, 0.001]
        g.config["Model"]["Maxine"]["body_position_offset"] = [0.0, 0.0, 0.0]

        maxine_adapter.apply_maxine_body(self._fake_body_result())

        self.assertTrue(g.maxine_body_trackers["LeftWrist"].enabled)
        self.assertTrue(g.maxine_body_trackers["RightWrist"].enabled)
        self.assertAlmostEqual(g.data["LeftWristPosition"][0]["v"], -0.25)
        self.assertAlmostEqual(g.data["RightWristPosition"][0]["v"], 0.25)
        self.assertAlmostEqual(g.data["RightWristPosition"][2]["v"], -0.06)


if __name__ == "__main__":
    unittest.main()
