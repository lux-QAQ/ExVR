from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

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
        maxine_adapter._face_mapper = None

    def tearDown(self) -> None:
        g.config = self._config
        g.data = self._data
        g.latest_data = self._latest_data
        g.face_version = self._face_version
        g.maxine_face_result = None
        g.maxine_face_landmarks = None
        maxine_adapter._face_mapper = None

    def _fake_face_result(self):
        expressions = [0.0] * 53
        expressions[0] = 0.25
        expressions[1] = 0.35
        expressions[6] = 0.2
        expressions[7] = 0.8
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


if __name__ == "__main__":
    unittest.main()
