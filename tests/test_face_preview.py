from __future__ import annotations

import copy
import struct
import unittest

import numpy as np

import utils.globals as g
from tracker.face.face import compose_expression_preview, draw_expression_avatar
from utils.actions import reset_eye
from utils.sender import pack_data


class FacePreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self._data = copy.deepcopy(g.data)
        self._default_data = copy.deepcopy(g.default_data)

    def tearDown(self) -> None:
        g.data = self._data
        g.default_data = self._default_data

    def test_expression_preview_keeps_input_height_and_adds_avatar_panel(self) -> None:
        image = np.zeros((108, 192, 3), dtype=np.uint8)
        preview = compose_expression_preview(image)

        self.assertEqual(preview.shape, (108, 384, 3))
        self.assertTrue(preview.flags["C_CONTIGUOUS"])

    def test_expression_avatar_reflects_blendshape_snapshot(self) -> None:
        for item in g.data["BlendShapes"]:
            if item["k"] == "JawOpen":
                item["v"] = 1.0
            if item["k"] == "MouthSmileLeft":
                item["v"] = 1.0
            if item["k"] == "MouthSmileRight":
                item["v"] = 1.0

        avatar = draw_expression_avatar(np.zeros((120, 120, 3), dtype=np.uint8))

        self.assertEqual(avatar.shape, (120, 120, 3))
        self.assertGreater(int(avatar.sum()), 0)

    def test_reset_eye_neutralizes_blink_without_legacy_partial_blink(self) -> None:
        g.data["BlendShapes"][9]["v"] = 0.35
        g.data["BlendShapes"][10]["v"] = 0.40

        reset_eye()

        self.assertAlmostEqual(g.data["BlendShapes"][9]["s"], -0.35)
        self.assertAlmostEqual(g.data["BlendShapes"][10]["s"], -0.40)
        packed = pack_data({"BlendShapes": g.data["BlendShapes"]}, {"BlendShapes": g.default_data["BlendShapes"]})
        values = struct.unpack(f">{len(g.data['BlendShapes']) - 1}f", packed)
        self.assertAlmostEqual(values[8], 0.0)
        self.assertAlmostEqual(values[9], 0.0)

    def test_face_sender_clamps_negative_standard_blendshapes_but_keeps_eye_rotation_signed(self) -> None:
        g.data["BlendShapes"][9].update({"v": 0.1, "s": -0.4, "w": 1.0, "max": 1.0, "e": True})
        g.data["BlendShapes"][56].update({"v": -0.5, "s": 0.0, "w": 1.0, "max": 1.0, "e": True})

        packed = pack_data({"BlendShapes": g.data["BlendShapes"]}, {"BlendShapes": g.default_data["BlendShapes"]})
        values = struct.unpack(f">{len(g.data['BlendShapes']) - 1}f", packed)

        self.assertAlmostEqual(values[8], 0.0)
        self.assertAlmostEqual(values[55], -0.5)


if __name__ == "__main__":
    unittest.main()
