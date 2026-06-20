from __future__ import annotations

import copy
import unittest

import numpy as np

import utils.globals as g
from tracker.face.face import compose_expression_preview, draw_expression_avatar


class FacePreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self._data = copy.deepcopy(g.data)

    def tearDown(self) -> None:
        g.data = self._data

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


if __name__ == "__main__":
    unittest.main()
