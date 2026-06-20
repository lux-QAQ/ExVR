from __future__ import annotations

import os
import sys
import unittest
import json
from pathlib import Path


def _add_dll_dir(path: Path) -> None:
    if os.name == "nt" and path.exists():
        os.add_dll_directory(str(path))


def _import_module():
    module_dir = Path(os.environ.get("EXVR_MAXINE_MODULE_DIR", "cxx/exvr_maxine/build/Release")).resolve()
    sys.path.insert(0, str(module_dir))
    _add_dll_dir(module_dir)

    arsdk_root = os.environ.get("ARSDK_ROOT")
    if arsdk_root:
        root = Path(arsdk_root)
        _add_dll_dir(root / "bin")
        for feature in (
            "nvarbodydetection",
            "nvarbodyposeestimation",
            "nvarfaceboxdetection",
            "nvarlandmarkdetection",
            "nvarfaceexpressions",
        ):
            _add_dll_dir(root / "features" / feature / "bin")

    import exvr_maxine

    return exvr_maxine


class MaxineBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exvr_maxine = _import_module()

    def test_config_defaults_are_realtime_oriented(self) -> None:
        config = self.exvr_maxine.MaxineBridgeConfig()
        self.assertTrue(config.enable_face)
        self.assertTrue(config.enable_body)
        self.assertEqual(config.width, 640)
        self.assertEqual(config.height, 480)
        self.assertEqual(config.face.pose_mode, 1)
        self.assertTrue(config.face.enable_cheek_puff)
        self.assertTrue(config.body.temporal)
        self.assertTrue(config.body.use_cuda_graph)

    def test_bridge_rejects_disabling_all_backends(self) -> None:
        config = self.exvr_maxine.MaxineBridgeConfig()
        config.enable_face = False
        config.enable_body = False
        with self.assertRaises(ValueError):
            self.exvr_maxine.MaxineBridge(config)

    def test_result_value_objects_are_constructible(self) -> None:
        face = self.exvr_maxine.FaceResult()
        body = self.exvr_maxine.BodyResult()
        frame = self.exvr_maxine.MaxineFrameResult()
        self.assertFalse(face.detected)
        self.assertFalse(body.detected)
        self.assertEqual(frame.frame_id, 0)

    def test_maxine_face_mapping_targets_existing_blendshapes(self) -> None:
        data = json.loads(Path("settings/data.json").read_text(encoding="utf-8"))
        mapping = json.loads(Path("settings/maxine_face_mapping.json").read_text(encoding="utf-8"))
        target_names = {item["k"] for item in data["BlendShapes"]}
        expression_count = mapping["source_expression_count"]

        for item in mapping["items"]:
            self.assertIn(item["target"], target_names)
            if "source_index" in item:
                self.assertGreaterEqual(item["source_index"], 0)
                self.assertLess(item["source_index"], expression_count)
            else:
                self.assertIn("source_indices", item)
                self.assertIn(item.get("combine"), {"max", "mean"})
                for source_index in item["source_indices"]:
                    self.assertGreaterEqual(source_index, 0)
                    self.assertLess(source_index, expression_count)


if __name__ == "__main__":
    unittest.main()
