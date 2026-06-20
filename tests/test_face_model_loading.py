from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from tracker.face import face


class FaceModelLoadingTests(unittest.TestCase):
    def test_initialize_face_uses_model_buffer_on_windows_safe_path(self) -> None:
        captured = {}

        def fake_base_options(**kwargs):
            captured["base_options"] = kwargs
            return SimpleNamespace(**kwargs)

        def fake_options(**kwargs):
            captured["options"] = kwargs
            return SimpleNamespace(**kwargs)

        fake_landmarker = SimpleNamespace(create_from_options=mock.Mock(return_value=object()))
        fake_running_mode = SimpleNamespace(LIVE_STREAM="live_stream")

        with (
            mock.patch("tracker.face.face.mp.tasks.BaseOptions", side_effect=fake_base_options),
            mock.patch("tracker.face.face.mp.tasks.vision.FaceLandmarker", fake_landmarker),
            mock.patch("tracker.face.face.mp.tasks.vision.FaceLandmarkerOptions", side_effect=fake_options),
            mock.patch("tracker.face.face.mp.tasks.vision.RunningMode", fake_running_mode),
        ):
            face.initialize_face(None, output_mode="tongue_only")

        base_options = captured["base_options"]
        self.assertIn("model_asset_buffer", base_options)
        self.assertNotIn("model_asset_path", base_options)
        self.assertEqual(len(base_options["model_asset_buffer"]), face.FACE_MODEL_PATH.stat().st_size)
        fake_landmarker.create_from_options.assert_called_once()


if __name__ == "__main__":
    unittest.main()
