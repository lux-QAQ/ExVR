from __future__ import annotations

import copy
import unittest
from unittest import mock

import numpy as np

import utils.globals as g
from tracker.hand import rtmpose_hand
from tracker.hand.rtmpose_hand import HandRoi, RTMPoseHandDetector


class RTMPoseHandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._config = copy.deepcopy(g.config)

    def tearDown(self) -> None:
        g.config = self._config

    def test_provider_plan_auto_prefers_gpu_backends(self) -> None:
        with mock.patch.object(rtmpose_hand.ort, "get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]):
            providers = rtmpose_hand._available_provider_list({"backend": "auto"})

        self.assertEqual(providers, ["CUDAExecutionProvider", "CPUExecutionProvider"])

    def test_decode_simcc_uses_configured_split_ratio(self) -> None:
        detector = RTMPoseHandDetector.__new__(RTMPoseHandDetector)
        detector.input_w = 256
        detector.input_h = 256
        detector.simcc_split_ratio = 2.0
        simcc_x = np.zeros((1, 21, 512), dtype=np.float32)
        simcc_y = np.zeros((1, 21, 512), dtype=np.float32)
        simcc_x[0, :, 100] = 10.0
        simcc_y[0, :, 200] = 10.0

        points, scores = detector._decode_outputs([simcc_x, simcc_y])

        self.assertEqual(points.shape, (21, 2))
        self.assertTrue(np.allclose(points[0], [50.0, 100.0]))
        self.assertEqual(scores.shape, (21,))
        self.assertGreater(float(scores[0]), 0.5)

    def test_preprocess_inverse_affine_restores_roi_center(self) -> None:
        detector = RTMPoseHandDetector.__new__(RTMPoseHandDetector)
        detector.input_w = 256
        detector.input_h = 256
        detector.channels_last = False
        detector.normalize = False
        detector.mean = np.zeros(3, dtype=np.float32)
        detector.std = np.ones(3, dtype=np.float32)
        detector.min_roi_size = 64.0
        roi = HandRoi("Left", 70, 40, 170, 140, 120.0, 90.0, 100.0)

        tensor, inv_affine = detector._preprocess(np.zeros((200, 240, 3), dtype=np.uint8), roi)
        restored = np.asarray([[128.0, 128.0, 1.0]], dtype=np.float32) @ inv_affine.T

        self.assertEqual(tensor.shape, (1, 3, 256, 256))
        self.assertTrue(np.allclose(restored[0], [120.0, 90.0], atol=1.0))


if __name__ == "__main__":
    unittest.main()
