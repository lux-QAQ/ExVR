from __future__ import annotations

import json
import unittest
from pathlib import Path

from tracker.face.tongue import MAXINE_MOUTH_ROI_INDICES


ROOT = Path(__file__).resolve().parents[1]


class MaxineMappingIntegrityTests(unittest.TestCase):
    def test_maxine_expression_mapping_uses_every_source_expression_once(self) -> None:
        mapping = json.loads((ROOT / "settings" / "maxine_face_mapping.json").read_text(encoding="utf-8"))
        source_indices = []
        targets = []

        for item in mapping["items"]:
            targets.append(item["target"])
            if "source_index" in item:
                source_indices.append(item["source_index"])
            else:
                source_indices.extend(item["source_indices"])

        self.assertEqual(sorted(source_indices), list(range(mapping["source_expression_count"])))
        self.assertEqual(len(targets), len(set(targets)))

    def test_maxine_mouth_roi_matches_expression_app_126_landmarks(self) -> None:
        mapping = json.loads((ROOT / "settings" / "maxine_landmark_mapping.json").read_text(encoding="utf-8"))

        # From AR-SDK-Samples/utils/featureVertexName.cpp:
        # 98 right mouth corner, 104 left mouth corner,
        # 101 upper lip middle top, 107 lower lip middle bottom.
        expected = [98, 104, 101, 107]
        self.assertEqual(mapping["mouth_roi_indices"], expected)
        self.assertEqual(MAXINE_MOUTH_ROI_INDICES, expected)


if __name__ == "__main__":
    unittest.main()
