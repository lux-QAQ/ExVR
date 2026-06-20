from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from utils.downloader import ModelDownloader


class ModelDownloaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.manifest_path = self.root / "manifest.json"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def write_manifest(self, groups):
        self.manifest_path.write_text(json.dumps({"version": 1, "groups": groups}), encoding="utf-8")

    def test_missing_required_group_needs_attention(self) -> None:
        self.write_manifest(
            [
                {
                    "id": "test_group",
                    "name": "Test Group",
                    "files": [
                        {
                            "id": "model",
                            "path": "models/test/model.onnx",
                            "required": True,
                            "urls": [],
                        }
                    ],
                }
            ]
        )

        downloader = ModelDownloader(self.manifest_path, root=self.root)
        status = downloader.group_status("test_group")

        self.assertEqual(status.state, "missing")
        self.assertTrue(status.needs_attention)
        self.assertTrue(downloader.any_required_missing())

    def test_activation_path_controls_expected_missing_models(self) -> None:
        self.write_manifest(
            [
                {
                    "id": "rtmpose_hand",
                    "name": "RTMPose Hand",
                    "activation_path": ["Tracking", "Hand", "backend"],
                    "activation_values": ["rtmpose"],
                    "files": [
                        {
                            "id": "model",
                            "path": "models/rtmpose_hand/model.onnx",
                            "required": True,
                            "urls": [],
                        }
                    ],
                }
            ]
        )

        downloader = ModelDownloader(self.manifest_path, root=self.root)
        mediapipe_config = {"Tracking": {"Hand": {"backend": "mediapipe"}}}
        rtmpose_config = {"Tracking": {"Hand": {"backend": "rtmpose"}}}

        self.assertFalse(downloader.any_required_missing(mediapipe_config))
        self.assertTrue(downloader.any_required_missing(rtmpose_config))

    def test_download_zip_member_apply_config_and_delete_group(self) -> None:
        payload = b"fake onnx payload"
        digest = hashlib.sha256(payload).hexdigest()
        source_zip = self.root / "source.zip"
        with zipfile.ZipFile(source_zip, "w") as archive:
            archive.writestr("export/end2end.onnx", payload)

        self.write_manifest(
            [
                {
                    "id": "rtmpose_hand",
                    "name": "RTMPose Hand",
                    "primary_file": "pose",
                    "config_path": ["Model", "RTMPoseHand", "model_path"],
                    "files": [
                        {
                            "id": "pose",
                            "name": "Pose",
                            "path": "models/rtmpose_hand/rtmpose_hand.onnx",
                            "archive_member": "end2end.onnx",
                            "sha256": digest,
                            "urls": [source_zip.as_uri()],
                        },
                        {
                            "id": "detector",
                            "name": "Detector",
                            "path": "models/rtmpose_hand/rtmdet_hand.onnx",
                            "required": False,
                            "urls": [],
                        },
                    ],
                }
            ]
        )

        progress_events = []
        downloader = ModelDownloader(self.manifest_path, root=self.root)
        status = downloader.download_group("rtmpose_hand", progress=lambda *args: progress_events.append(args))
        model_path = self.root / "models" / "rtmpose_hand" / "rtmpose_hand.onnx"

        self.assertEqual(status.state, "ready")
        self.assertEqual(model_path.read_bytes(), payload)
        self.assertGreater(len(progress_events), 0)

        config = {"Model": {"RTMPoseHand": {"model_path": ""}}}
        self.assertTrue(downloader.apply_group_to_config(config, "rtmpose_hand"))
        self.assertEqual(config["Model"]["RTMPoseHand"]["model_path"], "models/rtmpose_hand/rtmpose_hand.onnx")

        deleted = downloader.delete_group("rtmpose_hand")
        self.assertEqual(deleted.state, "missing")
        self.assertFalse(model_path.exists())


if __name__ == "__main__":
    unittest.main()
