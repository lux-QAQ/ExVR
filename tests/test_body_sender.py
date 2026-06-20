from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import utils.globals as g
from tracker.maxine.maxine_adapter import BodyTrackerState
from utils.hand_sender import GloveControllerSender, TrackerTransform
from utils.sender import handling_body_data, snapshot_body_data


class FakeOscClient:
    instances = []

    def __init__(self, _ip: str, _port: int):
        self.messages = []
        FakeOscClient.instances.append(self)

    def send_message(self, address, message):
        self.messages.append((address, list(message)))


class BodySenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._config = copy.deepcopy(g.config)
        self._data = copy.deepcopy(g.data)
        self._default_data = copy.deepcopy(g.default_data)
        self._body_trackers = copy.deepcopy(getattr(g, "maxine_body_trackers", {}))
        FakeOscClient.instances.clear()

    def tearDown(self) -> None:
        g.config = self._config
        g.data = self._data
        g.default_data = self._default_data
        g.maxine_body_trackers = self._body_trackers
        FakeOscClient.instances.clear()

    def test_send_tracker_dedupes_unchanged_transform(self) -> None:
        with patch("utils.hand_sender.udp_client.SimpleUDPClient", FakeOscClient):
            sender = GloveControllerSender()
            target = TrackerTransform(
                index=3,
                mode=7,
                position=(0.1, 0.2, 0.3),
                rotation=(0.0, 0.0, 0.0, 1.0),
                serial="HMD",
                enable=True,
            )

            sender.send_tracker(target)
            sender.send_tracker(target)

        joint_messages = [msg for msg in FakeOscClient.instances[0].messages if msg[0] == "/VMT/Joint/Driver"]
        self.assertEqual(len(joint_messages), 1)
        self.assertEqual(joint_messages[0][1][0], 3)
        self.assertEqual(joint_messages[0][1][1], 7)

    def test_disable_tracker_dedupes_unchanged_disable(self) -> None:
        with patch("utils.hand_sender.udp_client.SimpleUDPClient", FakeOscClient):
            sender = GloveControllerSender()
            sender.disable_tracker(3)
            sender.disable_tracker(3)

        disabled = [msg for msg in FakeOscClient.instances[0].messages if msg[0] == "/VMT/Room/Unity"]
        self.assertEqual(len(disabled), 1)
        self.assertEqual(disabled[0][1][0], 3)
        self.assertEqual(disabled[0][1][1], 0)

    def test_handling_body_data_builds_enabled_tracker_transform(self) -> None:
        g.config["Tracking"].setdefault("Body", {})["enable"] = True
        g.config["Tracking"]["Body"]["tracker_mode"] = 7
        g.config["Tracking"]["Body"]["trackers"] = {
            "LeftShoulder": {"index": 3, "serial": "HMD"},
        }
        g.maxine_body_trackers = {
            "LeftShoulder": BodyTrackerState(
                position=(0.1, -0.2, 0.3),
                rotation=(0.0, 0.0, 0.0, 1.0),
                confidence=0.9,
                enabled=True,
            )
        }
        for i, value in enumerate((0.1, -0.2, 0.3)):
            g.data["LeftShoulderPosition"][i]["v"] = value
        for i, value in enumerate((0.0, 0.0, 0.0, 2.0)):
            g.data["LeftShoulderRotation"][i]["v"] = value

        data_snapshot = snapshot_body_data(g.data)
        default_snapshot = snapshot_body_data(g.default_data)
        body_state = handling_body_data(data_snapshot, default_snapshot)

        left_shoulder = body_state["LeftShoulder"]
        self.assertTrue(left_shoulder.enable)
        self.assertEqual(left_shoulder.index, 3)
        self.assertEqual(left_shoulder.mode, 7)
        self.assertEqual(left_shoulder.position, (0.1, -0.2, 0.3))
        self.assertEqual(left_shoulder.rotation, (0.0, 0.0, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
