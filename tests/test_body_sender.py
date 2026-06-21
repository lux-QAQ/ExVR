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

    def test_hand_pose_can_be_disabled_without_blocking_skeleton(self) -> None:
        g.config["Tracking"]["Hand"]["send_vmt_pose"] = False
        g.config["Tracking"]["Hand"]["send_vmt_skeleton"] = True
        with patch("utils.hand_sender.udp_client.SimpleUDPClient", FakeOscClient):
            sender = GloveControllerSender()
            sender.send_hand(True, sender.left_hand)
            sender.send_finger(True, sender.left_hand)

        messages = FakeOscClient.instances[0].messages
        self.assertFalse(any(msg[0] == "/VMT/Joint/Driver" for msg in messages))
        self.assertTrue(any(msg[0] == "/VMT/Skeleton/Scalar" for msg in messages))

    def test_hand_inputs_can_be_disabled(self) -> None:
        g.config["Tracking"]["Hand"]["send_vmt_inputs"] = False
        with patch("utils.hand_sender.udp_client.SimpleUDPClient", FakeOscClient):
            sender = GloveControllerSender()
            sender.send_trigger(True, 0, 1.0)
            sender.send_button(True, 0, 1)

        messages = FakeOscClient.instances[0].messages
        self.assertFalse(any(msg[0].startswith("/VMT/Input/") for msg in messages))

    def test_default_hand_sender_keeps_recognized_side_for_vmt(self) -> None:
        with patch("utils.hand_sender.udp_client.SimpleUDPClient", FakeOscClient):
            sender = GloveControllerSender()
            sender.left_hand.position = (-0.2, 0.1, -0.4)
            sender.right_hand.position = (0.2, 0.1, -0.4)
            sender.send_hand(True, sender.left_hand)
            sender.send_hand(False, sender.right_hand)

        joint_messages = [msg for msg in FakeOscClient.instances[0].messages if msg[0] == "/VMT/Joint/Driver"]
        self.assertEqual(joint_messages[0][1][0:2], [1, 5])
        self.assertEqual(joint_messages[0][1][3:6], [-0.2, 0.1, -0.4])
        self.assertEqual(joint_messages[1][1][0:2], [2, 6])
        self.assertEqual(joint_messages[1][1][3:6], [0.2, 0.1, -0.4])

    def test_hand_sender_uses_vmt_documented_left_right_mapping(self) -> None:
        g.config["Tracking"]["Hand"]["vmt_left_index"] = 1
        g.config["Tracking"]["Hand"]["vmt_right_index"] = 2
        g.config["Tracking"]["Hand"]["vmt_left_mode"] = 5
        g.config["Tracking"]["Hand"]["vmt_right_mode"] = 6
        with patch("utils.hand_sender.udp_client.SimpleUDPClient", FakeOscClient):
            sender = GloveControllerSender()
            sender.left_hand.position = (0.1, 0.2, 0.3)
            sender.right_hand.position = (0.4, 0.5, 0.6)
            sender.send_hand(True, sender.left_hand)
            sender.send_hand(False, sender.right_hand)

        joint_messages = [msg for msg in FakeOscClient.instances[0].messages if msg[0] == "/VMT/Joint/Driver"]
        self.assertEqual(joint_messages[0][1][0:2], [1, 5])
        self.assertEqual(joint_messages[1][1][0:2], [2, 6])

    def test_vmt_hand_index_is_consistent_for_pose_skeleton_and_inputs(self) -> None:
        g.config["Tracking"]["Hand"]["vmt_left_index"] = 1
        g.config["Tracking"]["Hand"]["vmt_right_index"] = 2
        g.config["Tracking"]["Hand"]["vmt_left_mode"] = 5
        g.config["Tracking"]["Hand"]["vmt_right_mode"] = 6
        with patch("utils.hand_sender.udp_client.SimpleUDPClient", FakeOscClient):
            sender = GloveControllerSender()
            sender.left_hand.position = (0.1, 0.2, 0.3)
            sender.right_hand.position = (0.4, 0.5, 0.6)
            sender.send_hand(True, sender.left_hand)
            sender.send_hand(False, sender.right_hand)
            sender.send_finger(True, sender.left_hand)
            sender.send_trigger(True, 0, 1.0)

        messages = FakeOscClient.instances[0].messages
        joint_messages = [msg for msg in messages if msg[0] == "/VMT/Joint/Driver"]
        scalar_messages = [msg for msg in messages if msg[0] == "/VMT/Skeleton/Scalar"]
        apply_messages = [msg for msg in messages if msg[0] == "/VMT/Skeleton/Apply"]
        trigger_messages = [msg for msg in messages if msg[0] == "/VMT/Input/Trigger"]

        self.assertEqual(joint_messages[0][1][0:2], [1, 5])
        self.assertEqual(joint_messages[1][1][0:2], [2, 6])
        self.assertEqual({msg[1][0] for msg in scalar_messages}, {1})
        self.assertEqual(apply_messages[0][1][0], 1)
        self.assertEqual(trigger_messages[0][1][0], 1)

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
