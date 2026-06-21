from dataclasses import dataclass
from pythonosc import udp_client
import utils.globals as g
import time

def setup_controller():
    controller = GloveControllerSender(osc_ip=g.config["Sending"]["address"], osc_port=39570)
    return controller

# Define a simple Transform class to hold position and rotation data
@dataclass
class Transform:
    position: tuple  # (x, y, z)
    rotation: tuple  # (x, y, z, w)
    finger: tuple  # (0,1,2,3,4)
    follow: bool
    enable: bool
    force_enable: bool
    change_flag: bool

@dataclass
class TrackerTransform:
    index: int
    mode: int
    position: tuple
    rotation: tuple
    serial: str
    enable: bool

# GloveControllerSender equivalent in Python
class GloveControllerSender:
    def __init__(self, osc_ip: str = "127.0.0.1", osc_port: int = 39570):
        # Initialize OSC client
        self.client = udp_client.SimpleUDPClient(osc_ip, osc_port)

        self.left_hand = Transform((0, 0, 0), (0, 0, 0, 1), (1.0, 1.0, 1.0, 1.0, 1.0),False,False,False,True)
        self.right_hand = Transform((0, 0, 0), (0, 0, 0, 1), (1.0, 1.0, 1.0, 1.0, 1.0),False,False,False,True)
        self.body_trackers = {}
        self.keepalive_interval = 0.5
        self.pose_epsilon = 1e-4
        self._last_hand = {True: None, False: None}
        self._last_hand_time = {True: 0.0, False: 0.0}
        self._last_finger = {True: None, False: None}
        self._last_finger_time = {True: 0.0, False: 0.0}
        self._last_disabled = {True: None, False: None}
        self._last_tracker = {}
        self._last_tracker_time = {}
        self._last_tracker_disabled = {}
        self._last_input = {}
        self._last_input_time = {}
        self.vmt_init()

    def _hand_cfg(self):
        return g.config.get("Tracking", {}).get("Hand", {})

    def _vmt_hand_index(self, is_left_hand):
        # VMT device indices are semantic output slots, not a coordinate-system
        # correction knob. A recognized left hand must always drive the left VMT
        # controller index, and a recognized right hand must always drive the
        # right index. Axis/sign fixes belong upstream where positions are built.
        key = "vmt_left_index" if is_left_hand else "vmt_right_index"
        return int(self._hand_cfg().get(key, 1 if is_left_hand else 2))

    def _vmt_hand_mode(self, is_left_hand):
        key = "vmt_left_mode" if is_left_hand else "vmt_right_mode"
        return int(self._hand_cfg().get(key, 5 if is_left_hand else 6))

    def _vmt_target_serial(self):
        return str(self._hand_cfg().get("vmt_target_serial", "HMD"))

    def _due(self, last_time):
        return (time.monotonic() - last_time) >= self.keepalive_interval

    def _values_changed(self, prev, curr, epsilon=None):
        if prev is None:
            return True
        if len(prev) != len(curr):
            return True
        eps = self.pose_epsilon if epsilon is None else epsilon
        return any(abs(float(a) - float(b)) > eps for a, b in zip(prev, curr))

    def _input_changed_or_due(self, cache_key, status):
        now = time.monotonic()
        if self._last_input.get(cache_key) == status and (now - self._last_input_time.get(cache_key, 0.0)) < self.keepalive_interval:
            return False
        self._last_input[cache_key] = status
        self._last_input_time[cache_key] = now
        return True

    def send_hand(self, is_left_hand, target: Transform):
        if not g.config["Tracking"]["Hand"].get("send_vmt_pose", True):
            return
        hand_key = tuple(target.position) + tuple(target.rotation)
        if self._last_disabled[is_left_hand] is not True and not self._values_changed(self._last_hand[is_left_hand], hand_key) and not self._due(self._last_hand_time[is_left_hand]):
            return
        self._last_hand[is_left_hand] = hand_key
        self._last_hand_time[is_left_hand] = time.monotonic()
        self._last_disabled[is_left_hand] = False
        message = [
            self._vmt_hand_index(is_left_hand),
            self._vmt_hand_mode(is_left_hand),
            0.0,  # timeoffset
            target.position[0],
            target.position[1],
            target.position[2],  # -0.25,
            target.rotation[0],
            target.rotation[1],
            target.rotation[2],
            target.rotation[3],
            self._vmt_target_serial(),
        ]

        # if target.follow:
        #     self.client.send_message("/VMT/Follow/Driver", message)
        # else:
        #     self.client.send_message("/VMT/Joint/Driver", message)
        self.client.send_message("/VMT/Joint/Driver", message)

    def disable_hand(self,is_left_hand):
        if not g.config["Tracking"]["Hand"].get("send_vmt_pose", True):
            return
        if self._last_disabled[is_left_hand] is True and not self._due(self._last_hand_time[is_left_hand]):
            return
        self._last_disabled[is_left_hand] = True
        self._last_hand_time[is_left_hand] = time.monotonic()
        message = [self._vmt_hand_index(is_left_hand), 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.client.send_message("/VMT/Room/Unity", message)

    def send_tracker(self, target: TrackerTransform):
        tracker_key = tuple(target.position) + tuple(target.rotation)
        if (
            self._last_tracker_disabled.get(target.index) is not True
            and not self._values_changed(self._last_tracker.get(target.index), tracker_key)
            and not self._due(self._last_tracker_time.get(target.index, 0.0))
        ):
            return
        self._last_tracker[target.index] = tracker_key
        self._last_tracker_time[target.index] = time.monotonic()
        self._last_tracker_disabled[target.index] = False
        message = [
            int(target.index),
            int(target.mode),
            0.0,
            target.position[0],
            target.position[1],
            target.position[2],
            target.rotation[0],
            target.rotation[1],
            target.rotation[2],
            target.rotation[3],
            target.serial,
        ]
        self.client.send_message("/VMT/Joint/Driver", message)

    def disable_tracker(self, index):
        index = int(index)
        if self._last_tracker_disabled.get(index) is True and not self._due(self._last_tracker_time.get(index, 0.0)):
            return
        self._last_tracker_disabled[index] = True
        self._last_tracker_time[index] = time.monotonic()
        message = [index, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.client.send_message("/VMT/Room/Unity", message)

    def send_finger(self, is_left_hand, target: Transform):
        if not g.config["Tracking"]["Hand"].get("send_vmt_skeleton", True):
            return
        finger_key = tuple(float(value) for value in target.finger)
        if not self._values_changed(self._last_finger[is_left_hand], finger_key, 1e-3) and not self._due(self._last_finger_time[is_left_hand]):
            return
        self._last_finger[is_left_hand] = finger_key
        self._last_finger_time[is_left_hand] = time.monotonic()
        for i, value in enumerate(target.finger):
            index = i + 1
            message_0 = [
                self._vmt_hand_index(is_left_hand),
                int(index),
                float(value),
                0,
                0,
            ]
            self.client.send_message("/VMT/Skeleton/Scalar", message_0)
        message_1 = [self._vmt_hand_index(is_left_hand), 0.0]
        self.client.send_message("/VMT/Skeleton/Apply", message_1)

    def send_button(self,is_left_hand, index,status):
        if not g.config["Tracking"]["Hand"].get("send_vmt_inputs", True):
            return
        cache_key = ("button", is_left_hand, index)
        if not self._input_changed_or_due(cache_key, int(status)):
            return
        message = [self._vmt_hand_index(is_left_hand), int(index), 0.0, int(status)]
        self.client.send_message("/VMT/Input/Button", message)

    def send_trigger(self, is_left_hand, index, status=0.0):
        if not g.config["Tracking"]["Hand"].get("send_vmt_inputs", True):
            return
        cache_key = ("trigger", is_left_hand, index)
        status = float(status)
        if not self._input_changed_or_due(cache_key, status):
            return
        message = [self._vmt_hand_index(is_left_hand), int(index), 0.0, status]
        self.client.send_message("/VMT/Input/Trigger", message)

    def send_joystick(self, is_left_hand, index, status_0=0.0, status_1=0.0):
        if not g.config["Tracking"]["Hand"].get("send_vmt_inputs", True):
            return
        cache_key = ("joystick", is_left_hand, index)
        status = (float(status_0), float(status_1))
        if not self._input_changed_or_due(cache_key, status):
            return
        message = [
            self._vmt_hand_index(is_left_hand),
            int(index),
            0.0,
            float(status_0),
            float(status_1),
        ]
        self.client.send_message("/VMT/Input/Joystick", message)

    def send_joystick_click(self,is_left_hand, index, status):
        if not g.config["Tracking"]["Hand"].get("send_vmt_inputs", True):
            return
        cache_key = ("joystick_click", is_left_hand, index)
        if not self._input_changed_or_due(cache_key, int(status)):
            return
        message = [
            self._vmt_hand_index(is_left_hand),
            int(index),
            0.0,
            int(status)
        ]
        self.client.send_message("/VMT/Input/Joystick/Click", message)

    def vmt_init(self):
        self.client.send_message(
            "/VMT/SetRoomMatrix",
            [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -0.76, 0.0, 0.0, 1.0, 1.0],
        )

    def update(self):
        if not self.left_hand.enable and g.config["Tracking"]["Hand"]["enable_hand_down"] and not self.left_hand.force_enable:
            g.controller.send_trigger(True, 0, 0)
            self.disable_hand(True)
        else:
            self.send_hand(True, self.left_hand)
            self.send_finger(True, self.left_hand)

        if not self.right_hand.enable and g.config["Tracking"]["Hand"]["enable_hand_down"] and not self.right_hand.force_enable:
            g.controller.send_trigger(False, 0, 0)
            self.disable_hand(False)
        else:
            self.send_hand(False, self.right_hand)
            self.send_finger(False, self.right_hand)

        for tracker in self.body_trackers.values():
            if tracker.enable:
                self.send_tracker(tracker)
            else:
                self.disable_tracker(tracker.index)
