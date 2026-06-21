import math
import socket
import struct
import threading
import time
import utils.globals as g
from scipy.spatial.transform import Rotation as R
import numpy as np
from utils.actions import set_head_yaw, set_head_pitch
from utils.blendshape_values import get_value, resolved_blendshape_value
from utils.hand_sender import TrackerTransform
from utils.perf import perf_timer

def copy_value_list(values):
    return [value.copy() for value in values]

HAND_SNAPSHOT_KEYS = (
    "LeftHandPosition",
    "LeftHandRotation",
    "LeftHandFinger",
    "RightHandPosition",
    "RightHandRotation",
    "RightHandFinger",
    "LeftControllerPosition",
    "LeftControllerRotation",
    "LeftControllerFinger",
    "RightControllerPosition",
    "RightControllerRotation",
    "RightControllerFinger",
)

BODY_TRACKER_NAMES = (
    "Chest",
    "LeftShoulder",
    "RightShoulder",
    "LeftElbow",
    "RightElbow",
    "LeftWrist",
    "RightWrist",
)

BODY_SNAPSHOT_KEYS = tuple(
    key
    for name in BODY_TRACKER_NAMES
    for key in (f"{name}Position", f"{name}Rotation")
)

def snapshot_hand_data(source):
    return {key: copy_value_list(source[key]) for key in HAND_SNAPSHOT_KEYS}

def snapshot_body_data(source):
    return {key: copy_value_list(source[key]) for key in BODY_SNAPSHOT_KEYS if key in source}

def get_value_without_shifting(value, value_d):
    if value["e"]:
        return value["v"]
    else:
        return value_d["v"]

def get_shift(value, value_d):
    if value["e"]:
        return value["s"]
    else:
        return value_d["s"]

def pack_data(data, default_data):
    chunks = []
    for idx, (value, value_d) in enumerate(zip(data["BlendShapes"][1:], default_data["BlendShapes"][1:]), start=1):
        v = resolved_blendshape_value(value, value_d, idx)
        chunks.append(struct.pack(">f", v))
    return b"".join(chunks)

hmd_data_prev=None
hmd_data_curr=None
def pack_hmd_data(data, default):
    global hmd_data_prev, hmd_data_curr
    rot = [get_value(a, b) for a, b in zip(data["Rotation"], default["Rotation"])]
    pos = [get_value(a, b) for a, b in zip(data["Position"], default["Position"])]
    qx, qy, qz, qw = R.from_euler('xzy', [rot[1], rot[2], -rot[0]], degrees=True).as_quat()
    if hmd_data_prev is None:
        hmd_data_prev = hmd_data_curr = pos
    delta = R.from_euler(
        'z', get_shift(data["Rotation"][0], default["Rotation"][0]), degrees=True
    ).apply([p - q for p, q in zip(pos, hmd_data_prev)])
    hmd_data_curr = [c + d for c, d in zip(hmd_data_curr, delta)]
    hmd_data_prev = pos
    return struct.pack("7d", *hmd_data_curr, qw, qx, qy, qz)

def calculate_endpoint(start_point, length, euler_angles):
    rotation = R.from_euler('xyz', euler_angles, degrees=True)
    direction_vector = np.array([0, 0, -length])
    rotated_vector = rotation.apply(direction_vector)
    endpoint = np.array(start_point) + rotated_vector
    return endpoint

def handling_hand_data(data, default_data):
    if g.config["Tracking"]["LeftController"]["enable"]:
        left_hand_type="Controller"
    else:
        left_hand_type = "Hand"
    if g.config["Tracking"]["RightController"]["enable"]:
        right_hand_type="Controller"
    else:
        right_hand_type="Hand"

    # Process left hand data
    yaw_l = get_value(data[f"Left{left_hand_type}Rotation"][0], default_data[f"Left{left_hand_type}Rotation"][0])
    pitch_l = get_value(
        data[f"Left{left_hand_type}Rotation"][1], default_data[f"Left{left_hand_type}Rotation"][1]
    )
    roll_l = get_value(data[f"Left{left_hand_type}Rotation"][2], default_data[f"Left{left_hand_type}Rotation"][2])
    if g.config["Tracking"]["LeftController"]["enable"]:
        base_x_l=g.config["Tracking"]["LeftController"]["base_x"]
        base_y_l=g.config["Tracking"]["LeftController"]["base_y"]
        base_z_l=g.config["Tracking"]["LeftController"]["base_z"]
        length_l=g.config["Tracking"]["LeftController"]["length"]
        endpoint_l = calculate_endpoint([base_x_l,base_y_l,base_z_l], length_l, [yaw_l-40,pitch_l,roll_l])
        data[f"Left{left_hand_type}Position"][0]["v"],data[f"Left{left_hand_type}Position"][1]["v"],data[f"Left{left_hand_type}Position"][2]["v"] = endpoint_l

    x_l = get_value(data[f"Left{left_hand_type}Position"][0], default_data[f"Left{left_hand_type}Position"][0])
    y_l = get_value(data[f"Left{left_hand_type}Position"][1], default_data[f"Left{left_hand_type}Position"][1])
    z_l = get_value(data[f"Left{left_hand_type}Position"][2], default_data[f"Left{left_hand_type}Position"][2])
    quat_l = R.from_euler("xyz", [yaw_l, pitch_l, roll_l], degrees=True).as_quat()
    # Process right hand data
    yaw_r = get_value(
        data[f"Right{right_hand_type}Rotation"][0], default_data[f"Right{right_hand_type}Rotation"][0]
    )
    pitch_r = get_value(
        data[f"Right{right_hand_type}Rotation"][1], default_data[f"Right{right_hand_type}Rotation"][1]
    )
    roll_r = get_value(
        data[f"Right{right_hand_type}Rotation"][2], default_data[f"Right{right_hand_type}Rotation"][2]
    )
    if g.config["Tracking"]["RightController"]["enable"]:
        base_x_r=g.config["Tracking"]["RightController"]["base_x"]
        base_y_r=g.config["Tracking"]["RightController"]["base_y"]
        base_z_r=g.config["Tracking"]["RightController"]["base_z"]
        length_r=g.config["Tracking"]["RightController"]["length"]
        endpoint_r = calculate_endpoint([base_x_r,base_y_r,base_z_r], length_r, [yaw_r-40,pitch_r,roll_r])
        data[f"Right{right_hand_type}Position"][0]["v"],data[f"Right{right_hand_type}Position"][1]["v"],data[f"Right{right_hand_type}Position"][2]["v"] = endpoint_r

    x_r = get_value(data[f"Right{right_hand_type}Position"][0], default_data[f"Right{right_hand_type}Position"][0])
    y_r = get_value(data[f"Right{right_hand_type}Position"][1], default_data[f"Right{right_hand_type}Position"][1])
    z_r = get_value(data[f"Right{right_hand_type}Position"][2], default_data[f"Right{right_hand_type}Position"][2])
    quat_r = R.from_euler("xyz", [yaw_r, pitch_r, roll_r], degrees=True).as_quat()

    wrist_position_l = (x_l, y_l, z_l)
    wrist_position_r = (x_r, y_r, z_r)

    finger_l = tuple(
        get_value(v, v_d)
        for v, v_d in zip(data[f"Left{left_hand_type}Finger"], default_data[f"Left{left_hand_type}Finger"])
    )
    finger_r = tuple(
        get_value(v, v_d)
        for v, v_d in zip(data[f"Right{right_hand_type}Finger"], default_data[f"Right{right_hand_type}Finger"])
    )
    # print(f"Right{right_hand_type}Finger",finger_r)

    return wrist_position_l, quat_l, finger_l, wrist_position_r, quat_r, finger_r

def _normalized_quat(values):
    quat = np.array(values, dtype=np.float64)
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm < 1e-6:
        return (0.0, 0.0, 0.0, 1.0)
    quat /= norm
    return tuple(float(v) for v in quat)

def handling_body_data(data, default_data):
    body_cfg = g.config["Tracking"].get("Body", {})
    tracker_cfg = body_cfg.get("trackers", {})
    mode = int(body_cfg.get("tracker_mode", 7))
    transforms = {}
    with g.data_lock:
        state_snapshot = dict(g.maxine_body_trackers)

    for name in BODY_TRACKER_NAMES:
        if name == "Chest" and not body_cfg.get("send_chest", False):
            enabled = False
        elif "Shoulder" in name and not body_cfg.get("send_shoulders", True):
            enabled = False
        elif "Elbow" in name and not body_cfg.get("send_elbows", True):
            enabled = False
        elif "Wrist" in name and not body_cfg.get("send_wrists", False):
            enabled = False
        else:
            enabled = bool(getattr(state_snapshot.get(name), "enabled", False))

        pos_key = f"{name}Position"
        rot_key = f"{name}Rotation"
        if pos_key not in data or rot_key not in data:
            continue

        position = tuple(
            get_value(value, default)
            for value, default in zip(data[pos_key], default_data[pos_key])
        )
        rotation = _normalized_quat(
            [
                get_value(value, default)
                for value, default in zip(data[rot_key], default_data[rot_key])
            ]
        )
        cfg = tracker_cfg.get(name, {})
        transforms[name] = TrackerTransform(
            index=int(cfg.get("index", 0)),
            mode=int(cfg.get("mode", mode)),
            position=position,
            rotation=rotation,
            serial=str(cfg.get("serial", "HMD")),
            enable=enabled,
        )
    return transforms

def apply_hand_controller_state(hand_state):
    wrist_position_l, quat_l, finger_l, wrist_position_r, quat_r, finger_r = hand_state
    g.controller.left_hand.position = wrist_position_l
    g.controller.left_hand.rotation = quat_l
    g.controller.left_hand.finger = finger_l
    g.controller.right_hand.position = wrist_position_r
    g.controller.right_hand.rotation = quat_r
    g.controller.right_hand.finger = finger_r

def apply_body_controller_state(body_state):
    g.controller.body_trackers = body_state

prev_x=None
prev_y=None
def send_mouse_position(data, default_data):
    global prev_x, prev_y
    x = data["MousePosition"][0]["v"]
    y = data["MousePosition"][1]["v"]
    if abs(x)>=g.config["Mouse"]["bound_threshold"]:
        data["MousePosition"][0]["s"]+=math.copysign(1,x)*g.config["Mouse"]["dx"]/10
        data["MousePosition"][0]["s"]=data["MousePosition"][0]["s"]%360
    x = get_value(data["MousePosition"][0],default_data["MousePosition"][0])
    y = get_value(data["MousePosition"][1],default_data["MousePosition"][1])
    if prev_x is None or prev_y is None:
        prev_x = x
        prev_y = y
    else:
        if prev_x == x and prev_y == y:
            pass
        else:
            set_head_yaw(x * g.config['Mouse']["scalar_x"])
            set_head_pitch(y * g.config['Mouse']["scalar_y"])
            prev_x = x
            prev_y = y

def data_send_thread(target_ip):
    workers = [
        threading.Thread(target=face_send_thread, args=(target_ip,), daemon=True, name="FaceSender"),
        threading.Thread(target=hmd_send_thread, args=(target_ip,), daemon=True, name="HmdSender"),
        threading.Thread(target=hand_send_thread, daemon=True, name="HandSender"),
    ]
    for worker in workers:
        worker.start()
    while not g.stop_event.is_set():
        g.stop_event.wait(0.1)
    for worker in workers:
        worker.join()

def face_send_thread(target_ip):
    frame_duration = 1.0 / 60.0
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        while not g.stop_event.is_set():
            if g.config["Tracking"]["Face"]["enable"]:
                with g.data_lock:
                    data_snapshot = {"BlendShapes": copy_value_list(g.data["BlendShapes"])}
                    default_snapshot = {"BlendShapes": copy_value_list(g.default_data["BlendShapes"])}
                    face_version = g.face_version
                packed_data = pack_data(data_snapshot, default_snapshot)
                try:
                    with perf_timer("face_sender"):
                        sock.sendto(packed_data, (target_ip, 11111))
                    g.sent_face_version = face_version
                except OSError:
                    pass
            g.stop_event.wait(frame_duration)
    finally:
        sock.close()

def hmd_send_thread(target_ip):
    frame_duration = 1.0 / 60.0
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        while not g.stop_event.is_set():
            packed_hmd_data = None
            data_snapshot = None
            default_snapshot = None
            with g.data_lock:
                if g.config['Mouse']["enable"]:
                    send_mouse_position(g.data, g.default_data)
                if g.config["Tracking"]["Head"]["enable"] or g.config["Mouse"]["enable"]:
                    data_snapshot = {
                        "Rotation": copy_value_list(g.data["Rotation"]),
                        "Position": copy_value_list(g.data["Position"]),
                    }
                    default_snapshot = {
                        "Rotation": copy_value_list(g.default_data["Rotation"]),
                        "Position": copy_value_list(g.default_data["Position"]),
                    }
            if data_snapshot is not None:
                packed_hmd_data = pack_hmd_data(data_snapshot, default_snapshot)
            if packed_hmd_data is not None:
                try:
                    with perf_timer("hmd_sender"):
                        sock.sendto(packed_hmd_data, (target_ip, 4242))
                except OSError:
                    pass
            g.stop_event.wait(frame_duration)
    finally:
        sock.close()

def hand_send_thread():
    frame_duration = 1.0 / 60.0
    while not g.stop_event.is_set():
        body_enabled = g.config["Tracking"].get("Body", {}).get("enable", False)
        if g.config["Tracking"]["Hand"]["enable"] or g.config["Tracking"]["LeftController"]["enable"] or g.config["Tracking"]["RightController"]["enable"] or body_enabled:
            with g.data_lock:
                data_snapshot = snapshot_hand_data(g.data)
                default_snapshot = snapshot_hand_data(g.default_data)
                body_data_snapshot = snapshot_body_data(g.data)
                body_default_snapshot = snapshot_body_data(g.default_data)
            hand_state = handling_hand_data(data_snapshot, default_snapshot)
            body_state = handling_body_data(body_data_snapshot, body_default_snapshot) if body_enabled else {}
            with g.data_lock:
                apply_hand_controller_state(hand_state)
                apply_body_controller_state(body_state)
            try:
                with perf_timer("vmt_sender"):
                    g.controller.update()
            except OSError:
                pass
        g.stop_event.wait(frame_duration)
