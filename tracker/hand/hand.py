import cv2
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import numpy as np
import mediapipe as mp
from scipy.spatial.transform import Rotation as R
from copy import deepcopy
import utils.globals as g
import joblib
import queue
import threading
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from tracker.hand.depth_fusion import estimate_hand_position, reset_hand_depth_fusion
from utils.perf import perf_timer
# from collections import deque

def draw_hand_landmarks(rgb_image):
    MARGIN = 10  # pixels
    FONT_SIZE = 1
    FONT_THICKNESS = 1
    HANDEDNESS_TEXT_COLOR = (88, 205, 54)  # vibrant green

    hand_landmarks_list = g.hand_landmarks
    handedness_list = g.handedness

    if hand_landmarks_list is None or handedness_list is None:
        return rgb_image

    # Loop through each detected hand using zip
    for idx, (hand, hand_landmarks) in enumerate(zip(g.handedness, g.hand_landmarks)):
        # Draw the hand landmarks.
        hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        hand_landmarks_proto.landmark.extend(
            [
                landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z)
                for landmark in hand_landmarks.landmark  # Access through .landmark
            ]
        )
        solutions.drawing_utils.draw_landmarks(
            rgb_image,
            hand_landmarks_proto,
            solutions.hands.HAND_CONNECTIONS,
            solutions.drawing_styles.get_default_hand_landmarks_style(),
            solutions.drawing_styles.get_default_hand_connections_style(),
        )

        # Get the top left corner of the detected hand's bounding box.
        height, width, _ = rgb_image.shape
        x_coordinates = [landmark.x for landmark in hand_landmarks.landmark]
        y_coordinates = [landmark.y for landmark in hand_landmarks.landmark]
        text_x = int(min(x_coordinates) * width)
        text_y = int(min(y_coordinates) * height) - MARGIN

        # Draw handedness (left or right hand) on the image.
        cv2.putText(
            rgb_image,
            f"{resolve_hand_name(mediapipe_label_to_hand_name(hand.classification[0].label), hand_landmarks, update_temporal=False)}",
            (text_x, text_y),
            cv2.FONT_HERSHEY_DUPLEX,
            FONT_SIZE,
            HANDEDNESS_TEXT_COLOR,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )

    return rgb_image


def get_hand_pose(landmarks, reverse_flag=True):
    hand_pose = np.asarray([[l.x, l.y, l.z] for l in landmarks])
    if reverse_flag:
        hand_pose[:, 0] = -hand_pose[:, 0]  # flip the points a bit since steamvrs coordinate system is a bit diffrent
        hand_pose[:, 1] = -hand_pose[:, 1]
    return hand_pose

def calc_angle(vec1, vec2):
    with np.errstate(divide='ignore', invalid='ignore'):
        cross = np.linalg.norm(np.cross(vec1, vec2))
        dot = np.dot(vec1, vec2)
        return np.degrees(np.abs(np.arctan2(cross, dot)))

def _safe_normalized(vec, fallback):
    norm = np.linalg.norm(vec)
    if not np.isfinite(norm) or norm < 1e-6:
        return np.asarray(fallback, dtype=np.float64)
    return vec / norm

def finger_handling(hand_pose):
    global finger_mapper
    finger_curl= {}
    finger_names = ["thumb", "index", "middle", "ring", "pinky"]
    for name in finger_names:
        cfg = g.config["Tracking"]["Finger"]
        base_start, base_end = cfg[f"{name}_base"]
        tip_start, tip_end = cfg[f"{name}_tip"]
        min_val = cfg[f"{name}_min"]
        max_val = cfg[f"{name}_max"]
        base_vec = hand_pose[base_end] - hand_pose[base_start]
        tip_vec = hand_pose[tip_end] - hand_pose[tip_start]
        if np.linalg.norm(base_vec) < 1e-6 or np.linalg.norm(tip_vec) < 1e-6:
            raw_angle = 0.0
        else:
            raw_angle = calc_angle(base_vec, tip_vec)
        clamped = np.clip(raw_angle, min_val, max_val)
        range_val = max_val - min_val
        norm_value = 1 - (clamped - min_val) / range_val
        norm_value = np.clip(norm_value, 0.1, 1.0)
        finger_curl[name] = round(norm_value,1)
        # finger_curl[name] = finger_mapper[name]["mapper"](round(norm_value,1))

    return finger_curl

pinch_states = {
    "Left": {"distance": None, "active": False, "on_count": 0, "off_count": 0},
    "Right": {"distance": None, "active": False, "on_count": 0, "off_count": 0},
}
pinch_trigger_sent = {"Left": None, "Right": None}

def _hand_cfg(name, default):
    return g.config["Tracking"]["Hand"].get(name, default)

def _normalized_tip_distance(points):
    thumb_tip = points[4]
    index_tip = points[8]
    palm_size = np.linalg.norm(points[5] - points[17])
    if palm_size < 1e-6:
        palm_size = np.linalg.norm(points[0] - points[9])
    if palm_size < 1e-6:
        return None
    return float(np.linalg.norm(thumb_tip - index_tip) / palm_size)

def update_pinch_state(hand_name, hand_pose, image_hand_pose):
    state = pinch_states[hand_name]
    distance = _normalized_tip_distance(hand_pose)
    if distance is None or not np.isfinite(distance):
        distance = _normalized_tip_distance(image_hand_pose)
    if distance is None or not np.isfinite(distance):
        return state["active"]

    alpha = float(_hand_cfg("pinch_smoothing_alpha", 0.5))
    alpha = min(max(alpha, 0.0), 1.0)
    if state["distance"] is None:
        smoothed = distance
    else:
        smoothed = alpha * distance + (1.0 - alpha) * state["distance"]
    state["distance"] = smoothed

    on_threshold = float(_hand_cfg("pinch_on_threshold", 0.3))
    off_threshold = float(_hand_cfg("pinch_off_threshold", 0.42))
    confirm_frames = int(_hand_cfg("pinch_confirm_frames", 2))
    release_frames = int(_hand_cfg("pinch_release_frames", 2))

    if state["active"]:
        if smoothed > off_threshold:
            state["off_count"] += 1
            if state["off_count"] >= release_frames:
                state["active"] = False
                state["on_count"] = 0
        else:
            state["off_count"] = 0
    else:
        if smoothed < on_threshold:
            state["on_count"] += 1
            if state["on_count"] >= confirm_frames:
                state["active"] = True
                state["off_count"] = 0
        else:
            state["on_count"] = 0
    return state["active"]

def send_pinch_trigger(hand_name, pinch_active):
    if pinch_trigger_sent[hand_name] == pinch_active:
        return
    pinch_trigger_sent[hand_name] = pinch_active
    g.controller.send_trigger(hand_name == "Left", 0, 1.0 if pinch_active else 0.0)

def compute_bounding_size(reference_kp):
    xs = [kp.x for kp in reference_kp]
    ys = [kp.y for kp in reference_kp]
    return max(xs)-min(xs), max(ys)-min(ys)

def calculate_normalized_distance(kp1, kp2, reference_kp, points):
    distances = [
        np.linalg.norm(np.array([kp1[i].x, kp1[i].y]) - np.array([kp2[i].x, kp2[i].y]))
        for i in points
    ]
    avg_distance = np.mean(distances)
    width, height = compute_bounding_size(reference_kp)
    return avg_distance / max(width, height, 1e-6)


prev_hands = {}  # {key: {'left': landmarks, 'right': landmarks}}

MAXINE_WRIST_INDEX = {"Left": 24, "Right": 25}


def mediapipe_label_to_hand_name(label):
    # MediaPipe Hands reports handedness in selfie/mirrored-image terms. The
    # original ExVR pipeline therefore maps MediaPipe "Left" to ExVR semantic
    # "Right" and MediaPipe "Right" to ExVR semantic "Left". Keep this mapping
    # fixed; camera mirroring or VMT output fixes must not silently rewrite side
    # identity here.
    return "Right" if label == "Left" else "Left"


def hand_name_to_mediapipe_label(hand_name):
    return "Right" if hand_name == "Left" else "Left"


def _maxine_output_side(side):
    # Maxine BodyTrack keypoint names are already anatomical/semantic sides.
    # They are used as a stabilizing source for hand ROI assignment, so this
    # helper intentionally performs no runtime side swapping.
    return side


def _point_xy(point):
    if hasattr(point, "x") and hasattr(point, "y"):
        return float(point.x), float(point.y)
    return float(point[0]), float(point[1])


def _hand_landmark_center(hand_landmarks):
    points = getattr(hand_landmarks, "landmark", hand_landmarks)
    xs = [float(point.x) for point in points]
    ys = [float(point.y) for point in points]
    if not xs or not ys:
        return None
    return (min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5


def _maxine_wrist_points_normalized():
    body = getattr(g, "maxine_body_result", None)
    source_shape = getattr(g, "maxine_body_image_shape", None)
    if body is None or not getattr(body, "detected", False) or not source_shape:
        return {}

    keypoints = list(getattr(body, "keypoints2d", []))
    confidence = list(getattr(body, "confidence", []))
    if not keypoints:
        return {}

    image_h = max(1, int(source_shape[0]))
    image_w = max(1, int(source_shape[1]))
    min_conf = float(g.config.get("Model", {}).get("Maxine", {}).get("body_confidence_hold", 0.2))
    wrists = {}
    for source_side, wrist_idx in MAXINE_WRIST_INDEX.items():
        if wrist_idx >= len(keypoints):
            continue
        conf = float(confidence[wrist_idx]) if wrist_idx < len(confidence) else 0.0
        if conf < min_conf:
            continue
        x, y = _point_xy(keypoints[wrist_idx])
        output_side = _maxine_output_side(source_side)
        wrists[output_side] = (x / image_w, y / image_h, conf)
    return wrists


def _resolve_hand_name_from_maxine(hand_landmarks):
    if not _hand_cfg("side_resolver_use_maxine_wrist", True):
        return None
    center = _hand_landmark_center(hand_landmarks)
    if center is None:
        return None
    wrists = _maxine_wrist_points_normalized()
    if not wrists:
        return None

    distances = []
    for side, (x, y, conf) in wrists.items():
        dist = float(np.hypot(center[0] - x, center[1] - y))
        distances.append((dist, side, conf))
    distances.sort(key=lambda item: item[0])
    max_dist = float(_hand_cfg("side_resolver_maxine_max_distance", 0.28))
    margin = float(_hand_cfg("side_resolver_margin", 0.05))
    best_dist, best_side, _ = distances[0]
    if best_dist > max_dist:
        return None
    if len(distances) > 1 and (distances[1][0] - best_dist) < margin:
        return None
    return best_side


def _resolve_hand_name_from_temporal(raw_hand_name, hand_landmarks):
    if not _hand_cfg("side_resolver_use_temporal", True):
        return None
    history = prev_hands.get("hand_side", {})
    if not history:
        return None

    all_keypoints = [hand_landmarks.landmark[i] for i in range(21)]
    reference_keypoints = [hand_landmarks.landmark[i] for i in [0, 1, 17]]
    distances = []
    for side, previous_points in history.items():
        dist = calculate_normalized_distance(
            all_keypoints,
            previous_points,
            reference_keypoints,
            [0, 1, 5, 9, 13, 17, 20],
        )
        if np.isfinite(dist):
            distances.append((float(dist), side))
    if not distances:
        return None

    distances.sort(key=lambda item: item[0])
    best_dist, best_side = distances[0]
    max_dist = float(_hand_cfg("side_resolver_temporal_max_distance", 0.55))
    margin = float(_hand_cfg("side_resolver_margin", 0.05))
    if best_dist > max_dist:
        return None
    if len(distances) > 1:
        raw_dist = next((dist for dist, side in distances if side == raw_hand_name), None)
        if best_side != raw_hand_name and raw_dist is not None and (raw_dist - best_dist) < margin:
            return None
    return best_side


def _update_hand_side_history(hand_name, hand_landmarks):
    prev_hands.setdefault("hand_side", {})[hand_name] = [
        hand_landmarks.landmark[i] for i in range(21)
    ]


def clear_hand_side_history(hand_name):
    history = prev_hands.get("hand_side")
    if history:
        history.pop(hand_name, None)
        if not history:
            prev_hands.pop("hand_side", None)


def reset_hand_side_resolver():
    prev_hands.pop("hand_side", None)


def resolve_hand_name(raw_hand_name, hand_landmarks, update_temporal=True):
    maxine_side = _resolve_hand_name_from_maxine(hand_landmarks)
    temporal_side = _resolve_hand_name_from_temporal(raw_hand_name, hand_landmarks)
    resolved = maxine_side or temporal_side or raw_hand_name
    if update_temporal:
        _update_hand_side_history(resolved, hand_landmarks)
    return resolved


def hand_is_changed(key, hand_name, hand_landmarks, change_points, change_threshold, update_flag=True):
    global prev_hands
    all_keypoints = [hand_landmarks.landmark[i] for i in range(21)]
    reference_keypoints = [hand_landmarks.landmark[i] for i in [0, 1, 17]]
    other_hand = 'Right' if hand_name == 'Left' else 'Left'
    if key not in prev_hands:
        prev_hands[key] = {}
    swap_flag = False
    if prev_hands[key]:
        if hand_name in prev_hands[key] and other_hand in prev_hands[key]:
            self_dist = calculate_normalized_distance(
                all_keypoints,
                prev_hands[key][hand_name],
                reference_keypoints,
                change_points
            )
            other_dist = calculate_normalized_distance(
                all_keypoints,
                prev_hands[key][other_hand],
                reference_keypoints,
                change_points
            )
            swap_flag = other_dist < self_dist and (self_dist - other_dist) > g.config["Tracking"]["Hand"]["hand_swap_threshold"]

    changed = False
    norm_distance = 0
    if hand_name in prev_hands[key]:
        norm_distance = calculate_normalized_distance(
            all_keypoints,
            prev_hands[key][hand_name],
            reference_keypoints,
            change_points
        )
        changed = norm_distance >= change_threshold
    else:
        changed = True
    if update_flag and not swap_flag:
        prev_hands[key][hand_name] = all_keypoints
    return changed, norm_distance, swap_flag


hand_detection_counts = {"Left":0,"Right":0}
finger_action_threshold = {"Left":0,"Right":0}
prev_distance_scalar = None

def maxine_wrist_active(hand_name):
    wrist_key = f"{hand_name}Wrist"
    with g.data_lock:
        wrist_state = getattr(g, "maxine_body_trackers", {}).get(wrist_key)
        return (
            g.config["Tracking"]["Hand"].get("use_maxine_wrist_position", True)
            and wrist_state is not None
            and getattr(wrist_state, "enabled", False)
        )

def write_hand_output(hand_name, wrist_rot, hand_position, fingers, rotation_changed, position_changed, force_position_write=False):
    is_left = hand_name == "Left"
    rot_indices = (73, 74, 75) if is_left else (79, 80, 81)
    pos_indices = (70, 71, 72) if is_left else (76, 77, 78)
    finger_indices = (82, 83, 84, 85, 86) if is_left else (87, 88, 89, 90, 91)
    data_prefix = "LeftHand" if is_left else "RightHand"
    wrist_state_active = maxine_wrist_active(hand_name)
    should_write_position = force_position_write or (position_changed and not wrist_state_active)
    with g.data_lock:
        if g.config["Smoothing"]["enable"]:
            if rotation_changed:
                for offset, value in zip(rot_indices, wrist_rot):
                    g.latest_data[offset] = value
            if should_write_position:
                if not g.config["Tracking"]["Pose"]["enable"]:
                    g.latest_data[pos_indices[0]] = hand_position[0]
                    g.latest_data[pos_indices[1]] = hand_position[1]
                g.latest_data[pos_indices[2]] = hand_position[2]
            for offset, value in zip(finger_indices, fingers):
                g.latest_data[offset] = value
        else:
            if rotation_changed:
                for idx, value in enumerate(wrist_rot):
                    g.data[f"{data_prefix}Rotation"][idx]["v"] = value
            if should_write_position:
                if not g.config["Tracking"]["Pose"]["enable"]:
                    g.data[f"{data_prefix}Position"][0]["v"] = hand_position[0]
                    g.data[f"{data_prefix}Position"][1]["v"] = hand_position[1]
                g.data[f"{data_prefix}Position"][2]["v"] = hand_position[2]
            for idx, value in enumerate(fingers):
                g.data[f"{data_prefix}Finger"][idx]["v"] = value

        if is_left:
            g.controller.left_hand.enable = True
        else:
            g.controller.right_hand.enable = True

def reset_hand_output(hand_name):
    clear_hand_side_history(hand_name)
    reset_hand_depth_fusion(hand_name)
    is_left = hand_name == "Left"
    rot_indices = (73, 74, 75) if is_left else (79, 80, 81)
    pos_indices = (70, 71, 72) if is_left else (76, 77, 78)
    finger_indices = (82, 83, 84, 85, 86) if is_left else (87, 88, 89, 90, 91)
    data_prefix = "LeftHand" if is_left else "RightHand"
    wrist_state_active = maxine_wrist_active(hand_name)

    with g.data_lock:
        if g.config["Smoothing"]["enable"]:
            for offset, default in zip(rot_indices, g.default_data[f"{data_prefix}Rotation"]):
                g.latest_data[offset] = default["v"]
            if not wrist_state_active:
                for offset, default in zip(pos_indices, g.default_data[f"{data_prefix}Position"]):
                    g.latest_data[offset] = default["v"]
            for offset, default in zip(finger_indices, g.default_data[f"{data_prefix}Finger"]):
                g.latest_data[offset] = default["v"]
        else:
            if not wrist_state_active:
                g.data[f"{data_prefix}Position"] = deepcopy(g.default_data[f"{data_prefix}Position"])
            g.data[f"{data_prefix}Rotation"] = deepcopy(g.default_data[f"{data_prefix}Rotation"])
            g.data[f"{data_prefix}Finger"] = deepcopy(g.default_data[f"{data_prefix}Finger"])

        if is_left:
            g.controller.left_hand.enable = wrist_state_active
        else:
            g.controller.right_hand.enable = wrist_state_active

def hand_pred_handling(detection_result):
    global hand_detection_counts, finger_action_threshold,prev_distance_scalar

    with g.data_lock:
        g.hand_landmarks = detection_result.multi_hand_landmarks
        g.handedness = detection_result.multi_handedness

    hand_detection_counts["Left"] -= 1
    if hand_detection_counts["Left"] < 0:
        hand_detection_counts["Left"] = 0
    hand_detection_counts["Right"] -= 1
    if hand_detection_counts["Right"] < 0:
        hand_detection_counts["Right"] = 0

    if detection_result.multi_hand_landmarks is not None and detection_result.multi_handedness is not None and detection_result.multi_hand_world_landmarks is not None:
        same_hand_flag=None
        if len(detection_result.multi_handedness)==2:
            hands=detection_result.multi_handedness
            if hands[0].classification[0].label == hands[1].classification[0].label:
                hand_name = mediapipe_label_to_hand_name(hands[0].classification[0].label)
                _,avg_distance_0,_ = hand_is_changed("hand_change", hand_name, detection_result.multi_hand_landmarks[0],
                                                       [0,1,17],
                                                       0, False)
                _,avg_distance_1,_ = hand_is_changed("hand_change", hand_name, detection_result.multi_hand_landmarks[1],
                                                       [0,1,17],
                                                       0, False)
                if avg_distance_0<=avg_distance_1:
                    same_hand_flag=1
                else:
                    same_hand_flag=0

        for idx, (hand, hand_landmarks, hand_world_landmarks) in enumerate(
                zip(detection_result.multi_handedness, detection_result.multi_hand_landmarks,
                    detection_result.multi_hand_world_landmarks)):
            raw_hand_name = mediapipe_label_to_hand_name(hand.classification[0].label)
            if same_hand_flag == idx:
                continue
            else:
                _,_,_ = hand_is_changed("hand_change", raw_hand_name, hand_landmarks,
                                                       [0,1,17],
                                                       0)
            hand_confidence = float(hand.classification[0].score)
            if hand_confidence < g.config["Tracking"]["Hand"]["hand_confidence"]:
                continue
            hand_name = resolve_hand_name(raw_hand_name, hand_landmarks)
            if (g.config["Tracking"]["LeftController"]["enable"] and hand_name=="Left") or (g.config["Tracking"]["RightController"]["enable"] and hand_name=="Right"):
                continue
            if hand_name == "Left":
                hand_detection_counts["Left"] += 2
                if hand_detection_counts["Left"] > g.config["Tracking"]["Hand"]["hand_detection_upper_threshold"]:
                    hand_detection_counts["Left"] = g.config["Tracking"]["Hand"]["hand_detection_upper_threshold"]
                if hand_detection_counts["Left"] <= g.config["Tracking"]["Hand"]["hand_detection_lower_threshold"]:
                    continue
            else:
                hand_detection_counts["Right"] += 2
                if hand_detection_counts["Right"] > g.config["Tracking"]["Hand"]["hand_detection_upper_threshold"]:
                    hand_detection_counts["Right"] = g.config["Tracking"]["Hand"]["hand_detection_upper_threshold"]
                if hand_detection_counts["Right"] <= g.config["Tracking"]["Hand"]["hand_detection_lower_threshold"]:
                    continue

            world_landmarks = hand_world_landmarks.landmark
            hand_pose = get_hand_pose(world_landmarks)
            image_landmarks = hand_landmarks.landmark
            image_hand_pose = get_hand_pose(image_landmarks, False)
            # hand_position = [g.data["HeadImagePosition"][0]["v"], g.data["HeadImagePosition"][1]["v"],
            #                  g.data["HeadImagePosition"][2]["v"]] - image_hand_pose[2]
            with g.data_lock:
                head_image_position = [
                    g.data["HeadImagePosition"][0]["v"],
                    g.data["HeadImagePosition"][1]["v"],
                    g.data["HeadImagePosition"][2]["v"],
                ]
            # Match original ExVR's MediaPipe hand position convention:
            # HeadImagePosition - MCP(9). Because image X grows to the viewer's
            # right, this makes a hand to the viewer's right produce negative X.
            # The Maxine wrist path mirrors the same convention with a negative
            # body X scale in maxine_adapter._body_position().
            hand_position = np.asarray(head_image_position) - image_hand_pose[9]
            hand_position[:2] *= [g.config["Tracking"]["Hand"]["x_scalar"], g.config["Tracking"]["Hand"]["y_scalar"]]
            # hand_distance_temp=np.linalg.norm(np.array(image_hand_pose[1][:2]) - np.array(image_hand_pose[2][:2]))
            # import keyboard
            # import pickle
            # if keyboard.is_pressed('a'):
            #     filename = f'./depth_dataset/image_hand_pose_{hand_name}_{index}.pkl'
            #     with open(filename, 'wb') as f:
            #         pickle.dump(image_hand_pose, f)
            #     print(f"image_hand_pose {filename}")
            #     index += 1

            keypoints = [5, 9, 13]
            data = image_hand_pose - image_hand_pose[0]
            data = data[keypoints].flatten()
            data = np.array(data)
            data = data.reshape(1, -1)  # Reshape to 2D array
            data_transformed = g.hand_feature_model.transform(data)
            pred_distance = g.hand_regression_model.predict(data_transformed)
            hand_distance_temp=pred_distance[0]

            with g.data_lock:
                rounded_value = np.round(g.data["HeadImagePosition"][2]["v"], 2)
            clipped_value = np.clip(rounded_value, None, -1e-8)
            distance_scalar = clipped_value

            hand_distance = hand_distance_temp/distance_scalar

            hand_distance += g.config["Tracking"]["Hand"]["z_shifting"]
            hand_distance *= g.config["Tracking"]["Hand"]["z_scalar"]
            hand_distance = np.interp(hand_distance, [-2, 2], [-1.2, 1])
            # print(hand_distance)
            if g.config["Tracking"]["Hand"]["only_front"]:
                hand_distance = np.clip(hand_distance, -0.8, 0.0)

            hand_position[2] = hand_distance
            fused_position = estimate_hand_position(hand_name, hand_position, image_hand_pose)
            hand_position = fused_position.position

            position_change_flag,_,swap_flag = hand_is_changed("position",hand_name,hand_landmarks,g.config["Tracking"]["Hand"]["position_change_points"],g.config["Tracking"]["Hand"]["position_change_threshold"])
            with g.data_lock:
                if hand_name=="Left":
                    g.controller.left_hand.change_flag=position_change_flag
                elif hand_name=="Right":
                    g.controller.right_hand.change_flag=position_change_flag

            rotation_change_flag,_,_ = hand_is_changed("rotation",hand_name,hand_landmarks,g.config["Tracking"]["Hand"]["rotation_change_points"],g.config["Tracking"]["Hand"]["rotation_change_threshold"])
            if not g.config["Tracking"]["Pose"]["enable"]:
                if swap_flag and g.config["Tracking"]["Hand"]["enable_swap_strategy"]:
                    continue
            z = hand_pose[0] - hand_pose[17]
            x = np.cross(hand_pose[1] - hand_pose[0], z)
            y = np.cross(z, x)
            x = _safe_normalized(x, [1.0, 0.0, 0.0])
            y = _safe_normalized(y, [0.0, 1.0, 0.0])
            z = _safe_normalized(z, [0.0, 0.0, 1.0])

            wrist_matrix = np.vstack((x, y, z)).T
            wrist_rot = R.from_matrix(wrist_matrix).as_euler("xyz", degrees=True)
            pinch_active = False
            if _hand_cfg("pinch_enable", True):
                pinch_active = update_pinch_state(hand_name, hand_pose, image_hand_pose)
            if g.config["Tracking"]["Finger"]["enable"]:
                finger_curl=finger_handling(hand_pose)
                finger_0, finger_1, finger_2, finger_3, finger_4 = finger_curl["thumb"],finger_curl["index"],finger_curl["middle"],finger_curl["ring"],finger_curl["pinky"]
                if g.config["Tracking"]["Hand"]["enable_finger_action"]:
                    if _hand_cfg("pinch_use_trigger", True) and _hand_cfg("pinch_enable", True):
                        send_pinch_trigger(hand_name, pinch_active)
                    else:
                        if finger_1 < g.config["Tracking"]["Hand"]["trigger_threshold"]:
                            g.controller.send_trigger(True if hand_name=="Left" else False, 0, 1)
                        else:
                            g.controller.send_trigger(True if hand_name=="Left" else False, 0, 0)
                    if pinch_active and _hand_cfg("pinch_apply_to_fingers", False):
                        finger_0 = min(finger_0, 0.2)
                        finger_1 = min(finger_1, 0.2)
                    if finger_1>0.3 and finger_3>0.3 and finger_4 >0.5 and finger_0<0.7 and finger_2<0.4:
                        finger_action_threshold[hand_name] = g.config["Tracking"]["Hand"]["finger_action_threshold"]
                    else:
                        finger_action_threshold[hand_name] = max(0,finger_action_threshold[hand_name]-1)
                    if finger_action_threshold[hand_name] != 0:
                        finger_1 = 1.0
                        finger_3 = 1.0
                        finger_4 = 1.0
                        finger_0 = 0.0
                        finger_2 = 0.25

            else:
                finger_0, finger_1, finger_2, finger_3, finger_4 = 1.0, 1.0, 1.0, 1.0, 1.0

            write_hand_output(
                hand_name,
                wrist_rot,
                hand_position,
                (finger_0, finger_1, finger_2, finger_3, finger_4),
                rotation_change_flag,
                position_change_flag,
                fused_position.force_position_write,
            )

    if hand_detection_counts["Left"] <= g.config["Tracking"]["Hand"]["hand_detection_lower_threshold"] and \
            g.config["Tracking"]["Hand"]["enable_hand_auto_reset"] and not g.config["Tracking"]["LeftController"][
        "enable"]:
        reset_hand_output("Left")
        pinch_states["Left"].update({"distance": None, "active": False, "on_count": 0, "off_count": 0})
        pinch_trigger_sent["Left"] = None


    if hand_detection_counts["Right"] <= g.config["Tracking"]["Hand"]["hand_detection_lower_threshold"] and \
            g.config["Tracking"]["Hand"]["enable_hand_auto_reset"] and not g.config["Tracking"]["RightController"]["enable"]:
        reset_hand_output("Right")
        pinch_states["Right"].update({"distance": None, "active": False, "on_count": 0, "off_count": 0})
        pinch_trigger_sent["Right"] = None

# class HandDetector:

#     def __init__(self):
#         mp_hands = mp.solutions.hands
#         self.hands = mp_hands.Hands(
#             model_complexity         = g.config["Model"]["Hand"]["model_complexity"],
#             max_num_hands            = 2,
#             min_detection_confidence = g.config["Model"]["Hand"]["min_hand_detection_confidence"],
#             min_tracking_confidence  = g.config["Model"]["Hand"]["min_tracking_confidence"]
#         )
#
#         self._frame_queue = queue.Queue(maxsize=1)
#         self._stop_event  = threading.Event()
#         self._worker      = threading.Thread(
#             target=self._worker_loop,
#             daemon=True,
#             name="HandWorker"
#         )
#         self._worker.start()
#
#     def detect_async(self, image_bgr: np.ndarray) -> None:
#         if self._frame_queue.full():
#             try:
#                 _ = self._frame_queue.get_nowait()   # 丢弃旧帧
#             except queue.Empty:
#                 pass
#         self._frame_queue.put_nowait(image_bgr)
#
#     def close(self):
#         if not self._stop_event.is_set():
#             self._stop_event.set()
#             if self._worker.is_alive():
#                 self._worker.join(timeout=1.0)
#         if hasattr(self, "hands"):
#             self.hands.close()
#
#     def __del__(self):
#         self.close()
#
#     def _worker_loop(self):
#         while not self._stop_event.is_set():
#             try:
#                 frame_bgr = self._frame_queue.get(timeout=0.02)
#             except queue.Empty:
#                 continue
#
#             frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
#             result    = self.hands.process(frame_rgb)
#
#             hand_pred_handling(result)

class HandDetector:
    def __init__(self):
        mp_hands = mp.solutions.hands
        self._closed = False
        self._close_lock = threading.RLock()
        self.hands = mp_hands.Hands(
            model_complexity=g.config["Model"]["Hand"]["model_complexity"],
            max_num_hands=2,
            min_detection_confidence=g.config["Model"]["Hand"]["min_hand_detection_confidence"],
            min_tracking_confidence=g.config["Model"]["Hand"]["min_tracking_confidence"]
        )
        self._frame_queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="HandWorker")
        self._worker.start()

    def detect_async(self, image_rgb: np.ndarray) -> None:
        if self._stop_event.is_set():
            return
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._frame_queue.put_nowait(image_rgb)
        except queue.Full:
            pass

    def process(self, image_rgb: np.ndarray):
        with self._close_lock:
            if self._closed or self.hands is None:
                return None
            return self.hands.process(image_rgb)

    def close(self):
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            if not self._stop_event.is_set():
                self._stop_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        with self._close_lock:
            hands = getattr(self, "hands", None)
            self.hands = None
            if hands is not None:
                try:
                    hands.close()
                except ValueError:
                    pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _worker_loop(self):
        while not self._stop_event.is_set():
            try:
                frame_rgb = self._frame_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            with self._close_lock:
                hands = self.hands
                if self._closed or hands is None:
                    continue
                with perf_timer("mediapipe_hand"):
                    result = hands.process(frame_rgb)
            hand_pred_handling(result)

def initialize_hand():
    return HandDetector()

def initialize_hand_depth():
    feature_model = joblib.load('./models/hand_feature_model.pkl')
    hand_regression_model = joblib.load('./models/hand_regression_model.pkl')
    return feature_model, hand_regression_model
