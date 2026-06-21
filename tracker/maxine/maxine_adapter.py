from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

import utils.globals as g


FACE_BLENDSHAPE_COUNT = 64
HEAD_POSITION_OFFSET = 64
HEAD_ROTATION_OFFSET = 67
HEAD_IMAGE_POSITION_OFFSET = 114

BODY_TRACKER_KEYPOINTS = {
    "Chest": 3,
    "LeftShoulder": 20,
    "RightShoulder": 21,
    "LeftElbow": 22,
    "RightElbow": 23,
    "LeftWrist": 24,
    "RightWrist": 25,
}

HAND_WRIST_SLOTS = {
    "LeftWrist": ("LeftHandPosition", (70, 71, 72)),
    "RightWrist": ("RightHandPosition", (76, 77, 78)),
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _add_dll_dir(path: Path) -> None:
    if os.name == "nt" and path.exists():
        os.add_dll_directory(str(path))


def resolve_maxine_paths(config: dict[str, Any] | None = None) -> dict[str, Path | None]:
    cfg = config if config is not None else g.config
    maxine_cfg = cfg.get("Model", {}).get("Maxine", {})
    root = _repo_root()

    module_dir_raw = maxine_cfg.get("module_dir") or "cxx/exvr_maxine/build/Release"
    module_dir = Path(module_dir_raw)
    if not module_dir.is_absolute():
        module_dir = root / module_dir

    arsdk_root_raw = os.environ.get("ARSDK_ROOT") or maxine_cfg.get("arsdk_root") or ""
    arsdk_root = Path(arsdk_root_raw) if arsdk_root_raw else None

    sdk_library_dir_raw = maxine_cfg.get("sdk_library_dir") or ""
    if sdk_library_dir_raw:
      sdk_library_dir = Path(sdk_library_dir_raw)
      if not sdk_library_dir.is_absolute():
          sdk_library_dir = root / sdk_library_dir
    elif arsdk_root is not None:
        sdk_library_dir = arsdk_root / "bin"
    else:
        sdk_library_dir = None

    model_dir_raw = maxine_cfg.get("model_dir") or ""
    if model_dir_raw:
        model_dir = Path(model_dir_raw)
        if not model_dir.is_absolute():
            model_dir = root / model_dir
    elif arsdk_root is not None:
        model_dir = arsdk_root / "bin" / "models"
    else:
        model_dir = None

    return {
        "module_dir": module_dir,
        "arsdk_root": arsdk_root,
        "sdk_library_dir": sdk_library_dir,
        "model_dir": model_dir,
    }


def import_exvr_maxine(config: dict[str, Any] | None = None):
    paths = resolve_maxine_paths(config)
    module_dir = paths["module_dir"]
    sdk_library_dir = paths["sdk_library_dir"]
    arsdk_root = paths["arsdk_root"]

    if module_dir is None or not module_dir.exists():
        raise RuntimeError(f"exvr_maxine module directory was not found: {module_dir}")

    _add_dll_dir(module_dir)
    if sdk_library_dir is not None:
        _add_dll_dir(sdk_library_dir)
    if arsdk_root is not None:
        _add_dll_dir(arsdk_root / "bin")
        for feature in (
            "nvarbodydetection",
            "nvarbodyposeestimation",
            "nvarfaceboxdetection",
            "nvarlandmarkdetection",
            "nvarfaceexpressions",
        ):
            _add_dll_dir(arsdk_root / "features" / feature / "bin")

    module_dir_str = str(module_dir)
    if module_dir_str not in sys.path:
        sys.path.insert(0, module_dir_str)

    import exvr_maxine

    if sdk_library_dir is not None:
        exvr_maxine.set_sdk_library_dir(str(sdk_library_dir))
    return exvr_maxine


def create_bridge_config(
    exvr_maxine,
    config: dict[str, Any] | None = None,
    frame_size: tuple[int, int] | None = None,
):
    cfg = config if config is not None else g.config
    paths = resolve_maxine_paths(cfg)
    model_dir = paths["model_dir"]
    if model_dir is None or not model_dir.exists():
        raise RuntimeError(
            "NVIDIA Maxine model directory was not found. Set ARSDK_ROOT or Model.Maxine.model_dir."
        )

    setting_cfg = cfg.get("Setting", {})
    maxine_cfg = cfg.get("Model", {}).get("Maxine", {})
    tracking_cfg = cfg.get("Tracking", {})
    face_tracking = tracking_cfg.get("Face", {})
    head_tracking = tracking_cfg.get("Head", {})
    pose_tracking = tracking_cfg.get("Pose", {})
    body_tracking = tracking_cfg.get("Body", {})

    bridge_cfg = exvr_maxine.MaxineBridgeConfig()
    bridge_cfg.model_dir = str(model_dir)
    if frame_size is not None:
        bridge_cfg.width = int(frame_size[0])
        bridge_cfg.height = int(frame_size[1])
    else:
        bridge_cfg.width = int(maxine_cfg.get("camera_width") or setting_cfg.get("camera_width", 640))
        bridge_cfg.height = int(maxine_cfg.get("camera_height") or setting_cfg.get("camera_height", 480))
    bridge_cfg.enable_face = (
        bool(maxine_cfg.get("enable", True))
        and (face_tracking.get("backend", "maxine") == "maxine" or head_tracking.get("backend", "maxine") == "maxine")
        and (face_tracking.get("enable", False) or head_tracking.get("enable", False))
    )
    bridge_cfg.enable_body = (
        bool(maxine_cfg.get("enable", True))
        and pose_tracking.get("backend", "maxine") == "maxine"
        and (bool(pose_tracking.get("enable", False)) or bool(body_tracking.get("enable", False)))
    )

    bridge_cfg.face.temporal_filter = int(maxine_cfg.get("face_temporal_filter", 55))
    bridge_cfg.face.pose_mode = int(maxine_cfg.get("face_pose_mode", 1))
    bridge_cfg.face.enable_cheek_puff = bool(maxine_cfg.get("enable_cheek_puff", True))
    bridge_cfg.face.focal_length = float(maxine_cfg.get("focal_length", 0.0))

    bridge_cfg.body.mode = int(maxine_cfg.get("body_mode", 0))
    bridge_cfg.body.temporal = bool(maxine_cfg.get("temporal", True))
    bridge_cfg.body.use_cuda_graph = bool(maxine_cfg.get("use_cuda_graph", True))
    bridge_cfg.body.fullbody_only = bool(maxine_cfg.get("body_fullbody_only", False))
    bridge_cfg.body.postprocess_joint_angle = bool(maxine_cfg.get("body_postprocess_joint_angle", True))
    bridge_cfg.body.focal_length = float(maxine_cfg.get("body_focal_length", bridge_cfg.body.focal_length))
    return bridge_cfg


def initialize_maxine_bridge(config: dict[str, Any] | None = None, frame_size: tuple[int, int] | None = None):
    exvr_maxine = import_exvr_maxine(config)
    bridge_config = create_bridge_config(exvr_maxine, config, frame_size=frame_size)
    if not bridge_config.enable_face and not bridge_config.enable_body:
        return None
    return exvr_maxine.MaxineBridge(bridge_config)


class MaxineFaceMapper:
    def __init__(self, mapping_path: Path | None = None):
        path = mapping_path or (_repo_root() / "settings" / "maxine_face_mapping.json")
        mapping = json.loads(path.read_text(encoding="utf-8"))
        self.expression_count = int(mapping["source_expression_count"])
        self.items = mapping["items"]
        self.target_index = {
            entry["k"]: idx for idx, entry in enumerate(g.data.get("BlendShapes", []))
        }

    def map_expressions(self, expressions: list[float]) -> list[tuple[int, float]]:
        if len(expressions) < self.expression_count:
            return []

        mapped: list[tuple[int, float]] = []
        for item in self.items:
            target = self.target_index.get(item["target"])
            if target is None:
                continue

            if "source_index" in item:
                value = float(expressions[item["source_index"]])
            else:
                values = [float(expressions[idx]) for idx in item["source_indices"]]
                combine = item.get("combine", "max")
                value = max(values) if combine == "max" else sum(values) / len(values)

            value = value * float(item.get("scale", 1.0)) + float(item.get("offset", 0.0))
            if item.get("invert", False):
                value = 1.0 - value
            clamp = item.get("clamp", [0.0, 1.0])
            value = float(np.clip(value, clamp[0], clamp[1]))
            mapped.append((target, value))
        return mapped


_face_mapper: MaxineFaceMapper | None = None
_body_state: dict[str, "BodyTrackerState"] = {}


def get_face_mapper() -> MaxineFaceMapper:
    global _face_mapper
    if _face_mapper is None:
        _face_mapper = MaxineFaceMapper()
    return _face_mapper


def _quat_to_yaw_pitch_roll(quat) -> tuple[float, float, float]:
    rotation = R.from_quat([quat.x, quat.y, quat.z, quat.w])
    # This is intentionally kept in one function; coordinate tuning belongs here, not in C++.
    pitch, yaw, roll = rotation.as_euler("xyz", degrees=True)
    return float(yaw), float(pitch), float(roll)


def _config_vector(cfg: dict[str, Any], key: str, default: list[float], length: int) -> list[float]:
    values = list(cfg.get(key, default))
    if len(values) < length:
        values.extend(default[len(values):length])
    return [float(value) for value in values[:length]]


def _map_head(face_result, image_width: int, image_height: int) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    head_cfg = g.config["Tracking"]["Head"]
    maxine_head_cfg = g.config.get("Model", {}).get("Maxine", {}).get("Head", {})
    position_scale = _config_vector(maxine_head_cfg, "position_scale", [1.0, 1.0, 1.0], 3)
    position_offset = _config_vector(maxine_head_cfg, "position_offset", [0.0, 0.0, 0.0], 3)
    rotation_scale = _config_vector(maxine_head_cfg, "rotation_scale", [1.0, -1.0, -1.0], 3)
    rotation_offset = _config_vector(maxine_head_cfg, "rotation_offset", [0.0, 0.0, 0.0], 3)

    tx = float(face_result.head_translation.x)
    ty = float(face_result.head_translation.y)
    tz = float(face_result.head_translation.z)
    # Fixed Maxine-head to ExVR-head coordinate mapping:
    #   ExVR X = -Maxine X, ExVR Y = -Maxine Z, ExVR Z = Maxine Y.
    # This is a head-space axis conversion, not a left/right side swap. The
    # same principle applies to rotations below: keep the mapping centralized
    # here so hand/body side semantics cannot be accidentally changed by face
    # calibration options.
    head_position = (
        (-tx * head_cfg.get("x_scalar", 1.0) * position_scale[0]) + position_offset[0],
        (-tz * head_cfg.get("z_scalar", 1.0) * position_scale[1]) + position_offset[1],
        (ty * head_cfg.get("y_scalar", 1.0) * position_scale[2]) + position_offset[2],
    )

    yaw, pitch, roll = _quat_to_yaw_pitch_roll(face_result.head_rotation)
    head_rotation = (
        (yaw * rotation_scale[0] * head_cfg.get("yaw_rotation_scalar", 1.0)) + rotation_offset[0],
        (pitch * rotation_scale[1] * head_cfg.get("pitch_rotation_scalar", 1.0)) + rotation_offset[1],
        (roll * rotation_scale[2] * head_cfg.get("roll_rotation_scalar", 1.0)) + rotation_offset[2],
    )

    if face_result.boxes:
        box = face_result.boxes[0]
        head_image_position = (
            (float(box.x) + float(box.width) * 0.5) / max(1, image_width),
            (float(box.y) + float(box.height) * 0.5) / max(1, image_height),
            tz,
        )
    else:
        head_image_position = (0.0, 0.0, tz)
    return head_position, head_rotation, head_image_position


def _eye_values_from_blendshape_buffer(values: list[float]) -> tuple[float, float, float, float]:
    eye_yaw_left = float(np.clip(values[13] - values[15], -1.0, 1.0))
    eye_yaw_right = float(np.clip(values[16] - values[14], -1.0, 1.0))
    eye_pitch_left = float(np.clip(values[11] - values[17], -1.0, 1.0))
    eye_pitch_right = float(np.clip(values[12] - values[18], -1.0, 1.0))
    return eye_yaw_left, eye_pitch_left, eye_yaw_right, eye_pitch_right


def _to_normalized_landmarks(face_result, image_width: int, image_height: int):
    if not face_result.landmarks2d:
        return None
    return [
        SimpleNamespace(
            x=float(point.x) / max(1, image_width),
            y=float(point.y) / max(1, image_height),
            z=float(face_result.landmarks3d[idx].z) if idx < len(face_result.landmarks3d) else 0.0,
        )
        for idx, point in enumerate(face_result.landmarks2d)
    ]


def apply_maxine_face(face_result, image_shape: tuple[int, int, int] | tuple[int, int]) -> None:
    if not face_result.detected:
        return

    image_height = int(image_shape[0])
    image_width = int(image_shape[1])
    mapper = get_face_mapper()
    mapped = mapper.map_expressions(list(face_result.expressions))
    if not mapped:
        return

    blendshape_values = [0.0] * FACE_BLENDSHAPE_COUNT
    with g.data_lock:
        for idx, entry in enumerate(g.data["BlendShapes"][:FACE_BLENDSHAPE_COUNT]):
            blendshape_values[idx] = float(entry["v"])

    for idx, value in mapped:
        if idx < FACE_BLENDSHAPE_COUNT:
            blendshape_values[idx] = value

    eye_yaw_left, eye_pitch_left, eye_yaw_right, eye_pitch_right = _eye_values_from_blendshape_buffer(blendshape_values)
    head_position, head_rotation, head_image_position = _map_head(face_result, image_width, image_height)
    maxine_landmarks = _to_normalized_landmarks(face_result, image_width, image_height)

    with g.data_lock:
        if g.config["Smoothing"]["enable"]:
            for idx, value in mapped:
                if idx < FACE_BLENDSHAPE_COUNT:
                    g.latest_data[idx] = value
            g.latest_data[53] = 0.0
            g.latest_data[54] = 0.0
            g.latest_data[55] = 0.0
            g.latest_data[56] = eye_yaw_left
            g.latest_data[57] = eye_pitch_left
            g.latest_data[58] = 0.0
            g.latest_data[59] = eye_yaw_right
            g.latest_data[60] = eye_pitch_right
            g.latest_data[61] = 0.0
            if g.config["Tracking"]["Head"]["enable"]:
                for i, value in enumerate(head_position):
                    g.latest_data[HEAD_POSITION_OFFSET + i] = value
                for i, value in enumerate(head_rotation):
                    g.latest_data[HEAD_ROTATION_OFFSET + i] = value
            for i, value in enumerate(head_image_position):
                g.latest_data[HEAD_IMAGE_POSITION_OFFSET + i] = value
        else:
            for idx, value in mapped:
                if idx < len(g.data["BlendShapes"]):
                    g.data["BlendShapes"][idx]["v"] = value
            g.data["BlendShapes"][53]["v"] = 0.0
            g.data["BlendShapes"][54]["v"] = 0.0
            g.data["BlendShapes"][55]["v"] = 0.0
            g.data["BlendShapes"][56]["v"] = eye_yaw_left
            g.data["BlendShapes"][57]["v"] = eye_pitch_left
            g.data["BlendShapes"][58]["v"] = 0.0
            g.data["BlendShapes"][59]["v"] = eye_yaw_right
            g.data["BlendShapes"][60]["v"] = eye_pitch_right
            g.data["BlendShapes"][61]["v"] = 0.0
            if g.config["Tracking"]["Head"]["enable"]:
                for i, value in enumerate(head_position):
                    g.data["Position"][i]["v"] = value
                for i, value in enumerate(head_rotation):
                    g.data["Rotation"][i]["v"] = value
            for i, value in enumerate(head_image_position):
                g.data["HeadImagePosition"][i]["v"] = value

        g.maxine_face_landmarks = [maxine_landmarks] if maxine_landmarks is not None else None
        g.maxine_face_result = face_result
        g.maxine_face_image_shape = image_shape
        g.face_version += 1


@dataclass
class BodyTrackerState:
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    confidence: float = 0.0
    enabled: bool = False
    hold_count: int = 0


def _vec3_tuple(point) -> tuple[float, float, float]:
    return float(point.x), float(point.y), float(point.z)


def _quat_tuple(quat) -> tuple[float, float, float, float]:
    values = np.array([float(quat.x), float(quat.y), float(quat.z), float(quat.w)], dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if not math.isfinite(norm) or norm < 1e-6:
        return 0.0, 0.0, 0.0, 1.0
    values /= norm
    return tuple(float(v) for v in values)


def _body_position(point, anchor, scale: list[float], offset: list[float]) -> tuple[float, float, float]:
    px, py, pz = _vec3_tuple(point)
    ax, ay, az = _vec3_tuple(anchor)
    # Keep Maxine wrists compatible with the original MediaPipe hand formula:
    #   original hand X = HeadImagePosition.x - hand_mcp_9.x
    # Since camera/image X increases to the viewer's right, a point on the
    # viewer's right side becomes negative X. The default body_position_scale[0]
    # is therefore negative. Do not compensate by swapping VMT hand indices or
    # Maxine semantic sides; those represent identity, while this scale represents
    # coordinate conversion.
    return (
        (px - ax) * float(scale[0]) + float(offset[0]),
        (py - ay) * float(scale[1]) + float(offset[1]),
        (pz - az) * float(scale[2]) + float(offset[2]),
    )


def _body_config() -> dict[str, Any]:
    maxine_cfg = g.config.get("Model", {}).get("Maxine", {})
    return {
        "confidence_on": float(maxine_cfg.get("body_confidence_on", 0.35)),
        "confidence_hold": float(maxine_cfg.get("body_confidence_hold", 0.20)),
        "hold_frames": int(maxine_cfg.get("body_hold_frames", 12)),
        "anchor_keypoint": int(maxine_cfg.get("body_anchor_keypoint", 6)),
        "position_scale": _config_vector(maxine_cfg, "body_position_scale", [-0.001, -0.001, 0.001], 3),
        "position_offset": _config_vector(maxine_cfg, "body_position_offset", [0.0, 0.0, 0.0], 3),
    }


def _should_send_tracker(name: str) -> bool:
    body_cfg = g.config.get("Tracking", {}).get("Body", {})
    if not body_cfg.get("enable", False):
        return False
    if name == "Chest":
        return body_cfg.get("send_chest", False)
    if "Shoulder" in name:
        return body_cfg.get("send_shoulders", True)
    if "Elbow" in name:
        return body_cfg.get("send_elbows", True)
    if "Wrist" in name:
        return body_cfg.get("send_wrists", False) or _use_maxine_wrist_position()
    return True


def _use_maxine_wrist_position() -> bool:
    hand_cfg = g.config.get("Tracking", {}).get("Hand", {})
    return bool(hand_cfg.get("use_maxine_wrist_position", True))


def _write_body_data(name: str, state: BodyTrackerState) -> None:
    pos_key = f"{name}Position"
    rot_key = f"{name}Rotation"
    if pos_key in g.data:
        for i, value in enumerate(state.position):
            g.data[pos_key][i]["v"] = value
    if rot_key in g.data:
        for i, value in enumerate(state.rotation):
            g.data[rot_key][i]["v"] = value


def _write_maxine_wrist_hand_data(states: dict[str, BodyTrackerState]) -> None:
    if not _use_maxine_wrist_position():
        return
    for wrist_name, (data_key, latest_indices) in HAND_WRIST_SLOTS.items():
        state = states.get(wrist_name)
        if state is None or not state.enabled:
            continue
        if g.config["Smoothing"]["enable"]:
            for offset, value in zip(latest_indices, state.position):
                g.latest_data[offset] = value
        elif data_key in g.data:
            for i, value in enumerate(state.position):
                g.data[data_key][i]["v"] = value


def apply_maxine_body(body_result, image_shape: tuple[int, int, int] | tuple[int, int] | None = None) -> None:
    if not getattr(body_result, "detected", False):
        with g.data_lock:
            for state in _body_state.values():
                state.enabled = False
            g.maxine_body_trackers = dict(_body_state)
            g.maxine_body_result = body_result
            g.maxine_body_image_shape = image_shape
            g.pose_landmarks = body_result
        return

    cfg = _body_config()
    keypoints3d = list(getattr(body_result, "keypoints3d", []))
    joint_angles = list(getattr(body_result, "joint_angles", []))
    confidence = list(getattr(body_result, "confidence", []))
    anchor_idx = cfg["anchor_keypoint"]
    if not keypoints3d or anchor_idx >= len(keypoints3d):
        return

    anchor = keypoints3d[anchor_idx]
    next_state: dict[str, BodyTrackerState] = {}
    for source_name, keypoint_idx in BODY_TRACKER_KEYPOINTS.items():
        # BodyTrackApp/Maxine keypoint names are semantic body sides. Preserve
        # those names all the way to ExVR data keys; only coordinates are mapped.
        name = source_name
        current = _body_state.get(name, BodyTrackerState())
        if keypoint_idx >= len(keypoints3d) or not _should_send_tracker(name):
            current.enabled = False
            next_state[name] = current
            continue

        conf = float(confidence[keypoint_idx]) if keypoint_idx < len(confidence) else 0.0
        if conf >= cfg["confidence_on"]:
            rotation = _quat_tuple(joint_angles[keypoint_idx]) if keypoint_idx < len(joint_angles) else current.rotation
            current = BodyTrackerState(
                position=_body_position(keypoints3d[keypoint_idx], anchor, cfg["position_scale"], cfg["position_offset"]),
                rotation=rotation,
                confidence=conf,
                enabled=True,
                hold_count=0,
            )
        elif conf >= cfg["confidence_hold"] and current.enabled:
            current.confidence = conf
            current.hold_count = min(current.hold_count + 1, cfg["hold_frames"])
        elif current.enabled and current.hold_count < cfg["hold_frames"]:
            current.confidence = conf
            current.hold_count += 1
        else:
            current.confidence = conf
            current.enabled = False

        next_state[name] = current

    _body_state.clear()
    _body_state.update(next_state)
    with g.data_lock:
        for name, state in _body_state.items():
            _write_body_data(name, state)
        _write_maxine_wrist_hand_data(_body_state)
        g.maxine_body_trackers = dict(_body_state)
        g.maxine_body_result = body_result
        g.maxine_body_image_shape = image_shape
        g.pose_landmarks = body_result


def apply_maxine_result(frame_result, image_shape: tuple[int, int, int] | tuple[int, int]) -> None:
    if getattr(frame_result, "face", None) is not None and frame_result.face.detected:
        apply_maxine_face(frame_result.face, image_shape)
    if getattr(frame_result, "body", None) is not None and frame_result.body.num_keypoints:
        apply_maxine_body(frame_result.body, image_shape)
