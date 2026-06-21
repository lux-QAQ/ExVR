from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

import utils.globals as g


BODY_SIDE_INDEX = {
    "Left": {"shoulder": 20, "elbow": 22, "wrist": 24},
    "Right": {"shoulder": 21, "elbow": 23, "wrist": 25},
}


@dataclass
class HandDepthEstimate:
    position: np.ndarray
    used_maxine_xy: bool = False
    used_fused_depth: bool = False
    force_position_write: bool = False
    legacy_depth: float = 0.0
    fused_depth: float = 0.0
    maxine_depth: float | None = None
    palm_body_ratio: float | None = None
    arm_extension: float | None = None


@dataclass
class _HandDepthState:
    baseline_palm_body_ratio: float | None = None
    smoothed_depth: float | None = None


def _cfg() -> dict[str, Any]:
    hand_cfg = g.config.get("Tracking", {}).get("Hand", {})
    return hand_cfg.get("depth_fusion", {})


def _enabled() -> bool:
    hand_cfg = g.config.get("Tracking", {}).get("Hand", {})
    return hand_cfg.get("depth_model", "fusion") == "fusion" and bool(_cfg().get("enable", True))


def _point_xyz(point) -> np.ndarray:
    if hasattr(point, "x"):
        return np.array([float(point.x), float(point.y), float(point.z)], dtype=np.float64)
    return np.array([float(point[0]), float(point[1]), float(point[2])], dtype=np.float64)


def _point_xy(point) -> np.ndarray:
    if hasattr(point, "x"):
        return np.array([float(point.x), float(point.y)], dtype=np.float64)
    return np.array([float(point[0]), float(point[1])], dtype=np.float64)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    value = float(np.linalg.norm(a - b))
    return value if math.isfinite(value) else 0.0


def _safe_clip(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return lo
    return float(np.clip(value, lo, hi))


def _body_keypoints(body_result) -> tuple[list[Any], list[Any], list[float]]:
    if body_result is None or not getattr(body_result, "detected", False):
        return [], [], []
    return (
        list(getattr(body_result, "keypoints2d", [])),
        list(getattr(body_result, "keypoints3d", [])),
        list(getattr(body_result, "confidence", [])),
    )


class HandDepthFusionModel:
    """Fast monocular hand-depth fusion for VR controller placement.

    This is intentionally a lightweight model rather than another neural net:
    MediaPipe already supplies hand landmarks, Maxine already supplies body 3D
    keypoints, and the real-time path needs deterministic latency. The model
    fuses four cues:

    1. Legacy ExVR MediaPipe palm-regression depth, which is strong for
       near/far hand motion.
    2. Maxine wrist 3D position, which anchors the hand to shoulder/elbow body
       pose.
    3. Apparent palm size relative to shoulder/head size via the pinhole-camera
       size-depth relationship.
    4. Arm extension from shoulder-elbow-wrist lengths, so a fully extended arm
       is allowed to move farther forward than a bent arm.
    """

    def __init__(self) -> None:
        self._states = {"Left": _HandDepthState(), "Right": _HandDepthState()}

    def reset(self, hand_name: str | None = None) -> None:
        if hand_name in self._states:
            self._states[hand_name] = _HandDepthState()
        elif hand_name is None:
            self._states = {"Left": _HandDepthState(), "Right": _HandDepthState()}

    def estimate(
        self,
        hand_name: str,
        legacy_position,
        image_hand_pose,
    ) -> HandDepthEstimate:
        legacy = np.asarray(legacy_position, dtype=np.float64).copy()
        estimate = HandDepthEstimate(
            position=legacy,
            legacy_depth=float(legacy[2]),
            fused_depth=float(legacy[2]),
        )
        if not _enabled() or hand_name not in self._states:
            return estimate

        cfg = _cfg()
        state = self._states[hand_name]
        body_result = getattr(g, "maxine_body_result", None)
        body_2d, body_3d, confidence = _body_keypoints(body_result)
        maxine_position = self._maxine_wrist_position(hand_name)
        if maxine_position is not None and bool(cfg.get("use_maxine_xy", True)):
            estimate.position[0] = maxine_position[0]
            estimate.position[1] = maxine_position[1]
            estimate.used_maxine_xy = True
            estimate.force_position_write = True

        palm_body_ratio = self._palm_body_ratio(image_hand_pose, body_2d)
        arm_extension = self._arm_extension(hand_name, body_3d, confidence)
        apparent_delta = self._apparent_depth_delta(state, palm_body_ratio, arm_extension)
        extension_delta = self._extension_depth_delta(arm_extension, maxine_position)
        anthropometric_depth = float(legacy[2]) + apparent_delta + extension_delta

        candidates: list[tuple[float, float]] = [
            (float(legacy[2]), float(cfg.get("legacy_weight", 0.55))),
            (anthropometric_depth, float(cfg.get("anthropometric_weight", 0.20))),
        ]
        if maxine_position is not None:
            maxine_depth = _safe_clip(
                float(maxine_position[2]) * float(cfg.get("maxine_z_gain", 3.0)),
                float(cfg.get("min_depth", -1.2)),
                float(cfg.get("max_depth", 0.3)),
            )
            estimate.maxine_depth = maxine_depth
            candidates.append((maxine_depth, float(cfg.get("maxine_weight", 0.25))))

        total_weight = sum(max(0.0, weight) for _, weight in candidates)
        if total_weight > 1e-6:
            fused_depth = sum(value * max(0.0, weight) for value, weight in candidates) / total_weight
        else:
            fused_depth = float(legacy[2])

        fused_depth = _safe_clip(fused_depth, float(cfg.get("min_depth", -1.2)), float(cfg.get("max_depth", 0.3)))
        if state.smoothed_depth is not None:
            alpha = _safe_clip(float(cfg.get("temporal_alpha", 0.55)), 0.0, 1.0)
            fused_depth = (alpha * fused_depth) + ((1.0 - alpha) * state.smoothed_depth)
        state.smoothed_depth = fused_depth

        estimate.position[2] = fused_depth
        estimate.used_fused_depth = True
        estimate.force_position_write = True
        estimate.fused_depth = fused_depth
        estimate.palm_body_ratio = palm_body_ratio
        estimate.arm_extension = arm_extension
        return estimate

    def _maxine_wrist_position(self, hand_name: str) -> tuple[float, float, float] | None:
        hand_cfg = g.config.get("Tracking", {}).get("Hand", {})
        if not hand_cfg.get("use_maxine_wrist_position", True):
            return None
        tracker = getattr(g, "maxine_body_trackers", {}).get(f"{hand_name}Wrist")
        if tracker is None or not getattr(tracker, "enabled", False):
            return None
        return tuple(float(value) for value in tracker.position)

    def _palm_body_ratio(self, image_hand_pose, body_2d: list[Any]) -> float | None:
        hand = np.asarray(image_hand_pose, dtype=np.float64)
        if hand.shape[0] < 18:
            return None
        palm_size = float(np.mean([
            _dist(hand[0, :2], hand[5, :2]),
            _dist(hand[0, :2], hand[9, :2]),
            _dist(hand[0, :2], hand[13, :2]),
            _dist(hand[5, :2], hand[17, :2]),
        ]))
        refs = []
        source_shape = getattr(g, "maxine_body_image_shape", None)
        if len(body_2d) > 21 and source_shape:
            image_h = max(1.0, float(source_shape[0]))
            image_w = max(1.0, float(source_shape[1]))
            left = _point_xy(body_2d[20]) / np.array([image_w, image_h])
            right = _point_xy(body_2d[21]) / np.array([image_w, image_h])
            shoulder_width = _dist(left, right)
            if shoulder_width > 1e-4:
                refs.append(shoulder_width)
        face_result = getattr(g, "maxine_face_result", None)
        boxes = list(getattr(face_result, "boxes", []) or [])
        face_shape = getattr(g, "maxine_face_image_shape", None) or source_shape
        if boxes and face_shape:
            image_h = max(1.0, float(face_shape[0]))
            image_w = max(1.0, float(face_shape[1]))
            face_size = max(float(boxes[0].width) / image_w, float(boxes[0].height) / image_h)
            if face_size > 1e-4:
                refs.append(face_size * 0.75)
        if not refs or palm_size <= 1e-5:
            return None
        return palm_size / max(refs)

    def _arm_extension(self, hand_name: str, body_3d: list[Any], confidence: list[float]) -> float | None:
        indexes = BODY_SIDE_INDEX.get(hand_name)
        if indexes is None or len(body_3d) <= indexes["wrist"]:
            return None
        min_conf = float(_cfg().get("body_confidence_min", 0.20))
        for idx in indexes.values():
            if idx >= len(confidence) or float(confidence[idx]) < min_conf:
                return None
        shoulder = _point_xyz(body_3d[indexes["shoulder"]])
        elbow = _point_xyz(body_3d[indexes["elbow"]])
        wrist = _point_xyz(body_3d[indexes["wrist"]])
        upper = _dist(shoulder, elbow)
        forearm = _dist(elbow, wrist)
        reach = _dist(shoulder, wrist)
        arm_len = upper + forearm
        if arm_len <= 1e-5:
            return None
        return _safe_clip(reach / arm_len, 0.0, 1.0)

    def _apparent_depth_delta(
        self,
        state: _HandDepthState,
        palm_body_ratio: float | None,
        arm_extension: float | None,
    ) -> float:
        if palm_body_ratio is None or palm_body_ratio <= 1e-6:
            return 0.0
        cfg = _cfg()
        if state.baseline_palm_body_ratio is None:
            state.baseline_palm_body_ratio = palm_body_ratio
            return 0.0
        baseline_update_max = float(cfg.get("baseline_update_extension_max", 0.68))
        if arm_extension is None or arm_extension < baseline_update_max:
            alpha = _safe_clip(float(cfg.get("baseline_alpha", 0.02)), 0.0, 1.0)
            state.baseline_palm_body_ratio = (
                alpha * palm_body_ratio + (1.0 - alpha) * state.baseline_palm_body_ratio
            )
        ratio = palm_body_ratio / max(state.baseline_palm_body_ratio, 1e-6)
        delta = -math.log(max(ratio, 1e-6)) * float(cfg.get("apparent_size_gain", 0.28))
        return _safe_clip(delta, float(cfg.get("apparent_min_delta", -0.35)), float(cfg.get("apparent_max_delta", 0.25)))

    def _extension_depth_delta(
        self,
        arm_extension: float | None,
        maxine_position: tuple[float, float, float] | None,
    ) -> float:
        if arm_extension is None:
            return 0.0
        cfg = _cfg()
        neutral = _safe_clip(float(cfg.get("extension_neutral", 0.72)), 0.0, 0.98)
        amount = _safe_clip((arm_extension - neutral) / max(1e-6, 1.0 - neutral), 0.0, 1.0)
        if amount <= 0.0:
            return 0.0
        gain = float(cfg.get("extension_forward_gain", 0.18))
        if maxine_position is not None:
            # Trust the extension cue most when Maxine agrees that the wrist is
            # in front of the torso. Sideways fully-extended arms should not be
            # pushed as far forward.
            z = float(maxine_position[2])
            agreement = _safe_clip(abs(z) / 0.08, 0.25, 1.0) if z < 0.0 else 0.25
        else:
            agreement = 0.35
        return -amount * gain * agreement


hand_depth_fusion_model = HandDepthFusionModel()


def estimate_hand_position(hand_name: str, legacy_position, image_hand_pose) -> HandDepthEstimate:
    return hand_depth_fusion_model.estimate(hand_name, legacy_position, image_hand_pose)


def reset_hand_depth_fusion(hand_name: str | None = None) -> None:
    hand_depth_fusion_model.reset(hand_name)
