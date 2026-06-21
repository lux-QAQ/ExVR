from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

import utils.globals as g
from tracker.hand.hand import (
    _maxine_output_side,
    hand_name_to_mediapipe_label,
    hand_pred_handling,
    mediapipe_label_to_hand_name,
)
from utils.perf import perf_timer

try:
    import onnxruntime as ort
except ImportError:
    ort = None


MAXINE_WRIST_INDEX = {"Left": 24, "Right": 25}
MAXINE_ELBOW_INDEX = {"Left": 22, "Right": 23}


@dataclass(frozen=True)
class HandRoi:
    hand_name: str
    x0: int
    y0: int
    x1: int
    y1: int
    cx: float
    cy: float
    size: float
    score: float = 1.0


def _point_xy(point) -> tuple[float, float]:
    if hasattr(point, "x") and hasattr(point, "y"):
        return float(point.x), float(point.y)
    return float(point[0]), float(point[1])


def _clamp_roi(cx: float, cy: float, size: float, image_w: int, image_h: int, hand_name: str) -> HandRoi:
    half = max(8, int(round(size * 0.5)))
    x0 = max(0, int(round(cx)) - half)
    y0 = max(0, int(round(cy)) - half)
    x1 = min(image_w, int(round(cx)) + half)
    y1 = min(image_h, int(round(cy)) + half)
    if x1 <= x0 or y1 <= y0:
        return HandRoi(hand_name, 0, 0, 0, 0, cx, cy, size, 0.0)
    return HandRoi(hand_name, x0, y0, x1, y1, cx, cy, size)


def maxine_hand_rois(image_shape, min_confidence: float = 0.35, scale: float = 2.4) -> list[HandRoi]:
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    body = getattr(g, "maxine_body_result", None)
    source_shape = getattr(g, "maxine_body_image_shape", None) or image_shape
    if body is None or not getattr(body, "detected", False):
        return []
    keypoints = list(getattr(body, "keypoints2d", []))
    confidence = list(getattr(body, "confidence", []))
    if not keypoints:
        return []

    scale_x = image_w / max(1, int(source_shape[1]))
    scale_y = image_h / max(1, int(source_shape[0]))
    rois = []
    for source_hand_name, wrist_idx in MAXINE_WRIST_INDEX.items():
        if wrist_idx >= len(keypoints):
            continue
        conf = float(confidence[wrist_idx]) if wrist_idx < len(confidence) else 0.0
        if conf < min_confidence:
            continue
        hand_name = _maxine_output_side(source_hand_name)
        wx, wy = _point_xy(keypoints[wrist_idx])
        wx *= scale_x
        wy *= scale_y
        elbow_idx = MAXINE_ELBOW_INDEX[source_hand_name]
        if elbow_idx < len(keypoints):
            ex, ey = _point_xy(keypoints[elbow_idx])
            ex *= scale_x
            ey *= scale_y
            size = max(64.0, np.hypot(wx - ex, wy - ey) * scale)
        else:
            size = max(64.0, min(image_w, image_h) * 0.18)
        roi = _clamp_roi(wx, wy, size, image_w, image_h, hand_name)
        roi = HandRoi(roi.hand_name, roi.x0, roi.y0, roi.x1, roi.y1, roi.cx, roi.cy, roi.size, conf)
        if roi.x1 > roi.x0 and roi.y1 > roi.y0:
            rois.append(roi)
    return rois


def previous_hand_rois(image_shape, scale: float = 1.8) -> list[HandRoi]:
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    with g.data_lock:
        landmarks = g.hand_landmarks
        handedness = g.handedness
    if not landmarks or not handedness:
        return []
    rois = []
    for hand, hand_landmarks in zip(handedness, landmarks):
        hand_name = mediapipe_label_to_hand_name(hand.classification[0].label)
        xs = [float(point.x) * image_w for point in hand_landmarks.landmark]
        ys = [float(point.y) * image_h for point in hand_landmarks.landmark]
        if not xs or not ys:
            continue
        cx = (min(xs) + max(xs)) * 0.5
        cy = (min(ys) + max(ys)) * 0.5
        size = max(max(xs) - min(xs), max(ys) - min(ys), 64.0) * scale
        roi = _clamp_roi(cx, cy, size, image_w, image_h, hand_name)
        if roi.x1 > roi.x0 and roi.y1 > roi.y0:
            rois.append(roi)
    return rois


def build_hand_rois(image_shape) -> list[HandRoi]:
    cfg = g.config.get("Model", {}).get("RTMPoseHand", {})
    rois = maxine_hand_rois(
        image_shape,
        min_confidence=float(cfg.get("roi_min_confidence", 0.35)),
        scale=float(cfg.get("roi_scale", 2.4)),
    )
    if rois:
        return rois[:2]
    return previous_hand_rois(image_shape, scale=float(cfg.get("previous_roi_scale", 1.8)))[:2]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_model_path(cfg: dict[str, Any]) -> Path:
    model_path_raw = str(cfg.get("model_path", "")).strip()
    candidates = []
    if model_path_raw:
        model_path = Path(model_path_raw)
        candidates.append(model_path if model_path.is_absolute() else _repo_root() / model_path)
    else:
        models_dir = _repo_root() / "models"
        for pattern in (
            "rtmpose*hand*.onnx",
            "rtm*hand*.onnx",
            "hand*pose*.onnx",
            "**/rtmpose*hand*.onnx",
            "**/rtm*hand*.onnx",
            "**/hand*pose*.onnx",
        ):
            candidates.extend(sorted(models_dir.glob(pattern)))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if candidates:
        raise FileNotFoundError(f"RTMPose-Hand model not found: {candidates[0]}")
    raise FileNotFoundError("Model.RTMPoseHand.model_path is empty and no RTMPose hand ONNX model was found in ./models")


def _provider_plan(cfg: dict[str, Any]) -> list[str]:
    if ort is None:
        return []
    explicit = [str(provider) for provider in cfg.get("providers", []) if str(provider).strip()]
    if explicit:
        return explicit
    backend = str(cfg.get("backend", "auto")).lower()
    if backend == "auto":
        return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    if backend == "tensorrt":
        return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    if backend == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if backend in {"directml", "dml"}:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _available_provider_list(cfg: dict[str, Any]) -> list[str | tuple[str, dict[str, str]]]:
    available = set(ort.get_available_providers())
    providers = [provider for provider in _provider_plan(cfg) if provider in available]
    if not providers:
        providers = ["CPUExecutionProvider"]
    result: list[str | tuple[str, dict[str, str]]] = []
    for provider in providers:
        if provider == "TensorrtExecutionProvider":
            cache_dir = _repo_root() / "models" / ".trt_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            result.append((
                provider,
                {
                    "trt_engine_cache_enable": "1",
                    "trt_engine_cache_path": str(cache_dir),
                    "trt_fp16_enable": "1" if cfg.get("fp16", True) else "0",
                },
            ))
        else:
            result.append(provider)
    return result


def _make_session(model_path: Path, cfg: dict[str, Any]):
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.enable_mem_pattern = True
    session_options.enable_cpu_mem_arena = True
    session_options.intra_op_num_threads = int(cfg.get("intra_op_num_threads", 1))
    session_options.inter_op_num_threads = int(cfg.get("inter_op_num_threads", 1))
    providers = _available_provider_list(cfg)
    errors = []
    for start in range(len(providers)):
        candidate = providers[start:]
        try:
            session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=candidate)
            return session, candidate
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")
    raise RuntimeError("Unable to initialize RTMPose-Hand ONNX session. " + " | ".join(errors))


class RTMPoseHandDetector:
    def __init__(self):
        if ort is None:
            raise ImportError("onnxruntime is required for RTMPose-Hand")

        cfg = g.config.get("Model", {}).get("RTMPoseHand", {})
        model_path = _resolve_model_path(cfg)
        self.session, self.providers = _make_session(model_path, cfg)
        self.input = self.session.get_inputs()[0]
        self.output_names = [output.name for output in self.session.get_outputs()]
        shape = self.input.shape
        self.input_h = int(cfg.get("input_size", 256))
        self.input_w = int(cfg.get("input_size", 256))
        self.channels_last = len(shape) == 4 and shape[-1] == 3
        if self.channels_last and isinstance(shape[1], int) and isinstance(shape[2], int):
            self.input_h = int(shape[1])
            self.input_w = int(shape[2])
        elif len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.input_h = int(shape[2])
            self.input_w = int(shape[3])
        self.simcc_split_ratio = float(cfg.get("simcc_split_ratio", 2.0))
        self.keypoint_threshold = float(cfg.get("keypoint_threshold", 0.015))
        self.hand_score_threshold = float(cfg.get("hand_score_threshold", 0.03))
        self.min_valid_keypoints = int(cfg.get("min_valid_keypoints", 8))
        self.normalize = bool(cfg.get("normalize", True))
        self.mean = np.asarray(cfg.get("mean", [123.675, 116.28, 103.53]), dtype=np.float32)
        self.std = np.asarray(cfg.get("std", [58.395, 57.12, 57.375]), dtype=np.float32)
        self.min_roi_size = float(cfg.get("min_roi_size", 64.0))
        self._last_rois: dict[str, tuple[HandRoi, int]] = {}
        self._roi_hold_frames = int(cfg.get("roi_hold_frames", 8))
        self._low_score_counts = {"Left": 0, "Right": 0}
        self._max_low_score_frames = int(cfg.get("max_low_score_frames", 3))

        self._frame_queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._closed = False
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="RTMPoseHandWorker")
        self._worker.start()
        print(f"RTMPose Hand loaded: {model_path} providers={self.session.get_providers()}")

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

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self.session = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _worker_loop(self):
        while not self._stop_event.is_set():
            try:
                frame = self._frame_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            with perf_timer("rtmpose_hand"):
                try:
                    result = self._detect(frame)
                except Exception as exc:
                    print(f"RTMPose Hand inference failed: {exc}")
                    result = _no_hand_result()
            hand_pred_handling(result)

    def _detect(self, image_rgb: np.ndarray):
        rois = self._build_rois(image_rgb.shape)
        if not rois:
            return _no_hand_result()
        hand_landmarks = []
        world_landmarks = []
        handedness = []
        for roi in rois:
            points, score = self._infer_roi(image_rgb, roi)
            if points is None or len(points) < 21 or score < self.hand_score_threshold:
                self._low_score_counts[roi.hand_name] = self._low_score_counts.get(roi.hand_name, 0) + 1
                if self._low_score_counts[roi.hand_name] > self._max_low_score_frames:
                    self._last_rois.pop(roi.hand_name, None)
                continue
            self._low_score_counts[roi.hand_name] = 0
            landmarks = [SimpleNamespace(x=float(x), y=float(y), z=0.0) for x, y in points]
            pseudo_world = self._pseudo_world_landmarks(points, roi, image_rgb.shape)
            hand_landmarks.append(SimpleNamespace(landmark=landmarks))
            world_landmarks.append(SimpleNamespace(landmark=pseudo_world))
            label = hand_name_to_mediapipe_label(roi.hand_name)
            handedness.append(SimpleNamespace(classification=[SimpleNamespace(label=label, score=float(score))]))
            self._last_rois[roi.hand_name] = (self._roi_from_points(roi.hand_name, points, image_rgb.shape), self._roi_hold_frames)
        if not hand_landmarks:
            return _no_hand_result()
        return SimpleNamespace(
            multi_hand_landmarks=hand_landmarks,
            multi_hand_world_landmarks=world_landmarks,
            multi_handedness=handedness,
        )

    def _build_rois(self, image_shape) -> list[HandRoi]:
        rois = build_hand_rois(image_shape)
        seen = {roi.hand_name for roi in rois}
        held = []
        for hand_name, (roi, frames_left) in list(self._last_rois.items()):
            if hand_name in seen:
                continue
            if frames_left <= 0:
                self._last_rois.pop(hand_name, None)
                continue
            held.append(roi)
            self._last_rois[hand_name] = (roi, frames_left - 1)
        return (rois + held)[:2]

    def _roi_from_points(self, hand_name: str, points: np.ndarray, image_shape) -> HandRoi:
        image_h, image_w = int(image_shape[0]), int(image_shape[1])
        px = points[:, 0] * image_w
        py = points[:, 1] * image_h
        valid = np.isfinite(px) & np.isfinite(py)
        if not np.any(valid):
            return _clamp_roi(image_w * 0.5, image_h * 0.5, self.min_roi_size, image_w, image_h, hand_name)
        x0, x1 = float(np.min(px[valid])), float(np.max(px[valid]))
        y0, y1 = float(np.min(py[valid])), float(np.max(py[valid]))
        cx = (x0 + x1) * 0.5
        cy = (y0 + y1) * 0.5
        size = max(x1 - x0, y1 - y0, self.min_roi_size) * float(g.config.get("Model", {}).get("RTMPoseHand", {}).get("previous_roi_scale", 1.8))
        return _clamp_roi(cx, cy, size, image_w, image_h, hand_name)

    def _infer_roi(self, image_rgb: np.ndarray, roi: HandRoi):
        tensor, inv_affine = self._preprocess(image_rgb, roi)
        outputs = self.session.run(self.output_names, {self.input.name: tensor})
        points, scores = self._decode_outputs(outputs)
        if points is None:
            return None, 0.0
        ones = np.ones((points.shape[0], 1), dtype=np.float32)
        points = np.concatenate([points.astype(np.float32), ones], axis=1) @ inv_affine.T
        points[:, 0] /= max(1, image_rgb.shape[1])
        points[:, 1] /= max(1, image_rgb.shape[0])
        points = np.clip(points, 0.0, 1.0)
        if scores is None:
            return points, 1.0
        valid_scores = np.asarray(scores, dtype=np.float32)
        if valid_scores.shape[0] >= 21:
            valid_scores = valid_scores[:21]
        valid_count = int(np.count_nonzero(valid_scores >= self.keypoint_threshold))
        if valid_count < self.min_valid_keypoints:
            return points, 0.0
        score = float(np.mean(valid_scores))
        return points, score

    def _preprocess(self, image_rgb: np.ndarray, roi: HandRoi):
        size = max(float(roi.size), self.min_roi_size)
        src = np.asarray(
            [
                [roi.cx - size * 0.5, roi.cy - size * 0.5],
                [roi.cx + size * 0.5, roi.cy - size * 0.5],
                [roi.cx - size * 0.5, roi.cy + size * 0.5],
            ],
            dtype=np.float32,
        )
        dst = np.asarray(
            [
                [0.0, 0.0],
                [float(self.input_w - 1), 0.0],
                [0.0, float(self.input_h - 1)],
            ],
            dtype=np.float32,
        )
        affine = cv2.getAffineTransform(src, dst)
        inv_affine = cv2.invertAffineTransform(affine).astype(np.float32)
        warped = cv2.warpAffine(
            image_rgb,
            affine,
            (self.input_w, self.input_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        ).astype(np.float32)
        if self.normalize:
            warped = (warped - self.mean) / self.std
        else:
            warped /= 255.0
        if self.channels_last:
            tensor = warped[None].astype(np.float32)
        else:
            tensor = warped.transpose(2, 0, 1)[None].astype(np.float32)
        return np.ascontiguousarray(tensor), inv_affine

    def _decode_outputs(self, outputs):
        if len(outputs) >= 2 and outputs[0].ndim == 3 and outputs[1].ndim == 3:
            simcc_x, simcc_y = outputs[0], outputs[1]
            if simcc_x.shape[1] != simcc_y.shape[1]:
                return None, None
            split_x = self.simcc_split_ratio if self.simcc_split_ratio > 0 else max(1.0, simcc_x.shape[2] / max(1, self.input_w))
            split_y = self.simcc_split_ratio if self.simcc_split_ratio > 0 else max(1.0, simcc_y.shape[2] / max(1, self.input_h))
            x_locs = np.argmax(simcc_x[0], axis=1).astype(np.float32) / split_x
            y_locs = np.argmax(simcc_y[0], axis=1).astype(np.float32) / split_y
            scores = np.minimum(self._simcc_max_probability(simcc_x[0]), self._simcc_max_probability(simcc_y[0]))
            return np.stack([x_locs, y_locs], axis=1)[:21], scores[:21]
        first = outputs[0]
        if first.ndim == 3:
            first = first[0]
        if first.ndim == 4:
            return self._decode_heatmaps(first[0])
        if first.ndim == 2 and first.shape[1] >= 2:
            points = first[:21, :2].astype(np.float32)
            scores = first[:, 2] if first.shape[1] > 2 else np.ones(first.shape[0], dtype=np.float32)
            if np.nanmax(points[:, 0]) <= 1.5 and np.nanmax(points[:, 1]) <= 1.5:
                points[:, 0] *= self.input_w
                points[:, 1] *= self.input_h
            return points, scores[:21]
        return None, None

    @staticmethod
    def _simcc_max_probability(values: np.ndarray) -> np.ndarray:
        logits = values.astype(np.float32)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        prob = exp / np.maximum(np.sum(exp, axis=1, keepdims=True), 1e-8)
        return np.max(prob, axis=1)

    def _decode_heatmaps(self, heatmaps: np.ndarray):
        keypoints = min(21, heatmaps.shape[0])
        flat = heatmaps[:keypoints].reshape(keypoints, -1)
        idx = np.argmax(flat, axis=1)
        scores = np.max(flat, axis=1).astype(np.float32)
        ys, xs = np.divmod(idx, heatmaps.shape[2])
        points = np.stack(
            [
                xs.astype(np.float32) * (self.input_w / max(1, heatmaps.shape[2])),
                ys.astype(np.float32) * (self.input_h / max(1, heatmaps.shape[1])),
            ],
            axis=1,
        )
        return points, scores

    @staticmethod
    def _pseudo_world_landmarks(points: np.ndarray, roi: HandRoi, image_shape) -> list[SimpleNamespace]:
        image_h, image_w = int(image_shape[0]), int(image_shape[1])
        px = points[:, 0] * image_w
        py = points[:, 1] * image_h
        wrist_x = px[0]
        wrist_y = py[0]
        scale = max(roi.size, 1.0)
        world = []
        for x, y in zip(px, py):
            world.append(SimpleNamespace(x=float((x - wrist_x) / scale), y=float((y - wrist_y) / scale), z=0.0))
        return world


def initialize_rtmpose_hand():
    return RTMPoseHandDetector()


def _no_hand_result():
    return SimpleNamespace(
        multi_hand_landmarks=None,
        multi_hand_world_landmarks=None,
        multi_handedness=None,
    )
