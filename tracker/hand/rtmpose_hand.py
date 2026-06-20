from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import utils.globals as g
from tracker.hand.hand import hand_pred_handling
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
        return HandRoi(hand_name, 0, 0, 0, 0)
    return HandRoi(hand_name, x0, y0, x1, y1)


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
    for hand_name, wrist_idx in MAXINE_WRIST_INDEX.items():
        if wrist_idx >= len(keypoints):
            continue
        conf = float(confidence[wrist_idx]) if wrist_idx < len(confidence) else 0.0
        if conf < min_confidence:
            continue
        wx, wy = _point_xy(keypoints[wrist_idx])
        wx *= scale_x
        wy *= scale_y
        elbow_idx = MAXINE_ELBOW_INDEX[hand_name]
        if elbow_idx < len(keypoints):
            ex, ey = _point_xy(keypoints[elbow_idx])
            ex *= scale_x
            ey *= scale_y
            size = max(64.0, np.hypot(wx - ex, wy - ey) * scale)
        else:
            size = max(64.0, min(image_w, image_h) * 0.18)
        roi = _clamp_roi(wx, wy, size, image_w, image_h, hand_name)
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
        hand_name = "Right" if hand.classification[0].label == "Left" else "Left"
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


class RTMPoseHandDetector:
    def __init__(self):
        if ort is None:
            raise ImportError("onnxruntime is required for RTMPose-Hand")

        cfg = g.config.get("Model", {}).get("RTMPoseHand", {})
        model_path_raw = str(cfg.get("model_path", "")).strip()
        if not model_path_raw:
            raise FileNotFoundError("Model.RTMPoseHand.model_path is empty")
        model_path = Path(model_path_raw)
        if not model_path.is_absolute():
            model_path = Path.cwd() / model_path
        if not model_path.exists():
            raise FileNotFoundError(f"RTMPose-Hand model not found: {model_path}")

        providers = list(cfg.get("providers", []))
        if not providers:
            backend = cfg.get("backend", "tensorrt")
            if backend == "tensorrt":
                providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            elif backend == "cuda":
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
        available = set(ort.get_available_providers())
        providers = [provider for provider in providers if provider in available] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input = self.session.get_inputs()[0]
        shape = self.input.shape
        self.input_h = int(cfg.get("input_size", 256))
        self.input_w = int(cfg.get("input_size", 256))
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.input_h = int(shape[2])
            self.input_w = int(shape[3])

        self._frame_queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._closed = False
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="RTMPoseHandWorker")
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
        rois = build_hand_rois(image_rgb.shape)
        if not rois:
            return _no_hand_result()
        hand_landmarks = []
        world_landmarks = []
        handedness = []
        for roi in rois:
            points, score = self._infer_roi(image_rgb, roi)
            if points is None or len(points) < 21:
                continue
            landmarks = [SimpleNamespace(x=float(x), y=float(y), z=0.0) for x, y in points]
            hand_landmarks.append(SimpleNamespace(landmark=landmarks))
            world_landmarks.append(SimpleNamespace(landmark=landmarks))
            label = "Right" if roi.hand_name == "Left" else "Left"
            handedness.append(SimpleNamespace(classification=[SimpleNamespace(label=label, score=float(score))]))
        if not hand_landmarks:
            return _no_hand_result()
        return SimpleNamespace(
            multi_hand_landmarks=hand_landmarks,
            multi_hand_world_landmarks=world_landmarks,
            multi_handedness=handedness,
        )

    def _infer_roi(self, image_rgb: np.ndarray, roi: HandRoi):
        crop = image_rgb[roi.y0:roi.y1, roi.x0:roi.x1]
        if crop.size == 0:
            return None, 0.0
        resized = cv2.resize(crop, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        tensor = resized.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        outputs = self.session.run(None, {self.input.name: tensor})
        points, scores = self._decode_outputs(outputs)
        if points is None:
            return None, 0.0
        points[:, 0] = roi.x0 + points[:, 0] / max(1, self.input_w) * (roi.x1 - roi.x0)
        points[:, 1] = roi.y0 + points[:, 1] / max(1, self.input_h) * (roi.y1 - roi.y0)
        points[:, 0] /= max(1, image_rgb.shape[1])
        points[:, 1] /= max(1, image_rgb.shape[0])
        return points, float(np.mean(scores)) if scores is not None else 1.0

    def _decode_outputs(self, outputs):
        if len(outputs) >= 2 and outputs[0].ndim == 3 and outputs[1].ndim == 3:
            simcc_x, simcc_y = outputs[0], outputs[1]
            if simcc_x.shape[1] != simcc_y.shape[1]:
                return None, None
            x_locs = np.argmax(simcc_x[0], axis=1).astype(np.float32) / 2.0
            y_locs = np.argmax(simcc_y[0], axis=1).astype(np.float32) / 2.0
            scores = np.minimum(np.max(simcc_x[0], axis=1), np.max(simcc_y[0], axis=1))
            return np.stack([x_locs, y_locs], axis=1), scores
        first = outputs[0]
        if first.ndim == 3:
            first = first[0]
        if first.ndim == 2 and first.shape[1] >= 2:
            points = first[:, :2].astype(np.float32)
            scores = first[:, 2] if first.shape[1] > 2 else np.ones(first.shape[0], dtype=np.float32)
            return points, scores
        return None, None


def initialize_rtmpose_hand():
    return RTMPoseHandDetector()


def _no_hand_result():
    return SimpleNamespace(
        multi_hand_landmarks=None,
        multi_hand_world_landmarks=None,
        multi_handedness=None,
    )
