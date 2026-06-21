import threading
import cv2
import mediapipe as mp
from tracker.face.tongue import apply_tongue_from_maxine, initialize_tongue_model
from tracker.face.face import initialize_face
from tracker.hand.hand import initialize_hand,hand_pred_handling,initialize_hand_depth
from tracker.hand.rtmpose_hand import initialize_rtmpose_hand
from tracker.pose.pose import initialize_pose, pose_pred_handling
from tracker.maxine.maxine_adapter import apply_maxine_result, initialize_maxine_bridge
from utils.sender import data_send_thread
from utils.smoothing import apply_smoothing
from utils.perf import perf_timer
import utils.globals as g

class Tracker:
    def __init__(self):
        self.is_running = True
        self.image = None
        self.face_tongue_enabled = None
        self.face_output_mode = None
        self.maxine_input_size = None
        self.hand_backend = None

        # Start data send thread
        self.data_thread = threading.Thread(
            target=data_send_thread, args=(g.config["Sending"]["address"],), daemon=True
        )
        self.data_thread.start()

        # Start smoothing thread if enabled
        self.smoothing_thread=None
        if g.config["Smoothing"]["enable"]:
            self.smoothing_thread = threading.Thread(target=apply_smoothing, daemon=True)
            self.smoothing_thread.start()

    def _close_detector(self, detector):
        if detector is not None and hasattr(detector, "close"):
            detector.close()

    def _ensure_tongue(self):
        if g.config["Tracking"]["Tongue"]["enable"] and g.tongue_model is None:
            print("Initializing tongue model")
            g.tongue_model = initialize_tongue_model()

    def _maxine_face_needed(self):
        maxine_cfg = g.config.get("Model", {}).get("Maxine", {})
        if not maxine_cfg.get("enable", True):
            return False
        face_cfg = g.config["Tracking"]["Face"]
        head_cfg = g.config["Tracking"]["Head"]
        return (
            (face_cfg.get("backend", "maxine") == "maxine" and face_cfg.get("enable", False))
            or (head_cfg.get("backend", "maxine") == "maxine" and head_cfg.get("enable", False))
        )

    def _maxine_body_needed(self):
        maxine_cfg = g.config.get("Model", {}).get("Maxine", {})
        pose_cfg = g.config["Tracking"]["Pose"]
        body_cfg = g.config["Tracking"].get("Body", {})
        return (
            maxine_cfg.get("enable", True)
            and pose_cfg.get("backend", "maxine") == "maxine"
            and (pose_cfg.get("enable", False) or body_cfg.get("enable", False))
        )

    def _bounded_input_size(self, image_shape, width, height, preserve_aspect=True):
        image_h = int(image_shape[0])
        image_w = int(image_shape[1])
        width = int(width or image_w)
        height = int(height or image_h)
        if width <= 0 or height <= 0:
            return image_w, image_h
        if not preserve_aspect:
            return width, height
        scale = min(width / max(1, image_w), height / max(1, image_h), 1.0)
        target_w = max(1, int(round(image_w * scale)))
        target_h = max(1, int(round(image_h * scale)))
        return target_w, target_h

    def _maxine_target_size(self, image_shape):
        maxine_cfg = g.config.get("Model", {}).get("Maxine", {})
        return self._bounded_input_size(
            image_shape,
            maxine_cfg.get("camera_width", 640),
            maxine_cfg.get("camera_height", 480),
            maxine_cfg.get("preserve_aspect", True),
        )

    def _python_tracker_target_size(self, image_shape):
        hand_cfg = g.config["Tracking"].get("Hand", {})
        maxine_cfg = g.config.get("Model", {}).get("Maxine", {})
        return self._bounded_input_size(
            image_shape,
            hand_cfg.get("input_width", maxine_cfg.get("camera_width", 640)),
            hand_cfg.get("input_height", maxine_cfg.get("camera_height", 480)),
            hand_cfg.get("preserve_aspect", True),
        )

    def _resize_frame(self, image_rgb, target_size):
        target_w, target_h = target_size
        if image_rgb.shape[1] == target_w and image_rgb.shape[0] == target_h:
            return image_rgb
        interpolation = cv2.INTER_AREA if target_w < image_rgb.shape[1] or target_h < image_rgb.shape[0] else cv2.INTER_LINEAR
        return cv2.resize(image_rgb, (target_w, target_h), interpolation=interpolation)

    def _ensure_maxine(self, target_size=None):
        if not (self._maxine_face_needed() or self._maxine_body_needed()):
            self._close_detector(g.maxine_bridge)
            g.maxine_bridge = None
            self.maxine_input_size = None
            return
        if g.maxine_bridge is not None and target_size is not None and self.maxine_input_size != target_size:
            self._close_detector(g.maxine_bridge)
            g.maxine_bridge = None
            self.maxine_input_size = None
        if g.maxine_bridge is None:
            print("Initializing NVIDIA Maxine")
            g.maxine_bridge = initialize_maxine_bridge(frame_size=target_size)
            self.maxine_input_size = target_size

    def _ensure_face(self):
        face_backend = g.config["Tracking"]["Face"].get("backend", "maxine")
        head_backend = g.config["Tracking"]["Head"].get("backend", "maxine")
        tongue_backend = g.config["Tracking"]["Tongue"].get("backend", "mediapipe")
        needs_face = (
            (g.config["Tracking"]["Head"]["enable"] and head_backend == "mediapipe")
            or (g.config["Tracking"]["Face"]["enable"] and face_backend == "mediapipe")
            or (g.config["Tracking"]["Tongue"]["enable"] and tongue_backend == "mediapipe")
        )
        if not needs_face:
            self._close_detector(g.face_detector)
            g.face_detector = None
            self.face_tongue_enabled = None
            self.face_output_mode = None
            return
        tongue_enabled = g.config["Tracking"]["Tongue"]["enable"]
        if tongue_enabled:
            self._ensure_tongue()
        output_mode = "full"
        if face_backend == "maxine" and head_backend == "maxine":
            output_mode = "tongue_only"
        if g.face_detector is None or self.face_tongue_enabled != tongue_enabled or self.face_output_mode != output_mode:
            self._close_detector(g.face_detector)
            print(f"Initializing MediaPipe Face ({output_mode})")
            g.face_detector = initialize_face(g.tongue_model if tongue_enabled else None, output_mode=output_mode)
            self.face_tongue_enabled = tongue_enabled
            self.face_output_mode = output_mode

    def _ensure_hand(self):
        if not g.config["Tracking"]["Hand"]["enable"]:
            self._close_detector(g.hand_detector)
            g.hand_detector = None
            self.hand_backend = None
            return
        backend = g.config["Tracking"]["Hand"].get("backend", "mediapipe")
        if g.hand_detector is not None and self.hand_backend != backend:
            self._close_detector(g.hand_detector)
            g.hand_detector = None
            self.hand_backend = None
        if g.hand_detector is None:
            if backend == "rtmpose":
                try:
                    if not g.config.get("Model", {}).get("RTMPoseHand", {}).get("enable", True):
                        raise FileNotFoundError("Model.RTMPoseHand.enable is false")
                    print("Initializing RTMPose Hand")
                    g.hand_detector = initialize_rtmpose_hand()
                    self.hand_backend = "rtmpose"
                except (FileNotFoundError, RuntimeError, OSError) as exc:
                    if not g.config["Tracking"]["Hand"].get("fallback_to_mediapipe", True):
                        raise
                    print(f"RTMPose Hand unavailable, falling back to MediaPipe Hand: {exc}")
                    g.config["Tracking"]["Hand"]["backend"] = "mediapipe"
                    backend = "mediapipe"
            if backend == "mediapipe" and g.hand_detector is None:
                print("Initializing MediaPipe Hand")
                g.hand_detector = initialize_hand()
                self.hand_backend = "mediapipe"
        if g.hand_feature_model is None or g.hand_regression_model is None:
            g.hand_feature_model, g.hand_regression_model = initialize_hand_depth()

    def _ensure_pose(self):
        if not self._python_pose_needed():
            self._close_detector(g.pose_detector)
            g.pose_detector = None
            return
        if g.pose_detector is None:
            print("Initializing Pose")
            g.pose_detector = initialize_pose()

    def _python_pose_needed(self):
        pose_cfg = g.config["Tracking"]["Pose"]
        return pose_cfg.get("enable", False) and pose_cfg.get("backend", "maxine") != "maxine"

    def restart_smoothing(self):
        print("restart smoothing")
        if self.smoothing_thread:
            self.smoothing_thread.join()
        if g.config["Smoothing"]["enable"]:
            self.smoothing_thread = threading.Thread(target=apply_smoothing, daemon=True)
            self.smoothing_thread.start()

    def process_frames(self, image_rgb):
        timestamp_ms = int((cv2.getTickCount() - g.start_time) * 1000 / cv2.getTickFrequency())
        resized_frames = {}

        def frame_for(target_size):
            if target_size not in resized_frames:
                resized_frames[target_size] = self._resize_frame(image_rgb, target_size)
            return resized_frames[target_size]

        maxine_size = self._maxine_target_size(image_rgb.shape)
        self._ensure_maxine(maxine_size)
        if g.maxine_bridge is not None:
            maxine_image = frame_for(maxine_size)
            with perf_timer("maxine"):
                result = g.maxine_bridge.process_rgb(maxine_image)
            apply_maxine_result(result, maxine_image.shape)
            if (
                g.config["Tracking"]["Tongue"]["enable"]
                and g.config["Tracking"]["Tongue"].get("backend", "python_maxine_landmarks") in {"python_maxine_landmarks", "maxine"}
            ):
                self._ensure_tongue()
                with perf_timer("tongue"):
                    apply_tongue_from_maxine(maxine_image, g.tongue_model)

        self._ensure_face()
        if g.face_detector is not None and (
            (g.config["Tracking"]["Head"]["enable"] and g.config["Tracking"]["Head"].get("backend", "maxine") == "mediapipe")
            or (g.config["Tracking"]["Face"]["enable"] and g.config["Tracking"]["Face"].get("backend", "maxine") == "mediapipe")
            or (g.config["Tracking"]["Tongue"]["enable"] and g.config["Tracking"]["Tongue"].get("backend", "mediapipe") == "mediapipe")
        ):
            python_image = frame_for(self._python_tracker_target_size(image_rgb.shape))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=python_image)
            with perf_timer("mediapipe_face_enqueue"):
                g.face_detector.detect_async(mp_image, timestamp_ms=timestamp_ms)

        self._ensure_pose()
        if self._python_pose_needed() and g.pose_detector is not None:
            with perf_timer("pose_enqueue"):
                g.pose_detector.detect_async(frame_for(self._python_tracker_target_size(image_rgb.shape)))

        self._ensure_hand()
        if g.config["Tracking"]["Hand"]["enable"]:
            with perf_timer("hand_enqueue"):
                g.hand_detector.detect_async(frame_for(self._python_tracker_target_size(image_rgb.shape)))

    def stop(self):
        self.is_running = False
        g.stop_event.set()
        if self.smoothing_thread:
            self.smoothing_thread.join()
        self.data_thread.join()
        self._close_detector(g.hand_detector)
        self._close_detector(g.pose_detector)
        self._close_detector(g.face_detector)
        self._close_detector(g.maxine_bridge)
        g.hand_detector = None
        g.pose_detector = None
        g.face_detector = None
        g.maxine_bridge = None
        self.maxine_input_size = None
        self.face_tongue_enabled = None
        self.face_output_mode = None
        self.hand_backend = None
        g.stop_event.clear()
