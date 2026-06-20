import threading
import cv2
import mediapipe as mp
from tracker.face.tongue import initialize_tongue_model
from tracker.face.face import initialize_face
from tracker.hand.hand import initialize_hand,hand_pred_handling,initialize_hand_depth
from tracker.pose.pose import initialize_pose, pose_pred_handling
from tracker.maxine.maxine_adapter import apply_maxine_result, initialize_maxine_bridge
from utils.sender import data_send_thread
from utils.smoothing import apply_smoothing
import utils.globals as g

class Tracker:
    def __init__(self):
        self.is_running = True
        self.image = None
        self.face_tongue_enabled = None
        self.face_output_mode = None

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

    def _ensure_maxine(self):
        if not (self._maxine_face_needed() or self._maxine_body_needed()):
            self._close_detector(g.maxine_bridge)
            g.maxine_bridge = None
            return
        if g.maxine_bridge is None:
            print("Initializing NVIDIA Maxine")
            g.maxine_bridge = initialize_maxine_bridge()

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
            return
        if g.hand_detector is None:
            print("Initializing MediaPipe Hand")
            g.hand_detector = initialize_hand()
        if g.hand_feature_model is None or g.hand_regression_model is None:
            g.hand_feature_model, g.hand_regression_model = initialize_hand_depth()

    def _ensure_pose(self):
        if g.config["Tracking"]["Pose"].get("backend", "maxine") == "maxine":
            self._close_detector(g.pose_detector)
            g.pose_detector = None
            return
        if g.config["Tracking"]["Pose"]["enable"] and g.pose_detector is None:
            print("Initializing Pose")
            g.pose_detector = initialize_pose()

    def restart_smoothing(self):
        print("restart smoothing")
        if self.smoothing_thread:
            self.smoothing_thread.join()
        if g.config["Smoothing"]["enable"]:
            self.smoothing_thread = threading.Thread(target=apply_smoothing, daemon=True)
            self.smoothing_thread.start()

    def process_frames(self, image_rgb):
        timestamp_ms = int((cv2.getTickCount() - g.start_time) * 1000 / cv2.getTickFrequency())
        self._ensure_maxine()
        if g.maxine_bridge is not None:
            result = g.maxine_bridge.process_rgb(image_rgb)
            apply_maxine_result(result, image_rgb.shape)

        self._ensure_face()
        if g.face_detector is not None and (
            (g.config["Tracking"]["Head"]["enable"] and g.config["Tracking"]["Head"].get("backend", "maxine") == "mediapipe")
            or (g.config["Tracking"]["Face"]["enable"] and g.config["Tracking"]["Face"].get("backend", "maxine") == "mediapipe")
            or (g.config["Tracking"]["Tongue"]["enable"] and g.config["Tracking"]["Tongue"].get("backend", "mediapipe") == "mediapipe")
        ):
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            g.face_detector.detect_async(mp_image, timestamp_ms=timestamp_ms)

        self._ensure_pose()
        if g.config["Tracking"]["Pose"]["enable"]:
            g.pose_detector.detect_async(image_rgb)

        self._ensure_hand()
        if g.config["Tracking"]["Hand"]["enable"]:
            g.hand_detector.detect_async(image_rgb)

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
        self.face_tongue_enabled = None
        self.face_output_mode = None
        g.stop_event.clear()
