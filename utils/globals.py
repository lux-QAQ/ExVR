from threading import Event, RLock
from utils.config import setup_config, save_config
from utils.data import setup_data, save_data
from utils.hotkeys import setup_hotkeys,apply_hotkeys
from utils.smoothing import setup_smoothing
from utils.hand_sender import setup_controller
from tracker.controller.controller import setup_gestures
import cv2
from copy import deepcopy

config=setup_config()
data,default_data = setup_data()
latest_data = [0.0] * (64 + 6 + 12 + 10 + 12 + 10 + 3 + 2)
current_fps = 30
stop_event = Event()
data_lock = RLock()
perf_lock = RLock()
perf_stats = {}
face_version = 0
sent_face_version = 0
controller=setup_controller()
hotkey_config = setup_hotkeys()
smoothing_config = setup_smoothing()
gesture_config = setup_gestures()
face_landmarks=None
hand_landmarks=None
handedness=None
pose_landmarks=None
maxine_bridge=None
maxine_face_result=None
maxine_body_result=None
maxine_face_landmarks=None
maxine_body_image_shape=None
maxine_body_trackers={}

tongue_model=None
face_detector=None
hand_detector=None
hand_feature_model=None
hand_regression_model=None
pose_detector=None
start_time=cv2.getTickCount()

def update_configs():
    global config, data,default_data,latest_data,head_pos,controller,hotkey_config,smoothing_config,gesture_config,maxine_face_result,maxine_body_result,maxine_face_landmarks,maxine_body_image_shape,maxine_body_trackers,perf_stats
    config = setup_config()
    data,default_data=setup_data()
    latest_data = [0.0] * (64 + 6 + 12 + 10 + 12 + 10 + 3 + 2)
    maxine_face_result = None
    maxine_body_result = None
    maxine_face_landmarks = None
    maxine_body_image_shape = None
    maxine_body_trackers = {}
    perf_stats = {}
    controller=setup_controller()
    hotkey_config=setup_hotkeys()
    smoothing_config=setup_smoothing()
    gesture_config=setup_gestures()
    apply_hotkeys()

def save_configs():
    global config, data, default_data
    save_config(config)
    for idx,d in enumerate(data["BlendShapes"]):
        default_data["BlendShapes"][idx]["s"]=d["s"]
    save_data(default_data)
