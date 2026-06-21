from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QLineEdit,
    QComboBox,
    QHBoxLayout,
    QFrame,
    QCheckBox,
    QSlider,
    QMessageBox,
    QDialog,
    QScrollArea,
    QGridLayout,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QProgressBar,
    QAbstractItemView,
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap, QDoubleValidator
import winreg, shutil
import cv2
import utils.tracking
from utils.actions import *
import utils.globals as g
from utils.data import setup_data,save_data
from utils.hotkeys import stop_hotkeys, apply_hotkeys
from tracker.face.face import compose_expression_preview, draw_face_landmarks
from tracker.face.expression_mesh_preview import close_expression_renderer
from tracker.face.tongue import draw_tongue_position
from tracker.hand.hand import draw_hand_landmarks
from tracker.pose.pose import draw_pose_landmarks

from ctypes import windll
from cv2_enumerate_cameras import enumerate_cameras
from tracker.controller.controller import *
from utils.perf import perf_timer, snapshot_perf
from utils.downloader import ModelDownloader
import numpy as np
import warnings
warnings.filterwarnings("ignore")

RESOLUTION_OPTIONS = [
    (160, 90),
    (160, 120),
    (320, 180),
    (320, 240),
    (640, 360),
    (640, 480),
    (800, 450),
    (800, 600),
    (1280, 720),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
]


class VideoCaptureThread(QThread):
    frame_ready = pyqtSignal(QImage)

    def __init__(self, source,width=640, height=480, fps=60):
        super().__init__()
        self.source = source
        self.video_capture = None
        self.is_running = True
        self.show_image = False
        self.tracker = utils.tracking.Tracker()
        self.width, self.height = width, height
        self.fps = fps

    def run(self):
        self.video_capture = cv2.VideoCapture(self.source, cv2.CAP_ANY)
        self.video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.video_capture.set(cv2.CAP_PROP_FPS, self.fps)
        print(self.video_capture.get(cv2.CAP_PROP_FRAME_WIDTH), self.video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT),self.video_capture.get(cv2.CAP_PROP_FPS))
        g.current_fps =self.video_capture.get(cv2.CAP_PROP_FPS);
        self.video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        while self.is_running:
            with perf_timer("camera_read"):
                ret, frame = self.video_capture.read()
            if ret:
                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if g.config["Setting"]["flip_x"]:
                    rgb_image = cv2.flip(rgb_image, 1)
                if g.config["Setting"]["flip_y"]:
                    rgb_image = cv2.flip(rgb_image, 0)

                with perf_timer("tracking_total"):
                    self.tracker.process_frames(rgb_image)
                if self.show_image:
                    if g.config["Tracking"]["Head"]["enable"] or g.config["Tracking"]["Face"]["enable"]:
                        rgb_image = draw_face_landmarks(rgb_image)
                    if g.config["Tracking"]["Tongue"]["enable"]:
                        rgb_image = draw_tongue_position(rgb_image)
                    if g.config["Tracking"]["Pose"]["enable"] or g.config["Tracking"].get("Body", {}).get("enable", False):
                        rgb_image = draw_pose_landmarks(rgb_image)
                    if g.config["Tracking"]["Hand"]["enable"]:
                        rgb_image = draw_hand_landmarks(rgb_image)
                    rgb_image = compose_expression_preview(rgb_image)
                    h, w, ch = rgb_image.shape
                    bytes_per_line = ch * w
                    convert_to_Qt_format = QImage(
                        rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888
                    )
                    self.frame_ready.emit(convert_to_Qt_format.copy())
        self.cleanup()

    def stop(self):
        self.is_running = False
        self.tracker.stop()

    def cleanup(self):
        close_expression_renderer()
        if self.video_capture:
            self.video_capture.release()
            cv2.destroyAllWindows()


class ModelDownloadThread(QThread):
    progress_update = pyqtSignal(str, str, int, int, str)
    completed = pyqtSignal(str, bool, str)

    def __init__(self, group_id, parent=None):
        super().__init__(parent)
        self.group_id = group_id

    def run(self):
        try:
            downloader = ModelDownloader(use_system_proxy=True)

            def progress(group_id, file_id, downloaded, total, state):
                self.progress_update.emit(group_id, file_id, downloaded, total, state)

            status = downloader.download_group(self.group_id, progress=progress)
            if status.is_ready:
                self.completed.emit(self.group_id, True, "Download complete")
            else:
                self.completed.emit(self.group_id, False, f"Download finished but model state is {status.state}")
        except Exception as exc:
            self.completed.emit(self.group_id, False, str(exc))


class VideoWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        screen = QApplication.screens()[0]
        screen_size = screen.size()
        self.width = int(screen_size.width() * 0.3)
        self.height = int(screen_size.height() * 0.65)
        self.half_height = int(self.height / 2)

        # self.setAttribute(Qt.WA_TranslucentBackground)
        # self.setAttribute(Qt.WA_NoSystemBackground, False)
        # self.setAttribute(Qt.WA_PaintOnScreen)
        version=g.config["Version"]
        self.setWindowTitle(
            f"ExVR {version} - Experience Virtual Reality"
        )
        # self.setFixedSize(width, height)
        self.resize(self.width, self.height)

        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        self.image_label = QLabel(self)
        layout.addWidget(self.image_label)
        self.setMinimumSize(600, 800)
        self.image_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        top_right_layout = QHBoxLayout()
        top_right_layout.addStretch()
        self.steamvr_status_label = QLabel(self)
        top_right_layout.addWidget(self.steamvr_status_label)
        layout.insertLayout(0, top_right_layout)


        flip_layout = QHBoxLayout()  # Create a QHBoxLayout for new reset buttons
        self.flip_x_checkbox = QCheckBox("Flip X", self)
        self.flip_x_checkbox.clicked.connect(self.flip_x)
        self.flip_x_checkbox.setChecked(g.config["Setting"]["flip_x"])
        flip_layout.addWidget(self.flip_x_checkbox)

        self.flip_y_checkbox = QCheckBox("Flip Y", self)
        self.flip_y_checkbox.clicked.connect(self.flip_y)
        self.flip_y_checkbox.setChecked(g.config["Setting"]["flip_y"])
        flip_layout.addWidget(self.flip_y_checkbox)
        layout.addLayout(flip_layout)

        self.ip_camera_url_input = QLineEdit(self)
        self.ip_camera_url_input.setPlaceholderText("Enter IP camera URL")
        self.ip_camera_url_input.textChanged.connect(self.update_camera_ip)
        # use .get() to avoid KeyError with old config
        self.ip_camera_url_input.setText(g.config["Setting"].get("camera_ip", ""))
        layout.addWidget(self.ip_camera_url_input)

        camera_layout = QHBoxLayout()
        self.camera_selection = QComboBox(self)
        self.populate_camera_list()
        camera_layout.addWidget(self.camera_selection)
        self.camera_resolution_selection = QComboBox(self)
        self.populate_resolution_list()
        self.camera_resolution_selection.currentIndexChanged.connect(self.update_camera_resolution)
        camera_layout.addWidget(self.camera_resolution_selection)
        self.camera_fps_selection = QComboBox(self)
        self.populate_fps_list()
        self.camera_fps_selection.currentIndexChanged.connect(self.update_camera_fps)
        camera_layout.addWidget(self.camera_fps_selection)
        layout.addLayout(camera_layout)

        input_layout = QHBoxLayout()
        input_layout.addWidget(QLabel("Maxine Input", self))
        self.maxine_resolution_selection = QComboBox(self)
        self.populate_resolution_combo(
            self.maxine_resolution_selection,
            (
                g.config["Model"]["Maxine"].get("camera_width", 640),
                g.config["Model"]["Maxine"].get("camera_height", 480),
            ),
        )
        self.maxine_resolution_selection.currentIndexChanged.connect(self.update_maxine_resolution)
        input_layout.addWidget(self.maxine_resolution_selection)
        self.maxine_preserve_aspect_checkbox = QCheckBox("Keep AR", self)
        self.maxine_preserve_aspect_checkbox.clicked.connect(
            lambda value: self.set_config_bool(("Model", "Maxine", "preserve_aspect"), value)
        )
        input_layout.addWidget(self.maxine_preserve_aspect_checkbox)
        input_layout.addWidget(QLabel("Hand/Tongue Input", self))
        self.hand_input_resolution_selection = QComboBox(self)
        self.populate_resolution_combo(
            self.hand_input_resolution_selection,
            (
                g.config["Tracking"]["Hand"].get("input_width", 640),
                g.config["Tracking"]["Hand"].get("input_height", 480),
            ),
        )
        self.hand_input_resolution_selection.currentIndexChanged.connect(self.update_hand_input_resolution)
        input_layout.addWidget(self.hand_input_resolution_selection)
        self.hand_preserve_aspect_checkbox = QCheckBox("Keep AR", self)
        self.hand_preserve_aspect_checkbox.clicked.connect(
            lambda value: self.set_config_bool(("Tracking", "Hand", "preserve_aspect"), value)
        )
        input_layout.addWidget(self.hand_preserve_aspect_checkbox)
        layout.addLayout(input_layout)

        self.priority_selection = QComboBox(self)
        self.priority_selection.addItems(["IDLE_PRIORITY_CLASS", "BELOW_NORMAL_PRIORITY_CLASS", "NORMAL_PRIORITY_CLASS", "ABOVE_NORMAL_PRIORITY_CLASS", "HIGH_PRIORITY_CLASS", "REALTIME_PRIORITY_CLASS"])
        self.priority_selection.currentIndexChanged.connect(self.set_process_priority)
        layout.addWidget(self.priority_selection)
        self.priority_selection.setCurrentIndex(self.priority_selection.findText(g.config["Setting"]["priority"]))

        self.install_state, steamvr_driver_path, vrcfacetracking_path, check_steamvr_path = self.install_checking()
        if check_steamvr_path is not None:
            self.steamvr_status_label.setText("SteamVR Installed")
            self.steamvr_status_label.setStyleSheet("color: green; font-weight: bold;")
        else:
            self.steamvr_status_label.setText("SteamVR Not Installed")
            self.steamvr_status_label.setStyleSheet("color: red; font-weight: bold;")
        if self.install_state:
            self.install_button = QPushButton("Uninstall Drivers", self)
            self.install_button.setStyleSheet("")
        else:
            self.install_button = QPushButton("Install Drivers", self)
            self.install_button.setStyleSheet(
                "QPushButton { background-color: blue; color: white; }"
            )
        self.install_button.clicked.connect(self.install_function)
        layout.addWidget(self.install_button)

        self.toggle_button = QPushButton("Start Tracking", self)
        self.toggle_button.setStyleSheet(
            "QPushButton { background-color: green; color: white; }"
        )
        self.toggle_button.clicked.connect(self.toggle_camera)
        layout.addWidget(self.toggle_button)

        self.show_frame_button = QPushButton("Show Frame", self)
        self.show_frame_button.clicked.connect(self.toggle_video_display)
        layout.addWidget(self.show_frame_button)

        only_ingame_layout = QHBoxLayout()
        self.only_ingame_checkbox = QCheckBox("Only Ingame", self)
        self.only_ingame_checkbox.clicked.connect(lambda: self.toggle_only_in_game(self.only_ingame_checkbox.isChecked()))
        self.only_ingame_checkbox.setChecked(g.config["Setting"]["only_ingame"])
        self.only_ingame_checkbox.setToolTip("Currently this only applies to hotkeys and mouse input and not head movement")
        self.only_ingame_game_input = QLineEdit(self)
        self.only_ingame_game_input.setPlaceholderText("window title / process name / VRChat, VRChat.exe, javaw.exe")
        self.only_ingame_game_input.textChanged.connect(self.update_mouse_only_in_game_name)
        self.only_ingame_game_input.setText(g.config["Setting"]["only_ingame_game"])
        only_ingame_layout.addWidget(self.only_ingame_checkbox)
        only_ingame_layout.addWidget(self.only_ingame_game_input)
        layout.addLayout(only_ingame_layout)

        separator_0 = QFrame(self)
        separator_0.setFrameShape(
            QFrame.HLine
        )  # Set the frame to be a horizontal line
        separator_0.setFrameShadow(QFrame.Sunken)  # Give it a sunken shadow effect
        layout.addWidget(separator_0)

        reset_layout = QHBoxLayout()  # Create a QHBoxLayout for new reset buttons
        self.reset_head = QPushButton("Reset Head", self)
        self.reset_head.clicked.connect(reset_head)
        reset_layout.addWidget(self.reset_head)
        self.reset_eyes = QPushButton("Reset Eyes", self)
        self.reset_eyes.clicked.connect(reset_eye)
        reset_layout.addWidget(self.reset_eyes)
        self.reset_l_hand = QPushButton("Reset LHand", self)
        self.reset_l_hand.clicked.connect(lambda: reset_hand(True))
        reset_layout.addWidget(self.reset_l_hand)
        self.reset_r_hand = QPushButton("Reset RHand", self)
        self.reset_r_hand.clicked.connect(lambda: reset_hand(False))
        reset_layout.addWidget(self.reset_r_hand)
        layout.addLayout(reset_layout)

        checkbox_layout = QHBoxLayout()
        self.checkbox1 = QCheckBox("Head", self)
        self.checkbox1.clicked.connect(
            lambda: self.set_tracking_config("Head", self.checkbox1.isChecked())
        )
        checkbox_layout.addWidget(self.checkbox1)
        self.checkbox2 = QCheckBox("Face", self)
        self.checkbox2.clicked.connect(
            lambda: self.set_tracking_config("Face", self.checkbox2.isChecked())
        )
        checkbox_layout.addWidget(self.checkbox2)
        self.checkbox3 = QCheckBox("Tongue", self)
        self.checkbox3.clicked.connect(
            lambda: self.set_tracking_config("Tongue", self.checkbox3.isChecked())
        )
        checkbox_layout.addWidget(self.checkbox3)
        self.checkbox4 = QCheckBox("Hand", self)
        self.checkbox4.clicked.connect(
            lambda: self.set_tracking_config("Hand", self.checkbox4.isChecked())
        )
        checkbox_layout.addWidget(self.checkbox4)
        self.checkbox5 = QCheckBox("Pose", self)
        self.checkbox5.clicked.connect(
            lambda: self.set_tracking_config("Pose", self.checkbox5.isChecked())
        )
        checkbox_layout.addWidget(self.checkbox5)
        self.body_checkbox = QCheckBox("Body", self)
        self.body_checkbox.clicked.connect(
            lambda: self.set_tracking_config("Body", self.body_checkbox.isChecked())
        )
        checkbox_layout.addWidget(self.body_checkbox)
        layout.addLayout(checkbox_layout)

        checkbox_layout_1 = QHBoxLayout()
        self.checkbox6 = QCheckBox("Hand Down", self)
        self.checkbox6.clicked.connect(
            lambda: self.toggle_hand_down(self.checkbox6.isChecked())
        )
        checkbox_layout_1.addWidget(self.checkbox6)
        self.checkbox7 = QCheckBox("Finger Action", self)
        self.checkbox7.clicked.connect(
            lambda: self.toggle_finger_action(self.checkbox7.isChecked())
        )
        checkbox_layout_1.addWidget(self.checkbox7)
        self.body_shoulders_checkbox = QCheckBox("Shoulders", self)
        self.body_shoulders_checkbox.clicked.connect(
            lambda value: self.set_config_bool(("Tracking", "Body", "send_shoulders"), value)
        )
        checkbox_layout_1.addWidget(self.body_shoulders_checkbox)
        self.body_elbows_checkbox = QCheckBox("Elbows", self)
        self.body_elbows_checkbox.clicked.connect(
            lambda value: self.set_config_bool(("Tracking", "Body", "send_elbows"), value)
        )
        checkbox_layout_1.addWidget(self.body_elbows_checkbox)
        self.maxine_wrist_checkbox = QCheckBox("Maxine Wrist", self)
        self.maxine_wrist_checkbox.clicked.connect(
            lambda value: self.set_config_bool(("Tracking", "Hand", "use_maxine_wrist_position"), value)
        )
        checkbox_layout_1.addWidget(self.maxine_wrist_checkbox)
        layout.addLayout(checkbox_layout_1)

        backend_layout = QHBoxLayout()
        backend_layout.addWidget(QLabel("Face", self))
        self.face_backend_selection = QComboBox(self)
        self.face_backend_selection.addItems(["maxine", "mediapipe"])
        self.face_backend_selection.currentTextChanged.connect(lambda value: self.set_backend("Face", value))
        backend_layout.addWidget(self.face_backend_selection)
        backend_layout.addWidget(QLabel("Head", self))
        self.head_backend_selection = QComboBox(self)
        self.head_backend_selection.addItems(["maxine", "mediapipe"])
        self.head_backend_selection.currentTextChanged.connect(lambda value: self.set_backend("Head", value))
        backend_layout.addWidget(self.head_backend_selection)
        backend_layout.addWidget(QLabel("Pose", self))
        self.pose_backend_selection = QComboBox(self)
        self.pose_backend_selection.addItems(["maxine", "onnx"])
        self.pose_backend_selection.currentTextChanged.connect(lambda value: self.set_backend("Pose", value))
        backend_layout.addWidget(self.pose_backend_selection)
        backend_layout.addWidget(QLabel("Hand", self))
        self.hand_backend_selection = QComboBox(self)
        self.hand_backend_selection.addItems(["mediapipe", "rtmpose"])
        self.hand_backend_selection.currentTextChanged.connect(lambda value: self.set_backend("Hand", value))
        backend_layout.addWidget(self.hand_backend_selection)
        backend_layout.addWidget(QLabel("Tongue", self))
        self.tongue_backend_selection = QComboBox(self)
        self.tongue_backend_selection.addItems(["python_maxine_landmarks", "mediapipe"])
        self.tongue_backend_selection.currentTextChanged.connect(lambda value: self.set_backend("Tongue", value))
        backend_layout.addWidget(self.tongue_backend_selection)
        self.maxine_temporal_checkbox = QCheckBox("Maxine Temporal", self)
        self.maxine_temporal_checkbox.clicked.connect(
            lambda value: self.set_config_bool(("Model", "Maxine", "temporal"), value)
        )
        backend_layout.addWidget(self.maxine_temporal_checkbox)
        self.maxine_cuda_graph_checkbox = QCheckBox("CUDA Graph", self)
        self.maxine_cuda_graph_checkbox.clicked.connect(
            lambda value: self.set_config_bool(("Model", "Maxine", "use_cuda_graph"), value)
        )
        backend_layout.addWidget(self.maxine_cuda_graph_checkbox)
        layout.addLayout(backend_layout)

        slider_layout = QHBoxLayout()
        self.slider1 = QSlider(Qt.Horizontal)
        self.slider2 = QSlider(Qt.Horizontal)
        self.slider3 = QSlider(Qt.Horizontal)
        self.slider1.setRange(1, 200)
        self.slider2.setRange(1, 200)
        self.slider3.setRange(1, 100)
        self.slider1.setSingleStep(1)
        self.slider2.setSingleStep(1)
        self.slider3.setSingleStep(1)
        self.label1 = QLabel(f"x {g.config['Tracking']['Hand']['x_scalar']:.2f}")
        self.label2 = QLabel(f"y {g.config['Tracking']['Hand']['y_scalar']:.2f}")
        self.label3 = QLabel(f"z {g.config['Tracking']['Hand']['z_scalar']:.2f}")
        self.slider1.valueChanged.connect(lambda value: self.set_scalar(value, "x"))
        self.slider2.valueChanged.connect(lambda value: self.set_scalar(value, "y"))
        self.slider3.valueChanged.connect(lambda value: self.set_scalar(value, "z"))
        slider_layout.addWidget(self.label1)
        slider_layout.addWidget(self.slider1)
        slider_layout.addWidget(self.label2)
        slider_layout.addWidget(self.slider2)
        slider_layout.addWidget(self.label3)
        slider_layout.addWidget(self.slider3)
        layout.addLayout(slider_layout)

        separator_1 = QFrame(self)
        separator_1.setFrameShape(
            QFrame.HLine
        )  # Set the frame to be a horizontal line
        separator_1.setFrameShadow(QFrame.Sunken)  # Give it a sunken shadow effect
        layout.addWidget(separator_1)

        # label_layout = QHBoxLayout()
        # self.left_label = self.create_label("Left Controller", "red")
        # self.right_label = self.create_label("Right Controller", "red")
        # label_layout.addWidget(self.left_label)
        # label_layout.addWidget(self.right_label)
        # layout.addLayout(label_layout)

        controller_checkbox_layout = QHBoxLayout()
        self.controller_checkbox1 = QCheckBox("Left Controller", self)
        self.controller_checkbox1.clicked.connect(
            lambda: self.set_tracking_config("LeftController", self.controller_checkbox1.isChecked())
        )
        self.controller_checkbox2 = QCheckBox("Right Controller", self)
        self.controller_checkbox2.clicked.connect(
            lambda: self.set_tracking_config("RightController", self.controller_checkbox2.isChecked())
        )
        controller_checkbox_layout.addWidget(self.controller_checkbox1)
        controller_checkbox_layout.addWidget(self.controller_checkbox2)
        layout.addLayout(controller_checkbox_layout)

        controller_slider_layout = QHBoxLayout()
        self.controller_slider_x = QSlider(Qt.Horizontal)
        self.controller_slider_y = QSlider(Qt.Horizontal)
        self.controller_slider_z = QSlider(Qt.Horizontal)
        self.controller_slider_l = QSlider(Qt.Horizontal)
        self.controller_slider_x.setRange(-50, 50)
        self.controller_slider_y.setRange(-50, 50)
        self.controller_slider_z.setRange(-50, 50)
        self.controller_slider_l.setRange(0, 100)
        self.controller_slider_x.setSingleStep(1)
        self.controller_slider_y.setSingleStep(1)
        self.controller_slider_z.setSingleStep(1)
        self.controller_slider_l.setSingleStep(1)
        self.controller_label_x = QLabel(f"x {g.config['Tracking']['LeftController']['base_x']:.2f}")
        self.controller_label_y = QLabel(f"y {g.config['Tracking']['LeftController']['base_y']:.2f}")
        self.controller_label_z = QLabel(f"z {g.config['Tracking']['LeftController']['base_z']:.2f}")
        self.controller_label_l = QLabel(f"l {g.config['Tracking']['LeftController']['length']:.2f}")
        self.controller_slider_x.valueChanged.connect(lambda value: self.set_scalar(value, "controller_x"))
        self.controller_slider_y.valueChanged.connect(lambda value: self.set_scalar(value, "controller_y"))
        self.controller_slider_z.valueChanged.connect(lambda value: self.set_scalar(value, "controller_z"))
        self.controller_slider_l.valueChanged.connect(lambda value: self.set_scalar(value, "controller_l"))
        controller_slider_layout.addWidget(self.controller_label_x)
        controller_slider_layout.addWidget(self.controller_slider_x)
        controller_slider_layout.addWidget(self.controller_label_y)
        controller_slider_layout.addWidget(self.controller_slider_y)
        controller_slider_layout.addWidget(self.controller_label_z)
        controller_slider_layout.addWidget(self.controller_slider_z)
        controller_slider_layout.addWidget(self.controller_label_l)
        controller_slider_layout.addWidget(self.controller_slider_l)
        layout.addLayout(controller_slider_layout)


        separator_2 = QFrame(self)
        separator_2.setFrameShape(
            QFrame.HLine
        )  # Set the frame to be a horizontal line
        separator_2.setFrameShadow(QFrame.Sunken)  # Give it a sunken shadow effect
        layout.addWidget(separator_2)
        mouse_layout = QHBoxLayout()
        self.mouse_checkbox = QCheckBox("Mouse", self)
        self.mouse_checkbox.clicked.connect(lambda: self.toggle_mouse(self.mouse_checkbox.isChecked()))
        self.mouse_checkbox.setChecked(g.config["Mouse"]["enable"])

        self.mouse_slider_x = QSlider(Qt.Horizontal)
        self.mouse_slider_y = QSlider(Qt.Horizontal)
        self.mouse_slider_dx = QSlider(Qt.Horizontal)
        self.mouse_slider_x.setRange(0, 360)
        self.mouse_slider_y.setRange(0, 360)
        self.mouse_slider_dx.setRange(0, 20)
        self.mouse_slider_x.setSingleStep(1)
        self.mouse_slider_y.setSingleStep(1)
        self.mouse_slider_dx.setSingleStep(1)
        self.mouse_label_x = QLabel(f"x {int(g.config['Mouse']['scalar_x']*100)}")
        self.mouse_label_y = QLabel(f"y {int(g.config['Mouse']['scalar_y']*100)}")
        self.mouse_label_dx = QLabel(f"dx {g.config['Mouse']['dx']:.2f}")
        self.mouse_slider_x.valueChanged.connect(lambda value: self.set_scalar(value, "mouse_x"))
        self.mouse_slider_y.valueChanged.connect(lambda value: self.set_scalar(value, "mouse_y"))
        self.mouse_slider_dx.valueChanged.connect(lambda value: self.set_scalar(value, "mouse_dx"))
        mouse_layout.addWidget(self.mouse_checkbox)
        mouse_layout.addWidget(self.mouse_label_x)
        mouse_layout.addWidget(self.mouse_slider_x)
        mouse_layout.addWidget(self.mouse_label_y)
        mouse_layout.addWidget(self.mouse_slider_y)
        mouse_layout.addWidget(self.mouse_label_dx)
        mouse_layout.addWidget(self.mouse_slider_dx)
        layout.addLayout(mouse_layout)

        separator_3 = QFrame(self)
        separator_3.setFrameShape(
            QFrame.HLine
        )  # Set the frame to be a horizontal line
        separator_3.setFrameShadow(QFrame.Sunken)  # Give it a sunken shadow effect
        layout.addWidget(separator_3)

        config_layout = QHBoxLayout()
        self.reset_hotkey_button = QPushButton("Reset Hotkey", self)
        self.reset_hotkey_button.clicked.connect(self.reset_hotkeys)
        config_layout.addWidget(self.reset_hotkey_button)
        self.stop_hotkey_button = QPushButton("Stop Hotkey", self)
        self.stop_hotkey_button.clicked.connect(stop_hotkeys)
        config_layout.addWidget(self.stop_hotkey_button)
        self.set_face_button = QPushButton("Set Face", self)
        self.set_face_button.clicked.connect(self.face_dialog)
        config_layout.addWidget(self.set_face_button)
        self.advanced_tracking_button = QPushButton("Tracking Settings", self)
        self.advanced_tracking_button.clicked.connect(self.tracking_settings_dialog)
        config_layout.addWidget(self.advanced_tracking_button)
        self.models_button = QPushButton("Models", self)
        self.models_button.clicked.connect(self.model_manager_dialog)
        config_layout.addWidget(self.models_button)
        self.perf_button = QPushButton("Perf", self)
        self.perf_button.clicked.connect(self.show_perf_stats)
        config_layout.addWidget(self.perf_button)
        self.update_config_button = QPushButton("Update Config", self)
        self.update_config_button.clicked.connect(lambda:(g.update_configs(),self.update_checkboxes(), self.update_sliders(), self.update_model_button_state()))
        config_layout.addWidget(self.update_config_button)
        self.save_config_button = QPushButton("Save Config", self)
        self.save_config_button.clicked.connect(g.save_configs)
        config_layout.addWidget(self.save_config_button)
        layout.addLayout(config_layout)

        self.update_checkboxes()
        self.update_sliders()
        self.update_model_button_state()

        self.video_thread = None
        self.controller_thread = None
        self.model_download_thread = None

    def save_data(self):
        data=deepcopy(g.default_data)
        for i, (key, edits) in enumerate(self.lineEdits.items()):
            idx=i+1
            v = float(edits[0].text())
            s = float(edits[1].text())
            w = float(edits[2].text())
            max_value = float(edits[3].text())
            e = self.checkBoxes[key].isChecked()
            data["BlendShapes"][idx]["v"] = v
            data["BlendShapes"][idx]["s"] = s
            data["BlendShapes"][idx]["w"] = w
            data["BlendShapes"][idx]["max"] = max_value
            data["BlendShapes"][idx]["e"] = e
        save_data(data)
        self.dialog.close()

    def face_dialog(self):
        self.dialog = QDialog(self)
        self.dialog.setWindowTitle("Face Setting")
        self.dialog.resize(self.width, self.height)  # Set a fixed size for the dialog

        layout = QVBoxLayout(self.dialog)

        # Create a scroll area
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)

        # Create a widget to hold the form layout
        form_widget = QWidget()
        form_layout = QGridLayout(form_widget)  # Use a grid layout for better alignment

        # Add header labels for the form
        form_layout.addWidget(QLabel("BlendShape"), 0, 0)
        form_layout.addWidget(QLabel("Value"), 0, 1)
        form_layout.addWidget(QLabel("Shifting"), 0, 2)
        form_layout.addWidget(QLabel("Weight"), 0, 3)
        form_layout.addWidget(QLabel("Max"), 0, 4)
        form_layout.addWidget(QLabel("Enabled"), 0, 5)

        # Store QLineEdit and QCheckBox references
        self.lineEdits = {}
        self.checkBoxes = {}

        # Create input fields for each blend shape
        double_validator = QDoubleValidator()
        blendshape_data,_=setup_data()
        for i, blendshape in enumerate(blendshape_data["BlendShapes"][1:], start=1):  # Start from row 1
            key = blendshape["k"]
            v_edit = QLineEdit(str(round(blendshape["v"],2)))
            v_edit.setValidator(double_validator)
            s_edit = QLineEdit(str(round(blendshape["s"],2)))
            s_edit.setValidator(double_validator)
            w_edit = QLineEdit(str(round(blendshape["w"],2)))
            w_edit.setValidator(double_validator)
            max_edit = QLineEdit(str(round(blendshape["max"],2)))
            max_edit.setValidator(double_validator)
            e_check = QCheckBox()
            e_check.setChecked(blendshape["e"])

            # Save references to the QLineEdit and QCheckBox
            self.lineEdits[key] = (v_edit, s_edit, w_edit, max_edit)
            self.checkBoxes[key] = e_check

            # Add widgets to the grid layout
            form_layout.addWidget(QLabel(key), i, 0)  # Blend shape key in column 0
            form_layout.addWidget(v_edit, i, 1)  # v_edit in column 1
            form_layout.addWidget(s_edit, i, 2)  # s_edit in column 2
            form_layout.addWidget(w_edit, i, 3)  # w_edit in column 3
            form_layout.addWidget(max_edit, i, 4)  # max_edit in column 4
            form_layout.addWidget(e_check, i, 5)  # e_check in column 5

        # Add the form layout to the scroll area
        scroll_area.setWidget(form_widget)
        layout.addWidget(scroll_area)  # Add the scroll area to the dialog layout

        # Add a Save Config button
        self.save_config_button = QPushButton("Save Config", self.dialog)
        self.save_config_button.clicked.connect(self.save_data)
        layout.addWidget(self.save_config_button)

        self.dialog.exec_()

    def tracking_settings_dialog(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Tracking Settings")
        dialog.resize(self.width, self.height)
        layout = QVBoxLayout(dialog)
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        form_widget = QWidget()
        form_layout = QGridLayout(form_widget)
        editors = []

        def add_row(row, label, path, kind):
            form_layout.addWidget(QLabel(label), row, 0)
            value = self.get_config_value(path)
            if kind == "bool":
                editor = QCheckBox()
                editor.setChecked(bool(value))
                form_layout.addWidget(editor, row, 1)
            else:
                editor = QLineEdit(str(value))
                if kind in {"float", "int"}:
                    editor.setValidator(QDoubleValidator())
                form_layout.addWidget(editor, row, 1)
            editors.append((path, editor, kind))

        rows = [
            ("ARSDK Root", ("Model", "Maxine", "arsdk_root"), "str"),
            ("Maxine Module Dir", ("Model", "Maxine", "module_dir"), "str"),
            ("Maxine SDK Library Dir", ("Model", "Maxine", "sdk_library_dir"), "str"),
            ("Maxine Model Dir", ("Model", "Maxine", "model_dir"), "str"),
            ("Face Temporal Filter", ("Model", "Maxine", "face_temporal_filter"), "int"),
            ("Face Pose Mode", ("Model", "Maxine", "face_pose_mode"), "int"),
            ("Enable Cheek Puff", ("Model", "Maxine", "enable_cheek_puff"), "bool"),
            ("Expression Mesh Preview", ("Model", "Maxine", "expression_mesh_preview"), "bool"),
            ("Expression Render Model", ("Model", "Maxine", "expression_render_model"), "str"),
            ("Expression Preview Size", ("Model", "Maxine", "expression_preview_size"), "int"),
            ("Body Confidence On", ("Model", "Maxine", "body_confidence_on"), "float"),
            ("Body Confidence Hold", ("Model", "Maxine", "body_confidence_hold"), "float"),
            ("Body Hold Frames", ("Model", "Maxine", "body_hold_frames"), "int"),
            ("Body Use CUDA Graph", ("Model", "Maxine", "use_cuda_graph"), "bool"),
            ("Body Temporal", ("Model", "Maxine", "temporal"), "bool"),
            ("Hand Detection Confidence", ("Model", "Hand", "min_hand_detection_confidence"), "float"),
            ("Hand Tracking Confidence", ("Model", "Hand", "min_tracking_confidence"), "float"),
            ("RTMPose-Hand Enable", ("Model", "RTMPoseHand", "enable"), "bool"),
            ("RTMPose-Hand Backend", ("Model", "RTMPoseHand", "backend"), "str"),
            ("RTMPose-Hand Model Path", ("Model", "RTMPoseHand", "model_path"), "str"),
            ("RTMPose-Hand Input Size", ("Model", "RTMPoseHand", "input_size"), "int"),
            ("RTMPose SimCC Split", ("Model", "RTMPoseHand", "simcc_split_ratio"), "float"),
            ("RTMPose Hand Score", ("Model", "RTMPoseHand", "hand_score_threshold"), "float"),
            ("RTMPose Keypoint Score", ("Model", "RTMPoseHand", "keypoint_threshold"), "float"),
            ("RTMPose Min Keypoints", ("Model", "RTMPoseHand", "min_valid_keypoints"), "int"),
            ("RTMPose ROI Min Confidence", ("Model", "RTMPoseHand", "roi_min_confidence"), "float"),
            ("RTMPose ROI Scale", ("Model", "RTMPoseHand", "roi_scale"), "float"),
            ("RTMPose Previous ROI Scale", ("Model", "RTMPoseHand", "previous_roi_scale"), "float"),
            ("RTMPose ROI Hold Frames", ("Model", "RTMPoseHand", "roi_hold_frames"), "int"),
            ("Performance Counters", ("Performance", "enable"), "bool"),
            ("Body Focal Length", ("Model", "Maxine", "body_focal_length"), "float"),
            ("Pinch On Threshold", ("Tracking", "Hand", "pinch_on_threshold"), "float"),
            ("Pinch Off Threshold", ("Tracking", "Hand", "pinch_off_threshold"), "float"),
            ("Pinch Smoothing Alpha", ("Tracking", "Hand", "pinch_smoothing_alpha"), "float"),
            ("Hand Depth Fusion", ("Tracking", "Hand", "depth_fusion", "enable"), "bool"),
            ("Hand Depth Legacy Weight", ("Tracking", "Hand", "depth_fusion", "legacy_weight"), "float"),
            ("Hand Depth Maxine Weight", ("Tracking", "Hand", "depth_fusion", "maxine_weight"), "float"),
            ("Hand Depth Body Weight", ("Tracking", "Hand", "depth_fusion", "anthropometric_weight"), "float"),
            ("Hand Depth Maxine Z Gain", ("Tracking", "Hand", "depth_fusion", "maxine_z_gain"), "float"),
            ("Hand Depth Temporal Alpha", ("Tracking", "Hand", "depth_fusion", "temporal_alpha"), "float"),
            ("Send VMT Hand Pose", ("Tracking", "Hand", "send_vmt_pose"), "bool"),
            ("Send VMT Hand Skeleton", ("Tracking", "Hand", "send_vmt_skeleton"), "bool"),
            ("Send VMT Hand Inputs", ("Tracking", "Hand", "send_vmt_inputs"), "bool"),
            ("VMT Left Index", ("Tracking", "Hand", "vmt_left_index"), "int"),
            ("VMT Right Index", ("Tracking", "Hand", "vmt_right_index"), "int"),
            ("VMT Left Mode", ("Tracking", "Hand", "vmt_left_mode"), "int"),
            ("VMT Right Mode", ("Tracking", "Hand", "vmt_right_mode"), "int"),
            ("VMT Target Serial", ("Tracking", "Hand", "vmt_target_serial"), "str"),
            ("Hand Side Use Maxine Wrist", ("Tracking", "Hand", "side_resolver_use_maxine_wrist"), "bool"),
            ("Hand Side Use Temporal", ("Tracking", "Hand", "side_resolver_use_temporal"), "bool"),
            ("Hand Side Resolver Margin", ("Tracking", "Hand", "side_resolver_margin"), "float"),
            ("Hand Side Maxine Distance", ("Tracking", "Hand", "side_resolver_maxine_max_distance"), "float"),
            ("Hand Side Temporal Distance", ("Tracking", "Hand", "side_resolver_temporal_max_distance"), "float"),
            ("Hand Position Change Threshold", ("Tracking", "Hand", "position_change_threshold"), "float"),
            ("Hand Rotation Change Threshold", ("Tracking", "Hand", "rotation_change_threshold"), "float"),
            ("Face Detection Confidence", ("Model", "Face", "min_face_detection_confidence"), "float"),
            ("Face Presence Confidence", ("Model", "Face", "min_face_presence_confidence"), "float"),
            ("Face Tracking Confidence", ("Model", "Face", "min_tracking_confidence"), "float"),
        ]
        for row, (label, path, kind) in enumerate(rows):
            add_row(row, label, path, kind)

        scroll_area.setWidget(form_widget)
        layout.addWidget(scroll_area)
        save_button = QPushButton("Apply", dialog)

        def apply_settings():
            for path, editor, kind in editors:
                if kind == "bool":
                    value = editor.isChecked()
                elif kind == "int":
                    value = int(float(editor.text()))
                elif kind == "float":
                    value = float(editor.text())
                else:
                    value = editor.text()
                self.set_config_value(path, value)
            close_expression_renderer()
            self.update_checkboxes()
            self.update_sliders()
            dialog.close()

        save_button.clicked.connect(apply_settings)
        layout.addWidget(save_button)
        dialog.exec_()

    def update_model_button_state(self):
        if not hasattr(self, "models_button"):
            return
        try:
            downloader = ModelDownloader(use_system_proxy=True)
            missing = downloader.any_required_missing(g.config)
        except Exception as exc:
            self.models_button.setText("Models (!)")
            self.models_button.setToolTip(str(exc))
            self.models_button.setStyleSheet("QPushButton { background-color: #d6a300; color: black; font-weight: bold; }")
            return
        if missing:
            self.models_button.setText("Models (Missing)")
            self.models_button.setToolTip("One or more required model files are missing.")
            self.models_button.setStyleSheet("QPushButton { background-color: #d6a300; color: black; font-weight: bold; }")
        else:
            self.models_button.setText("Models")
            self.models_button.setToolTip("All required model files are ready.")
            self.models_button.setStyleSheet("")

    def model_manager_dialog(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Model Manager")
        dialog.resize(max(self.width, 900), max(self.height, 600))
        layout = QVBoxLayout(dialog)

        table = QTableWidget(dialog)
        table.setColumnCount(5)
        table.setHorizontalHeaderLabels(["Model", "Expected", "State", "Files", "Path"])
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        layout.addWidget(table)

        progress_label = QLabel("Idle", dialog)
        progress_bar = QProgressBar(dialog)
        progress_bar.setRange(0, 100)
        progress_bar.setValue(0)
        layout.addWidget(progress_label)
        layout.addWidget(progress_bar)

        button_layout = QHBoxLayout()
        download_button = QPushButton("Download Selected", dialog)
        delete_button = QPushButton("Delete Selected", dialog)
        refresh_button = QPushButton("Refresh", dialog)
        close_button = QPushButton("Close", dialog)
        button_layout.addWidget(download_button)
        button_layout.addWidget(delete_button)
        button_layout.addWidget(refresh_button)
        button_layout.addWidget(close_button)
        layout.addLayout(button_layout)

        statuses = []

        def selected_group_id():
            row = table.currentRow()
            if row < 0 or row >= len(statuses):
                return None
            return statuses[row].group_id

        def refresh():
            nonlocal statuses
            try:
                downloader = ModelDownloader(use_system_proxy=True)
                statuses = downloader.all_statuses()
            except Exception as exc:
                self.display_message("Model Manager", str(exc))
                statuses = []
            table.setRowCount(len(statuses))
            for row, status in enumerate(statuses):
                group = downloader.manifest.group(status.group_id)
                expected = downloader.is_group_expected(group, g.config)
                files = []
                paths = []
                for file_status in status.files:
                    mark = "OK" if file_status.exists and file_status.valid else "Missing"
                    if file_status.exists and not file_status.valid:
                        mark = "Invalid"
                    required = "required" if file_status.required else "optional"
                    files.append(f"{file_status.name}: {mark} ({required})")
                    paths.append(str(file_status.path))
                table.setItem(row, 0, QTableWidgetItem(status.name))
                table.setItem(row, 1, QTableWidgetItem("Yes" if expected else "No"))
                table.setItem(row, 2, QTableWidgetItem(status.state))
                table.setItem(row, 3, QTableWidgetItem("\n".join(files)))
                table.setItem(row, 4, QTableWidgetItem("\n".join(paths)))
                table.resizeRowToContents(row)
            if statuses and table.currentRow() < 0:
                table.selectRow(0)
            self.update_model_button_state()

        def apply_group_config(group_id):
            downloader = ModelDownloader(use_system_proxy=True)
            if downloader.apply_group_to_config(g.config, group_id):
                g.save_configs()
                self.update_checkboxes()

        def clear_group_config(group_id):
            downloader = ModelDownloader(use_system_proxy=True)
            group = downloader.manifest.group(group_id)
            if not group.config_path:
                return
            target = g.config
            for key in group.config_path[:-1]:
                target = target.get(key, {})
            if isinstance(target, dict):
                target[group.config_path[-1]] = ""
                g.save_configs()

        def start_download():
            group_id = selected_group_id()
            if not group_id:
                self.display_message("Model Manager", "Select a model group first.")
                return
            if self.model_download_thread is not None and self.model_download_thread.isRunning():
                self.display_message("Model Manager", "A model download is already running.")
                return
            progress_bar.setRange(0, 100)
            progress_bar.setValue(0)
            progress_label.setText(f"Downloading {group_id}...")
            download_button.setEnabled(False)
            delete_button.setEnabled(False)
            self.model_download_thread = ModelDownloadThread(group_id, self)

            def on_progress(_group_id, file_id, downloaded, total, state):
                if total > 0:
                    progress_bar.setRange(0, 100)
                    progress_bar.setValue(min(100, int(downloaded * 100 / total)))
                    progress_label.setText(f"{file_id}: {state} {downloaded / 1024 / 1024:.1f}/{total / 1024 / 1024:.1f} MB")
                else:
                    progress_bar.setRange(0, 0)
                    progress_label.setText(f"{file_id}: {state} {downloaded / 1024 / 1024:.1f} MB")

            def on_completed(done_group_id, ok, message):
                progress_bar.setRange(0, 100)
                progress_bar.setValue(100 if ok else 0)
                progress_label.setText(message)
                download_button.setEnabled(True)
                delete_button.setEnabled(True)
                if ok:
                    apply_group_config(done_group_id)
                refresh()
                if not ok:
                    self.display_message("Model Download Failed", message)

            self.model_download_thread.progress_update.connect(on_progress)
            self.model_download_thread.completed.connect(on_completed)
            self.model_download_thread.start()

        def delete_selected():
            group_id = selected_group_id()
            if not group_id:
                self.display_message("Model Manager", "Select a model group first.")
                return
            answer = QMessageBox.question(
                dialog,
                "Delete Model",
                f"Delete downloaded files for {group_id}?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
            try:
                downloader = ModelDownloader(use_system_proxy=True)
                downloader.delete_group(group_id)
                clear_group_config(group_id)
                progress_label.setText(f"Deleted {group_id}")
                progress_bar.setValue(0)
                refresh()
            except Exception as exc:
                self.display_message("Model Delete Failed", str(exc))

        download_button.clicked.connect(start_download)
        delete_button.clicked.connect(delete_selected)
        refresh_button.clicked.connect(refresh)
        close_button.clicked.connect(dialog.close)
        refresh()
        dialog.exec_()

    def show_perf_stats(self):
        stats = snapshot_perf()
        if not stats:
            self.display_message("Performance", "No performance samples yet.")
            return
        lines = []
        for name, values in sorted(stats.items()):
            lines.append(
                f"{name}: avg {values['avg_ms']:.2f} ms, last {values['last_ms']:.2f} ms, max {values['max_ms']:.2f} ms, n={values['count']}"
            )
        self.display_message("Performance", "\n".join(lines))

    def get_config_value(self, path):
        target = g.config
        for key in path:
            target = target[key]
        return target

    def set_config_value(self, path, value):
        target = g.config
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    def set_config_bool(self, path, value):
        self.set_config_value(path, bool(value))

    def set_backend(self, key, value):
        if key in g.config["Tracking"]:
            g.config["Tracking"][key]["backend"] = value

    def select_combo_data(self, combo, value):
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def select_combo_text(self, combo, value):
        index = combo.findText(str(value))
        if index >= 0:
            combo.setCurrentIndex(index)

    def populate_resolution_combo(self, combo, current_resolution):
        for width, height in RESOLUTION_OPTIONS:
            gcd = np.gcd(width, height)
            aspect_ratio = f"{width // gcd}:{height // gcd}"
            combo.addItem(f"{width} x {height} ({aspect_ratio})", (width, height))
        self.select_combo_data(combo, tuple(current_resolution))

    def update_maxine_resolution(self):
        current_resolution = self.maxine_resolution_selection.currentData()
        if current_resolution:
            width, height = current_resolution
            g.config["Model"]["Maxine"]["camera_width"] = width
            g.config["Model"]["Maxine"]["camera_height"] = height
            print(f"Maxine input updated to: {width} x {height}")

    def update_hand_input_resolution(self):
        current_resolution = self.hand_input_resolution_selection.currentData()
        if current_resolution:
            width, height = current_resolution
            g.config["Tracking"]["Hand"]["input_width"] = width
            g.config["Tracking"]["Hand"]["input_height"] = height
            print(f"Hand/Tongue input updated to: {width} x {height}")

    def flip_x(self, value):
        g.config["Setting"]["flip_x"] = value

    def flip_y(self, value):
        g.config["Setting"]["flip_y"] = value

    def set_hand_front(self, value):
        g.config["Tracking"]["Hand"]["only_front"] = value

    def set_face_block(self, value):
        g.config["Tracking"]["Face"]["block"] = value

    def update_checkboxes(self):
        self.flip_x_checkbox.setChecked(g.config["Setting"]["flip_x"])
        self.flip_y_checkbox.setChecked(g.config["Setting"]["flip_y"])
        self.checkbox1.setChecked(g.config["Tracking"]["Head"]["enable"])
        self.checkbox2.setChecked(g.config["Tracking"]["Face"]["enable"])
        self.checkbox3.setChecked(g.config["Tracking"]["Tongue"]["enable"])
        self.checkbox4.setChecked(g.config["Tracking"]["Hand"]["enable"])
        self.checkbox5.setChecked(g.config["Tracking"]["Pose"]["enable"])
        self.body_checkbox.setChecked(g.config["Tracking"].get("Body", {}).get("enable", False))
        self.checkbox6.setChecked(g.config["Tracking"]["Hand"]["enable_hand_down"])
        self.checkbox7.setChecked(g.config["Tracking"]["Hand"]["enable_finger_action"])
        self.body_shoulders_checkbox.setChecked(g.config["Tracking"].get("Body", {}).get("send_shoulders", True))
        self.body_elbows_checkbox.setChecked(g.config["Tracking"].get("Body", {}).get("send_elbows", True))
        self.maxine_wrist_checkbox.setChecked(g.config["Tracking"]["Hand"].get("use_maxine_wrist_position", True))
        self.controller_checkbox1.setChecked(g.config["Tracking"]["LeftController"]["enable"])
        self.controller_checkbox2.setChecked(g.config["Tracking"]["RightController"]["enable"])
        self.mouse_checkbox.setChecked(g.config["Mouse"]["enable"])
        self.maxine_preserve_aspect_checkbox.setChecked(g.config["Model"]["Maxine"].get("preserve_aspect", True))
        self.hand_preserve_aspect_checkbox.setChecked(g.config["Tracking"]["Hand"].get("preserve_aspect", True))
        self.maxine_temporal_checkbox.setChecked(g.config["Model"]["Maxine"].get("temporal", True))
        self.maxine_cuda_graph_checkbox.setChecked(g.config["Model"]["Maxine"].get("use_cuda_graph", True))
        self.select_combo_text(self.face_backend_selection, g.config["Tracking"]["Face"].get("backend", "maxine"))
        self.select_combo_text(self.head_backend_selection, g.config["Tracking"]["Head"].get("backend", "maxine"))
        self.select_combo_text(self.pose_backend_selection, g.config["Tracking"]["Pose"].get("backend", "maxine"))
        self.select_combo_text(self.hand_backend_selection, g.config["Tracking"]["Hand"].get("backend", "mediapipe"))
        self.select_combo_text(self.tongue_backend_selection, g.config["Tracking"]["Tongue"].get("backend", "python_maxine_landmarks"))
        self.select_combo_data(
            self.maxine_resolution_selection,
            (
                g.config["Model"]["Maxine"].get("camera_width", 640),
                g.config["Model"]["Maxine"].get("camera_height", 480),
            ),
        )
        self.select_combo_data(
            self.hand_input_resolution_selection,
            (
                g.config["Tracking"]["Hand"].get("input_width", 640),
                g.config["Tracking"]["Hand"].get("input_height", 480),
            ),
        )

    def set_scalar(self, value, axis):
        slider_value = value / 100.0
        if axis == "x":
            g.config["Tracking"]["Hand"]["x_scalar"] = slider_value
            self.label1.setText(f"x {slider_value:.2f}")
        elif axis == "y":
            g.config["Tracking"]["Hand"]["y_scalar"] = slider_value
            self.label2.setText(f"y {slider_value:.2f}")
        elif axis == "z":
            g.config["Tracking"]["Hand"]["z_scalar"] = slider_value
            self.label3.setText(f"z {slider_value:.2f}")
        elif axis == "controller_x":
            g.config["Tracking"]["LeftController"]["base_x"] = slider_value
            g.config["Tracking"]["RightController"]["base_x"] = -slider_value
            self.controller_label_x.setText(f"x {slider_value:.2f}")
        elif axis == "controller_y":
            g.config["Tracking"]["LeftController"]["base_y"] = slider_value
            g.config["Tracking"]["RightController"]["base_y"] = slider_value
            self.controller_label_y.setText(f"y {slider_value:.2f}")
        elif axis == "controller_z":
            g.config["Tracking"]["LeftController"]["base_z"] = slider_value
            g.config["Tracking"]["RightController"]["base_z"] = slider_value
            self.controller_label_z.setText(f"z {slider_value:.2f}")
        elif axis == "controller_l":
            g.config["Tracking"]["LeftController"]["length"] = slider_value
            g.config["Tracking"]["RightController"]["length"] = slider_value
            self.controller_label_l.setText(f"l {slider_value:.2f}")
        elif axis == "mouse_x":
            g.config["Mouse"]["scalar_x"]=slider_value*100
            self.mouse_label_x.setText(f"x {int(slider_value*100)}")
        elif axis == "mouse_y":
            g.config["Mouse"]["scalar_y"]=slider_value*100
            self.mouse_label_y.setText(f"y {int(slider_value*100)}")
        elif axis == "mouse_dx":
            g.config["Mouse"]["dx"]=slider_value
            self.mouse_label_dx.setText(f"dx {slider_value:.2f}")


    def update_sliders(self):
        x_scalar = g.config["Tracking"]["Hand"]["x_scalar"]
        y_scalar = g.config["Tracking"]["Hand"]["y_scalar"]
        z_scalar = g.config["Tracking"]["Hand"]["z_scalar"]
        self.slider1.setValue(int(x_scalar * 100))
        self.slider2.setValue(int(y_scalar * 100))
        self.slider3.setValue(int(z_scalar * 100))
        self.label1.setText(f"x {x_scalar:.2f}")
        self.label2.setText(f"y {y_scalar:.2f}")
        self.label3.setText(f"z {z_scalar:.2f}")

        controller_x = g.config["Tracking"]["LeftController"]["base_x"]
        controller_y = g.config["Tracking"]["LeftController"]["base_y"]
        controller_z = g.config["Tracking"]["LeftController"]["base_z"]
        controller_l = g.config["Tracking"]["LeftController"]["length"]
        self.controller_slider_x.setValue(int(controller_x * 100))
        self.controller_slider_y.setValue(int(controller_y * 100))
        self.controller_slider_z.setValue(int(controller_z * 100))
        self.controller_slider_l.setValue(int(controller_l * 100))
        self.controller_label_x.setText(f"x {controller_x:.2f}")
        self.controller_label_y.setText(f"y {controller_y:.2f}")
        self.controller_label_z.setText(f"z {controller_z:.2f}")
        self.controller_label_l.setText(f"l {controller_l:.2f}")

        mouse_x=g.config["Mouse"]["scalar_x"]
        mouse_y=g.config["Mouse"]["scalar_y"]
        mouse_dx=g.config["Mouse"]["dx"]
        self.mouse_slider_x.setValue(int(mouse_x))
        self.mouse_slider_y.setValue(int(mouse_y))
        self.mouse_slider_dx.setValue(int(mouse_dx * 100))
        self.mouse_label_x.setText(f"x {int(mouse_x)}")
        self.mouse_label_y.setText(f"y {int(mouse_y)}")
        self.mouse_label_dx.setText(f"dx {mouse_dx:.2f}")

    def reset_hotkeys(self):
        stop_hotkeys()
        apply_hotkeys()
        if self.video_thread is None:
            stop_hotkeys()

    def set_tracking_config(self, key, value):
        if key in g.config["Tracking"]:
            g.config["Tracking"][key]["enable"] = value
        with g.data_lock:
            if key == "LeftController":
                g.controller.left_hand.force_enable = value
            if key == "RightController":
                g.controller.right_hand.force_enable = value

    def toggle_mouse(self, value):
        g.config["Mouse"]["enable"] = value

    def toggle_only_in_game(self, value):
        g.config["Setting"]["only_ingame"] = value

    def update_mouse_only_in_game_name(self, value):
        g.config["Setting"]["only_ingame_game"] = value

    def toggle_hand_down(self, value):
        g.config["Tracking"]["Hand"]["enable_hand_down"] = value

    def toggle_finger_action(self, value):
        g.config["Tracking"]["Hand"]["enable_finger_action"] = value

    def install_checking(self):
        # Open registry key to get Steam installation path
        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\WOW6432Node\Valve\Steam",
                0,
                winreg.KEY_READ,
            ) as reg_key:
                steam_path, _ = winreg.QueryValueEx(reg_key, "InstallPath")
            steamvr_driver_path = os.path.join(
                steam_path, "steamapps", "common", "SteamVR", "drivers"
            )

            check_steamvr_path = os.path.join(
                steam_path, "steamapps", "common", "SteamVR", "bin"
            )
            if not os.path.exists(check_steamvr_path):
                check_steamvr_path = None

            vrcfacetracking_path = os.path.join(
                os.getenv("APPDATA"), "VRCFaceTracking", "CustomLibs"
            )
            vrcfacetracking_module_path = os.path.join(
                vrcfacetracking_path, "VRCFT-MediapipePro.dll"
            )

            # Check all required paths
            required_paths = [vrcfacetracking_module_path] + [
                os.path.join(steamvr_driver_path, driver)
                for driver in ["vmt", "vrto3d"]
            ]
            if all(os.path.exists(path) for path in required_paths):
                return True, steamvr_driver_path, vrcfacetracking_path, check_steamvr_path
            else:
                return False, steamvr_driver_path, vrcfacetracking_path, check_steamvr_path
        except Exception as e:
            print(f"Error accessing registry or file system: {e}")
            return False, None, None, None

    def set_process_priority(self):
        priority_key = self.priority_selection.currentText()
        print(priority_key)
        # Define a mapping of priority indexes to their corresponding priority classes
        priority_classes = {
            "IDLE_PRIORITY_CLASS": 0x00000040,
            "BELOW_NORMAL_PRIORITY_CLASS": 0x00004000,
            "NORMAL_PRIORITY_CLASS": 0x00000020,  # NORMAL_PRIORITY_CLASS
            "ABOVE_NORMAL_PRIORITY_CLASS": 0x00008000,
            "HIGH_PRIORITY_CLASS": 0x00000080,
            "REALTIME_PRIORITY_CLASS": 0x00000100
        }
        # Check if the index is valid
        if priority_key not in priority_classes:
            self.display_message("Error","Invalid priority index")
            return False
        priority_class = priority_classes[priority_key]
        current_pid = os.getpid()  # Get the current process ID
        handle = windll.kernel32.OpenProcess(0x0200 | 0x0400, False, current_pid)  # Open the current process
        success = windll.kernel32.SetPriorityClass(handle, priority_class)
        windll.kernel32.CloseHandle(handle)
        print("Finished setting priority")
        g.config["Setting"]["priority"] = priority_key

    def display_message(self,title,message,style=""):
        msg_box = QMessageBox()
        msg_box.setIcon(QMessageBox.Critical)
        msg_box.setText(message)
        msg_box.setWindowTitle(title)
        msg_box.setStyleSheet(style)
        msg_box.exec_()
        return

    def install_function(self):
        self.install_state, steamvr_driver_path, vrcfacetracking_path, check_steamvr_path = (
            self.install_checking()
        )
        if check_steamvr_path is not None:
            self.steamvr_status_label.setText("SteamVR Installed")
            self.steamvr_status_label.setStyleSheet("color: green; font-weight: bold;")
        else:
            self.steamvr_status_label.setText("SteamVR Not Installed")
            self.steamvr_status_label.setStyleSheet("color: red; font-weight: bold;")
        if self.install_state:
            # Uninstall process
            dll_path = os.path.join(vrcfacetracking_path, "VRCFT-MediapipePro.dll")

            error_occurred = False
            drivers_to_remove = ["vmt", "vrto3d"]
            for driver in drivers_to_remove:
                dir_path = os.path.join(steamvr_driver_path, driver)
                try:
                    shutil.rmtree(dir_path)
                except FileNotFoundError:
                    pass
                except Exception as e:
                    error_occurred = True
                if os.path.exists(dir_path):
                    error_occurred = True
            if error_occurred:
                self.display_message("Error", "SteamVR is running, Please close SteamVR and try again.")
                return
            try:
                os.remove(dll_path)
            except PermissionError:
                self.display_message("Error", "VRCFT is running, please close VRCFT and try again.")
                return
            self.install_button.setText("Install Drivers")
            self.install_button.setStyleSheet("QPushButton { background-color: blue; color: white; }")
        else:
            # Install process
            for driver in ["vmt", "vrto3d"]:
                source = os.path.join("./drivers", driver)
                destination = os.path.join(steamvr_driver_path, driver)
                if not os.path.exists(destination):
                    shutil.copytree(source, destination)
            dll_source = os.path.join("./drivers", "VRCFT-MediapipePro.dll")
            dll_destination = os.path.join(
                vrcfacetracking_path, "VRCFT-MediapipePro.dll"
            )
            if not os.path.exists(dll_destination):
                os.makedirs(os.path.dirname(dll_destination), exist_ok=True)
                shutil.copy(dll_source, dll_destination)
            self.install_button.setText("Uninstall Drivers")
            self.install_button.setStyleSheet("")

    def toggle_camera(self):
        self.update_checkboxes()
        self.update_sliders()
        self.update_camera_resolution()
        self.update_camera_fps()
        if self.video_thread and self.video_thread.isRunning():
            stop_hotkeys()
            self.toggle_button.setText("Start Tracking")
            self.toggle_button.setStyleSheet(
                "QPushButton { background-color: green; color: white; }"
            )
            self.thread_stopped()
        else:
            apply_hotkeys()
            self.toggle_button.setText("Stop Tracking")
            self.toggle_button.setStyleSheet(
                "QPushButton { background-color: red; color: white; }"
            )
            ip_camera_url = g.config["Setting"]["camera_ip"]
            selected_camera_name = self.camera_selection.currentText()
            source = (
                ip_camera_url
                if ip_camera_url != ""
                else self.get_camera_source(selected_camera_name)
            )
            self.video_thread = VideoCaptureThread(source,g.config["Setting"]["camera_width"],g.config["Setting"]["camera_height"],g.config["Setting"]["camera_fps"])
            self.video_thread.frame_ready.connect(self.update_frame)
            self.video_thread.start()

            # controller
            self.controller_thread = ControllerApp()
            self.controller_thread.start()


        self.show_frame_button.setText("Show Frame")

    def toggle_video_display(self):
        if self.video_thread:
            if self.video_thread.show_image:
                self.video_thread.show_image = False
                self.show_frame_button.setText("Show Frame")
            else:
                self.video_thread.show_image = True
                self.show_frame_button.setText("Hide Frame")
        else:
            self.show_frame_button.setText("Show Frame")
        self.image_label.setPixmap(QPixmap())

    def get_camera_source(self, selected_camera_name):
        devices = enumerate_cameras(cv2.CAP_ANY)
        for device in devices:
            if device.index > 1000:
                device.name += " (MSMF)"
            else:
                device.name += " (DSHOW)"
        for device in devices:
            if device.name == selected_camera_name:
                return device.index
        return 0

    def update_frame(self, image):
        if self.video_thread and self.video_thread.show_image:
            pixmap = QPixmap.fromImage(image)
            target_size = self.image_label.size()
            if target_size.width() > 0 and target_size.height() > 0:
                pixmap = pixmap.scaled(target_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(pixmap)
            self.image_label.setAlignment(Qt.AlignCenter)

    def populate_camera_list(self):
        devices = enumerate_cameras(cv2.CAP_ANY)
        dshow_devices = []
        msmf_devices = []
        for device in devices:
            if device.index > 1000:
                device.name += " (MSMF)"
                msmf_devices.append(device)
            else:
                device.name += " (DSHOW)"
                dshow_devices.append(device)
        for device in dshow_devices + msmf_devices:
            self.camera_selection.addItem(device.name)

    def populate_resolution_list(self):
        resolutions = RESOLUTION_OPTIONS
        self.populate_resolution_combo(self.camera_resolution_selection, (g.config["Setting"]["camera_width"], g.config["Setting"]["camera_height"]))
        config_width = int(g.config["Setting"]["camera_width"])
        config_height = int(g.config["Setting"]["camera_height"])
        config_resolution = (config_width, config_height)
        if config_resolution in resolutions:
            index = resolutions.index(config_resolution)
            self.camera_resolution_selection.setCurrentIndex(index)
        else:
            self.camera_resolution_selection.setCurrentIndex(0)

    def populate_fps_list(self):
        fps_list = [30,60]
        for fps in fps_list:
            self.camera_fps_selection.addItem(f"{fps} FPS", fps)
        config_fps = int(g.config["Setting"]["camera_fps"])
        if config_fps in fps_list:
            index = fps_list.index(config_fps)
            self.camera_fps_selection.setCurrentIndex(index)
        else:
            self.camera_fps_selection.setCurrentIndex(0)

    def update_camera_resolution(self):
        # Get the currently selected resolution
        current_resolution = self.camera_resolution_selection.currentData()
        if current_resolution:
            width, height = current_resolution
            g.config["Setting"]["camera_width"] = width
            g.config["Setting"]["camera_height"] = height
            if self.video_thread and self.video_thread.video_capture:
                self.video_thread.width = width
                self.video_thread.height = height
                self.video_thread.video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.video_thread.video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            print(f"Resolution updated to: {width} x {height}")

    def update_camera_fps(self):
        # Get the currently selected resolution
        current_fps = self.camera_fps_selection.currentData()
        if current_fps:
            g.config["Setting"]["camera_fps"] = current_fps
            if self.video_thread and self.video_thread.video_capture:
                self.video_thread.fps = current_fps
                self.video_thread.video_capture.set(cv2.CAP_PROP_FPS, current_fps)
            print(f"FPS updated to: {current_fps}")

    def update_camera_ip(self, value):
        g.config["Setting"]["camera_ip"] = value 

    def thread_stopped(self):
        if self.video_thread:
            self.video_thread.stop()
            self.video_thread.wait()
            self.video_thread = None
        if self.controller_thread:
            self.controller_thread.stop()
            self.controller_thread.wait()
            self.controller_thread = None
        self.image_label.setPixmap(QPixmap())

    def closeEvent(self, event):
        self.thread_stopped()
        super().closeEvent(event)

