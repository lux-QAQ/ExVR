import mediapipe as mp
import numpy as np
import math
import cv2
from pathlib import Path
from tracker.face.tongue import mouth_roi_on_image, detect_tongue
from tracker.face.expression_mesh_preview import render_expression_mesh_preview
import utils.globals as g
from utils.blendshape_values import resolved_blendshape_snapshot
from mediapipe.framework.formats import landmark_pb2
from mediapipe import solutions
from scipy.spatial.transform import Rotation as R

FACE_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"


def _blendshape_snapshot():
    with g.data_lock:
        return resolved_blendshape_snapshot(g.data, g.default_data)


def _bs(values, name, default=0.0):
    return float(np.clip(values.get(name, default), 0.0, 1.0))


def draw_expression_avatar(rgb_image):
    height, width = rgb_image.shape[:2]
    mesh_preview = render_expression_mesh_preview(width, height)
    if mesh_preview is not None:
        return mesh_preview

    canvas = np.full((height, width, 3), 236, dtype=np.uint8)
    values = _blendshape_snapshot()

    center = (width // 2, height // 2)
    face_radius = max(20, int(min(width, height) * 0.34))
    jaw_open = _bs(values, "JawOpen")
    jaw_left = _bs(values, "JawLeft") - _bs(values, "JawRight")
    smile = (_bs(values, "MouthSmileLeft") + _bs(values, "MouthSmileRight")) * 0.5
    frown = (_bs(values, "MouthFrownLeft") + _bs(values, "MouthFrownRight")) * 0.5
    pucker = _bs(values, "MouthPucker")
    funnel = _bs(values, "MouthFunnel")
    mouth_left = _bs(values, "MouthLeft") - _bs(values, "MouthRight")
    mouth_stretch = (_bs(values, "MouthStretchLeft") + _bs(values, "MouthStretchRight")) * 0.5
    upper_up = (_bs(values, "MouthUpperUpLeft") + _bs(values, "MouthUpperUpRight")) * 0.5
    lower_down = (_bs(values, "MouthLowerDownLeft") + _bs(values, "MouthLowerDownRight")) * 0.5
    blink_l = max(_bs(values, "EyeBlinkLeft"), _bs(values, "EyeSquintLeft") * 0.7)
    blink_r = max(_bs(values, "EyeBlinkRight"), _bs(values, "EyeSquintRight") * 0.7)
    wide_l = _bs(values, "EyeWideLeft")
    wide_r = _bs(values, "EyeWideRight")
    eye_yaw_l = _bs(values, "EyeYawLeft", 0.5) * 2.0 - 1.0
    eye_yaw_r = _bs(values, "EyeYawRight", 0.5) * 2.0 - 1.0
    eye_pitch_l = _bs(values, "EyePitchLeft", 0.5) * 2.0 - 1.0
    eye_pitch_r = _bs(values, "EyePitchRight", 0.5) * 2.0 - 1.0
    brow_up = _bs(values, "BrowInnerUp")
    brow_down_l = _bs(values, "BrowDownLeft")
    brow_down_r = _bs(values, "BrowDownRight")
    brow_outer_l = _bs(values, "BrowOuterUpLeft")
    brow_outer_r = _bs(values, "BrowOuterUpRight")
    cheek = _bs(values, "CheekPuff")
    tongue = _bs(values, "TongueOut")
    tongue_x = _bs(values, "TongueX", 0.5) * 2.0 - 1.0
    tongue_y = _bs(values, "TongueY", 0.5) * 2.0 - 1.0
    sneer = (_bs(values, "NoseSneerLeft") + _bs(values, "NoseSneerRight")) * 0.5

    skin_color = (235, 198, 170)
    shadow_color = (210, 170, 145)
    outline_color = (70, 70, 70)

    neck_w = max(8, int(face_radius * 0.48))
    cv2.rectangle(
        canvas,
        (center[0] - neck_w // 2, center[1] + int(face_radius * 0.82)),
        (center[0] + neck_w // 2, min(height, center[1] + int(face_radius * 1.55))),
        skin_color,
        -1,
    )
    cv2.ellipse(
        canvas,
        (center[0], min(height + face_radius // 3, center[1] + int(face_radius * 1.55))),
        (int(face_radius * 1.15), int(face_radius * 0.35)),
        0,
        180,
        360,
        (70, 95, 135),
        -1,
    )
    cv2.ellipse(canvas, center, (face_radius, int(face_radius * 1.18)), 0, 0, 360, skin_color, -1)
    cv2.ellipse(canvas, center, (face_radius, int(face_radius * 1.18)), 0, 0, 360, outline_color, 2)
    cv2.ellipse(canvas, (center[0], center[1] + int(face_radius * 0.42)), (int(face_radius * 0.72), int(face_radius * 0.55)), 0, 0, 180, shadow_color, 1)

    eye_y = center[1] - int(face_radius * 0.25)
    eye_dx = int(face_radius * 0.42)
    eye_w = max(5, int(face_radius * 0.19))
    eye_h_l = max(2, int(face_radius * (0.10 + wide_l * 0.07) * (1.0 - blink_l * 0.92)))
    eye_h_r = max(2, int(face_radius * (0.10 + wide_r * 0.07) * (1.0 - blink_r * 0.92)))

    def draw_eye(cx, cy, ew, eh, yaw, pitch):
        cv2.ellipse(canvas, (cx, cy), (ew, eh), 0, 0, 360, (252, 252, 248), -1)
        cv2.ellipse(canvas, (cx, cy), (ew, eh), 0, 0, 360, outline_color, 1)
        pupil_x = cx + int(yaw * ew * 0.42)
        pupil_y = cy - int(pitch * eh * 0.45)
        cv2.circle(canvas, (pupil_x, pupil_y), max(2, int(eh * 0.70)), (25, 25, 25), -1)

    draw_eye(center[0] - eye_dx, eye_y, eye_w, eye_h_l, eye_yaw_l, eye_pitch_l)
    draw_eye(center[0] + eye_dx, eye_y, eye_w, eye_h_r, eye_yaw_r, eye_pitch_r)

    brow_y = eye_y - int(face_radius * (0.23 + brow_up * 0.18))
    cv2.line(
        canvas,
        (center[0] - eye_dx - eye_w, brow_y - int(brow_outer_l * face_radius * 0.14) + int(brow_down_l * face_radius * 0.18)),
        (center[0] - eye_dx + eye_w, brow_y - int(brow_up * face_radius * 0.10)),
        outline_color,
        2,
    )
    cv2.line(
        canvas,
        (center[0] + eye_dx - eye_w, brow_y - int(brow_up * face_radius * 0.10)),
        (center[0] + eye_dx + eye_w, brow_y - int(brow_outer_r * face_radius * 0.14) + int(brow_down_r * face_radius * 0.18)),
        outline_color,
        2,
    )

    nose_y = center[1] + int(face_radius * 0.08)
    nose_w = max(4, int(face_radius * (0.08 + sneer * 0.05)))
    nose_h = max(8, int(face_radius * 0.22))
    cv2.line(canvas, (center[0], eye_y + int(face_radius * 0.08)), (center[0] - nose_w, nose_y + nose_h), shadow_color, 2)
    cv2.line(canvas, (center[0] - nose_w, nose_y + nose_h), (center[0] + nose_w, nose_y + nose_h), shadow_color, 2)

    cheek_radius = max(2, int(face_radius * (0.05 + cheek * 0.10)))
    cv2.circle(canvas, (center[0] - int(face_radius * 0.55), center[1] + int(face_radius * 0.08)), cheek_radius, (220, 150, 160), -1)
    cv2.circle(canvas, (center[0] + int(face_radius * 0.55), center[1] + int(face_radius * 0.08)), cheek_radius, (220, 150, 160), -1)

    mouth_x = center[0] + int((mouth_left + jaw_left * 0.35) * face_radius * 0.22)
    mouth_y = center[1] + int(face_radius * (0.40 + jaw_open * 0.12 - upper_up * 0.04 + lower_down * 0.06))
    mouth_w = max(8, int(face_radius * (0.34 + smile * 0.25 + mouth_stretch * 0.20 - pucker * 0.20 - funnel * 0.12)))
    mouth_h = max(3, int(face_radius * (0.035 + jaw_open * 0.34 + lower_down * 0.12 + frown * 0.04)))
    curve = int(face_radius * (smile - frown) * 0.20)
    if jaw_open > 0.10 or funnel > 0.10:
        cv2.ellipse(canvas, (mouth_x, mouth_y), (mouth_w, mouth_h), 0, 0, 360, (75, 25, 40), -1)
        teeth_h = max(2, int(mouth_h * (0.24 + upper_up * 0.28)))
        cv2.ellipse(canvas, (mouth_x, mouth_y - int(mouth_h * 0.38)), (max(4, mouth_w - 2), teeth_h), 0, 0, 180, (245, 245, 235), -1)
    cv2.ellipse(canvas, (mouth_x, mouth_y - curve), (mouth_w, mouth_h), 0, 0, 180 if smile >= frown else -180, (90, 35, 45), 3)
    if jaw_open > 0.12:
        cv2.ellipse(canvas, (mouth_x, mouth_y), (mouth_w, mouth_h), 0, 0, 360, (80, 30, 45), 1)
    if tongue > 0.15:
        tongue_h = max(3, int(face_radius * tongue * 0.25))
        tongue_center = (mouth_x + int(tongue_x * mouth_w * 0.25), mouth_y + tongue_h + int(tongue_y * tongue_h * 0.45))
        cv2.ellipse(canvas, tongue_center, (max(4, mouth_w // 3), tongue_h), 0, 0, 180, (190, 80, 105), -1)
        cv2.line(canvas, (tongue_center[0], tongue_center[1] - tongue_h // 2), (tongue_center[0], tongue_center[1] + tongue_h // 3), (160, 55, 85), 1)

    cv2.putText(canvas, "Expression Preview", (12, max(24, height // 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, outline_color, 2, cv2.LINE_AA)
    return canvas


def compose_expression_preview(rgb_image):
    avatar = draw_expression_avatar(rgb_image)
    return np.ascontiguousarray(np.concatenate((rgb_image, avatar), axis=1))


def draw_face_landmarks(rgb_image):
    face_landmarks_list = g.face_landmarks or getattr(g, "maxine_face_landmarks", None)

    if face_landmarks_list is None:
        return rgb_image

    for idx in range(len(face_landmarks_list)):
        face_landmarks = face_landmarks_list[idx]
        if len(face_landmarks) < 468:
            height, width = rgb_image.shape[:2]
            for landmark in face_landmarks:
                x = int(float(landmark.x) * width)
                y = int(float(landmark.y) * height)
                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(rgb_image, (x, y), 1, (0, 255, 0), -1)
            continue

        face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        face_landmarks_proto.landmark.extend([landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in face_landmarks])
        solutions.drawing_utils.draw_landmarks(
            image=rgb_image,
            landmark_list=face_landmarks_proto,
            connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles
            .get_default_face_mesh_tesselation_style())
        solutions.drawing_utils.draw_landmarks(
            image=rgb_image,
            landmark_list=face_landmarks_proto,
            connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles
            .get_default_face_mesh_contours_style())
        solutions.drawing_utils.draw_landmarks(
            image=rgb_image,
            landmark_list=face_landmarks_proto,
            connections=mp.solutions.face_mesh.FACEMESH_IRISES,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles
            .get_default_face_mesh_iris_connections_style())

    return rgb_image

def is_hand_in_face():

    with g.data_lock:
        face_landmarks = g.face_landmarks
        hand_landmarks = g.hand_landmarks

    if not g.config["Tracking"]["Face"]["block"] or not face_landmarks or not hand_landmarks:
        return 0.0

    face_x = [f.x for f in face_landmarks[0]]
    face_y = [f.y for f in face_landmarks[0]]

    min_x, max_x = min(face_x), max(face_x)
    min_y, max_y = min(face_y), max(face_y)
    face_area = (max_x - min_x) * (max_y - min_y)

    blocked_area = 0.0

    # target_indices = [0, 1, 2, 5, 9, 13, 17, 6, 10, 14, 18]
    target_indices = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]

    for hand in hand_landmarks:
        hand_points = [(h.x, h.y) for i, h in enumerate(hand.landmark) if
                       i in target_indices and min_x <= h.x <= max_x and min_y <= h.y <= max_y]
        if hand_points:
            hand_min_x = min([p[0] for p in hand_points])
            hand_max_x = max([p[0] for p in hand_points])
            hand_min_y = min([p[1] for p in hand_points])
            hand_max_y = max([p[1] for p in hand_points])
            blocked_area += (hand_max_x - hand_min_x) * (hand_max_y - hand_min_y)

    if blocked_area > 0:
        normalized_area = blocked_area / face_area
        return normalized_area
    return 0.0

def write_face_output(
    coverage_ratio,
    eye_yaw_left,
    eye_pitch_left,
    eye_yaw_right,
    eye_pitch_right,
    tongue_out,
    tongue_x,
    tongue_y,
    head_position,
    head_rotation,
    head_image_position,
):
    with g.data_lock:
        face_unblocked = not coverage_ratio > g.config["Tracking"]["Face"]["face_block_threshold"]
        position_unblocked = not coverage_ratio > g.config["Tracking"]["Face"]["position_block_threshold"]
        rotation_unblocked = not coverage_ratio > g.config["Tracking"]["Face"]["rotation_block_threshold"]

        if g.config["Smoothing"]["enable"]:
            if face_unblocked:
                g.latest_data[53] = 0.0
                g.latest_data[54] = 0.0
                g.latest_data[55] = 0.0
                g.latest_data[56] = eye_yaw_left
                g.latest_data[57] = eye_pitch_left
                g.latest_data[58] = 0.0
                g.latest_data[59] = eye_yaw_right
                g.latest_data[60] = eye_pitch_right
                g.latest_data[61] = 0.0
                if g.config["Tracking"]["Tongue"]["enable"] and tongue_out is not None and tongue_x is not None and tongue_y is not None:
                    g.latest_data[52] = tongue_out
                    g.latest_data[62] = tongue_x
                    g.latest_data[63] = tongue_y

            if g.config["Tracking"]["Head"]["enable"]:
                if position_unblocked:
                    g.latest_data[64] = head_position[0]
                    g.latest_data[65] = head_position[1]
                    g.latest_data[66] = head_position[2]
                if rotation_unblocked:
                    g.latest_data[67] = head_rotation[0]
                    g.latest_data[68] = head_rotation[1]
                    g.latest_data[69] = head_rotation[2]
            if position_unblocked:
                g.latest_data[114] = head_image_position[0]
                g.latest_data[115] = head_image_position[1]
                g.latest_data[116] = head_image_position[2]
        else:
            if face_unblocked:
                g.data["BlendShapes"][53]["v"] = 0.0
                g.data["BlendShapes"][54]["v"] = 0.0
                g.data["BlendShapes"][55]["v"] = 0.0
                g.data["BlendShapes"][56]["v"] = eye_yaw_left
                g.data["BlendShapes"][57]["v"] = eye_pitch_left
                g.data["BlendShapes"][58]["v"] = 0.0
                g.data["BlendShapes"][59]["v"] = eye_yaw_right
                g.data["BlendShapes"][60]["v"] = eye_pitch_right
                g.data["BlendShapes"][61]["v"] = 0.0
                if g.config["Tracking"]["Tongue"]["enable"] and tongue_out is not None and tongue_x is not None and tongue_y is not None:
                    g.data["BlendShapes"][52]["v"] = tongue_out
                    g.data["BlendShapes"][62]["v"] = tongue_x
                    g.data["BlendShapes"][63]["v"] = tongue_y

            if g.config["Tracking"]["Head"]["enable"]:
                if position_unblocked:
                    g.data["Position"][0]["v"] = head_position[0]
                    g.data["Position"][1]["v"] = head_position[1]
                    g.data["Position"][2]["v"] = head_position[2]
                if rotation_unblocked:
                    g.data["Rotation"][0]["v"] = head_rotation[0]
                    g.data["Rotation"][1]["v"] = head_rotation[1]
                    g.data["Rotation"][2]["v"] = head_rotation[2]
            if position_unblocked:
                g.data["HeadImagePosition"][0]["v"] = head_image_position[0]
                g.data["HeadImagePosition"][1]["v"] = head_image_position[1]
                g.data["HeadImagePosition"][2]["v"] = head_image_position[2]

def _write_tongue_output(tongue_out, tongue_x, tongue_y):
    if tongue_out is None or tongue_x is None or tongue_y is None:
        return
    with g.data_lock:
        if g.config["Smoothing"]["enable"]:
            g.latest_data[52] = tongue_out
            g.latest_data[62] = tongue_x
            g.latest_data[63] = tongue_y
        else:
            g.data["BlendShapes"][52]["v"] = tongue_out
            g.data["BlendShapes"][62]["v"] = tongue_x
            g.data["BlendShapes"][63]["v"] = tongue_y
        g.face_version += 1


def face_pred_handling(detection_result, output_image, timestamp_ms, tongue_model, output_mode="full"):
    # For each face detected
    for idx in range(len(detection_result.face_landmarks)):
        with g.data_lock:
            g.face_landmarks = detection_result.face_landmarks

        if output_mode == "tongue_only":
            if g.config["Tracking"]["Tongue"]["enable"] and tongue_model is not None:
                mouth_image = mouth_roi_on_image(output_image.numpy_view(), detection_result.face_landmarks[0])
                tongue_out, tongue_x, tongue_y = detect_tongue(mouth_image, tongue_model, g.data)
                _write_tongue_output(tongue_out, tongue_x, tongue_y)
            continue

        # Block handling
        coverage_ratio = is_hand_in_face()

        # Head Image Position
        head_image_position_x = detection_result.face_landmarks[0][4].x
        head_image_position_y = detection_result.face_landmarks[0][4].y
        head_image_position_z = detection_result.face_landmarks[0][4].z

        if not coverage_ratio > g.config["Tracking"]["Face"]["face_block_threshold"]:
            with g.data_lock:
                for i in range(len(detection_result.face_blendshapes[0])):
                    if g.config["Smoothing"]["enable"]:
                        g.latest_data[i] = detection_result.face_blendshapes[0][i].score
                    else:
                        g.data["BlendShapes"][i]["v"] = detection_result.face_blendshapes[0][i].score
                g.face_version += 1
        # Eye with shifting
        with g.data_lock:
            EyeYawLeft = (-g.data["BlendShapes"][15]["v"] + g.data["BlendShapes"][13]["v"] -g.data["BlendShapes"][14]["v"] + g.data["BlendShapes"][16]["v"])/2
            EyePitchLeft = np.clip((g.data["BlendShapes"][11]["v"] - 0.5) + (g.data["BlendShapes"][12]["v"] - 0.5),-1,0.1)
        EyeYawRight = EyeYawLeft
        EyePitchRight=EyePitchLeft

        # Tongue detection
        if g.config["Tracking"]["Tongue"]["enable"]:
            mouth_image = mouth_roi_on_image(
                output_image.numpy_view(), detection_result.face_landmarks[0]
            )
            # cv2.imwrite("test.png",mouth_image)
            tongue_out, tongue_x, tongue_y = detect_tongue(
                mouth_image, tongue_model, g.data
            )
        else:
            tongue_out, tongue_x, tongue_y= None, None, None

        # Head Position
        mat = np.array(detection_result.facial_transformation_matrixes[0])
        position_x = -mat[0][3] * g.config["Tracking"]["Head"]["x_scalar"]
        position_y = -mat[2][3] * g.config["Tracking"]["Head"]["z_scalar"]
        position_z = mat[1][3] * g.config["Tracking"]["Head"]["y_scalar"]
        head_position=np.array([position_x, position_y,position_z])

        rotation_yaw = (
            -np.arctan2(-mat[2, 0], np.sqrt(mat[2, 1] ** 2 + mat[2, 2] ** 2))
                * 180
                / math.pi
            * g.config["Tracking"]["Head"]["yaw_rotation_scalar"]
        )
        rotation_pitch = (
            -np.arctan2(mat[2, 1], mat[2, 2])
            * 180
            / math.pi
            * g.config["Tracking"]["Head"]["pitch_rotation_scalar"]
        )
        rotation_roll = (
            -np.arctan2(mat[1, 0], mat[0, 0])
            * 180
            / math.pi
            * g.config["Tracking"]["Head"]["roll_rotation_scalar"]
        )
        head_rotation=np.array([rotation_yaw, rotation_pitch,rotation_roll])

        write_face_output(
            coverage_ratio,
            EyeYawLeft,
            EyePitchLeft,
            EyeYawRight,
            EyePitchRight,
            tongue_out,
            tongue_x,
            tongue_y,
            head_position,
            head_rotation,
            (head_image_position_x, head_image_position_y, head_image_position_z),
        )




def initialize_face(tongue_model, output_mode="full"):
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    model = BaseOptions(model_asset_buffer=FACE_MODEL_PATH.read_bytes())
    options = FaceLandmarkerOptions(
        base_options=model,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=g.config["Model"]["Face"]["min_face_detection_confidence"],
        min_face_presence_confidence=g.config["Model"]["Face"]["min_face_presence_confidence"],
        min_tracking_confidence=g.config["Model"]["Face"]["min_tracking_confidence"],
        num_faces=1,
        # running_mode=VisionRunningMode.IMAGE,
        running_mode=VisionRunningMode.LIVE_STREAM,
        result_callback=lambda detection_result, output_image, timestamp_ms: face_pred_handling(
            detection_result, output_image, timestamp_ms, tongue_model, output_mode=output_mode),
    )
    return FaceLandmarker.create_from_options(options)
