import torch.nn as nn
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import math
import json
from pathlib import Path
from scipy.ndimage import uniform_filter
import utils.globals as g

torch.set_num_threads(1)

MAXINE_MOUTH_ROI_INDICES = [98, 104, 101, 107]
MAXINE_LANDMARK_MAPPING_PATH = Path(__file__).resolve().parents[2] / "settings" / "maxine_landmark_mapping.json"
_maxine_landmark_mapping = None

def get_tongue_device():
    device_config = g.config.get("Model", {}).get("Tongue", {}).get("device", "auto")
    if device_config == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_config == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def draw_tongue_position(rgb_image):
    try:
        face_landmarks_list = g.face_landmarks or getattr(g, "maxine_face_landmarks", None)
        if face_landmarks_list is None:
            return rgb_image

        for idx in range(len(face_landmarks_list)):
            indices = _mouth_indices_for_landmarks(face_landmarks_list[idx])
            if not indices:
                continue
            mouth_landmarks = [face_landmarks_list[idx][i] for i in indices]

            min_x = int(min([lm.x for lm in mouth_landmarks]) * rgb_image.shape[1])
            max_x = int(max([lm.x for lm in mouth_landmarks]) * rgb_image.shape[1])
            min_y = int(min([lm.y for lm in mouth_landmarks]) * rgb_image.shape[0])
            max_y = int(max([lm.y for lm in mouth_landmarks]) * rgb_image.shape[0])

            cv2.rectangle(rgb_image, (min_x, min_y), (max_x, max_y), (255, 0, 0), 2)
            with g.data_lock:
                tongue_out = g.data["BlendShapes"][52]["v"]
            if tongue_out >= 0.0001:
                height, width, _ = rgb_image.shape
                left_corner, right_corner = mouth_landmarks[0], mouth_landmarks[1]
                dx = (right_corner.x - left_corner.x) * width
                dy = (right_corner.y - left_corner.y) * height
                angle = math.degrees(math.atan2(dy, dx))

                with g.data_lock:
                    tongue_x = -g.data["BlendShapes"][62]["v"] * 32
                    tongue_y = -g.data["BlendShapes"][63]["v"] * 32

                center = ((min_x + max_x) // 2, (min_y + max_y) // 2)
                M_inv = cv2.getRotationMatrix2D(center, -angle, 1.0)
                tongue_position = np.array([tongue_x + center[0], tongue_y + center[1], 1])
                tongue_original = M_inv.dot(tongue_position)
                tongue_original[0] = np.clip(tongue_original[0], min_x, max_x)
                tongue_original[1] = np.clip(tongue_original[1], min_y, max_y)
                cv2.circle(rgb_image, (int(tongue_original[0]), int(tongue_original[1])), 4, (255, 0, 0), -1)
        return rgb_image
    except Exception as e:
        print(f"Error: {e}")
        return rgb_image

# Define the LightDoubleConv block
class LightDoubleConv(nn.Module):
    """(Convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels):
        super(LightDoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class KeypointCNN(nn.Module):
    def __init__(self, num_keypoints=1):
        super(KeypointCNN, self).__init__()
        self.inc = LightDoubleConv(1, 32)
        self.down1 = nn.Sequential(
            nn.MaxPool2d(2),
            LightDoubleConv(32, 64)
        )
        self.down2 = nn.Sequential(
            nn.MaxPool2d(2),
            LightDoubleConv(64, 128)
        )
        self.keypoint_features = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.classification_features = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.heatmap_conv = nn.Conv2d(128, num_keypoints, kernel_size=1)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_classifier = nn.Linear(128, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        keypoint_features = F.relu(self.keypoint_features(x3))
        keypoints_heatmap = self.heatmap_conv(keypoint_features)
        keypoints_heatmap = F.interpolate(
            keypoints_heatmap, size=x.size()[2:], mode='bilinear', align_corners=False
        )
        classification_features = F.relu(self.classification_features(x3))
        x_flat = self.avgpool(classification_features)
        x_flat = torch.flatten(x_flat, 1)
        classification = torch.sigmoid(self.fc_classifier(x_flat))
        return keypoints_heatmap, classification


def initialize_tongue_model():
    device = get_tongue_device()
    tongue_model = KeypointCNN()
    tongue_model.load_state_dict(
        torch.load("./models/model_epoch_196.pth", weights_only=True, map_location=device)
    )
    tongue_model.to(device)
    tongue_model.eval()
    return tongue_model


def _load_maxine_landmark_mapping():
    global _maxine_landmark_mapping
    if _maxine_landmark_mapping is None:
        if MAXINE_LANDMARK_MAPPING_PATH.exists():
            _maxine_landmark_mapping = json.loads(MAXINE_LANDMARK_MAPPING_PATH.read_text(encoding="utf-8"))
        else:
            _maxine_landmark_mapping = {}
    return _maxine_landmark_mapping


def _mouth_indices_for_landmarks(face_landmarks):
    count = len(face_landmarks)
    if count >= 468:
        return [57, 287, 164, 18]
    mapping = _load_maxine_landmark_mapping()
    indices = mapping.get("mouth_roi_indices", MAXINE_MOUTH_ROI_INDICES)
    if all(0 <= int(idx) < count for idx in indices):
        return [int(idx) for idx in indices]
    return []


def _mouth_roi_from_points(rgb_image, mouth_landmarks):
    try:
        min_x = min([lm.x for lm in mouth_landmarks])
        max_x = max([lm.x for lm in mouth_landmarks])
        min_y = min([lm.y for lm in mouth_landmarks])
        max_y = max([lm.y for lm in mouth_landmarks])

        height, width, _ = rgb_image.shape
        start_x, start_y = int(min_x * width), int(min_y * height)
        end_x, end_y = int(max_x * width), int(max_y * height)
        box_w = max(1, end_x - start_x)
        box_h = max(1, end_y - start_y)
        pad_x = max(8, int(box_w * 1.5))
        pad_y = max(8, int(box_h * 1.5))

        crop_x0 = max(0, start_x - pad_x)
        crop_y0 = max(0, start_y - pad_y)
        crop_x1 = min(width, end_x + pad_x)
        crop_y1 = min(height, end_y + pad_y)
        crop = rgb_image[crop_y0:crop_y1, crop_x0:crop_x1]
        if crop.size == 0:
            return None

        left_corner, right_corner = mouth_landmarks[0], mouth_landmarks[1]
        dx = (right_corner.x - left_corner.x) * width
        dy = (right_corner.y - left_corner.y) * height
        angle = math.degrees(math.atan2(dy, dx))

        crop_h, crop_w = crop.shape[:2]
        center = (crop_w // 2, crop_h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_crop = cv2.warpAffine(crop, M, (crop_w, crop_h))

        box = np.array(
            [
                [start_x - crop_x0, start_y - crop_y0],
                [end_x - crop_x0, start_y - crop_y0],
                [end_x - crop_x0, end_y - crop_y0],
                [start_x - crop_x0, end_y - crop_y0],
            ],
            dtype="float32",
        )
        box_rotated = cv2.transform(np.array([box]), M)[0]

        min_x_rot = max(0, int(min(box_rotated[:, 0])))
        max_x_rot = min(crop_w, int(max(box_rotated[:, 0])))
        min_y_rot = max(0, int(min(box_rotated[:, 1])))
        max_y_rot = min(crop_h, int(max(box_rotated[:, 1])))
        if min_x_rot >= max_x_rot or min_y_rot >= max_y_rot:
            return None

        mouth_roi = rotated_crop[min_y_rot:max_y_rot, min_x_rot:max_x_rot]
        mouth_roi = cv2.cvtColor(mouth_roi, cv2.COLOR_RGB2GRAY)
        mouth_roi = cv2.resize(mouth_roi, (32, 32), interpolation=cv2.INTER_LINEAR)
        return mouth_roi
    except:
        return None


def mouth_roi_on_image(rgb_image, face_landmarks):
    indices = _mouth_indices_for_landmarks(face_landmarks)
    if not indices:
        return None
    return _mouth_roi_from_points(rgb_image, [face_landmarks[i] for i in indices])


def mouth_roi_from_maxine(rgb_image):
    with g.data_lock:
        face_landmarks_list = g.maxine_face_landmarks
        face_result = g.maxine_face_result
    if face_landmarks_list:
        roi = mouth_roi_on_image(rgb_image, face_landmarks_list[0])
        if roi is not None:
            return roi

    boxes = list(getattr(face_result, "boxes", [])) if face_result is not None else []
    if not boxes:
        return None
    box = boxes[0]
    height, width = rgb_image.shape[:2]
    x0 = max(0, int(float(box.x)))
    y0 = max(0, int(float(box.y) + float(box.height) * 0.55))
    x1 = min(width, int(float(box.x) + float(box.width)))
    y1 = min(height, int(float(box.y) + float(box.height) * 0.86))
    crop = rgb_image[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return cv2.resize(crop, (32, 32), interpolation=cv2.INTER_LINEAR)


def write_tongue_output(tongue_out, tongue_x, tongue_y):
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


def apply_tongue_from_maxine(rgb_image, tongue_model):
    mouth_image = mouth_roi_from_maxine(rgb_image)
    tongue_out, tongue_x, tongue_y = detect_tongue(mouth_image, tongue_model, g.data)
    write_tongue_output(tongue_out, tongue_x, tongue_y)


def max_average_point(heatmap, window_size=5):
    filtered_heatmap = uniform_filter(heatmap, size=window_size)
    best_point = np.unravel_index(np.argmax(filtered_heatmap, axis=None), heatmap.shape)
    return best_point

tongue_count = 0
def detect_tongue(mouth_image, tongue_model, data):
    global tongue_count
    tongue_out, tongue_x, tongue_y = 0.0, 0.0, 0.0
    if mouth_image is not None:
        device = next(tongue_model.parameters()).device
        with torch.inference_mode():
            input_tensor = torch.from_numpy(mouth_image).view(1, 1, 32, 32).float()
            input_tensor = (input_tensor / 255.0).to(device)
            out_keypoints, out_classification = tongue_model(input_tensor)
            # out_keypoints = out_keypoints * out_classification
            _, _, y, x = max_average_point(out_keypoints.detach().cpu().numpy(), 5)
        out_classification_value = out_classification.item()
    else:
        out_classification_value = 0.0

    if out_classification_value > g.config["Tracking"]["Tongue"]["tongue_confidence"]:
        tongue_count += 1
        if tongue_count >= g.config["Tracking"]["Tongue"]["tongue_threshold"]:
            tongue_count = g.config["Tracking"]["Tongue"]["tongue_threshold"]  # Prevent counter from growing too large
            tongue_out = 1.0
            tongue_x = float(-(x / 32 - 0.5) * g.config["Tracking"]["Tongue"]["tongue_x_scalar"])
            tongue_y = float(-(y / 32 - 0.5) * g.config["Tracking"]["Tongue"]["tongue_y_scalar"])
            # print(tongue_x, tongue_y, out_classification_value)
    else:
        tongue_count -= 1
        if tongue_count <= 0:
            tongue_count = 0
            tongue_out = 0.0
            tongue_x = 0.0
            tongue_y = 0.0
        else:
            # print(tongue_count)
            with g.data_lock:
                tongue_out = g.data["BlendShapes"][52]["v"]
                tongue_x = g.data["BlendShapes"][62]["v"]
                tongue_y = g.data["BlendShapes"][63]["v"]
    # Reset tongue if mouth is closed
    with g.data_lock:
        mouth_closed = data["BlendShapes"][25]["v"] < g.config["Tracking"]["Tongue"]["mouth_close_threshold"]
    if mouth_closed:
        # tongue_count = 0
        tongue_out = 0.0
        tongue_x = 0.0
        tongue_y = 0.0

    return tongue_out, tongue_x, tongue_y
