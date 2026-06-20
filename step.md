# Maxine / RTMPose Migration Plan

## 0. Goal

Migrate ExVR from the current MediaPipe-first Python tracking stack to a hybrid stack:

- C++ / CUDA / NVIDIA Maxine AR SDK for face expression, head pose, gaze, upper-body pose, shoulder, elbow, wrist and joint angles.
- Python for application UI, configuration, smoothing, VRCFT UDP, VMT OSC, hotkeys, controller server, tongue tracking, and temporary hand tracking.
- pybind11 as the in-process bridge between Python and the C++ Maxine runtime.
- RTMPose-Hand as the future hand tracking backend. Until RTMPose-Hand is implemented, keep the current Python hand and tongue modules alive.

This is a model-pipeline migration, not a small detector swap. The important boundary is: C++ owns heavy CUDA inference and returns compact frame results; Python owns product logic, calibration, smoothing, fallback and communication.

## 1. Current Project Shape

```text
main.py VideoCaptureThread
    reads camera frame as BGR -> RGB
    calls Tracker.process_frames(rgb_image)
    optionally draws preview landmarks

utils/tracking.py Tracker
    lazy initializes detectors
    Face: MediaPipe FaceLandmarker async callback
    Hand: MediaPipe Hands worker thread
    Pose: ONNX Runtime worker thread
    Tongue: PyTorch CNN called from face callback

tracker/face/face.py
    writes BlendShapes, Head Rotation/Position, HeadImagePosition

tracker/hand/hand.py
    writes LeftHand/RightHand Position, Rotation, Finger
    still required for temporary hand capture and pinch

tracker/pose/pose.py
    ONNX 2D pose model
    currently only adjusts LeftHandPosition/RightHandPosition x/y from wrist keypoints
    does not create shoulder/elbow trackers or full upper-body IK

utils/sender.py
    sends face blendshape packet to UDP 11111
    sends HMD packet to UDP 4242
    updates g.controller hand state at 60Hz

utils/hand_sender.py
    sends VMT OSC to port 39570
    currently sends only left/right hand tracker ids 1 and 2
    also sends VMT skeleton finger scalar values
```

Current weaknesses for the new target:

- Face and Hands mostly run on CPU.
- Pose is optional and currently disabled in config.
- Pose output is not used as a real upper-body skeleton.
- No shoulder/elbow tracker state exists in `settings/data.json` or `utils/hand_sender.py`.
- Hand and tongue are tightly coupled to face/head image state, so migration must preserve `HeadImagePosition` or provide an equivalent face/head reference.

## 2. Useful C++ Sample Findings

### 2.1 ExpressionApp

Source: `cxx/example/AR-SDK-Samples/apps/ExpressionApp/ExpressionApp.cpp`

The sample uses:

```cpp
NvAR_Create(NvAR_Feature_FaceExpressions, &_featureHan)
NvAR_SetCudaStream(_featureHan, NvAR_Parameter_Config(CUDAStream), _stream)
NvAR_SetU32(_featureHan, NvAR_Parameter_Config(Temporal), _filtering)
NvAR_SetU32(_featureHan, NvAR_Parameter_Config(PoseMode), _poseMode)
NvAR_SetU32(_featureHan, NvAR_Parameter_Config(EnableCheekPuff), _enableCheekPuff)
NvAR_Load(_featureHan)
```

Important outputs:

```cpp
NvAR_Parameter_Output(BoundingBoxes)          -> NvAR_BBoxes
NvAR_Parameter_Output(Landmarks)              -> 126 NvAR_Point2f
NvAR_Parameter_Output(Landmarks3d)            -> 126 NvAR_Point3f
NvAR_Parameter_Output(LandmarksConfidence)    -> float[126]
NvAR_Parameter_Output(ExpressionCoefficients) -> float[exprCount]
NvAR_Parameter_Output(Pose)                   -> NvAR_Quaternion
NvAR_Parameter_Output(PoseTranslation)        -> NvAR_Vector3f
```

Per-frame path:

```text
CPU cv::Mat / NvCVImage wrapper
    -> NvCVImage_Transfer CPU image to GPU image
    -> NvAR_Run(FaceExpressions)
    -> expression coefficients / landmarks / pose are updated in output buffers
    -> normalize expression weights
```

ExpressionApp also has useful calibration logic:

```text
zero point = current neutral expression
scale = 1 / (1 - zero point)
y = 1 - pow(1 - max(x - zero, 0) * scale, exponent)
```

This should replace or augment the current Python face calibration UI. Do not blindly send raw Maxine coefficients without a mapping/calibration layer.

### 2.2 BodyTrackApp

Source: `cxx/example/AR-SDK-Samples/apps/BodyTrackApp/bodyEngine.cpp`

The sample uses:

```cpp
NvAR_Create(NvAR_Feature_BodyPoseEstimation, &keyPointDetectHandle)
NvAR_SetCudaStream(keyPointDetectHandle, NvAR_Parameter_Config(CUDAStream), stream)
NvAR_SetU32(keyPointDetectHandle, NvAR_Parameter_Config(BatchSize), batchSize)
NvAR_SetU32(keyPointDetectHandle, NvAR_Parameter_Config(Mode), nvARMode)
NvAR_SetU32(keyPointDetectHandle, NvAR_Parameter_Config(Temporal), bStabilizeBody)
NvAR_SetU32(keyPointDetectHandle, NvAR_Parameter_Config(UseCudaGraph), bUseCudaGraph)
NvAR_SetU32(keyPointDetectHandle, NvAR_Parameter_Config(FullBodyOnly), bFullBodyOnly)
NvAR_SetU32(keyPointDetectHandle, NvAR_Parameter_Config(PostprocessJointAngle), bPostProcessJointAngle)
NvAR_Load(keyPointDetectHandle)
```

Important outputs:

```cpp
NvAR_Parameter_Output(KeyPoints)           -> NvAR_Point2f[numBodies * numKeyPoints]
NvAR_Parameter_Output(KeyPoints3D)         -> NvAR_Point3f[numBodies * numKeyPoints]
NvAR_Parameter_Output(JointAngles)         -> NvAR_Quaternion[numBodies * numKeyPoints]
NvAR_Parameter_Output(KeyPointsConfidence) -> float[numBodies * numKeyPoints]
NvAR_Parameter_Output(BoundingBoxes)       -> NvAR_BBoxes
```

The sample names the 34 body keypoints as:

```text
0 pelvis
1 left_hip
2 right_hip
3 torso
4 left_knee
5 right_knee
6 neck
7 left_ankle
8 right_ankle
9 left_big_toe
10 right_big_toe
11 left_small_toe
12 right_small_toe
13 left_heel
14 right_heel
15 nose
16 left_eye
17 right_eye
18 left_ear
19 right_ear
20 left_shoulder
21 right_shoulder
22 left_elbow
23 right_elbow
24 left_wrist
25 right_wrist
26 left_pinky_knuckle
27 right_pinky_knuckle
28 left_middle_tip
29 right_middle_tip
30 left_index_knuckle
31 right_index_knuckle
32 left_thumb_tip
33 right_thumb_tip
```

For ExVR the first body migration target is keypoints 20-25 plus optional neck/torso:

```text
left_shoulder  = 20
right_shoulder = 21
left_elbow     = 22
right_elbow    = 23
left_wrist     = 24
right_wrist    = 25
neck           = 6
torso          = 3
```

## 3. Target Architecture

```text
                                      ┌─────────────────────────────────┐
                                      │              Python UI           │
                                      │ main.py / PyQt / config / hotkey │
                                      └─────────────────┬───────────────┘
                                                        │
                                                        │ camera frames RGB/BGR
                                                        ▼
┌────────────────────────────────────────────────────────────────────────────────────┐
│                                  Python Tracker                                     │
│ utils/tracking.py                                                                   │
│                                                                                      │
│  ┌──────────────────────────────┐      ┌─────────────────────────────────────────┐  │
│  │ MaxineBridge pybind11 module │      │ Python fallback / remaining trackers    │  │
│  │ cxx/exvr_maxine              │      │                                         │  │
│  │                              │      │ - Tongue PyTorch CNN                    │  │
│  │ - Face Expression            │      │ - current MediaPipe Hand, temporary     │  │
│  │ - Body Pose                  │      │ - later RTMPose-Hand backend            │  │
│  │ - CUDA streams               │      │ - pinch / finger gesture logic          │  │
│  │ - Maxine temporal filters    │      │                                         │  │
│  └──────────────┬───────────────┘      └──────────────────┬──────────────────────┘  │
│                 │                                         │                         │
│                 │ MaxineFrameResult                       │ Hand/Tongue results      │
│                 ▼                                         ▼                         │
│        ┌───────────────────────────────────────────────────────────┐                 │
│        │             Python state mapper / fusion layer             │                 │
│        │ tracker/maxine_adapter.py                                  │                 │
│        │                                                           │                 │
│        │ - map Maxine expressions -> g.data[BlendShapes]            │                 │
│        │ - map Maxine head pose -> g.data[Rotation/Position]        │                 │
│        │ - map Maxine upper body -> body tracker state              │                 │
│        │ - keep HeadImagePosition equivalent for tongue/hand depth  │                 │
│        │ - confidence gating, history hold, smoothing input         │                 │
│        └───────────────────────────────────────────────────────────┘                 │
└───────────────────────────────────────┬──────────────────────────────────────────────┘
                                        │ shared snapshots under g.data_lock
                                        ▼
┌────────────────────────────────────────────────────────────────────────────────────┐
│                              Python sender layer                                    │
│                                                                                      │
│  face_send_thread  -> UDP 11111 VRCFT BlendShapes                                    │
│  hmd_send_thread   -> UDP 4242 HMD pose                                              │
│  vmt_send_thread   -> OSC 39570 VMT trackers                                         │
│                                                                                      │
│  VMT tracker ids proposal:                                                           │
│    1 left hand / wrist                                                               │
│    2 right hand / wrist                                                              │
│    3 left shoulder                                                                   │
│    4 right shoulder                                                                  │
│    5 left elbow                                                                      │
│    6 right elbow                                                                     │
│    optional 7 chest / torso                                                          │
└────────────────────────────────────────────────────────────────────────────────────┘
```

## 4. Process Boundary Decision

Use an in-process pybind11 module, not a separate C++ process.

Reasoning:

- The user explicitly wants pybind11.
- Avoids camera duplication and IPC serialization.
- Python can keep one camera capture thread and pass the frame to C++.
- C++ can copy CPU frame into NvCV GPU image internally, run Maxine, then return compact vectors.
- Python remains the orchestration layer and can keep current UI/sender code.

Important pybind11 rule:

- Release the GIL while running CUDA / NvAR inference.
- Reacquire the GIL only when returning Python objects.
- Do not expose raw NvAR pointers to Python.
- Return plain value objects: lists, dict-like structs, or numpy arrays with owned memory.

## 5. Proposed C++ Module

New directory:

```text
cxx/exvr_maxine/
    CMakeLists.txt
    pybind_module.cpp
    maxine_bridge.h
    maxine_bridge.cpp
    maxine_face.h
    maxine_face.cpp
    maxine_body.h
    maxine_body.cpp
    maxine_types.h
```

Build output:

```text
exvr_maxine.pyd
```

Python import:

```python
import exvr_maxine
```

### 5.1 C++ Value Types

```cpp
struct Vec2 {
    float x;
    float y;
};

struct Vec3 {
    float x;
    float y;
    float z;
};

struct Quat {
    float x;
    float y;
    float z;
    float w;
};

struct FaceResult {
    bool detected;
    uint64_t frame_id;
    std::vector<float> expressions;
    std::vector<Vec2> landmarks2d;        // 126
    std::vector<Vec3> landmarks3d;        // 126
    std::vector<float> landmark_confidence;
    Quat head_rotation;
    Vec3 head_translation;
};

struct BodyResult {
    bool detected;
    uint64_t frame_id;
    int num_keypoints;                    // expected 34
    std::vector<Vec2> keypoints2d;
    std::vector<Vec3> keypoints3d;
    std::vector<Quat> joint_angles;
    std::vector<float> confidence;
    int selected_body_index;
};

struct MaxineFrameResult {
    uint64_t frame_id;
    FaceResult face;
    BodyResult body;
};
```

### 5.2 pybind11 API

```python
bridge = exvr_maxine.MaxineBridge(
    model_dir="...",
    width=640,
    height=480,
    enable_face=True,
    enable_body=True,
    face_pose_mode=1,
    body_mode=0,
    temporal=True,
    use_cuda_graph=True,
    body_fullbody_only=False,
    body_postprocess_joint_angle=True,
)

result = bridge.process_bgr(frame_bgr)
# or result = bridge.process_rgb(frame_rgb)
bridge.close()
```

Recommended methods:

```text
MaxineBridge.__init__(config)
MaxineBridge.process_bgr(np.ndarray uint8 HxWx3 contiguous) -> MaxineFrameResult
MaxineBridge.process_rgb(np.ndarray uint8 HxWx3 contiguous) -> MaxineFrameResult
MaxineBridge.set_face_enabled(bool)
MaxineBridge.set_body_enabled(bool)
MaxineBridge.set_temporal(bool)
MaxineBridge.set_camera_intrinsics(focal, cx, cy)
MaxineBridge.close()
```

The bridge should internally own:

```text
CUstream
NvCVImage CPU wrapper per frame
NvCVImage GPU input image for face
NvCVImage GPU input image for body
NvAR FaceExpressions feature handle
NvAR BodyPoseEstimation feature handle
output buffers reused every frame
```

Do not allocate output vectors every frame if avoidable. Keep C++ buffers and copy into result structs only after `NvAR_Run`.

## 6. Python Integration Plan

### 6.1 Replace face/pose initialization

Current:

```text
utils/tracking.py
    _ensure_face() -> initialize_face() MediaPipe
    _ensure_pose() -> initialize_pose() ONNX Runtime
```

Target:

```text
utils/tracking.py
    _ensure_maxine()
        creates g.maxine_bridge
        configures face/body from g.config

    process_frames(image_rgb)
        if Maxine face/body enabled:
            result = g.maxine_bridge.process_rgb(image_rgb)
            apply_maxine_result(result)
        if Python hand enabled:
            g.hand_detector.detect_async(image_rgb)
        if tongue enabled:
            run tongue from Maxine landmarks or from a lightweight face ROI path
```

The old MediaPipe face and ONNX pose should remain as fallback initially:

```text
Tracking.Face.backend = "maxine" | "mediapipe"
Tracking.Pose.backend = "maxine" | "onnx"
```

During migration use default:

```text
Face.backend = "maxine"
Pose.backend = "maxine"
Hand.backend = "mediapipe"
Tongue.backend = "python"
```

### 6.2 New mapper module

New file:

```text
tracker/maxine/maxine_adapter.py
```

Responsibilities:

```text
apply_maxine_face(face_result)
apply_maxine_body(body_result)
apply_maxine_result(frame_result)
```

Mapper should be the only Python code that understands Maxine index layouts.

### 6.3 Face mapping

Current face sender expects `g.data["BlendShapes"]` in the existing order from `settings/data.json`.

ExpressionApp returns Maxine expression coefficients in SDK order. We need an explicit mapping file:

```text
settings/maxine_face_mapping.json
```

Shape:

```json
{
  "source": "nvidia_maxine_face_expressions",
  "target": "ExVR/VRCFT BlendShapes",
  "items": [
    {"target": "BrowDownLeft", "source_index": 0, "scale": 1.0, "offset": 0.0, "invert": false},
    {"target": "JawOpen", "source_index": 17, "scale": 1.0, "offset": 0.0, "invert": false}
  ]
}
```

Do not rely on equal list order unless verified against the SDK expression definition. The sample README points to ARKit blendshape conversion in the SDK programming guide, so the first implementation should log expression count and names if available, or keep a manually verified mapping.

Python write path:

```python
with g.data_lock:
    for item in mapping:
        g.data["BlendShapes"][target_index]["v"] = remapped_value
    g.face_version += 1
```

Keep tongue override:

```text
BlendShapes[52] tongueOut
BlendShapes[62] tongueX
BlendShapes[63] tongueY
```

Tongue should still be allowed to overwrite these three channels after Maxine face values are applied.

### 6.4 Head pose mapping

ExpressionApp gives:

```text
head_rotation: quaternion x,y,z,w
head_translation: x,y,z
```

Current Python HMD sender expects Euler values in `g.data["Rotation"]` and position in `g.data["Position"]`, then converts using:

```python
R.from_euler('xzy', [rot[1], rot[2], -rot[0]], degrees=True)
```

Recommended migration:

1. Short term: convert Maxine quaternion to the current Euler convention in `maxine_adapter.py`, write current `Rotation`/`Position` fields, keep `utils/sender.py` unchanged.
2. Long term: store quaternions directly and update sender to avoid Euler conversion.

Short-term adapter:

```text
Maxine Quat -> scipy Rotation -> Euler tuned to existing ExVR coordinate convention -> g.data["Rotation"]
Maxine Translation -> scale/offset -> g.data["Position"]
```

Add calibration parameters:

```json
"Maxine": {
  "Head": {
    "position_scale": [1.0, 1.0, 1.0],
    "position_offset": [0.0, 0.0, 0.0],
    "rotation_offset": [0.0, 0.0, 0.0],
    "coordinate_mode": "maxine_to_exvr_v1"
  }
}
```

### 6.5 Body mapping

BodyTrackApp provides 2D keypoints, 3D keypoints, confidence and joint angles.

Create new state keys in `settings/data.json`:

```text
LeftShoulderPosition / LeftShoulderRotation
RightShoulderPosition / RightShoulderRotation
LeftElbowPosition / LeftElbowRotation
RightElbowPosition / RightElbowRotation
ChestPosition / ChestRotation optional
```

For first implementation:

```text
position source: KeyPoints3D[20-25]
rotation source: JointAngles[20-25] if stable; otherwise derive from bone vectors
confidence source: KeyPointsConfidence[20-25]
```

Confidence policy:

```text
confidence >= high threshold -> write current frame
low threshold <= confidence < high threshold -> blend with history
confidence < low threshold -> hold last pose for N frames, then disable tracker
```

Suggested initial thresholds:

```json
"Maxine": {
  "Body": {
    "confidence_on": 0.35,
    "confidence_hold": 0.20,
    "hold_frames": 12,
    "position_scale": [1.0, 1.0, 1.0],
    "position_offset": [0.0, 0.0, 0.0],
    "send_shoulders": true,
    "send_elbows": true,
    "send_wrists": true,
    "send_chest": false
  }
}
```

The body adapter should choose one of two rotation modes:

```text
Mode A: use Maxine JointAngles directly.
Mode B: derive segment rotations from keypoint vectors:
    upper arm = elbow - shoulder
    forearm   = wrist - elbow
```

Start with Mode A if joint angles are stable. Keep Mode B as fallback because engine/character coordinate systems often need custom bone alignment.

## 7. VMT Communication Changes

Current `GloveControllerSender` only has:

```text
left_hand  -> VMT id 1, role 5
right_hand -> VMT id 2, role 6
```

VMT profile already contains shoulder and elbow tracker roles:

```text
TrackerRole_LeftShoulder
TrackerRole_RightShoulder
TrackerRole_LeftElbow
TrackerRole_RightElbow
```

Add a generic tracker sender:

```python
@dataclass
class TrackerTransform:
    index: int
    role: int
    position: tuple
    rotation: tuple
    enable: bool
```

Proposed indices and roles:

```text
index 1 role 5  left hand
index 2 role 6  right hand
index 3 role 9  left shoulder    verify exact VMT role code
index 4 role 10 right shoulder   verify exact VMT role code
index 5 role 11 left elbow       verify exact VMT role code
index 6 role 12 right elbow      verify exact VMT role code
index 7 role chest/waist optional
```

Important: verify VMT role numeric constants before implementation. The current code already uses 5/6 for left/right hand, but shoulder/elbow role numbers must match VMT driver expectations.

Generic OSC message:

```python
self.client.send_message(
    "/VMT/Joint/Driver",
    [
        tracker.index,
        tracker.role,
        0.0,
        x, y, z,
        qx, qy, qz, qw,
        "HMD",
    ],
)
```

Keep dedupe and keepalive logic identical to hand pose dedupe. Body trackers should not be sent at 60Hz if unchanged.

## 8. Hand Tracking Strategy

Hand capture remains in Python for phase 1.

Current hand module:

```text
tracker/hand/hand.py
    MediaPipe Hands CPU
    21 landmarks
    wrist rotation from hand world landmarks
    finger curl from landmark angles
    depth estimated by sklearn regression
    pinch hysteresis
```

Integration with Maxine body:

- Use Maxine wrist keypoints 24/25 as the authoritative wrist position when confidence is good.
- Use Python hand landmarks for finger curl and wrist orientation until RTMPose-Hand is ready.
- If Maxine body confidence for wrist is high, stop writing x/y hand position from MediaPipe hand; only write z/fingers/rotation from hand module or use Maxine wrist position entirely.
- Keep hand swap logic for MediaPipe until RTMPose replaces it.

Phase 2 RTMPose-Hand:

```text
Maxine body wrist / hand anchors
    -> crop hand ROI from original frame
    -> RTMPose-Hand ONNX/TensorRT 256x256
    -> 21 landmarks per hand
    -> finger curl / finger bone rotation
    -> VMT Skeleton Scalar or full skeleton if implemented
```

pybind11 can later expose a second module or extend `exvr_maxine`:

```python
rtm_hand = exvr_rtmpose.RTMPoseHand(model_path, backend="tensorrt")
left, right = rtm_hand.process(frame, left_roi, right_roi)
```

Do not block Maxine migration on RTMPose-Hand. Keep current hand path first.

## 9. Tongue Tracking Strategy

Tongue remains Python.

Current tongue code uses:

```text
face landmarks -> mouth ROI -> 32x32 grayscale crop -> PyTorch CNN -> tongue out/x/y
```

After replacing MediaPipe face, update ROI source:

```text
Maxine 126 landmarks or landmarks3d -> mouth corner / upper lip / lower lip indices -> mouth ROI
```

Needed task:

- Identify Maxine landmark indices corresponding to the current MediaPipe mouth points `[57, 287, 164, 18]`.
- Add `settings/maxine_landmark_mapping.json` for mouth ROI and eye/head reference points.
- Implement `mouth_roi_from_maxine_landmarks(rgb_image, maxine_landmarks2d)`.

Until landmark indices are verified, keep MediaPipe face fallback only for tongue if needed:

```text
Face backend = Maxine
Tongue ROI backend = Maxine landmarks if mapping exists, else lightweight MediaPipe face landmarks, else disable tongue
```

Long term, tongue should use Maxine landmarks so MediaPipe face can be removed completely.

## 10. Threading Model

Recommended phase-1 threading:

```text
Camera QThread
    reads frame
    creates tracking_image when preview is enabled
    calls Tracker.process_frames(tracking_image)

Tracker.process_frames
    MaxineBridge.process_rgb(frame) synchronous in C++ with GIL released
    apply_maxine_result(result)
    hand_detector.detect_async(frame) for Python hand worker
    tongue processing either in adapter or a small worker

HandWorker
    MediaPipe hand process
    writes hand/finger state

Sender threads
    unchanged split: face, hmd, vmt/body
```

Why synchronous Maxine call is acceptable:

- It is GPU/TensorRT/CUDA and should be low-latency.
- It replaces both MediaPipe face and ONNX pose work.
- pybind11 releases the GIL, so Python sender/hand worker can continue.
- Keeping one Maxine call per frame avoids extra queues and stale face/body mismatch.

If Maxine processing becomes too slow:

```text
Camera thread enqueues newest frame into MaxineQueue(maxsize=1)
MaxineWorker processes latest frame
Python uses latest Maxine result snapshot
```

Do this only after measuring, because async result lag can make face/body/hand fusion harder.

## 11. Shared State Model

Keep `g.data_lock` but avoid C++ writing Python globals directly.

Flow:

```text
C++ returns MaxineFrameResult
Python mapper validates and converts
Python mapper writes g.data/g.latest_data under short lock
Sender threads read snapshots under short lock
```

Do not let pybind11 code mutate `g.data` directly. That would mix Python locking, C++ exceptions and SDK lifetime management in the worst possible place.

## 12. Config Additions

Add to `settings/config.json`:

```json
"Tracking": {
  "Face": {
    "backend": "maxine"
  },
  "Pose": {
    "backend": "maxine",
    "enable": true
  },
  "Hand": {
    "backend": "mediapipe"
  },
  "Tongue": {
    "backend": "python_maxine_landmarks"
  },
  "Body": {
    "enable": true,
    "send_shoulders": true,
    "send_elbows": true,
    "send_wrists": true,
    "send_chest": false
  }
},
"Model": {
  "Maxine": {
    "enable": true,
    "model_dir": "",
    "camera_width": 640,
    "camera_height": 480,
    "temporal": true,
    "use_cuda_graph": true,
    "face_pose_mode": 1,
    "enable_cheek_puff": true,
    "body_mode": 0,
    "body_fullbody_only": false,
    "body_postprocess_joint_angle": true,
    "body_confidence_on": 0.35,
    "body_confidence_hold": 0.20,
    "body_hold_frames": 12
  },
  "RTMPoseHand": {
    "enable": false,
    "backend": "tensorrt",
    "model_path": "",
    "input_size": 256
  }
}
```

## 13. Migration Phases

### Phase 1: pybind11 skeleton and BodyTrack proof

Deliverables:

- Build `exvr_maxine.pyd`.
- Wrap BodyTrackApp core only.
- Python test script feeds one webcam frame and prints:
  - num keypoints
  - left/right shoulder/elbow/wrist 2D and 3D
  - confidence
  - joint angle quaternions

No sender changes yet.

### Phase 2: ExpressionApp wrapper

Deliverables:

- Wrap FaceExpressions.
- Return expression coefficients, 126 landmarks, head pose.
- Python test prints expression count and plots/logs top changing coefficients.
- Create initial `settings/maxine_face_mapping.json`.

### Phase 3: Python adapter integration

Deliverables:

- `tracker/maxine/maxine_adapter.py`.
- `utils/tracking.py` supports Maxine backend.
- Maxine face writes `BlendShapes`, `Rotation`, `Position`, `HeadImagePosition` equivalent.
- Existing face UDP sender works unchanged.
- Existing tongue still works through either Maxine mouth landmarks or fallback.

### Phase 4: Upper-body VMT output

Deliverables:

- Extend `utils/hand_sender.py` to generic tracker transforms.
- Add shoulder/elbow state.
- Send left/right shoulder and elbow to VMT.
- Add preview drawing for Maxine 34 keypoints.
- Confidence-based hold and disable policy.

### Phase 5: Hand fusion

Deliverables:

- Maxine wrist position becomes authoritative when confidence is high.
- Current MediaPipe hand provides finger curl and pinch.
- Remove old ONNX pose path from default config.

### Phase 6: RTMPose-Hand

Deliverables:

- Export/import RTMPose-Hand ONNX/TensorRT.
- Crop ROIs from Maxine wrists/body or previous hand boxes.
- Replace MediaPipe Hands.
- Keep Python finger mapping and VMT skeleton output.

### Phase 7: Cleanup

Deliverables:

- MediaPipe face disabled by default or removed after tongue ROI mapping is verified.
- ONNX pose removed from default path.
- Performance counters added for camera, Maxine face/body, hand, tongue, sender.
- Crash-safe close for all C++ SDK handles.

## 14. Risks and Decisions

### 14.1 Expression coefficient order

Risk: Maxine expression order may not match existing `settings/data.json` order.

Decision: use explicit mapping JSON, not positional blind copy.

### 14.2 Coordinate systems

Risk: Maxine 3D coordinates and VMT room coordinates will not match directly.

Decision: add calibration scale/offset/axis conversion layer in Python. Keep coordinate conversion out of C++ until stable.

### 14.3 VMT shoulder/elbow roles

Risk: numeric role ids for shoulder/elbow must match VMT driver.

Decision: verify from VMT documentation/source before hardcoding. Build generic sender so role numbers are config-driven.

### 14.4 Tongue ROI landmark indices

Risk: Maxine 126 landmark indices differ from MediaPipe indices.

Decision: create explicit landmark mapping file and visual debug overlay before removing MediaPipe face fallback.

### 14.5 GIL and blocking

Risk: C++ inference blocks Python camera/UI if pybind11 holds GIL.

Decision: every `process_*` binding must use `py::gil_scoped_release` around C++ inference.

### 14.6 SDK lifetime

Risk: SDK handles, CUDA stream and NvCVImage buffers can double-close or leak.

Decision: RAII wrappers in C++, `close()` idempotent, destructor catches no exceptions, Python `Tracker.stop()` calls bridge close explicitly.

## 15. First Implementation Checklist

1. Create `cxx/exvr_maxine` CMake project with pybind11.
2. Copy minimal BodyEngine code from BodyTrackApp, remove UI/video writing/drawing.
3. Copy minimal FaceExpressions code from ExpressionApp, remove renderer/UI/output video.
4. Define C++ result structs and pybind11 bindings.
5. Add `scripts/test_maxine_bridge.py` that opens one camera frame and prints result shapes.
6. Add `tracker/maxine/maxine_adapter.py` and mapping JSON files.
7. Add config backend switches.
8. Integrate Maxine into `utils/tracking.py` behind config flags.
9. Extend VMT sender for generic body trackers.
10. Add preview overlay for Maxine face/body landmarks.
11. Keep current Python hand/tongue enabled until RTMPose and Maxine tongue landmarks are validated.
