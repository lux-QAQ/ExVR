# ExVR MANO 手部约束拟合方案

> 当前状态：TODO。MANO 只保留为方案和后续研究方向，暂时不接入 ExVR 运行框架、不出现在 UI 配置中，也不参与当前手部 tracking/发送链路。当前默认手部方案仍是 MediaPipe。

MANO 不应该替代 MediaPipe 做观测，而应该作为 MediaPipe 后面的姿态约束/修正层，把不稳定的 21 点转换成更符合人体结构的手指状态。

当前已存在官方 MANO v1.2 模型：

```text
models/mano_v1_2/
├─ __init__.py
├─ webuser/
└─ models/
   ├─ MANO_LEFT.pkl
   └─ MANO_RIGHT.pkl
```

## 结论

推荐架构：

```text
MediaPipe Hand
  ├─ 21 image landmarks
  ├─ 21 world landmarks
  └─ handedness / confidence
        ↓
MANO Fitter
  ├─ 固定 beta 手型参数
  ├─ 每帧只拟合 pose
  ├─ landmark loss
  ├─ anatomy loss
  ├─ temporal loss
  └─ pose prior
        ↓
阶段 1：稳定的 5 个 finger curl scalar
        ↓
当前 VMT / VRChat 输出

阶段 2：MANO local bone rotations
        ↓
SteamVR skeletal bone mapper
        ↓
完整 VRChat hand skeleton
```

最重要的边界：

- MediaPipe 负责检测和跟踪。
- MANO 负责“让手像一只真实的手”。
- 每帧不要优化 `beta`。`beta` 是个人手型，应在校准阶段固定。
- 当前 ExVR 发送的是 5 个 finger scalar，不是完整逐骨骼 rotation。因此第一阶段不要声称已经完全利用 MANO，只先用 MANO 得到更稳定的 curl。
- 完整利用 MANO 的价值，需要后续把 SteamVR skeletal rotation sender/driver 接出来。

## 官方代码分析

### `models/mano_v1_2/__init__.py`

这个文件只是包初始化文件，并提示 MANO/SMPL+H 的研究用途许可。它没有运行逻辑。

### `webuser/hello_world/MANO___hello_world.py`

官方示例使用：

```python
from webuser.smpl_handpca_wrapper_HAND_only import load_model

m = load_model("../../models/MANO_RIGHT.pkl", ncomps=6, flat_hand_mean=False)
m.betas[:] = ...
m.pose[:3] = ...
m.pose[3:] = ...
```

含义：

- `m.pose[:3]` 是手腕/全局方向。
- `m.pose[3:]` 是 PCA hand pose 系数，不是完整 45 维手指 axis-angle。
- `ncomps=6` 表示只用 6 个 PCA 分量控制整只手。
- `flat_hand_mean=False` 表示从 MANO 自带的自然手均值开始，而不是平手均值。
- 示例最后把 `m.r` 顶点写成 OBJ，只用于演示，不适合实时运行。

### `webuser/smpl_handpca_wrapper_HAND_only.py`

这个 wrapper 的关键逻辑：

```text
pose_coeffs = [global_rot(3), PCA_coeffs(ncomps)]
full_hand_pose = PCA_coeffs @ hands_components
fullpose = concat(global_rot, hands_mean + full_hand_pose)
```

它暴露给用户的 `m.pose` 是低维 PCA 参数，但真正驱动 LBS 的是 `fullpose`。

对 ExVR 的意义：

- 实时第一版可以拟合低维 PCA 参数，速度快，姿态更自然。
- 如果需要更细的每根手指控制，可以拟合 45 维 full hand pose，但必须有强约束，否则容易抖动/反关节。
- `hands_mean` 很重要。不要从全 0 手势硬拟合；用 MANO mean pose 或校准姿势作为初值更稳。

### `webuser/serialization.py`

这是直接加载完整 SMPL/MANO 参数的路径。它会：

```text
v_shaped = v_template + shapedirs @ betas
J = J_regressor @ v_shaped
v_posed = v_shaped + posedirs @ posemap(pose)
verts_core(...)
```

对 ExVR 的意义：

- `J_regressor` 根据当前固定手型算 16 个骨架关节。
- `posedirs` 是姿态 blendshape，和 pose 一起修正网格。
- 如果我们用 manotorch，它内部也会做同类 forward，只是换成 PyTorch autograd。

### `webuser/lbs.py`

`global_rigid_transformation` 做 MANO 的运动链：

```text
axis-angle pose
  → Rodrigues rotation matrices
  → kintree parent-child global transforms
  → A_global / Jtr
  → linear blend skinning vertices
```

输出里有：

- `Jtr` / `J_transformed`：变换后的关节点。
- `A_global`：每个关节的全局矩阵。
- `A`：扣除 rest joint offset 后的 skinning 矩阵。

对 ExVR 的意义：

- 逐骨骼 rotation 应来自 MANO pose 的局部旋转，或由 `A_global` 与 parent inverse 推导。
- 不要直接把 MANO 的 `transforms_abs` 当成 SteamVR 骨骼结构发送。SteamVR skeleton 的骨骼层级和 MANO 不完全一致，需要 mapper。

### 为什么不直接用官方 `webuser` 运行时

官方代码是老的 Python2/Chumpy 风格：

- 使用 `cPickle` 和 Python2 `print`。
- README 面向 OSX/Linux，不是现代 Windows 实时程序。
- Chumpy autograd 对实时每帧优化不友好。
- 当前 `exvr` 环境没有 `chumpy`，直接反序列化 MANO pkl 会失败。

所以官方代码只作为模型公式和字段含义参考。运行时建议用 `manotorch`，或者后续自己把 MANO forward 转成纯 PyTorch/C++。

## ExVR 当前手部链路

当前代码大致是：

```text
MediaPipe/RTMPose detection_result
        ↓
tracker.hand.hand_pred_handling
        ↓
get_hand_pose(world_landmarks)
        ↓
finger_handling(...)
        ↓
5 个 scalar:
thumb / index / middle / ring / pinky
        ↓
utils.hand_sender.send_finger
        ↓
/VMT/Skeleton/Scalar
```

当前输出不是完整骨骼旋转：

```text
/VMT/Skeleton/Scalar
  hand side
  finger index 1..5
  scalar value
```

因此 MANO 的接入必须分两期：

### Phase A：MANO 稳定当前 5 个 finger scalar

这是短期最现实、风险最低的方案。

输入：

```text
MediaPipe world landmarks 21x3
MediaPipe image landmarks 21x2
handedness
confidence
```

输出：

```text
ManoFitResult:
  valid: bool
  hand: Left/Right
  joints_21: np.ndarray
  local_rotation_matrices: np.ndarray
  finger_curl: tuple[float, float, float, float, float]
  confidence: float
```

接入点：

```text
tracker/hand/hand.py
  hand_pred_handling(...)
    world_landmarks = ...
    image_landmarks = ...
    if MANO enabled:
        fit = g.mano_fitter.fit(...)
        if fit.valid:
            finger_0..finger_4 = fit.finger_curl
        else:
            fallback to current finger_handling(...)
```

这样不会改动 sender 和 VMT 协议，能先验证 MANO 是否真的改善实际手感。

### Phase B：完整 SteamVR skeletal rotation

当 Phase A 稳定后，再做完整骨骼旋转输出：

```text
MANO local rotations
        ↓
SteamVRHandSkeletonMapper
        ↓
thumb/index/middle/ring/pinky metacarpal/proximal/middle/distal/tip
        ↓
SteamVR skeletal driver / 新 sender
```

这一步需要新增数据模型，而不是继续塞进 5 个 scalar。

## MANO 拟合目标

每帧只优化：

```text
global_orient: 3
hand_pose: 45 或 PCA ncomps
```

不要每帧优化：

```text
betas
```

`betas` 固定来源：

1. 默认全 0。
2. 或用户校准阶段拟合一次。
3. 或从配置读取固定值。

建议第一版：

```text
pose 表达：PCA 6 或 12 维
global_orient：拟合或由 Kabsch 初始化后轻微优化
betas：固定 0
iterations：3 或 4
```

原因：

- PCA 维度低，更快，更不容易产生奇怪手势。
- 当前输出只有 5 个 scalar，没必要一开始拟合 full 45 维。
- full 45 维可以作为 Phase B 的高级模式。

## 输入归一化

MediaPipe world landmarks 不是稳定的真实世界坐标。进入 MANO 前必须归一化：

```python
def normalize_hand_local(points):
    points = points.astype(np.float32).copy()
    points -= points[0]  # wrist

    palm_scale = np.linalg.norm(points[9])  # middle MCP
    palm_scale = max(float(palm_scale), 1e-5)

    return points / palm_scale, palm_scale
```

注意：

- landmark fitting 用局部坐标。
- wrist 位置和 SteamVR room 位置仍由现有 ExVR 逻辑处理，不交给 MANO。
- 深度/距离仍保留当前手腕位置估算或 Maxine wrist。

## 初始姿态

每只手维护一个 warm state：

```text
ManoHandState:
  pose
  global_orient
  beta
  last_local_rotations
  last_joints
  lost_frames
```

初始化策略：

1. 如果上一帧有效：直接 warm start。
2. 如果重新入镜：用 Kabsch 从掌心关键点初始化全局方向。
3. 如果完全失败：回到 MANO mean pose。

Kabsch 用这些稳定点：

```text
wrist: 0
index MCP: 5
middle MCP: 9
ring MCP: 13
pinky MCP: 17
```

不要用指尖初始化手掌方向，指尖最容易抖。

## Loss 设计

总损失：

```text
L =
  w_lm       * L_landmark
+ w_tip      * L_tip
+ w_palm     * L_palm
+ w_anatomy  * L_anatomy
+ w_prior    * L_pose_prior
+ w_temporal * L_temporal
+ w_2d       * L_2d_reprojection  # Phase B
```

### Landmark loss

MANO 输出的 21 点和 MediaPipe 21 点做 Huber loss：

```text
L_landmark = Huber(normalize(MANO_joints_21) - normalize(MediaPipe_world_21))
```

权重建议：

```text
wrist / MCP: 1.5
PIP / DIP: 1.0
tips: 2.0
```

指尖权重大一点，可以改善握拳和捏合。

### Palm loss

手掌比手指更稳定，应额外约束：

```text
PALM_IDS = [0, 5, 9, 13, 17]
```

这能减少整只手翻转、漂移和镜像误判。

### Anatomy loss

如果使用 `manotorch`：

```text
AxisLayerFK
AnatomyConstraintLossEE
```

用途：

- 限制 twist。
- 限制 spread。
- 限制 bend。
- 减少反关节、拇指穿掌、手指扭曲。

这部分是 MANO 比普通 landmark smoothing 更有价值的地方。

### Pose prior

PCA 模式：

```text
L_prior = ||pca_coeffs||^2
```

Full pose 模式：

```text
L_prior = ||hand_pose - hands_mean||^2
```

握拳不够深时，降低 `pose_prior_weight`。

### Temporal loss

不要直接对欧拉角做差。建议：

```text
L_temporal =
  geodesic_distance(R_t, R_{t-1})
```

第一版为了简单，也可以先用 axis-angle 差，但要控制权重。

### 2D reprojection loss

第二阶段再加：

```text
MANO 3D joints
  → camera intrinsics K
  → image plane
  → compare MediaPipe image landmarks
```

这需要相机内参。没有标定时不要强行加，否则可能把拟合拉歪。

## 参数建议

第一版实时参数：

```text
enabled = false by default
mode = pca
ncomps = 6 或 12
iterations = 3
lr = 0.025
landmark_weight = 1.0
tip_weight = 1.5
palm_weight = 1.2
anatomy_weight = 0.02
pose_prior_weight = 0.01
temporal_weight = 0.015
lost_reset_frames = 8
max_solve_ms = 4.0
```

调参：

| 现象 | 调整 |
| --- | --- |
| 手指仍然抖 | 增加 `temporal_weight` |
| 动作跟手慢 | 降低 `temporal_weight` 或 `iterations` |
| 手指反关节 | 增加 `anatomy_weight` |
| 握拳不够深 | 降低 `pose_prior_weight`，增加 tip 权重 |
| 拇指穿掌 | 增加 anatomy，给 thumb tips 更高权重 |
| 遮挡后姿态卡死 | 丢失超过 `lost_reset_frames` 后 reset |
| 左右手怪异 | 检查 handedness 镜像和 joint mapping |

## 高性能实时策略

不要在摄像头线程同步做多轮 MANO 优化。

推荐线程模型：

```text
camera thread
  ├─ MediaPipe async
  └─ hand_pred_handling receives result
        ↓ latest-only queue
MANO worker thread
  ├─ warm start
  ├─ max 3-4 iterations
  ├─ deadline budget
  └─ publish latest ManoFitResult snapshot
        ↓
hand output uses newest available fit
```

规则：

- 队列长度 1，只保留最新帧。
- worker 超时则返回上一帧稳定结果。
- 手丢失时不继续优化，逐帧衰减或 reset。
- 左右手状态分开，避免互相污染。
- 不持有 `g.data_lock` 做优化。只在读入/发布 snapshot 时短暂加锁。

CPU/GPU 建议：

- 第一版优先 CPU 或可配置 device。
- MANO 参数量很小，GPU kernel launch 可能不一定赚。
- 如果 PyTorch CUDA 已存在并且 Maxine GPU 负载不高，可以允许 `device=cuda`。
- 不要和 Maxine 同步阻塞同一线程。

## 依赖与模型路径

当前模型路径：

```text
models/mano_v1_2/models/MANO_LEFT.pkl
models/mano_v1_2/models/MANO_RIGHT.pkl
```

推荐运行时依赖：

```powershell
conda activate exvr
pip install "git+https://github.com/mattloper/chumpy.git"
pip install manotorch
```

但更推荐的工程做法：

```text
官方 webuser:
  只作参考/离线验证

manotorch:
  作为第一版运行时 fitter

未来 C++/TorchScript:
  用于高性能生产路径
```

MANO 模型许可限制非常重要：

- 不能把 MANO pkl 直接随软件商业分发。
- 模型管理 UI 应标记为 “manual/local model required”。
- downloader 不应该自动下载 MANO 官方 pkl，除非用户自己提供 URL 且许可允许。

## 建议新增配置

```json
{
  "Model": {
    "MANO": {
      "enable": false,
      "backend": "manotorch",
      "device": "cpu",
      "left_model_path": "models/mano_v1_2/models/MANO_LEFT.pkl",
      "right_model_path": "models/mano_v1_2/models/MANO_RIGHT.pkl",
      "mode": "pca",
      "ncomps": 6,
      "iterations": 3,
      "lr": 0.025,
      "landmark_weight": 1.0,
      "tip_weight": 1.5,
      "palm_weight": 1.2,
      "anatomy_weight": 0.02,
      "pose_prior_weight": 0.01,
      "temporal_weight": 0.015,
      "lost_reset_frames": 8,
      "max_solve_ms": 4.0
    }
  }
}
```

默认 `enable=false`，因为 MANO 是增强层，不应该影响基础追踪可用性。

## 建议新增文件

```text
tracker/hand/mano/
├─ __init__.py
├─ fitter.py
├─ mapping.py
├─ constraints.py
├─ result.py
└─ worker.py

tests/
├─ test_mano_model_paths.py
├─ test_mano_mapping.py
├─ test_mano_fitter_math.py
└─ test_mano_worker.py
```

职责：

```text
fitter.py
  load left/right model
  fit one hand
  maintain warm state

mapping.py
  MediaPipe 21 ↔ MANO 21 joint mapping
  MANO local rotations → finger curl scalar
  Phase B: MANO → SteamVR skeleton mapper

constraints.py
  Huber landmark loss
  temporal/geodesic loss
  optional anatomy loss wrapper

worker.py
  latest-only queue
  async solve
  publish snapshot

result.py
  ManoFitResult dataclass
```

## Joint mapping 必须单独验证

MediaPipe 顺序：

```text
0 wrist
1-4 thumb
5-8 index
9-12 middle
13-16 ring
17-20 pinky
```

MANO/manotorch 的 21 点顺序不要凭记忆硬写。必须通过测试确认：

```text
1. 加载 MANO_RIGHT/MANO_LEFT
2. 输出 neutral 21 joints
3. 根据 kintree 和 fingertip vertices 确认每根手指顺序
4. 建立 MP_TO_MANO / MANO_TO_MP
5. 用可视化或单测确认 thumb/index/middle/ring/pinky 没交换
```

如果 mapping 错，MANO 会看起来“努力但很怪”：手指互相拉扯、左右手反、拇指尤其异常。

## Finger curl 从 MANO 输出计算

Phase A 不直接发送 MANO rotation，而是转换成当前 5 个 scalar。

建议：

```text
thumb:
  综合 thumb MCP/PIP/DIP bend + thumb-index distance

index/middle/ring/pinky:
  每根手指 proximal/middle/distal flexion 加权
```

输出范围保持兼容当前系统：

```text
0.0 = 更弯曲/更接近触发
1.0 = 更伸直
```

为了兼容当前配置，可以保留旧逻辑作为 fallback：

```text
MANO fit valid:
  use mano_finger_curl
else:
  use current finger_handling(hand_pose)
```

## 完整骨骼旋转映射

Phase B 才做：

```text
MANO wrist
  → SteamVR wrist

MANO finger local rotations
  → SteamVR proximal / middle / distal

SteamVR metacarpal
  → 静态 rest spread 或从 MCP spread 推导

SteamVR tip
  → 继承 distal rotation
```

不要直接把 MANO 16 joints 一对一塞给 SteamVR。两者层级不同。

## 风险与预期

MANO 能改善：

- 握拳、半握拳更自然。
- 拇指更稳定。
- 单个 landmark 飘动不再让整根手指翻转。
- 短暂遮挡时不会立刻崩。
- 输出更适合后续骨骼 rotation。

MANO 不能解决：

- 单 RGB 看不到的真实深度。
- 手完全遮挡。
- 双手严重重叠。
- MediaPipe handedness 彻底识别错。
- 当前 sender 只有 5 scalar 导致的表达上限。

## 推荐开发顺序

1. 保持默认 MediaPipe。
2. 新增 MANO 配置，默认关闭。
3. 新增模型存在性检查：左右手 pkl 都必须存在。
4. 新增 `tracker/hand/mano/mapping.py`，先只做 mapping 单测。
5. 新增 `ManoFitResult` 和 fallback 逻辑，不改变 sender。
6. 新增 MANO worker，latest-only queue，避免阻塞摄像头线程。
7. Phase A：输出 5 个稳定 finger scalar。
8. 实测握拳、捏合、拇指、遮挡恢复。
9. 只有 Phase A 明显改善后，再做 Phase B skeletal rotation。

这条路线比较保守，但符合 ExVR 的实时要求：先把手感变稳，再逐步吃掉 MANO 的完整骨骼旋转能力。
