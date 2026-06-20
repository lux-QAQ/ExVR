**推荐组合：NVIDIA Maxine AR SDK + RTMPose-Hand / 3D 手部补强。**

这是目前最适合“CUDA、本地实时、游戏角色驱动”的工程路线，不建议用单一全身模型同时承担脸、手、胳膊和表情。

### 1. 脸部表情、头姿：NVIDIA Maxine AR SDK

把 **Maxine AR SDK** 作为主面捕模型。它是 Tensor Core / CUDA / TensorRT 路线，直接输出：

* 126 个高质量人脸关键点；
* 3D 头部姿态；
* 53 个表情 Blendshape 系数；
* 眼睛视线；
* 3D 面部网格与表情系数，适合直接映射到角色 Morph Target / BlendShape。

SDK 本身就提供高质量模式、时序优化和表情校准能力；其表情系数明确面向驱动虚拟角色。([NVIDIA Docs][1])

对于 RTX 显卡，Maxine 的推理延迟很低。官方基准中，RTX 4090 上人脸表情估计约 0.76 ms、3D 身体姿态约 1.37 ms；实际端到端延迟仍会受摄像头采集、拷贝、渲染和游戏引擎影响。([NVIDIA Docs][1])

**适用前提：** NVIDIA Turing、Ampere 或 Ada 架构并带 Tensor Cores 的显卡。([NVIDIA Docs][1])

### 2. 胳膊、肩膀、上半身：继续用 Maxine 3D Body Pose

Maxine 的 3D Body Pose 能输出 34 个 2D/3D 关键点和 Joint Angles，包含肩、肘、腕等，直接适合作为角色上半身骨骼驱动输入。它还支持“上半身 + 全身”模式；桌面推流场景建议使用上半身高质量模式，并开启低置信度关节后处理。([NVIDIA Docs][2])

注意：它的手部只覆盖腕部与少量手指锚点，不是完整手指骨骼追踪，所以不能单靠它做高质量手部面捕。([NVIDIA Docs][3])

### 3. 手指：RTMPose-Hand，单独跑手部 ROI

手部建议单独使用 **RTMPose-m Hand 21-keypoint**：

* 每只手 21 个关键点；
* 输入裁成手部 ROI 后跑 256×256；
* 导出 ONNX，再编译 TensorRT FP16；
* 使用 Maxine 的手腕点或人体检测结果生成手部 ROI；
* 根据 21 点解算每根手指骨骼旋转，再用 IK 对齐腕关节。

RTMPose 官方提供 21 点手部模型、ONNX 模型和 TensorRT 部署路径；其手部模型以多套手部数据训练，适合作为工程化实时基础。([GitHub][4])

### 不建议作为主方案：RTMW / DWPose 一把梭

RTMW、DWPose 这类 whole-body 模型适合快速获得 133 点全身骨架，但对于直播面捕并不是最高质量解：

* 人脸只能得到关键点，不能直接得到可靠的表情 Blendshape；
* 手在全帧里通常像素太小，指尖稳定性逊于独立手部 ROI；
* 脸、手、上肢共享同一个输入分辨率，细节天然受限。

RTMW 更适合作为“快速原型”或多人全身捕捉方案，而不是高质量单人虚拟主播驱动核心。([GitHub][5])

### 推荐的最终管线

```text
摄像头 1080p60 / 4K60
        │
        ├─ Maxine Face Expression
        │    ├─ 53 Blendshape
        │    ├─ Head Pose
        │    └─ Gaze
        │
        ├─ Maxine 3D Upper-body Pose
        │    └─ Shoulder / Elbow / Wrist / Joint Angles
        │
        └─ RTMPose-Hand × 2
             └─ 21 landmarks per hand → finger bone rotations
```

角色侧做：

* 表情：每个 Blendshape 单独校准 neutral / min / max；
* 头部：四元数平滑，不要直接平滑 Euler Angle；
* 手臂：Maxine Joint Angles 为主，角色 IK 微调；
* 手指：用 21 点构建各指骨方向，腕部位置以 Maxine 输出为准；
* 遮挡时：按关键点置信度降权，保留短时历史姿态，不要瞬间归零。

### 真正“高质量 3D 手部”的边界

如果你只使用**单个 RGB 摄像头**，手指前后深度、手掌翻转、手指互相遮挡时的 3D 结果本质上都是估计，不可能完全稳定。

若你要的是接近动捕级别的手指 3D，可以在 RTMPose-Hand 之上尝试 HaMeR 或 ReJSHand 一类手部网格恢复模型：HaMeR 输出 MANO 3D 手部网格，对遮挡和复杂手势较强，但工程部署更重；ReJSHand 论文报告在 RTX 2080 Ti 上可达 72 FPS，不过更适合验证后再接入实时直播主链路。([geopavlakos.github.io][6])

**一句话选择：**

> **脸和胳膊用 NVIDIA Maxine AR SDK，手指用 RTMPose-Hand TensorRT；追求更强 3D 手势时再叠 HaMeR / ReJSHand。**

对于单人游戏推流面捕，这比 MediaPipe 全家桶或单模型 RTMW 更偏“高质量、低延迟、可直接驱动角色”。