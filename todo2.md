结论：当前 BodyTrackApp/Maxine body 数据没有被充分利用；左右手不一定在默认配置下反了，但存在明确的反手风险；C++ 输出基础数组大体正确，主要问题在 Python 映射/坐标系/发送层。
1. BodyTrack 数据是否充分利用
没有充分利用。
NVIDIA 文档确认 BodyPose 有 34 个 keypoints：pelvis、torso、neck、肩、肘、腕，以及 26-33 的手部辅助点。我们 C++ 侧确实取出了 keypoints2d、keypoints3d、joint_angles、confidence，见 [maxine_body.cpp (line 104)](E:/code/ExVR/cxx/exvr_maxine/src/maxine_body.cpp:104) 和 [maxine_body.cpp (line 176)](E:/code/ExVR/cxx/exvr_maxine/src/maxine_body.cpp:176)。
但 Python 侧只映射了 6 个点：
LeftShoulder: 20
RightShoulder: 21
LeftElbow: 22
RightElbow: 23
LeftWrist: 24
RightWrist: 25
位置在 [maxine_adapter.py (line 23)](E:/code/ExVR/tracker/maxine/maxine_adapter.py:23)。
而最后真正作为 body tracker 发送给游戏的只有肩和肘，因为 [sender.py (line 31)](E:/code/ExVR/utils/sender.py:31) 的 BODY_TRACKER_NAMES 只有 4 个 tracker，不包含 wrist/chest/torso/neck。腕部只在 use_maxine_wrist_position=true 时写到手的位置，见 [maxine_adapter.py (line 438)](E:/code/ExVR/tracker/maxine/maxine_adapter.py:438)。
所以目前浪费了：
torso/neck/pelvis，可用于胸/腰/身体基准
26-33 手部辅助点，可用于手 ROI、手腕朝向、手掌粗姿态
joint_angles，目前基本原样塞给 VMT，没有做 Maxine 坐标系到 VMT/SteamVR 坐标系的明确转换
多人/多目标 tracking 信息，C++ 目前只复制第 0 个 body
2. 左右手是否刚好反了
默认 flip_x=false，从静态代码看，Maxine Body 的索引本身没有反。BodyTrackApp 示例和官方文档都确认：
left wrist = 24
right wrist = 25
left elbow = 22
right elbow = 23
我们这里也一致。
但当前存在左右不一致风险：
UI 会在 tracking 前执行 flip_x，见 [ui/main_window.py (line 91)](E:/code/ExVR/ui/main_window.py:91)。
MediaPipe 手部代码会把 label 反过来用，见 [hand.py (line 346)](E:/code/ExVR/tracker/hand/hand.py:346)。
Maxine Body 不会根据 flip_x 反转左右，见 [maxine_adapter.py (line 23)](E:/code/ExVR/tracker/maxine/maxine_adapter.py:23)。
也就是说：如果你打开 Flip X，Maxine 腕部位置和 MediaPipe 手指输出很可能左右语义不一致。现在应该加一个统一的 input_is_mirrored / output_side_policy，所有后端都走同一套左右手转换，而不是各自硬编码。
3. C++ 端数据/定位点是否错误
C++ 端基础采集基本正确：创建 BodyPoseEstimation、设置 GPU stream、设置输入图、取 NumKeyPoints、输出 2D/3D/jointAngles/confidence，整体和 BodyTrackApp 示例一致。
但有几个正确性风险：
C++ 只选第 0 个 body：selected_body_index = 0，没有按最大 bbox、跟踪 ID 或中心最近选择，见 [maxine_body.cpp (line 165)](E:/code/ExVR/cxx/exvr_maxine/src/maxine_body.cpp:165)。
Python 用 neck/index 6 做 anchor，配置在 [config.json (line 238)](E:/code/ExVR/settings/config.json:238)。这适合上半身相对 HMD，但不是完整身体坐标。
body_position_scale 是经验值 [0.001, -0.001, -0.001]，见 [config.json (line 242)](E:/code/ExVR/settings/config.json:242)，没有显式说明 Maxine camera space 到 VMT/Unity space 的坐标变换。
joint_angles 被当成 tracker quaternion 发给 VMT，见 [maxine_adapter.py (line 483)](E:/code/ExVR/tracker/maxine/maxine_adapter.py:483) 和 [sender.py (line 194)](E:/code/ExVR/utils/sender.py:194)。这一步缺少坐标系转换/父骨骼局部旋转解释，可能导致肘/肩旋转方向不对。
send_chest 配置存在，但发送链路没有 chest tracker，对应功能目前实际未实现。
draw_pose_landmarks() 里用了 cv2 但 [pose.py (line 1)](E:/code/ExVR/tracker/pose/pose.py:1) 没有 import cv2，打开 body preview 时存在直接报错风险。
我建议下一步优先修两件事：先统一左右/镜像策略，再建立 MaxineBodySkeletonMapper，明确把 34 点和 joint angles 转成 ExVR 内部标准骨架快照，再由 VMT/VRChat 输出层消费。这样后面接胸、手腕、手部辅助点、校准和滤波都会顺很多。