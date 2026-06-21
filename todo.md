1. 预览修改分辨率和实际输入的一直,不再缩放
2. 在ui里面允许切换输入(所有的输入包括Maxine的输入)的分辨率
3. 在ui允许切换识别模型算法路径,默认采用Maxine
4. 在cxx\example\AR-SDK-Samples\apps\ExpressionApp中可以看到脸部追踪预览webcam左侧是人脸的关键点图,右侧是一个对照的表情的虚拟人脸图,我们的预览也做成这个样子
5. 给ui添加更多的可能的需要配置的参数
6. 检查各种可能的bug,特别是一致性问题,或者性能问题






Phase 1-4：已完成主线。
Phase 5：这轮完成了第一版 hand fusion，也就是 Maxine wrist 接管手部位置，MediaPipe 继续管手指/pinch。
Phase 6：还没完成，RTMPose-Hand 还没有接入。
Phase 7：还没完成，清理 MediaPipe face fallback、性能计数器、最终资源关闭审计还没做。
Tongue 的 Maxine landmark ROI 映射还没完全替换，所以现在 tongue 仍然可以走 MediaPipe fallback。



**结论**
还没有“所有阶段都完全完成”。当前是 Phase 1-5 基本完成，Phase 6/7 已经有框架和默认路径，但还不能算彻底闭环。

**阶段完成度**
- Phase 1-4：基本完成。C++ Maxine bridge、face/body wrapper、Python adapter、上半身 VMT 输出、预览/UI 都已经存在。
- Phase 5：基本完成。Maxine wrist 已接管手部位置，手指/pinch 继续走 hand 后端。
- Phase 6：部分完成。RTMPose-Hand 后端代码已接入，支持 TensorRT/CUDA/CPU provider、队列 worker、Maxine wrist ROI。但配置里 `Model.RTMPoseHand.model_path` 仍为空：[settings/config.json](E:/code/ExVR/settings/config.json:290)，所以默认实际会 fallback 到 MediaPipe Hands。也就是说“框架完成”，但“真正替换 MediaPipe Hands”还没完成。
- Phase 7：部分完成。MediaPipe face 默认已不再用于 Maxine face/head，tongue 默认走 Maxine landmarks：[settings/config.json](E:/code/ExVR/settings/config.json:79)。但 Maxine tongue landmark mapping 仍是可配置/待验证映射，不是已经经过真实 SDK 校准的最终版本。性能计数器和 crash-safe close 已做。

**性能/GPU/多线程**
整体方向是高性能的：Maxine face/body 在 C++ 中走 CUDA stream、CPU->GPU transfer、`NvAR_Run`，并且 pybind 释放 GIL：[cxx/exvr_maxine/src/pybind_module.cpp](E:/code/ExVR/cxx/exvr_maxine/src/pybind_module.cpp:241)。Body 还启用了 CUDA Graph 配置：[cxx/exvr_maxine/src/maxine_body.cpp](E:/code/ExVR/cxx/exvr_maxine/src/maxine_body.cpp:76)。

多线程也基本合理：camera/UI 线程负责取帧，Maxine 同步调用但释放 GIL；hand/pose/RTMPose 都是 `Queue(maxsize=1)` worker，能丢旧帧防延迟堆积：[tracker/hand/rtmpose_hand.py](E:/code/ExVR/tracker/hand/rtmpose_hand.py:159)。sender 分 face/hmd/vmt 线程，VMT hand/body/finger 也做了变化去重和 0.5s keepalive：[utils/hand_sender.py](E:/code/ExVR/utils/hand_sender.py:39)。

**仍然不够高性能/不够彻底的点**
1. RTMPose-Hand 默认没真正启用，因为模型路径为空，会回落到 MediaPipe。GPU 手部识别能力还没真正发挥。
2. Maxine face/body 当前在同一帧内顺序跑 face 再跑 body：[cxx/exvr_maxine/src/maxine_bridge.cpp](E:/code/ExVR/cxx/exvr_maxine/src/maxine_bridge.cpp:64)。虽然合理且低延迟，但不是最大化 GPU 并行。
3. `process_rgb` 里 Python 传 RGB，C++ 再 `cvtColor` 成 BGR；这是每帧一次 CPU 转换。可优化为 camera 直接保留 BGR 给 Maxine，preview 再转 RGB。
4. tongue 模型很小，但仍在 Python/PyTorch 路径，heatmap 后处理会 `.cpu().numpy()`：[tracker/face/tongue.py](E:/code/ExVR/tracker/face/tongue.py:282)。问题不大，但不是纯 GPU pipeline。
5. RTMPose-Hand 当前把 2D landmarks 伪装成 world landmarks，手腕旋转/深度仍不如真实 3D/专用后处理可靠。
6. MediaPipe fallback 仍保留，默认 RTMPose 模型缺失时会实际使用 MediaPipe Hands，所以“完全 Maxine/RTMPose 化”还差最后一截。

**优先级**
下一步最该做的是：配置真实 RTMPose-Hand ONNX/TensorRT 模型并验证输出解码，然后把默认 fallback 从“自动 MediaPipe”改成“明确提示模型缺失”。这一步完成后，Phase 6 才算真正完成，也才算手部 GPU 性能真正发挥出来。


1. 检查是否还存在图裁切/内存生命周期问题
2. 是否存在Maxine mouth ROI 索引错误
3. 是否完全正确利用了Maxine的所有的点映射最后给游戏
4. 是否还存在错误的缩放或者裁剪
5. 分析是否还有其他正确性问题

需要把它的 OpenGL mesh renderer 或等价 C++ 渲染器接进 pybind，这属于下一步较大组件。