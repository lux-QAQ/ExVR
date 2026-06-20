**1. 队列是否需要加锁**

队列本身**不需要额外加锁**。

`queue.Queue(maxsize=1)` 已经是线程安全的，`put_nowait()` / `get_nowait()` 内部有锁。现在的 Hand/Pose 单帧队列模式是合理的：

- 摄像头线程：只投递最新帧
- worker 线程：只取最新帧推理
- 队列满时丢旧帧

这里真正需要注意的不是“队列锁”，而是**入队帧的内存引用**。

当前 `detect_async(image_rgb)` 入队的是同一个 `numpy.ndarray` 引用。主线程随后在 `show_image` 分支里可能对 `rgb_image` 画 landmark：

[main.py](E:/code/ExVR/main.py:87) 先 `process_frames(rgb_image)`  
随后 [main.py](E:/code/ExVR/main.py:88) 之后可能 `draw_*_landmarks(rgb_image)`

所以风险是：Hand/Pose worker 还没开始处理时，预览绘制已经修改了同一块图像内存。  
这不应该用队列锁解决，应该用**入队时复制帧**解决：

```python
g.hand_detector.detect_async(image_rgb.copy())
g.pose_detector.detect_async(image_rgb.copy())
```

如果非常在意拷贝成本，可以只在 `show_image == True` 时 copy；但从正确性看，异步 worker 最安全的是持有自己的帧副本。

Face 的 `mp.Image(..., data=image_rgb)` 也要谨慎。MediaPipe 可能内部持有/复制数据，但从代码层面不能完全依赖。若开启预览绘制，Face 也建议传入 copy 或在 `process_frames()` 前先拆分 `tracking_image` 和 `preview_image`。

**2. 多线程 / GPU 利用是否充分**

多线程利用：**比之前合理很多，但还不是满血高性能架构**。

现在已有这些线程/异步路径：

- 摄像头 QThread
- MediaPipe Face `LIVE_STREAM` async callback
- Hand worker thread
- Pose worker thread
- Smoothing thread
- Face/HMD/Hand 三个 sender thread
- Controller Flask/WebSocket/OSC threads

这已经能把摄像头采集、手部推理、姿态推理、发送分开，避免最大阻塞点。但仍有几个点：

- Face callback 里还跑舌头 PyTorch CPU 推理，Face callback 本身可能被 tongue 拖慢。
- Smoothing 是单线程 120Hz 全量扫描，不是 dirty-only。
- Sender 虽拆线程，但部分打包计算仍在 `data_lock` 内，会产生短时竞争。
- Python 线程受 GIL 影响，但 OpenCV、MediaPipe、ONNX Runtime、NumPy 大多会释放 GIL，所以当前多线程仍有实际收益。

GPU 利用：**不充分，当前主要只有 Pose 可能用 GPU**。

- Pose 使用 `onnxruntime-directml`，配置为 `DmlExecutionProvider` 时可走 DirectML GPU。
- MediaPipe Hands 使用 `mp.solutions.hands.Hands`，当前代码没有配置 GPU delegate，基本按 CPU 路径理解。
- MediaPipe FaceLandmarker 也没有显式 GPU delegate 配置。
- Tongue 模型是 PyTorch CPU，且 `torch.set_num_threads(1)`，没有 `.to("cuda")` / DirectML / ONNX。
- Hand depth 是 sklearn/joblib 模型，CPU，很轻。

所以结论是：**线程并行已经明显改善，但 GPU 只被 Pose 利用了；Face/Hand/Tongue 主要还是 CPU。**

**3. 是否加了过多锁导致异步性能下降**

锁的方向是对的，但现在有些锁的**范围偏大**，可能造成抖动，不一定是 CPU 平均占用高，而是实时线程偶发等待。

比较好的锁：

- Face/Hand/Pose/Hotkeys 写共享状态时短锁，合理。
- `Queue` 不额外加锁，合理。
- `RLock` 避免嵌套调用死锁，合理。

可能偏重的锁：

- [utils/sender.py](E:/code/ExVR/utils/sender.py:175) face sender 在锁内 `pack_data()`，会遍历并 `struct.pack` 全部 blendshape。量不大，但可以更好。
- [utils/sender.py](E:/code/ExVR/utils/sender.py:193) HMD sender 在锁内调用 `pack_hmd_data()`，里面有 `scipy Rotation`，这不该长期放锁内。
- [utils/sender.py](E:/code/ExVR/utils/sender.py:211) hand sender 在锁内调用 `handling_hand_data()`，里面也有 `scipy Rotation` 和 controller 状态组装，锁范围偏大。
- [utils/smoothing.py](E:/code/ExVR/utils/smoothing.py:79) smoothing 在锁内循环写多个通道，120Hz 下还能接受，但不是最优。

更好的模式是：

1. 锁内只做 snapshot：
   - 复制需要的数值
   - 复制 default/enable/shift 等轻量状态

2. 锁外做计算：
   - scipy Rotation
   - struct.pack
   - hand endpoint
   - smoothing delta 计算

3. 锁内提交结果：
   - 写回少量字段

也就是说，现在不是“锁太多”，而是**部分锁包住了计算**。这会让 Face callback、Hand worker、Smoothing、Sender 偶尔互相等锁。

**当前最重要的结论**

- 队列不需要加锁。
- 入队帧需要考虑 `.copy()`，这是数据正确性问题，不是锁问题。
- 多线程已经利用得比之前好，但 GPU 利用不充分，主要只有 Pose 可能上 GPU。
- 锁不是灾难，但 sender 和 smoothing 的锁粒度还能优化。
- 现在最值得下一步修的是：入队帧 copy、sender 锁内只 snapshot、trigger/button 增加 keepalive。

**4. 2026-06-20 当前修复状态**

已处理：

- 队列本身不加额外锁，继续使用 `Queue(maxsize=1)` 丢旧帧，保持摄像头线程不等待 worker。
- 预览绘制与追踪帧已经拆开：`show_image` 开启时使用 `tracking_image = rgb_image.copy()`，避免绘制 landmark 污染异步 worker 正在读取的帧。没有给 Hand/Pose 各自再复制一份，因为它们只读同一张 tracking frame，继续复制会增加内存带宽压力。
- Sender 已改成 Face/HMD/Hand 三个线程，并且锁内只做必要 snapshot/状态提交；`struct.pack`、`scipy Rotation`、OSC/UDP 发送都移到锁外，减少偶发等待。
- trigger/button/joystick/click/finger/hand OSC 都已加入变化去重与 keepalive，避免 60Hz 重复发送同样状态。
- Tongue PyTorch 模型支持 `Model.Tongue.device = "auto" | "cuda" | "cpu"`，默认 `auto`，CUDA 可用时会把模型和输入放到 GPU，并使用 `torch.inference_mode()`。
- Pose ONNX Runtime 会优先使用配置的 provider，例如 `DmlExecutionProvider`，不可用时自动回退 `CPUExecutionProvider`，避免没有 DirectML 的机器初始化失败。
- UI/hotkey/action/controller/face/hand/pose 对共享状态的写入已改成短锁，避免读写撕裂。

仍需观察：

- MediaPipe Face/Hands 当前仍按 CPU 路径运行。Python/Windows 下强行切 GPU delegate 风险较高，且可能引入额外拷贝和初始化问题，建议先保持 CPU，除非后续确认当前 MediaPipe 包稳定支持 GPU delegate。
- Smoothing 仍是 120Hz 单线程扫描，锁范围已经可控；如果后续仍有卡顿，再改 dirty-only 或按模块分组调度。
- Tongue 输入只有 32x32，GPU 不一定总比 CPU 快。`auto` 是保守选择，实际机器上如果 CUDA 启动/同步开销更大，可以把 `Model.Tongue.device` 改为 `"cpu"`。
