# exvr_maxine Phase 1

This directory contains the ExVR pybind11 bridge for NVIDIA Maxine AR SDK.

The current bridge wraps:

- C++23
- pybind11 module: `exvr_maxine`
- Python classes: `FaceTracker`, `BodyTracker`, `MaxineBridge`
- Input: `numpy.ndarray` `uint8` frame, shape `H x W x 3`
- Face output: expression coefficients, 126 2D/3D landmarks, landmark confidence, head pose and face boxes
- Body output: 2D keypoints, 3D keypoints, joint quaternions, confidence and body boxes

The implementation keeps SDK handles, CUDA stream, GPU input image and output buffers alive across frames. Per-frame work is limited to CPU->GPU image transfer, `NvAR_Run`, and copying compact result values. The pybind11 binding releases the Python GIL while running C++ inference.

## Configure

From the repo root:

```powershell
conda activate exvr
cmake -S cxx/exvr_maxine -B cxx/exvr_maxine/build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$env:CONDA_PREFIX/python.exe"
cmake --build cxx/exvr_maxine/build --config Release
```

The CMake project resolves NVIDIA AR SDK from `ARSDK_ROOT`. Set it as an environment variable:

```powershell
$env:ARSDK_ROOT = "E:/code/nv/ARSDK"
```

Or pass it explicitly:

```powershell
cmake -S cxx/exvr_maxine -B cxx/exvr_maxine/build -DARSDK_ROOT="E:/code/nv/ARSDK" -DPython_EXECUTABLE="$env:CONDA_PREFIX/python.exe" -DCMAKE_BUILD_TYPE=Release
```

`CMakeLists.txt` uses the sample repository's `FindARSDK.cmake` and `external` OpenCV target. pybind11 is downloaded through `FetchContent`.

## Smoke Test

After building, run:

```powershell
python scripts/test_maxine_body.py --module-dir cxx/exvr_maxine/build/Release --model-dir "<ARSDK model dir>"
python scripts/test_maxine_bridge.py --module-dir cxx/exvr_maxine/build/Release
```

If the module was copied elsewhere, point `--module-dir` at the directory containing `exvr_maxine.pyd`.
`test_maxine_bridge.py` reads `ARSDK_ROOT` by default; otherwise pass both `--model-dir` and `--sdk-library-dir`.
