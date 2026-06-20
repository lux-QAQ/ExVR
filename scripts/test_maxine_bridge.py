from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2


def _add_dll_dir(path: Path) -> None:
    if os.name == "nt" and path.exists():
        os.add_dll_directory(str(path))


def _prepare_paths(args: argparse.Namespace) -> None:
    module_dir = args.module_dir.resolve()
    sdk_library_dir = args.sdk_library_dir.resolve() if args.sdk_library_dir else None
    model_dir = args.model_dir.resolve() if args.model_dir else None

    _add_dll_dir(module_dir)
    if sdk_library_dir:
        _add_dll_dir(sdk_library_dir)
        sdk_root = sdk_library_dir.parent if sdk_library_dir.name.lower() == "bin" else sdk_library_dir
        _add_dll_dir(sdk_root / "features" / "nvarbodydetection" / "bin")
        _add_dll_dir(sdk_root / "features" / "nvarbodyposeestimation" / "bin")
        _add_dll_dir(sdk_root / "features" / "nvarfaceboxdetection" / "bin")
        _add_dll_dir(sdk_root / "features" / "nvarlandmarkdetection" / "bin")
        _add_dll_dir(sdk_root / "features" / "nvarfaceexpressions" / "bin")

    if model_dir and model_dir.name.lower() == "models":
        sdk_root = model_dir.parent.parent
        _add_dll_dir(sdk_root / "bin")
        _add_dll_dir(sdk_root / "features" / "nvarbodydetection" / "bin")
        _add_dll_dir(sdk_root / "features" / "nvarbodyposeestimation" / "bin")
        _add_dll_dir(sdk_root / "features" / "nvarfaceboxdetection" / "bin")
        _add_dll_dir(sdk_root / "features" / "nvarlandmarkdetection" / "bin")
        _add_dll_dir(sdk_root / "features" / "nvarfaceexpressions" / "bin")

    sys.path.insert(0, str(module_dir))


def _open_frame(camera: int, width: int, height: int):
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read a frame from camera {camera}")
    if frame.shape[1] != width or frame.shape[0] != height:
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return frame


def main() -> int:
    arsdk_root_env = os.environ.get("ARSDK_ROOT")
    default_model_dir = Path(arsdk_root_env) / "bin" / "models" if arsdk_root_env else None
    default_sdk_library_dir = Path(arsdk_root_env) / "bin" if arsdk_root_env else None

    parser = argparse.ArgumentParser(description="Smoke test the unified Maxine face/body bridge.")
    parser.add_argument("--module-dir", type=Path, default=Path("cxx/exvr_maxine/build/Release"))
    parser.add_argument("--model-dir", type=Path, default=default_model_dir)
    parser.add_argument("--sdk-library-dir", type=Path, default=default_sdk_library_dir)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--face-only", action="store_true")
    parser.add_argument("--body-only", action="store_true")
    args = parser.parse_args()

    if args.model_dir is None or args.sdk_library_dir is None:
        parser.error("Set ARSDK_ROOT or pass both --model-dir and --sdk-library-dir")

    _prepare_paths(args)
    import exvr_maxine

    if args.sdk_library_dir:
        exvr_maxine.set_sdk_library_dir(str(args.sdk_library_dir.resolve()))

    config = exvr_maxine.MaxineBridgeConfig()
    config.model_dir = str(args.model_dir.resolve()) if args.model_dir else ""
    config.width = args.width
    config.height = args.height
    config.enable_face = not args.body_only
    config.enable_body = not args.face_only
    if not config.enable_face and not config.enable_body:
        raise ValueError("At least one of face or body must be enabled")

    bridge = exvr_maxine.MaxineBridge(config)
    frame = _open_frame(args.camera, args.width, args.height)
    result = bridge.process_bgr(frame)
    bridge.close()

    print(f"frame_id={result.frame_id}")
    if config.enable_face:
        face = result.face
        print(
            "face "
            f"detected={face.detected} "
            f"expressions={face.expression_count}/{len(face.expressions)} "
            f"landmarks={face.landmark_count}/{len(face.landmarks2d)} "
            f"boxes={len(face.boxes)}"
        )
        print(
            "head "
            f"rot=({face.head_rotation.x:.4f},{face.head_rotation.y:.4f},"
            f"{face.head_rotation.z:.4f},{face.head_rotation.w:.4f}) "
            f"pos=({face.head_translation.x:.4f},{face.head_translation.y:.4f},{face.head_translation.z:.4f})"
        )
        top = sorted(enumerate(face.expressions), key=lambda item: item[1], reverse=True)[:8]
        print("top_expressions=" + ",".join(f"{idx}:{value:.3f}" for idx, value in top))

    if config.enable_body:
        body = result.body
        print(
            "body "
            f"detected={body.detected} "
            f"keypoints={body.num_keypoints}/{len(body.keypoints2d)} "
            f"boxes={len(body.boxes)}"
        )
        for idx, name in ((20, "left_shoulder"), (21, "right_shoulder"), (22, "left_elbow"), (23, "right_elbow")):
            if idx < len(body.keypoints2d):
                point = body.keypoints2d[idx]
                conf = body.confidence[idx] if idx < len(body.confidence) else 0.0
                print(f"{idx:02d} {name:<14} 2d=({point.x:.1f},{point.y:.1f}) conf={conf:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
