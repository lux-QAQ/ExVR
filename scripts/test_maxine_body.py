import argparse
import os
import sys
from pathlib import Path

import cv2


BODY_NAMES = {
    20: "left_shoulder",
    21: "right_shoulder",
    22: "left_elbow",
    23: "right_elbow",
    24: "left_wrist",
    25: "right_wrist",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Smoke-test the exvr_maxine BodyTracker binding.")
    parser.add_argument("--module-dir", type=Path, default=None, help="Directory containing exvr_maxine.pyd")
    parser.add_argument("--model-dir", type=str, default="", help="AR SDK model directory")
    parser.add_argument("--sdk-library-dir", type=Path, default=None, help="Directory containing nvARPose.dll")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--mode", type=int, default=0, help="Maxine body mode: 0 high quality, 1 high performance")
    parser.add_argument("--fullbody-only", action="store_true")
    parser.add_argument("--no-temporal", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    dll_dirs = []
    if args.module_dir is not None:
        module_dir = args.module_dir.resolve()
        sys.path.insert(0, str(module_dir))
        dll_dirs.append(module_dir)

    sdk_library_dir = args.sdk_library_dir
    if sdk_library_dir is None and args.model_dir:
        model_dir = Path(args.model_dir).resolve()
        if model_dir.name.lower() == "models":
            sdk_library_dir = model_dir.parent
            sdk_root = model_dir.parent.parent
            dll_dirs.extend(
                [
                    sdk_root / "features" / "nvarbodyposeestimation" / "bin",
                    sdk_root / "features" / "nvarbodydetection" / "bin",
                ]
            )
    if sdk_library_dir is not None:
        dll_dirs.append(sdk_library_dir.resolve())

    if hasattr(os, "add_dll_directory"):
        seen = set()
        for dll_dir in dll_dirs:
            dll_dir = dll_dir.resolve()
            if dll_dir in seen or not dll_dir.exists():
                continue
            seen.add(dll_dir)
            os.add_dll_directory(str(dll_dir))

    import exvr_maxine

    if sdk_library_dir is not None:
        exvr_maxine.set_sdk_library_dir(str(sdk_library_dir.resolve()))

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read a frame from camera {args.camera}")

    if frame.shape[1] != args.width or frame.shape[0] != args.height:
        frame = cv2.resize(frame, (args.width, args.height), interpolation=cv2.INTER_LINEAR)

    cfg = exvr_maxine.BodyConfig()
    cfg.model_dir = args.model_dir
    cfg.width = args.width
    cfg.height = args.height
    cfg.mode = args.mode
    cfg.temporal = not args.no_temporal
    cfg.use_cuda_graph = not args.no_cuda_graph
    cfg.fullbody_only = args.fullbody_only
    cfg.postprocess_joint_angle = True

    tracker = exvr_maxine.BodyTracker(cfg)
    result = tracker.process_bgr(frame)
    tracker.close()

    print(f"detected={result.detected} frame_id={result.frame_id} num_keypoints={result.num_keypoints}")
    print(f"boxes={len(result.boxes)} selected_body_index={result.selected_body_index}")
    if result.boxes:
        box = result.boxes[0]
        print(
            "box0="
            f"x={box.x:.1f} y={box.y:.1f} w={box.width:.1f} h={box.height:.1f} conf={box.confidence:.3f}"
        )

    for idx, name in BODY_NAMES.items():
        if idx >= len(result.keypoints2d):
            continue
        p2 = result.keypoints2d[idx]
        p3 = result.keypoints3d[idx]
        q = result.joint_angles[idx]
        conf = result.confidence[idx] if idx < len(result.confidence) else 0.0
        print(
            f"{idx:02d} {name:15s} "
            f"2d=({p2.x:.1f},{p2.y:.1f}) "
            f"3d=({p3.x:.4f},{p3.y:.4f},{p3.z:.4f}) "
            f"quat=({q.x:.4f},{q.y:.4f},{q.z:.4f},{q.w:.4f}) "
            f"conf={conf:.3f}"
        )


if __name__ == "__main__":
    main()
