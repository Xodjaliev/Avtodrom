"""Build the TensorRT version of the YOLO model for this laptop's GPU.

TensorRT runs the same network 2-3x faster on an NVIDIA GPU (FP16, like the
normal run). The engine is tied to one GPU model, one TensorRT version and one
input size, so it is built here, once, and never committed.

The input size is the YOLO_IMGSZ-wide frame of a 16:9 camera (2560x1440 ->
960x544). processor.get_model() uses the engine automatically when its size
fits the video being processed, and the normal .pt model otherwise.

usage: venv\\Scripts\\python.exe tools\\build_trt.py [frame_width frame_height]
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import YOLO_IMGSZ, YOLO_MODEL  # noqa: E402
from processor import trt_engine_path, trt_input_shape  # noqa: E402


def main() -> None:
    fw, fh = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (2560, 1440)
    h, w = trt_input_shape(fw, fh, YOLO_IMGSZ)
    target = trt_engine_path(YOLO_MODEL, h, w)
    from ultralytics import YOLO
    print(f"Building {target.name} for {fw}x{fh} video (input {w}x{h}, FP16)...")
    out = YOLO(YOLO_MODEL).export(format="engine", imgsz=[h, w], half=True, device=0,
                                  dynamic=False, batch=1, verbose=False)
    shutil.move(str(out), str(target))
    print(f"Done: {target}")


if __name__ == "__main__":
    main()
