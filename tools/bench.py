"""Speed benchmark: how long will a recording take on THIS computer?

Runs the real lap-counting pipeline on the first N seconds of a video against a
throw-away database (your real DB and data folder are not touched), then prints
the processing speed and how long one hour of video would take. Optionally
compares YOLO input sizes so you can pick YOLO_IMGSZ for this machine.

    Windows:  venv\\Scripts\\python tools\\bench.py D:\\video\\D05.mp4
    macOS:    venv/bin/python tools/bench.py ~/video/D05.mp4 --seconds 60
    Compare sizes:  ... tools/bench.py video.mp4 --imgsz 640,960,1280

Settings come from .env as usual (DEVICE, YOLO_MODEL, YOLO_IMGSZ, ...), so the
numbers match what the worker will do with the same .env.
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="path to a recording")
    ap.add_argument("--seconds", type=float, default=120.0,
                    help="how much of the video to process (default 120 s)")
    ap.add_argument("--start", type=float, default=0.0, help="skip this many seconds first")
    ap.add_argument("--imgsz", default="", help="also time YOLO alone at these sizes, e.g. 640,960,1280")
    args = ap.parse_args()

    video = Path(args.video).expanduser()
    if not video.is_file():
        print(f"Video not found: {video}")
        return 2

    # Throw-away DB + data dir BEFORE importing project modules (they read env at import).
    tmp = Path(tempfile.mkdtemp(prefix="avtodrom-bench-"))
    os.environ["DATABASE_URL"] = f"sqlite:///{(tmp / 'bench.sqlite').as_posix()}"
    os.environ["DATA_DIR"] = str(tmp)
    os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)  # .env and yolov8*.pt are looked up here

    try:
        import cv2
        import config
        from db import ensure_tables, create_web_job
        from processor import process_video, get_device, get_model, stream_video_frames

        cap = cv2.VideoCapture(str(video))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        cap.release()
        device = get_device()
        print(f"Video: {video.name}  {w}x{h} @ {fps:.1f} fps")
        print(f"Device: {device} | model {config.YOLO_MODEL} | imgsz {config.YOLO_IMGSZ} | "
              f"analysed fps {config.FPS_FOR_PROCESSING} | plate OCR "
              f"{'on' if config.PLATE_OCR_ENABLED else 'off'} | body numbers {config.TARGET_CAR_NUMBERS or 'any'}")
        try:
            import torch
            if torch.cuda.is_available():
                print(f"GPU: {torch.cuda.get_device_name(0)}")
            elif str(device).startswith("cuda"):
                print("WARNING: DEVICE is cuda but torch has no CUDA - install the CUDA build of torch")
        except Exception:
            pass

        # Load the model and the OCR engine first, so start-up time is not counted.
        print("Loading model and OCR (not timed)...")
        t0 = time.time()
        get_model()
        from utils.plate_ocr import get_recognizer
        rec = get_recognizer()
        _ = rec.available
        print(f"  loaded in {time.time() - t0:.0f} s")

        if args.imgsz:
            _compare_imgsz(video, args, config, device, stream_video_frames, get_model)

        ensure_tables()
        job_id = "bench"
        create_web_job(job_id, str(video), video.name, source="bench")
        span = args.seconds
        print(f"\nFull pipeline on {span:.0f} s of video (from {args.start:.0f} s)...")
        # Full-width lines across the middle: we time the work, not the laps.
        mid = h // 2
        t0 = time.time()
        result = process_video(
            video_path=str(video), job_id=job_id,
            start_line=((0, mid - h // 10), (w, mid - h // 10)), start_direction=0,
            finish_line=((0, mid + h // 10), (w, mid + h // 10)), finish_direction=0,
            target_numbers=config.parse_car_numbers(config.TARGET_CAR_NUMBERS),
            max_seconds=args.start + span,
        ) if args.start == 0 else _run_from_offset(video, args, process_video, config, w, h, job_id)
        wall = time.time() - t0

        frames = int(span * config.FPS_FOR_PROCESSING)
        per_hour = wall / span * 3600
        print("\n=== Result ===")
        print(f"Processed {span:.0f} s of video in {wall:.0f} s "
              f"(~{frames / wall:.1f} analysed frames/s, {span / wall:.2f}x real time)")
        print(f"One hour of video would take about {_fmt(per_hour)}")
        print(f"(found {result.get('total_tracks', 0)} tracks / {result.get('total_laps', 0)} laps "
              f"with test lines - not a real lap count)")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_from_offset(video, args, process_video, config, w, h, job_id):
    """Benchmark a later part of the video: cut it to a temp file with ffmpeg."""
    import subprocess
    clip = Path(os.environ["DATA_DIR"]) / f"clip{video.suffix}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(args.start), "-i", str(video),
         "-t", str(args.seconds), "-c", "copy", str(clip)],
        check=True,
    )
    mid = h // 2
    return process_video(
        video_path=str(clip), job_id=job_id,
        start_line=((0, mid - h // 10), (w, mid - h // 10)), start_direction=0,
        finish_line=((0, mid + h // 10), (w, mid + h // 10)), finish_direction=0,
        target_numbers=config.parse_car_numbers(config.TARGET_CAR_NUMBERS),
    )


def _compare_imgsz(video, args, config, device, stream_video_frames, get_model):
    sizes = [int(s) for s in args.imgsz.split(",") if s.strip()]
    frames = []
    for f in stream_video_frames(str(video), target_fps=config.FPS_FOR_PROCESSING):
        frames.append(f["frame"])
        if len(frames) >= 40:
            break
    model = get_model()
    half = config.YOLO_HALF and str(device).startswith("cuda")
    print(f"\nYOLO alone on {len(frames)} frames:")
    for size in sizes:
        model.predict(frames[0], device=device, imgsz=size, half=half, verbose=False)  # warm-up
        t0 = time.time()
        boxes = 0
        for fr in frames:
            r = model.predict(fr, device=device, imgsz=size, half=half, verbose=False,
                              classes=config.VEHICLE_CLASSES, conf=config.TRACK_CONF)[0]
            boxes += 0 if r.boxes is None else len(r.boxes)
        dt = (time.time() - t0) / len(frames)
        print(f"  imgsz {size:>5}: {dt * 1000:6.0f} ms/frame, {boxes / len(frames):.1f} cars per frame")
    print("  More cars per frame at a bigger size = distant cars it was missing before.")


def _fmt(sec: float) -> str:
    sec = int(sec)
    h, m = sec // 3600, (sec % 3600) // 60
    return f"{h} h {m} min" if h else f"{m} min"


if __name__ == "__main__":
    sys.exit(main())
