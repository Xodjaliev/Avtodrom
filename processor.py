"""
Video Processing Pipeline for AvtoDrom Lap Counter - Version 3.

What changed vs v2 (and why)
----------------------------
1. LAP COUNTING is now geometric (sign-change of the line equation between the
   previous and current centroid). A car that jumps fully across the line in a
   single frame - common at 5 fps on a fast track - is now counted. The old v2
   state machine required N consecutive frames *after* the line and silently
   missed those cars.

2. PLATE RECOGNITION is now multi-frame + voting. Instead of one noisy read at
   the crossing frame, every track is read repeatedly while it is on camera and
   the readings are voted into a consensus plate (see utils/plate_ocr.py). After
   the whole video is processed, every lap of a track is reconciled to that
   track's final consensus plate, so the report is keyed by the real plate.

3. The report is per-car: PLATE -> number of laps (built from the DB after
   reconciliation).

Public API kept stable for worker.py and tests:
    detect_and_track_with_yolo, stream_video_frames, centroid, iou,
    line_side, line_crossed, LapCounter, read_plate, overlay_text,
    create_evidence_image, process_video.
"""
import cv2
import json
import os
import numpy as np
from ultralytics import YOLO
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Callable, Any, Generator
import logging
import time

from config import (
    DATA_DIR, EVIDENCE_DIR, LAP_LINE, MIN_LAP_TIME, MIN_TRACK_FRAMES,
    MIN_PLATE_CONFIDENCE, YOLO_MODEL, DETECTION_CONFIDENCE,
    VEHICLE_CLASSES, FPS_FOR_PROCESSING, CROSSING_DIRECTION,
    PLATE_READ_EVERY_N_FRAMES, PLATE_MIN_BBOX_HEIGHT,
    PLATE_MAX_SAMPLES_PER_TRACK,
    DEVICE, YOLO_IMGSZ, YOLO_HALF, PROGRESS_UPDATE_INTERVAL,
    TIMESTAMP_OCR_ENABLED, TIMESTAMP_OCR_REGION, TIMESTAMP_DATE_ORDER,
    TIMESTAMP_REFRESH_SEC,
    LINE_DEBOUNCE_SECONDS, MAX_LAP_TIME_SECONDS, DEBUG_VIDEO, DEBUG_VIDEO_DIR,
    MAX_STALE_FRAMES,
    LINE_ANCHOR, TRACK_REASSOC_SECONDS, TRACK_REASSOC_RADIUS,
    TRACK_REASSOC_RADIUS_PER_SEC, LINE_SEGMENT_MARGIN, MAX_ANCHOR_SPEED_PX_S,
    IDENTITY_MERGE_ENABLED,
    TRACKER_TYPE, TRACKER_REID, TRACK_CONF, TRACK_NEW_THRESH, TRACK_BUFFER_SEC,
    TRACK_MATCH_THRESH, AGNOSTIC_NMS,
    CAR_NUMBER_ENABLED, CAR_NUMBER_MIN_REL_HEIGHT, CAR_NUMBER_MIN_CONF, NUMBER_OCR_ASYNC,
    CAR_NUMBER_MIN_VOTES, CAR_NUMBER_MAX_SAMPLES, CAR_NUMBER_SINGLE_READ_CONF,
    CAR_NUMBER_CONFIRM_VOTES, CAR_NUMBER_MAX_ATTEMPTS, PLATE_OCR_ENABLED,
    CAR_NUMBER_REOPEN_ATTEMPTS, CAR_NUMBER_REOPEN_GROWTH,
    REAR_DIGIT_ENABLED, REAR_DIGIT_MIN_REL, REAR_DIGIT_MAX_REL, REAR_DIGIT_MIN_CONF,
    REAR_DIGIT_EVERY_N_FRAMES, CAR_NUMBER_SIDE_SCAN, YOLO_PRESCALE, YOLO_TENSORRT,
    YOLO_GPU_PREPROCESS,
    NUMBER_PAIRING_ENABLED, NUMBER_PAIR_MIN_SEC, NUMBER_PAIR_MAX_SEC,
    CAR_PHOTO_ENABLED, CAR_PHOTO_PADDING,
    TRUCK_GROUP_ENABLED, TRUCK_LABEL, TRUCK_CLASSES, TRUCK_MIN_SHARE, TRUCK_MIN_FRAMES,
    IDLE_SKIP_ENABLED, IDLE_AFTER_SEC, IDLE_PROBE_SEC, MOTION_PIXEL_DELTA, MOTION_MIN_PIXELS,
    IDLE_MASK_REGION,
)
from utils.idle_gate import IdleGate
from db import upsert_car, record_lap, update_track_plate, get_car_lap_summary, utcnow
from utils.plate_ocr import get_recognizer, PlateVoter, CarNumberVoter
from utils.device import resolve_device
from utils.timestamp_ocr import ClockEstimator
# Lap geometry + counters live in a torch-free module so they can be unit-tested.
from lap_logic import (
    centroid, anchor_point, iou, line_side, line_crossed, LapCounter,
    StartFinishCounter, CarState, format_timestamp_hms, format_clock,
    format_duration,
)
from identity import (
    TrackStitcher, merge_identities, pair_by_identity, unpaired_of_known_cars,
    open_starts_of_known_cars,
)

# Lazy model loading
_model = None
_engines: Dict[str, YOLO] = {}


def get_model() -> YOLO:
    """Get or initialize YOLO model with tracking enabled."""
    global _model
    if _model is None:
        _model = YOLO(YOLO_MODEL)
    return _model


def trt_input_shape(frame_w: int, frame_h: int, imgsz: int) -> Tuple[int, int]:
    """(h, w) YOLO actually sees for this frame: long side imgsz, the other
    side rounded up to the network stride (2560x1440 at 960 -> 544x960)."""
    scale = imgsz / float(max(frame_w, frame_h))
    h, w = frame_h * scale, frame_w * scale
    return int(np.ceil(h / 32.0) * 32), int(np.ceil(w / 32.0) * 32)


def trt_engine_path(model_path: str, h: int, w: int) -> Path:
    """Where tools/build_trt.py puts the engine for this model and input size."""
    p = Path(model_path)
    return p.with_name(f"{p.stem}_{h}x{w}_fp16.engine")


def get_model_for(frame_w: int, frame_h: int, device: str, logger=None) -> Tuple[YOLO, Any]:
    """(model, imgsz) for a video of this size: the TensorRT engine when one
    was built for exactly this input (2-3x faster), else the normal model."""
    if YOLO_TENSORRT and str(device).startswith("cuda") and frame_w and frame_h:
        h, w = trt_input_shape(frame_w, frame_h, YOLO_IMGSZ)
        path = trt_engine_path(YOLO_MODEL, h, w)
        if path.exists():
            try:
                if str(path) not in _engines:
                    _engines[str(path)] = YOLO(str(path), task="detect")
                if logger:
                    logger.info(f"YOLO: TensorRT engine {path.name} (input {w}x{h})")
                return _engines[str(path)], [h, w]
            except Exception as e:  # missing/old TensorRT: the normal model still works
                if logger:
                    logger.warning(f"TensorRT engine {path.name} not usable ({e}); using {YOLO_MODEL}")
    return get_model(), YOLO_IMGSZ


def get_device() -> str:
    """Resolve the compute device once (auto -> cuda/mps/cpu)."""
    return resolve_device(DEVICE)


# ============ Video Streaming ============

# Frames decoded ahead of the analysis loop. One 2560x1440 frame is ~11 MB,
# so 16 frames cost ~180 MB of RAM - and keep the GPU fed while the CPU
# decodes the next frames in parallel.
PREFETCH_FRAMES = 16


def stream_video_frames(
    video_path: str,
    target_fps: float = None,
    logger: Optional[logging.Logger] = None,
    prefetch: int = PREFETCH_FRAMES,
    yolo_size: Optional[int] = None,
) -> Generator[Dict[str, Any], None, None]:
    """Like _decode_frames, but decodes in a background thread.

    Video decoding (CPU) used to alternate with YOLO/OCR (GPU), so each one
    sat idle while the other worked. OpenCV releases the GIL while decoding,
    so a reader thread runs truly in parallel with the analysis loop.
    The order of frames and their contents are exactly the same.
    yolo_size: also hand over a copy shrunk for YOLO (see _decode_frames).
    """
    if not prefetch or prefetch <= 0:
        yield from _decode_frames(video_path, target_fps, logger, yolo_size)
        return

    import queue
    import threading

    q: "queue.Queue" = queue.Queue(maxsize=prefetch)
    stop = threading.Event()
    _END = object()

    def _put(item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _reader() -> None:
        try:
            for info in _decode_frames(video_path, target_fps, logger, yolo_size):
                if not _put(info):
                    return
            _put(_END)
        except BaseException as e:  # hand the error to the consumer
            _put(e)

    t = threading.Thread(target=_reader, name="frame-reader", daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is _END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        # Consumer finished early (max_seconds, stop button, error): let the
        # reader exit and release the video file.
        stop.set()
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass
        t.join(timeout=5)


def _decode_frames(
    video_path: str,
    target_fps: float = None,
    logger: Optional[logging.Logger] = None,
    yolo_size: Optional[int] = None,
) -> Generator[Dict[str, Any], None, None]:
    """
    Stream frames from video without saving to disk.

    Memory-efficient generator that yields one frame at a time, so multi-hour
    CCTV recordings process in constant memory. Timestamps come from the
    container PTS (CAP_PROP_POS_MSEC) for accurate lap times.

    Yields dicts with: frame (BGR), frame_idx, timestamp_sec, original_frame_idx.
    With yolo_size also 'yolo_frame' (the frame shrunk so its long side is
    yolo_size - what YOLO would do itself) and 'yolo_scale' (yolo/frame px):
    shrinking a 2560x1440 frame costs ~7 ms of CPU, done here it runs in the
    reader thread while the GPU works on the previous frame.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"Video: {video_fps:.2f} fps, {total_frames} frames")

    # Frame interval for downsampling to target_fps.
    frame_interval = 1
    if target_fps and video_fps and target_fps < video_fps:
        frame_interval = max(1, int(round(video_fps / target_fps)))
        logger.info(f"Processing every {frame_interval} frames (~{target_fps} fps)")

    # Expected number of frames we will actually process (for progress %).
    expected_total = (total_frames // frame_interval) if total_frames > 0 else 0

    frame_count = 0
    processed_count = 0
    try:
        while True:
            # Only every frame_interval-th frame is analysed. grab() advances
            # the stream without converting the frame to a BGR image, which on
            # 2K/4K CCTV video is a large share of the decode cost; retrieve()
            # does the conversion only for the frames we actually use.
            if not cap.grab():
                break
            if frame_count % frame_interval != 0:
                frame_count += 1
                continue
            ret, frame = cap.retrieve()
            if not ret:
                break

            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            # Some CCTV streams report 0 PTS; fall back to frame math.
            if timestamp_ms and timestamp_ms > 0:
                timestamp_sec = timestamp_ms / 1000.0
            elif video_fps and video_fps > 0:
                timestamp_sec = frame_count / video_fps
            else:
                timestamp_sec = 0.0

            if frame_count % frame_interval == 0:
                info = {
                    'frame': frame,
                    'frame_idx': processed_count,
                    'timestamp_sec': timestamp_sec,
                    'original_frame_idx': frame_count,
                    'expected_total': expected_total,
                }
                if yolo_size:
                    fh, fw = frame.shape[:2]
                    scale = yolo_size / float(max(fh, fw))
                    if scale < 1.0:
                        # Same interpolation as ultralytics' own letterbox.
                        info['yolo_frame'] = cv2.resize(
                            frame, (round(fw * scale), round(fh * scale)),
                            interpolation=cv2.INTER_LINEAR,
                        )
                        info['yolo_scale'] = scale
                yield info
                processed_count += 1
                if processed_count % 500 == 0:
                    progress = (frame_count / total_frames * 100) if total_frames > 0 else 0
                    logger.info(f"Progress: {frame_count}/{total_frames} frames ({progress:.1f}%)")

            frame_count += 1
    finally:
        cap.release()
        logger.info(f"Stream complete: {processed_count} frames processed")


class ProcessingCancelled(Exception):
    """Raised inside process_video when the user stopped the job from the UI."""


# ============ Detection & Tracking ============

def build_tracker_config(out_dir: Optional[Path] = None) -> str:
    """
    Write the tuned ultralytics tracker YAML for this run and return its path.

    Why a generated file: track_buffer is in FRAMES and the tracker assumes
    30 fps, so the seconds we actually want (TRACK_BUFFER_SEC) depend on our
    sampling rate. The other values encode the accuracy fixes:
      - track_low_thresh = TRACK_CONF: boxes down to 0.1 keep tracks alive
        through blur / partial occlusion (ByteTrack's second stage);
      - new_track_thresh = TRACK_NEW_THRESH: junk never STARTS a track;
      - gmc_method none: the CCTV camera is static; motion compensation off.
    """
    ttype = TRACKER_TYPE if TRACKER_TYPE in ("bytetrack", "botsort") else "bytetrack"
    frames = max(10, int(round(TRACK_BUFFER_SEC * max(1, FPS_FOR_PROCESSING))))
    reid = bool(TRACKER_REID and ttype == "botsort")
    lines = [
        f"tracker_type: {ttype}",
        "track_high_thresh: 0.25",
        f"track_low_thresh: {TRACK_CONF}",
        f"new_track_thresh: {TRACK_NEW_THRESH}",
        f"track_buffer: {frames}",
        f"match_thresh: {TRACK_MATCH_THRESH}",
        "fuse_score: true",
        "gmc_method: none",
        "proximity_thresh: 0.5",
        "appearance_thresh: 0.8",
        f"with_reid: {'true' if reid else 'false'}",
        "model: auto",
    ]
    out_dir = Path(out_dir) if out_dir is not None else Path(DATA_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"tracker_{ttype}.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def gpu_letterbox_fits(img_shape, imgsz, stride: int = 32) -> bool:
    """True when ultralytics' letterbox would only PAD this image (no resize):
    then gpu_letterbox gives identical pixels. Otherwise use the CPU path."""
    h, w = img_shape[:2]
    H, W = int(np.ceil(h / stride)) * stride, int(np.ceil(w / stride)) * stride
    if isinstance(imgsz, (list, tuple)):      # fixed input (TensorRT engine)
        # scale = min(H/h, W/w) is exactly 1 only when one side already fits.
        return (int(imgsz[0]), int(imgsz[1])) == (H, W) and (h == H or w == W)
    return max(h, w) == int(imgsz)            # .pt model: rect letterbox, long side = imgsz


def gpu_letterbox(img: np.ndarray, device, half: bool, stride: int = 32):
    """BGR uint8 HxWx3 -> normalised RGB BCHW tensor on `device`, padded to a
    multiple of `stride` exactly like ultralytics' LetterBox (centre padding,
    value 114, no resize). Returns (tensor, top_pad, left_pad)."""
    import torch
    import torch.nn.functional as F
    h, w = img.shape[:2]
    dh = (int(np.ceil(h / stride)) * stride - h) / 2
    dw = (int(np.ceil(w / stride)) * stride - w) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    x = torch.from_numpy(np.ascontiguousarray(img)).to(device)
    x = x.flip(-1).permute(2, 0, 1).unsqueeze(0)            # BGR HWC -> RGB BCHW
    if top or bottom or left or right:
        x = F.pad(x, (left, right, top, bottom), value=114)
    x = x.half() if half else x.float()
    x /= 255
    return x.contiguous(), top, left


def detect_and_track_with_yolo(
    frame: np.ndarray,
    model: YOLO,
    device: str = "cpu",
    imgsz: int = 640,
    half: bool = False,
    tracker: str = "bytetrack.yaml",
    conf: Optional[float] = None,
    yolo_frame: Optional[np.ndarray] = None,
    yolo_scale: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    Detect and track vehicles using YOLO's built-in ByteTrack / BoT-SORT.

    Returns a list of detections, each with bbox [x1,y1,x2,y2], confidence,
    class_id and a stable track_id. `conf` is the threshold of boxes handed to
    the tracker (keep it LOW - see build_tracker_config); callers decide which
    tracks are confident enough to count.
    yolo_frame / yolo_scale: an already shrunk copy of the frame to run YOLO
    on; boxes are mapped back to full-frame pixels.
    """
    use_small = yolo_frame is not None and yolo_scale and yolo_scale < 1.0
    src, top, left = (yolo_frame if use_small else frame), 0, 0
    gpu_ok = YOLO_GPU_PREPROCESS and str(device).startswith("cuda")
    if use_small and gpu_ok and gpu_letterbox_fits(yolo_frame.shape, imgsz):
        src, top, left = gpu_letterbox(yolo_frame, device, half)
    results = model.track(
        src,
        persist=True,
        tracker=tracker,
        conf=DETECTION_CONFIDENCE if conf is None else conf,
        classes=VEHICLE_CLASSES,
        agnostic_nms=AGNOSTIC_NMS,
        verbose=False,
        imgsz=imgsz,
        device=device,
        half=half and str(device).startswith("cuda"),
    )

    detections = []
    for r in results:
        if r.boxes is None or r.boxes.id is None:
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        if top or left:                       # GPU letterbox: undo the padding
            h, w = yolo_frame.shape[:2]
            boxes = boxes - np.array([left, top, left, top], dtype=boxes.dtype)
            boxes = np.clip(boxes, 0, [w, h, w, h])
        if use_small:
            boxes = boxes / yolo_scale
        confidences = r.boxes.conf.cpu().numpy()
        class_ids = r.boxes.cls.cpu().numpy()
        track_ids = r.boxes.id.cpu().numpy()
        for i in range(len(boxes)):
            detections.append({
                'bbox': boxes[i].tolist(),
                'confidence': float(confidences[i]),
                'class_id': int(class_ids[i]),
                'track_id': int(track_ids[i])
            })
    return detections


def reset_yolo_trackers(model: YOLO) -> None:
    """Best-effort reset of Ultralytics trackers at a missing-video boundary."""
    predictor = getattr(model, "predictor", None)
    for tracker in getattr(predictor, "trackers", None) or []:
        reset = getattr(tracker, "reset", None)
        if callable(reset):
            reset()


# ============ License Plate Recognition ============

def read_plate(crop: np.ndarray) -> Tuple[str, float]:
    """
    Read a license plate from a vehicle crop.

    Thin wrapper over the shared PlateRecognizer (EasyOCR/Tesseract/none) so the
    historical processor.read_plate(crop) -> (text, confidence) API still works.
    Returns ("UNKNOWN", conf) when nothing plate-like is found.
    """
    recognizer = get_recognizer()
    text, conf = recognizer.read(crop)
    if text == "UNKNOWN" or conf < MIN_PLATE_CONFIDENCE:
        return "UNKNOWN", conf
    return text, conf


# ============ Image Overlay & Evidence ============

def overlay_text(
    img: np.ndarray,
    time_str: str,
    plate_str: str,
    track_id: Optional[int] = None,
    lap_number: Optional[int] = None,
) -> np.ndarray:
    """
    Overlay lap info on an image. track_id / lap_number are optional so the
    same helper serves both quick screenshots and full evidence frames.
    """
    result = img.copy()
    h, w = result.shape[:2]
    if w < 640:
        scale = 640 / w
        result = cv2.resize(result, (640, int(h * scale)))
        h, w = result.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    padding = 10

    lines = [f"TIME: {time_str}"]
    if track_id is not None:
        lines.append(f"TRACK: {track_id}")
    if lap_number is not None:
        lines.append(f"LAP: {lap_number}")
    lines.append(f"PLATE: {plate_str}")

    y_offset = padding
    for line in lines:
        (tw, th), _ = cv2.getTextSize(line, font, font_scale, thickness)
        cv2.rectangle(
            result, (0, y_offset), (tw + padding * 2, y_offset + th + padding),
            (0, 0, 0), -1
        )
        cv2.putText(
            result, line, (padding, y_offset + th), font, font_scale,
            (255, 255, 255), thickness
        )
        y_offset += th + padding * 2

    return result


def create_evidence_image(
    frame: np.ndarray,
    bbox: List[float],
    time_str: str,
    plate_str: str,
    track_id: Optional[int] = None,
    lap_number: Optional[int] = None,
    padding: int = 50
) -> np.ndarray:
    """Crop the vehicle (with padding) and overlay lap info."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    crop = frame[y1:y2, x1:x2]
    crop_h, crop_w = crop.shape[:2]
    if crop_w < 640:
        scale = 640 / max(1, crop_w)
        crop = cv2.resize(crop, (640, int(crop_h * scale)))

    return overlay_text(crop, time_str, plate_str, track_id, lap_number)


# ============ Plate sampling helper ============

def _number_confirmed(number_voter: CarNumberVoter, track_id: int) -> bool:
    """True once the track's leading body number has enough votes to stop reading."""
    num, _conf, votes = number_voter.consensus(track_id)
    return num is not None and votes >= CAR_NUMBER_CONFIRM_VOTES


def _number_attempt_allowed(track_meta: Dict[str, Any], box_h: int) -> bool:
    """Attempt budget for reading a car's body number.

    Each car gets CAR_NUMBER_MAX_ATTEMPTS reads. When they run out, the car
    gets CAR_NUMBER_REOPEN_ATTEMPTS more every time it is seen clearly bigger
    (CAR_NUMBER_REOPEN_GROWTH x) than at its largest read so far - so the
    attempts spent while it was mid-distance never cost us its close-up view,
    while a car without a digit still costs a bounded amount of OCR.
    """
    attempts = track_meta.get('num_attempts', 0)
    budget = track_meta.get('num_budget', CAR_NUMBER_MAX_ATTEMPTS)
    if attempts < budget:
        return True
    biggest = track_meta.get('num_max_h', 0)
    if biggest and box_h >= biggest * CAR_NUMBER_REOPEN_GROWTH:
        track_meta['num_budget'] = attempts + CAR_NUMBER_REOPEN_ATTEMPTS
        track_meta['num_reopened'] = track_meta.get('num_reopened', 0) + 1
        return True
    return False


def _read_rear_digit(
    recognizer, crop: np.ndarray, targets: Optional[set]
) -> Tuple[Optional[str], float]:
    """The lone trunk digit (cheap: only digit-shaped marks are recognised)."""
    reader = getattr(recognizer, "read_digit_mark", None)
    if not REAR_DIGIT_ENABLED or reader is None:
        return None, 0.0
    return reader(crop, targets, REAR_DIGIT_MIN_REL, REAR_DIGIT_MAX_REL, REAR_DIGIT_MIN_CONF)


def _read_target_number(
    recognizer, crop: np.ndarray, targets: Optional[set], full_scan: bool = True,
) -> Tuple[Optional[str], float]:
    """Body-number read accepting only the job's target digits.

    First the lone trunk digit (seen from behind), then - only when
    CAR_NUMBER_SIDE_SCAN is on and full_scan is not False - the general text
    scan of the whole car (a big number on the side).
    OCR still sees all digits (restricting its alphabet would force a 7 into a
    1); a digit outside the target list is treated as a misread and dropped.
    """
    num, conf = _read_rear_digit(recognizer, crop, targets)
    if num or not full_scan or not CAR_NUMBER_SIDE_SCAN:
        return num, conf
    num, conf = recognizer.read_car_number(crop, CAR_NUMBER_MIN_REL_HEIGHT, CAR_NUMBER_MIN_CONF)
    if num and targets and num not in targets:
        return None, 0.0
    return num, conf


def _keep_digit_view(
    views: Optional[Dict[int, Dict[str, Any]]], track_id: int, num: str, conf: float,
    crop: Optional[np.ndarray], when: Any,
) -> None:
    """Remember the car view where its number was read (the most confident
    read wins) - shown on its laps as proof of WHICH car it was."""
    if views is None or crop is None or getattr(crop, "size", 0) == 0:
        return
    cur = views.get(track_id)
    if cur is not None and (cur['num'] == num and cur['conf'] >= conf):
        return
    if cur is not None and cur['num'] != num and cur['conf'] >= conf:
        return
    ts, clock = when if isinstance(when, tuple) else (when, None)
    views[track_id] = {'num': num, 'conf': float(conf), 'crop': crop.copy(), 'ts': ts, 'clock': clock}


class AsyncNumberReader:
    """Reads body numbers in a background thread.

    Reading a number (EasyOCR) used to stop the whole loop: YOLO for the next
    frame waited for it, so on a busy track the GPU sat mostly idle. Now the
    main loop hands the car crop over and goes on; results are added to the
    voter in the main thread (drain), in the order they were asked for.
    Every read that used to happen still happens - when the queue is full the
    loop waits for the oldest read instead of skipping one.
    """

    def __init__(self, recognizer, number_voter: CarNumberVoter,
                 targets: Optional[set], max_in_flight: int = 4,
                 digit_views: Optional[Dict[int, Dict[str, Any]]] = None,
                 workers: int = 2):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        self.recognizer = recognizer
        self.number_voter = number_voter
        self.targets = targets
        self.digit_views = digit_views
        self.max_in_flight = max(1, max_in_flight)
        # Two readers: the digit search (OpenCV, releases the GIL) of one car
        # runs while the other is recognised, so the main loop no longer waits
        # for a single busy reader. Results are still applied strictly in the
        # order they were asked for (the deque below), so the votes are the same.
        self._pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="number-ocr")
        self._pending = deque()  # (track_id, future, quality, crop, when)

    def submit(self, track_id: int, crop: np.ndarray, quality: float, full_scan: bool = True,
               when: Any = None) -> None:
        self.drain()
        while len(self._pending) >= self.max_in_flight:
            self._apply(*self._pending.popleft())
        crop = crop.copy()
        fut = self._pool.submit(
            _read_target_number, self.recognizer, crop, self.targets, full_scan
        )
        self._pending.append((track_id, fut, quality, crop, when))

    def _apply(self, track_id: int, fut, quality: float, crop=None, when=None) -> None:
        try:
            num, conf = fut.result()
        except Exception as e:  # never let one bad read stop the job
            logging.getLogger(__name__).debug("Background number read failed: %s", e)
            return
        if num:
            self.number_voter.add(track_id, num, conf, quality=quality)
            _keep_digit_view(self.digit_views, track_id, num, conf, crop, when)

    def drain(self, wait: bool = False) -> None:
        """Apply finished reads (all of them, waiting, when wait=True)."""
        while self._pending and (wait or self._pending[0][1].done()):
            self._apply(*self._pending.popleft())

    def close(self) -> None:
        self.drain(wait=True)
        self._pool.shutdown(wait=True)


def _maybe_sample_plate(
    recognizer,
    voter: PlateVoter,
    number_voter: CarNumberVoter,
    frame: np.ndarray,
    det: Dict[str, Any],
    track_meta: Dict[str, Any],
    frame_count: int,
    targets: Optional[set] = None,
    async_reader: Optional[AsyncNumberReader] = None,
    digit_views: Optional[Dict[int, Dict[str, Any]]] = None,
    when: Any = None,
) -> None:
    """
    Throttled per-track identity read feeding the voters.

    Reads the big body digit (school fleet) until the car is identified, and -
    only when PLATE_OCR_ENABLED - the license plate. Skips tiny boxes, reads a
    far car every PLATE_READ_EVERY_N_FRAMES frames and caps attempts per track,
    so OCR time is spent only on cars that are not identified yet.

    When a car's full attempts are used up it still gets a cheap look for the
    trunk digit every REAR_DIGIT_EVERY_N_FRAMES frames: the attempts go while
    it stands near the office side-on, and its back (where the digit is) only
    shows later, as it drives away over START and gets SMALLER - so the
    "seen bigger" reopening never fires for it.
    """
    bbox = det['bbox']
    x1, y1, x2, y2 = map(int, bbox)
    box_h = y2 - y1
    if box_h < PLATE_MIN_BBOX_HEIGHT:
        return

    unidentified = (
        CAR_NUMBER_ENABLED
        and not _number_confirmed(number_voter, det['track_id'])
        and number_voter.votes_total(det['track_id']) < CAR_NUMBER_MAX_SAMPLES
    )
    want_number = unidentified and _number_attempt_allowed(track_meta, box_h)
    want_rear = (
        unidentified and not want_number and REAR_DIGIT_ENABLED
        and frame_count % max(1, REAR_DIGIT_EVERY_N_FRAMES) == 0
    )
    want_plate = PLATE_OCR_ENABLED and track_meta['plate_samples'] < PLATE_MAX_SAMPLES_PER_TRACK
    if not (want_number or want_rear or want_plate):
        return
    if not recognizer.available:
        return

    # Adaptive cadence: when the car is close (large box = readable text),
    # sample every frame; when it's far, keep the cheaper N-frame cadence.
    every = 1 if box_h >= 2 * PLATE_MIN_BBOX_HEIGHT else PLATE_READ_EVERY_N_FRAMES
    if frame_count % every != 0:
        want_number = want_plate = False
    if not (want_number or want_rear or want_plate):
        return

    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = frame[y1:y2, x1:x2]

    track_id = det['track_id']
    quality = min(2.0, max(0.5, box_h / (2.0 * PLATE_MIN_BBOX_HEIGHT)))

    if want_number or want_rear:
        if want_number:
            track_meta['num_attempts'] = track_meta.get('num_attempts', 0) + 1
            track_meta['num_max_h'] = max(track_meta.get('num_max_h', 0), box_h)
        else:
            track_meta['rear_reads'] = track_meta.get('rear_reads', 0) + 1
        if async_reader is not None:
            async_reader.submit(track_id, crop, quality, full_scan=want_number, when=when)
        else:
            num, nconf = _read_target_number(recognizer, crop, targets, full_scan=want_number)
            if num:
                number_voter.add(track_id, num, nconf, quality=quality)
                _keep_digit_view(digit_views, track_id, num, nconf, crop, when)

    if want_plate:
        text, conf = recognizer.read(crop)
        if text != "UNKNOWN":
            # Weight the vote by view quality: close-up reads count for more.
            voter.add(track_id, text, conf, quality=quality)
            track_meta['plate_samples'] += 1


# ============ Best-angle car photo ============

def _photo_score(frame: np.ndarray, bbox) -> Tuple[float, float]:
    """(score, area) of a car view: big, sharp and not cut by the frame edge wins."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in bbox)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return 0.0, 0.0
    area = float(bw * bh)
    crop = frame[y1:y2, x1:x2]
    # Sharpness on a small grey copy: cheap, and comparable across box sizes.
    small = cv2.resize(crop, (160, max(8, int(160 * bh / bw))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharp = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 200.0)
    edge = 3
    truncated = x1 <= edge or y1 <= edge or x2 >= w - edge or y2 >= h - edge
    score = area * (0.4 + 0.6 * sharp) * (0.5 if truncated else 1.0)
    return score, area


def _update_best_photo(frame: np.ndarray, bbox, meta: Dict[str, Any]) -> None:
    """Keep the best view of this car seen so far, as JPEG bytes in meta['photo']."""
    best = meta.get('photo')
    x1, y1, x2, y2 = (int(v) for v in bbox)
    area_now = float(max(0, x2 - x1) * max(0, y2 - y1))
    # A clearly smaller view can't win - skip scoring it (saves time).
    if best and area_now < 0.85 * best['area']:
        return
    score, area = _photo_score(frame, bbox)
    if score <= 0 or (best and score <= best['score']):
        return
    h, w = frame.shape[:2]
    pad_x = int((x2 - x1) * CAR_PHOTO_PADDING)
    pad_y = int((y2 - y1) * CAR_PHOTO_PADDING)
    crop = frame[max(0, y1 - pad_y):min(h, y2 + pad_y), max(0, x1 - pad_x):min(w, x2 + pad_x)]
    ok, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        meta['photo'] = {'score': score, 'area': area, 'jpg': buf.tobytes()}


def _photo_path(job_id: str, track_id: int) -> str:
    return str(Path(EVIDENCE_DIR) / f"{job_id}_car{track_id}.jpg")


def _flush_photo(job_id: str, track_id: int, meta: Dict[str, Any], keep: bool, logger=None) -> None:
    """Write the track's best photo to disk (keep=True) or drop it, freeing memory.

    The score is kept after writing, so a later, better view of the same car
    (it came back into frame) replaces the file; a dropped photo resets it.
    """
    photo = meta.get('photo')
    if not photo or photo.get('jpg') is None:
        return
    if keep:
        try:
            Path(EVIDENCE_DIR).mkdir(parents=True, exist_ok=True)
            with open(_photo_path(job_id, track_id), 'wb') as f:
                f.write(photo['jpg'])
        except OSError as e:
            if logger:
                logger.warning(f"Could not save car photo for track {track_id}: {e}")
        photo['jpg'] = None
    else:
        meta.pop('photo', None)


def _number_accepted(number_voter: CarNumberVoter, track_id: int) -> Optional[str]:
    """The track's body number if the reads are enough to trust it, else None.

    Normally CAR_NUMBER_MIN_VOTES reads are needed. A single read is enough
    when it is very confident (CAR_NUMBER_SINGLE_READ_CONF) and no other digit
    was read on that track - the trunk digit reader is strict, and some cars
    show their trunk only once on a pass.
    """
    num, nconf, nvotes = number_voter.consensus(track_id)
    if num is None or nconf < CAR_NUMBER_MIN_CONF:
        return None
    if nvotes >= CAR_NUMBER_MIN_VOTES:
        return num
    if (0 < CAR_NUMBER_SINGLE_READ_CONF <= 1 and nvotes >= 1 and nconf >= CAR_NUMBER_SINGLE_READ_CONF
            and number_voter.votes_total(track_id) == nvotes):
        return num
    return None


def _track_identity(
    track_id: int,
    voter: PlateVoter,
    number_voter: CarNumberVoter,
) -> Tuple[Optional[str], float, str]:
    """
    Final identity of a track: ("№<digit>", conf, "number") for a school car,
    (plate, conf, "plate") for everyone else, (None, 0, "none") if unknown.
    School cars are identified by the painted digit ONLY - their plate is
    intentionally ignored, per track rules.
    """
    if CAR_NUMBER_ENABLED:
        num = _number_accepted(number_voter, track_id)
        if num is not None:
            return f"№{num}", number_voter.consensus(track_id)[1], "number"
    plate, pconf, pvotes = voter.consensus(track_id)
    if plate != "UNKNOWN" and pvotes >= 1:
        return plate, pconf, "plate"
    return None, 0.0, "none"


def _vehicle_type_identity(meta: Dict[str, Any]) -> Tuple[Optional[str], float]:
    """(TRUCK_LABEL, share) if most of this car's detections say truck/bus.

    YOLO decides the class per frame and may flip on single frames, so the
    whole track votes (weighted by detection confidence).
    """
    if not TRUCK_GROUP_ENABLED:
        return None, 0.0
    votes = meta.get('cls_votes') or {}
    total = sum(votes.values())
    if not total or meta.get('cls_frames', 0) < TRUCK_MIN_FRAMES:
        return None, 0.0
    share = sum(w for c, w in votes.items() if c in TRUCK_CLASSES) / total
    if share >= TRUCK_MIN_SHARE:
        return TRUCK_LABEL, float(share)
    return None, 0.0


def _lap_flags(meta: Dict[str, Any], ev: Dict[str, Any], det_conf: float) -> List[str]:
    """Quality flags for one lap, so the report can mark laps worth a look."""
    flags: List[str] = []
    start_sec, finish_sec = ev.get('start_sec'), ev.get('finish_sec')
    lo = start_sec if start_sec is not None else finish_sec
    if lo is not None and finish_sec is not None and any(
        lo - 1.0 <= t <= finish_sec for t in meta.get('stitches', [])
    ):
        flags.append('stitched')
    if ev.get('near_end'):
        flags.append('near_end')
    if det_conf < DETECTION_CONFIDENCE:
        flags.append('low_conf')
    return flags


def _pairing_identity(
    track_id: int, track_data: Dict[int, Dict[str, Any]], number_voter: CarNumberVoter,
) -> Optional[str]:
    """Who a track is for joining crossings: its body number, or the truck."""
    if CAR_NUMBER_ENABLED:
        num = _number_accepted(number_voter, track_id)
        if num is not None:
            return f"№{num}"
    label, _share = _vehicle_type_identity(track_data.get(track_id, {}))
    return label


def _proof_image(
    finish_img: Optional[np.ndarray],
    start_view: Optional[Dict[str, Any]],
    finish_view: Optional[Dict[str, Any]],
    height: int = 420,
) -> Optional[np.ndarray]:
    """FINISH frame | trunk digit read on the START track | on the FINISH track."""
    if finish_img is None or not (start_view or finish_view):
        return None

    def panel(img, lines):
        s = height / max(1, img.shape[0])
        img = cv2.resize(img, (max(1, int(img.shape[1] * s)), height),
                         interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        img = cv2.copyMakeBorder(img, 0, 0, 0, max(0, 300 - img.shape[1]), cv2.BORDER_CONSTANT)
        for i, text in enumerate(lines):
            y = 28 + i * 30
            cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
        return img

    def when(v):
        return format_clock(v.get('clock')) or (
            format_timestamp_hms(v['ts']) if v.get('ts') is not None else "")

    panels = [panel(finish_img, [])]
    for title, v in (("START car", start_view), ("FINISH car", finish_view)):
        if v:
            panels.append(panel(v['crop'], [title, f"#{v['num']} read {when(v)}"]))
        else:
            panels.append(panel(np.full((height, 300, 3), 40, np.uint8), [title, "digit not read"]))
    return np.hstack(panels)


def _pair_loose_crossings(
    job_id: str,
    counter: StartFinishCounter,
    track_data: Dict[int, Dict[str, Any]],
    number_voter: CarNumberVoter,
    counted_laps: List[Dict[str, Any]],
    track_laps: Dict[int, List[Tuple[int, str]]],
    lap_records: List[Dict[str, Any]],
    notify_callback,
    logger: logging.Logger,
    digit_views: Optional[Dict[int, Dict[str, Any]]] = None,
    leftover: Optional[Dict[str, int]] = None,
) -> int:
    """Turn loose START + FINISH of one car (by number / truck) into laps.

    The lap is recorded on the FINISH track, with the best photo of either
    track. Its screenshot is the FINISH frame plus - for a school car - the
    two views where the trunk digit was read on the START track and on the
    FINISH track, so anyone can check it was the same car. Screenshots and
    photos kept for crossings that stayed loose are deleted. Returns laps added.
    `leftover` (if given) receives {"start", "finish"}: crossings of the job's
    own identified cars that stayed loose (see unpaired_of_known_cars).
    """
    digit_views = digit_views or {}
    tids = set(counter.loose_track_ids) | {lap['track_id'] for lap in counted_laps}
    identity_of = {}
    for tid in tids:
        ident = _pairing_identity(tid, track_data, number_voter)
        if ident is not None:
            identity_of[tid] = ident
    pairs = pair_by_identity(
        counter.loose_starts, counter.loose_finishes, counted_laps, identity_of,
        NUMBER_PAIR_MIN_SEC, NUMBER_PAIR_MAX_SEC,
    )
    if leftover is not None:
        n_start, n_finish = unpaired_of_known_cars(
            counter.loose_starts, counter.loose_finishes, counted_laps, pairs, identity_of,
        )
        leftover.update(start=n_start, finish=n_finish)
        open_starts = open_starts_of_known_cars(
            counter.loose_starts, counted_laps, pairs, identity_of,
        )
        for o in open_starts:
            logger.info(
                f"START without FINISH: {o['car']} at "
                f"{format_clock(o.get('start_clock')) or format_timestamp_hms(o['start_sec'])} "
                f"(its FINISH was not recognised - check on video)"
            )
        leftover["open_starts"] = [
            {"car": o["car"], "start_sec": o["start_sec"],
             "start_clock": o["start_clock"].isoformat() if o.get("start_clock") else None}
            for o in open_starts
        ]

    used_evidence = set()
    for start, finish in pairs:
        tid = finish['track_id']
        lap_number = len(track_laps.get(tid, [])) + 1
        start_sec, finish_sec = start['start_sec'], finish['finish_sec']
        duration = finish_sec - start_sec
        time_hms = format_timestamp_hms(finish_sec)
        evidence_path = finish.get('evidence_path')
        if evidence_path:
            final = str(Path(EVIDENCE_DIR) / (
                f"{job_id}_track{tid}_lap{lap_number}_{time_hms.replace(':', '_').replace('.', '_')}.jpg"
            ))
            try:
                proof = _proof_image(
                    cv2.imread(evidence_path),
                    digit_views.get(start['track_id']), digit_views.get(tid),
                )
                if proof is not None:
                    cv2.imwrite(final, proof, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    Path(evidence_path).unlink(missing_ok=True)
                else:
                    os.replace(evidence_path, final)
                evidence_path = final
            except (OSError, cv2.error):
                pass
            used_evidence.add(evidence_path)
        photo = None
        if CAR_PHOTO_ENABLED:
            for cand in (tid, start['track_id']):
                if Path(_photo_path(job_id, cand)).exists():
                    photo = _photo_path(job_id, cand)
                    break
        flags = ['near_end'] if (start.get('near_end') or finish.get('near_end')) else []
        if finish.get('confidence') is not None and finish['confidence'] < DETECTION_CONFIDENCE:
            flags.append('low_conf')
        ident = identity_of[tid]
        logger.info(
            f"LAP: Track {tid} #{lap_number} | {ident}: START track {start['track_id']} "
            f"{format_clock(start.get('start_clock')) or format_timestamp_hms(start_sec)} -> "
            f"FINISH track {tid} {format_clock(finish.get('finish_clock')) or time_hms} "
            f"dur={format_duration(duration)} (joined by {'number' if ident.startswith('№') else 'vehicle type'})"
        )
        track_uuid = f"{job_id}_track{tid}"
        lap_id = record_lap(
            job_id=job_id,
            track_uuid=track_uuid,
            lap_number=lap_number,
            lap_time_seconds=finish_sec,
            lap_time_mmss=time_hms,
            timestamp_utc=utcnow(),
            plate_estimate=None,
            plate_confidence=0.0,
            evidence_path=evidence_path,
            car_id=None,
            start_time_seconds=start_sec,
            finish_time_seconds=finish_sec,
            lap_duration_seconds=duration,
            start_clock=start.get('start_clock'),
            finish_clock=finish.get('finish_clock'),
            flags=json.dumps(flags) if flags else None,
            photo_path=photo,
        )
        track_laps.setdefault(tid, []).append((lap_id, track_uuid))
        lap_record = {
            'lap_id': lap_id,
            'track_id': tid,
            'track_uuid': track_uuid,
            'lap_number': lap_number,
            'lap_time_seconds': finish_sec,
            'lap_time_mmss': time_hms,
            'start_clock': format_clock(start.get('start_clock')),
            'finish_clock': format_clock(finish.get('finish_clock')),
            'duration': format_duration(duration),
            'plate': "UNKNOWN",
            'plate_confidence': 0.0,
            'evidence_path': evidence_path,
            'photo_path': photo,
            'car_id': None,
            'flags': flags,
        }
        lap_records.append(lap_record)
        if notify_callback:
            try:
                notify_callback(lap_record)
            except Exception as e:
                logger.error(f"Notify callback error: {e}")

    # Screenshots / photos kept only in case a lap would be joined.
    for f in counter.loose_finishes:
        p = f.get('evidence_path')
        if p and p not in used_evidence:
            Path(p).unlink(missing_ok=True)
    if CAR_PHOTO_ENABLED:
        for tid in counter.loose_track_ids:
            if tid not in track_laps and not any(
                s['track_id'] == tid for s, _f in pairs
            ):
                Path(_photo_path(job_id, tid)).unlink(missing_ok=True)
    if pairs:
        logger.info(f"Joined by car number / type: {len(pairs)} lap(s) from START and FINISH on different tracks")
    return len(pairs)


def draw_debug_overlay(frame, detections, counter, voter, start_line, finish_line, clock_str):
    """Annotate a frame for DEBUG_VIDEO: lines, per-car box/state/lap, CCTV time."""
    img = frame
    # Control lines.
    if start_line is not None:
        cv2.line(img, tuple(map(int, start_line[0])), tuple(map(int, start_line[1])), (0, 200, 0), 3)
        cv2.putText(img, "START", tuple(map(int, start_line[0])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
    if finish_line is not None:
        cv2.line(img, tuple(map(int, finish_line[0])), tuple(map(int, finish_line[1])), (0, 0, 230), 3)
        cv2.putText(img, "FINISH", tuple(map(int, finish_line[0])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 230), 2)
    # CCTV time.
    if clock_str:
        cv2.putText(img, clock_str, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    # Per-car boxes + state (canonical id when the stitcher assigned one).
    for det in detections:
        tid = det.get('cid', det['track_id'])
        x1, y1, x2, y2 = map(int, det['bbox'])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 180, 0), 2)
        st = counter.track_states.get(tid) if hasattr(counter, "track_states") else None
        plate, _, _ = voter.consensus(tid)
        state = ""
        laps = 0
        if st:
            state = st.get('state')
            state = state.name if hasattr(state, "name") else str(state)
            laps = st.get('laps', 0)
        lines = [f"Track: {tid}", f"Plate: {plate}", f"State: {state}", f"Lap: {laps}"]
        yy = max(0, y1 - 4)
        for i, ln in enumerate(reversed(lines)):
            cv2.putText(img, ln, (x1, yy - i * 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


# ============ Main Processing Function ============

def process_video(
    video_path: str,
    job_id: str,
    notify_callback: Optional[Callable[[Dict], None]] = None,
    logger: Optional[logging.Logger] = None,
    progress_callback: Optional[Callable[[Dict], None]] = None,
    start_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
    start_direction: Optional[int] = None,
    finish_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
    finish_direction: Optional[int] = None,
    discontinuities: Optional[List[float]] = None,
    target_numbers: Optional[List[str]] = None,
    max_seconds: Optional[float] = None,
    control_check: Optional[Callable[[], Optional[str]]] = None,
) -> Dict[str, Any]:
    """
    Process a video to detect and count laps - streaming, constant memory.

    Two-line mode (start + finish): a lap starts when a car crosses the START
    line and completes when it crosses the FINISH line; lap duration = finish -
    start. If finish_line is not given, falls back to single-line mode (one lap
    per crossing of start_line / LAP_LINE).

    Real wall-clock times (e.g. 12:30) are read from the video's burned-in
    timestamp via OCR; if unreadable, times fall back to video offsets.

    Args:
        progress_callback: optional, called periodically with
            {frames_done, frames_total, percent, laps, tracks}.
        discontinuities: compact-output offsets where source footage had a
            confirmed gap/unknown join. Tracking and unfinished laps are reset
            there so no lap can bridge missing video.
        target_numbers: body numbers of the cars that matter (["1", "3"]).
            A body-number reading outside this list is dropped as a misread.
            None / empty = accept any number.
        max_seconds: stop after this much video (benchmarks / quick tests).
        control_check: polled about once a second; returns None, "pause" or
            "cancel". "pause" holds processing (state kept in memory) until
            the flag clears; "cancel" raises ProcessingCancelled.

    Returns a dict:
        status, total_tracks, total_laps, laps (list),
        cars (list of {plate, laps, confidence, best_lap_time, evidence_path}).
    """
    if logger is None:
        logger = logging.getLogger(f"processor.{job_id}")

    video_path = Path(video_path)
    device = get_device()
    logger.info(f"Starting STREAMING video processing: {video_path}")
    logger.info(f"Model: {YOLO_MODEL}, FPS: {FPS_FOR_PROCESSING}, device: {device}, imgsz: {YOLO_IMGSZ}")

    _probe = cv2.VideoCapture(str(video_path))
    _vw = int(_probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    _vh = int(_probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    _probe.release()
    model, yolo_imgsz = get_model_for(_vw, _vh, device, logger)
    # The model is cached per process. Under rq SimpleWorker (run_worker.sh,
    # Windows) one process runs job after job, and model.track(persist=True)
    # would carry the previous video's tracks into this one.
    reset_yolo_trackers(model)
    tracker_cfg = build_tracker_config()
    logger.info(
        f"YOLO model loaded; tracker {TRACKER_TYPE} (cfg {tracker_cfg}), "
        f"track conf {TRACK_CONF}, new-track {TRACK_NEW_THRESH}, buffer {TRACK_BUFFER_SEC}s, "
        f"agnostic NMS {AGNOSTIC_NMS}, count conf >= {DETECTION_CONFIDENCE}"
    )

    recognizer = get_recognizer()
    logger.info(f"OCR backend: {recognizer.engine if recognizer.available else 'disabled'}")
    targets = set(target_numbers) if target_numbers else None
    logger.info(
        f"Body numbers: {', '.join(sorted(targets, key=int)) if targets else 'any'} | "
        f"plate OCR {'on' if PLATE_OCR_ENABLED else 'off'} | "
        f"car photos {'on' if CAR_PHOTO_ENABLED else 'off'}"
    )

    # Progress throttling
    last_progress_t = 0.0

    def _report_progress(frames_done: int, frames_total: int, laps: int, tracks: int, force: bool = False):
        nonlocal last_progress_t
        if progress_callback is None:
            return
        now = time.time()
        if not force and (now - last_progress_t) < PROGRESS_UPDATE_INTERVAL:
            return
        last_progress_t = now
        percent = (frames_done / frames_total * 100.0) if frames_total > 0 else 0.0
        try:
            progress_callback({
                'frames_done': frames_done,
                'frames_total': frames_total,
                'percent': round(percent, 1),
                'laps': laps,
                'tracks': tracks,
            })
        except Exception as e:
            logger.debug(f"progress_callback error: {e}")

    s_line = start_line if start_line is not None else LAP_LINE
    s_dir = start_direction if start_direction is not None else CROSSING_DIRECTION
    two_line = finish_line is not None
    if two_line:
        f_dir = finish_direction if finish_direction is not None else CROSSING_DIRECTION
        logger.info(f"START line: {s_line} dir {s_dir} | FINISH line: {finish_line} dir {f_dir}")
        counter = StartFinishCounter(
            start_line=s_line, start_direction=s_dir,
            finish_line=finish_line, finish_direction=f_dir,
            min_lap_time=MIN_LAP_TIME, min_track_frames=MIN_TRACK_FRAMES,
            line_debounce_seconds=LINE_DEBOUNCE_SECONDS,
            max_lap_time_seconds=MAX_LAP_TIME_SECONDS,
            logger=logger,
            anchor=LINE_ANCHOR,
            segment_margin=LINE_SEGMENT_MARGIN if LINE_SEGMENT_MARGIN >= 0 else None,
            max_anchor_speed=MAX_ANCHOR_SPEED_PX_S if MAX_ANCHOR_SPEED_PX_S > 0 else None,
            interpolate_times=True,
        )
        logger.info(
            "Crossing rules: %s, directions start=%s finish=%s, max speed %.0f px/s",
            (f"drawn segment +{LINE_SEGMENT_MARGIN:.0%}" if LINE_SEGMENT_MARGIN >= 0 else "infinite line"),
            "any" if s_dir == 0 else s_dir, "any" if f_dir == 0 else f_dir, MAX_ANCHOR_SPEED_PX_S,
        )
    else:
        logger.info(f"Single control line: {s_line} dir {s_dir}")
        counter = LapCounter(
            line=s_line, direction=s_dir,
            min_lap_time=MIN_LAP_TIME, min_track_frames=MIN_TRACK_FRAMES,
            anchor=LINE_ANCHOR,
        )

    # Clock estimator: read the burned-in CCTV timestamp -> real datetime.
    clock = ClockEstimator(
        recognizer=recognizer,
        region_frac=TIMESTAMP_OCR_REGION,
        date_order=TIMESTAMP_DATE_ORDER,
        refresh_sec=TIMESTAMP_REFRESH_SEC,
        enabled=TIMESTAMP_OCR_ENABLED,
    )

    voter = PlateVoter()
    number_voter = CarNumberVoter()
    # track -> the car view where its body number was read (proof on the laps).
    digit_views: Dict[int, Dict[str, Any]] = {}
    # Body numbers are read in parallel with YOLO (see AsyncNumberReader).
    async_reader = (
        AsyncNumberReader(recognizer, number_voter, targets, digit_views=digit_views)
        if CAR_NUMBER_ENABLED and NUMBER_OCR_ASYNC else None
    )

    # Skip YOLO on empty stretches of the recording (see utils/idle_gate.py).
    idle_gate = IdleGate(
        after_sec=IDLE_AFTER_SEC, probe_sec=IDLE_PROBE_SEC,
        mask_region=IDLE_MASK_REGION or TIMESTAMP_OCR_REGION,
        pixel_delta=MOTION_PIXEL_DELTA, min_pixels=MOTION_MIN_PIXELS,
    ) if IDLE_SKIP_ENABLED else None

    # Raw tracker ids -> canonical car ids (survive tracker id switches).
    stitcher = TrackStitcher(
        max_gap_sec=TRACK_REASSOC_SECONDS,
        base_radius=TRACK_REASSOC_RADIUS,
        radius_per_sec=TRACK_REASSOC_RADIUS_PER_SEC,
        anchor=LINE_ANCHOR,
    )

    # canonical track id -> per-track metadata
    track_data: Dict[int, Dict[str, Any]] = {}
    # track_id -> list of (lap_id, track_uuid) recorded for that track
    track_laps: Dict[int, List[Tuple[int, str]]] = {}
    lap_records: List[Dict] = []
    # Laps counted on one track, for joining loose crossings after the run.
    counted_laps: List[Dict[str, Any]] = []
    pairing = two_line and NUMBER_PAIRING_ENABLED and hasattr(counter, "loose_finishes")

    def _keep_photo(tid: int) -> bool:
        """A car's photo is kept if it made a lap - or may still get one when
        its loose START / FINISH is joined by number after the run."""
        if tid in track_laps:
            return True
        if not pairing:
            return False
        return tid in counter.loose_track_ids or bool(counter.track_states.get(tid, {}).get('in_lap'))

    # For the final progress tick (survives an empty video).
    processed_frames = 0
    expected_total_final = 0
    last_ts = 0.0

    # DEBUG_VIDEO writer (lazy-created on first frame) + track-loss bookkeeping.
    debug_writer = None
    debug_path = None
    lost_logged = set()
    pending_discontinuities = sorted({
        float(x) for x in (discontinuities or []) if x is not None and float(x) > 0
    })
    next_discontinuity = 0
    segment_id = 0

    last_control_t = 0.0

    def _honor_control() -> None:
        """Pause / stop requested from the UI. Polled at most once a second."""
        nonlocal last_control_t
        if control_check is None:
            return
        now = time.time()
        if now - last_control_t < 1.0:
            return
        last_control_t = now
        action = control_check()
        if action == "pause":
            logger.info("Paused from the UI - waiting for resume or stop...")
            paused_at = time.time()
            while action == "pause":
                time.sleep(1.0)
                action = control_check()
            logger.info(f"Pause ended after {time.time() - paused_at:.0f} s")
        if action == "cancel":
            raise ProcessingCancelled("stopped by user")

    logger.info("Processing frames from video stream...")
    try:
        for frame_info in stream_video_frames(
            str(video_path), target_fps=FPS_FOR_PROCESSING, logger=logger,
            yolo_size=YOLO_IMGSZ if YOLO_PRESCALE else None,
        ):
            frame = frame_info['frame']
            frame_idx = frame_info['frame_idx']
            timestamp_sec = frame_info['timestamp_sec']
            if max_seconds is not None and timestamp_sec > max_seconds:
                break
            _honor_control()
            expected_total = frame_info.get('expected_total', 0)
            processed_frames = frame_idx + 1
            expected_total_final = expected_total
            last_ts = timestamp_sec

            # The assembled file is compact: an hour of missing CCTV footage
            # becomes an immediate frame cut. Reset state exactly at that cut.
            while (
                next_discontinuity < len(pending_discontinuities)
                and timestamp_sec >= pending_discontinuities[next_discontinuity]
            ):
                boundary = pending_discontinuities[next_discontinuity]
                next_discontinuity += 1
                segment_id += 1
                reset_yolo_trackers(model)
                stitcher.forget_all()
                if hasattr(counter, "track_states"):
                    counter.track_states.clear()
                if hasattr(counter, "segment"):
                    counter.segment = segment_id
                for old_tid, old_meta in track_data.items():
                    old_meta["reassigned_to"] = "discontinuity"
                    _flush_photo(job_id, old_tid, old_meta, keep=_keep_photo(old_tid), logger=logger)
                lost_logged.update(track_data.keys())
                clock.reset()
                logger.warning(
                    "Reset tracking/lap state at assembled-video discontinuity %.3fs",
                    boundary,
                )

            # Read / re-anchor the burned-in CCTV clock, then map this frame.
            clock.maybe_refresh(frame, timestamp_sec)
            clock_dt = clock.clock_at(timestamp_sec)

            # Reset cars that started a lap but vanished / never finished in time.
            if two_line:
                counter.sweep_timeouts(timestamp_sec)

            # Empty track and no car mid-lap: skip the YOLO pass on this frame.
            if idle_gate is not None:
                busy = two_line and counter.open_laps() > 0
                # The prescaled copy is enough to see motion (and far cheaper).
                gate_img = frame_info.get('yolo_frame')
                if gate_img is None:
                    gate_img = frame
                if not idle_gate.should_detect(gate_img, timestamp_sec, busy=busy):
                    _report_progress(frame_idx, expected_total, len(lap_records), len(track_data))
                    continue

            detections = detect_and_track_with_yolo(
                frame, model, device=device, imgsz=yolo_imgsz, half=YOLO_HALF,
                tracker=tracker_cfg, conf=TRACK_CONF,
                yolo_frame=frame_info.get('yolo_frame'),
                yolo_scale=frame_info.get('yolo_scale', 1.0),
            )
            if idle_gate is not None:
                idle_gate.observe([d['bbox'] for d in detections], timestamp_sec)
            if segment_id:
                namespace = segment_id * 1_000_000
                for det in detections:
                    det['track_id'] = int(det['track_id']) + namespace

            # Resolve raw tracker ids to canonical car ids BEFORE anything else,
            # so a car that came back under a new id continues as itself.
            resolved = stitcher.resolve_frame(
                [(det['track_id'], det['bbox']) for det in detections], timestamp_sec
            )
            for det, (cid, from_raw) in zip(detections, resolved):
                det['cid'] = cid
                det['stitched_from'] = from_raw

            # Track-loss logging: a track not seen for > MAX_STALE_FRAMES.
            seen_now = {d['cid'] for d in detections}
            for tid, m in track_data.items():
                if tid in seen_now or tid in lost_logged:
                    continue
                if frame_idx - m.get('last_seen_frame', frame_idx) > MAX_STALE_FRAMES:
                    logger.info(f"Track {tid} lost (not seen for >{MAX_STALE_FRAMES} frames)")
                    lost_logged.add(tid)
                    # Save the photo of a car that made (or may make) laps;
                    # forget the others'.
                    _flush_photo(job_id, tid, m, keep=_keep_photo(tid), logger=logger)

            for det in detections:
                track_id = det['cid']
                meta = track_data.get(track_id)
                if meta is None:
                    meta = {
                        'first_seen_frame': frame_idx,
                        'first_timestamp': timestamp_sec,
                        'frame_count': 0,
                        'bbox': det['bbox'],
                        'last_timestamp': timestamp_sec,
                        'last_seen_frame': frame_idx,
                        'plate_samples': 0,
                        'max_conf': 0.0,
                        'stitches': [],
                    }
                    track_data[track_id] = meta
                if det.get('stitched_from') is not None:
                    gap = timestamp_sec - meta['last_timestamp']
                    meta['stitches'].append(timestamp_sec)
                    lost_logged.discard(track_id)
                    logger.info(
                        f"Track {track_id} continues under new tracker id {det['track_id']} "
                        f"(was {det['stitched_from']}, gap {gap:.1f}s)"
                    )
                meta['frame_count'] += 1
                meta['bbox'] = det['bbox']
                meta['last_timestamp'] = timestamp_sec
                meta['last_seen_frame'] = frame_idx
                meta['max_conf'] = max(meta['max_conf'], det['confidence'])
                # Vehicle type vote (car / truck / bus...) for the truck group.
                cls_votes = meta.setdefault('cls_votes', {})
                cid_cls = det.get('class_id')
                if cid_cls is not None:
                    cls_votes[cid_cls] = cls_votes.get(cid_cls, 0.0) + float(det['confidence'])
                    meta['cls_frames'] = meta.get('cls_frames', 0) + 1
                # Low-score boxes keep the track alive, but only a track that was
                # detected confidently at least once may produce laps.
                eligible = meta['max_conf'] >= DETECTION_CONFIDENCE

                # Sample body number (+ plate if enabled) for the voters, and
                # keep the best view of the car for the report photo.
                if eligible:
                    det_for_ocr = dict(det, track_id=track_id)
                    _maybe_sample_plate(
                        recognizer, voter, number_voter, frame, det_for_ocr, meta, frame_idx,
                        targets=targets, async_reader=async_reader,
                        digit_views=digit_views, when=(timestamp_sec, clock_dt),
                    )
                    if CAR_PHOTO_ENABLED:
                        _update_best_photo(frame, det['bbox'], meta)

                # Lap check. Two-line mode returns a lap (with start/finish) on
                # FINISH crossing; single-line returns a lap on each crossing.
                if two_line:
                    n_loose = len(counter.loose_finishes) if pairing else 0
                    ev = counter.update(
                        track_id, det['bbox'], timestamp_sec, clock_dt,
                        meta['frame_count'], frame_idx=frame_info.get('original_frame_idx'),
                        eligible=eligible,
                    )
                    # FINISH without START: keep its screenshot - the lap may
                    # still be joined to a START of the same car after the run.
                    if pairing and len(counter.loose_finishes) > n_loose:
                        loose = counter.loose_finishes[-1]
                        loose_name = f"{job_id}_track{track_id}_finish{len(counter.loose_finishes)}.jpg"
                        loose['evidence_path'] = str(Path(EVIDENCE_DIR) / loose_name)
                        loose['confidence'] = float(det['confidence'])
                        try:
                            Path(EVIDENCE_DIR).mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(
                                loose['evidence_path'],
                                create_evidence_image(
                                    frame, det['bbox'],
                                    format_clock(loose.get('finish_clock'))
                                    or format_timestamp_hms(loose['finish_sec']),
                                    "?", track_id, None,
                                ),
                                [cv2.IMWRITE_JPEG_QUALITY, 90],
                            )
                        except Exception as e:
                            logger.debug(f"Loose FINISH screenshot failed: {e}")
                            loose['evidence_path'] = None
                else:
                    li = counter.update(
                        track_id=track_id, bbox=det['bbox'],
                        timestamp_sec=timestamp_sec,
                        frame_count=meta['frame_count'] if eligible else -1,
                    )
                    ev = None
                    if li:
                        ev = {
                            'track_id': track_id, 'lap_number': li['lap_number'],
                            'start_sec': None, 'finish_sec': timestamp_sec,
                            'start_clock': None, 'finish_clock': clock_dt,
                            'duration_sec': None,
                        }
                if not ev:
                    continue

                lap_number = ev['lap_number']
                start_sec = ev['start_sec']
                finish_sec = ev['finish_sec']
                start_clock = ev['start_clock']
                finish_clock = ev['finish_clock']
                duration_sec = ev['duration_sec']
                time_hms = format_timestamp_hms(finish_sec)
                start_clock_str = format_clock(start_clock)
                finish_clock_str = format_clock(finish_clock)
                logger.info(
                    f"LAP: Track {track_id} #{lap_number} | start="
                    f"{start_clock_str or (format_timestamp_hms(start_sec) if start_sec is not None else '-')}"
                    f" finish={finish_clock_str or time_hms} dur={format_duration(duration_sec)}"
                )

                # Best plate label available *now* for the screenshot: prefer the
                # voted consensus once we have a couple of samples, else a fresh
                # direct read at the crossing frame.
                bbox = det['bbox']
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = map(int, bbox)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                vehicle_crop = frame[y1:y2, x1:x2]

                direct_plate, direct_conf = "UNKNOWN", 0.0
                if PLATE_OCR_ENABLED:
                    direct_plate, direct_conf = recognizer.read(vehicle_crop)
                    if direct_plate != "UNKNOWN":
                        voter.add(track_id, direct_plate, direct_conf)
                # Background reads still running must count before the car's
                # identity is decided for this lap.
                if async_reader is not None:
                    async_reader.drain(wait=True)
                # One more body-number look at the crossing, unless the car is
                # already identified (then it would be wasted time).
                if CAR_NUMBER_ENABLED and not _number_confirmed(number_voter, track_id):
                    dnum, dnconf = _read_target_number(recognizer, vehicle_crop, targets)
                    if dnum:
                        number_voter.add(track_id, dnum, dnconf)
                        _keep_digit_view(digit_views, track_id, dnum, dnconf, vehicle_crop,
                                         (timestamp_sec, clock_dt))

                # School car (body digit) wins over any plate reading.
                ident, ident_conf, ident_src = _track_identity(track_id, voter, number_voter)
                if ident_src == "number":
                    plate_text, plate_confidence = ident, ident_conf
                else:
                    cons_plate, cons_conf, votes = voter.consensus(track_id)
                    if votes >= 2 and cons_plate != "UNKNOWN":
                        plate_text, plate_confidence = cons_plate, cons_conf
                    elif direct_plate != "UNKNOWN":
                        plate_text, plate_confidence = direct_plate, direct_conf
                    else:
                        plate_text, plate_confidence = cons_plate, cons_conf  # may be UNKNOWN

                # Evidence screenshot at the crossing.
                time_safe = time_hms.replace(':', '_').replace('.', '_')
                evidence_name = f"{job_id}_track{track_id}_lap{lap_number}_{time_safe}.jpg"
                evidence_path = str(Path(EVIDENCE_DIR) / evidence_name)
                # cv2.putText is ASCII-only: "№1" would render as "?1".
                overlay_label = plate_text.replace("№", "#") if plate_text else plate_text
                evidence_img = create_evidence_image(
                    frame, bbox, time_hms, overlay_label, track_id, lap_number
                )
                cv2.imwrite(evidence_path, evidence_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                logger.info(f"Saved evidence: {evidence_path}")

                now = utcnow()
                track_uuid = f"{job_id}_track{track_id}"
                flags = _lap_flags(meta, ev, det['confidence'])
                if flags:
                    logger.info(f"Lap flags for track {track_id} #{lap_number}: {', '.join(flags)}")

                # car_id is finalised during reconciliation; record what we know.
                car_id = None
                if plate_text != "UNKNOWN" and plate_confidence >= MIN_PLATE_CONFIDENCE:
                    car_id = upsert_car(plate_text, first_seen=now, last_seen=now)

                lap_id = record_lap(
                    job_id=job_id,
                    track_uuid=track_uuid,
                    lap_number=lap_number,
                    lap_time_seconds=finish_sec,
                    lap_time_mmss=time_hms,
                    timestamp_utc=now,
                    plate_estimate=plate_text if plate_text != "UNKNOWN" else None,
                    plate_confidence=plate_confidence,
                    evidence_path=evidence_path,
                    car_id=car_id,
                    start_time_seconds=start_sec,
                    finish_time_seconds=finish_sec,
                    lap_duration_seconds=duration_sec,
                    start_clock=start_clock,
                    finish_clock=finish_clock,
                    flags=json.dumps(flags) if flags else None,
                    photo_path=_photo_path(job_id, track_id) if CAR_PHOTO_ENABLED else None,
                )
                track_laps.setdefault(track_id, []).append((lap_id, track_uuid))
                counted_laps.append({
                    'track_id': track_id, 'start_sec': start_sec, 'finish_sec': finish_sec,
                    'segment': segment_id,
                })

                lap_record = {
                    'lap_id': lap_id,
                    'track_id': track_id,
                    'track_uuid': track_uuid,
                    'lap_number': lap_number,
                    'lap_time_seconds': finish_sec,
                    'lap_time_mmss': time_hms,
                    'start_clock': start_clock_str,
                    'finish_clock': finish_clock_str,
                    'duration': format_duration(duration_sec),
                    'plate': plate_text,
                    'plate_confidence': plate_confidence,
                    'evidence_path': evidence_path,
                    'photo_path': _photo_path(job_id, track_id) if CAR_PHOTO_ENABLED else None,
                    'car_id': car_id,
                    'flags': flags,
                }
                lap_records.append(lap_record)

                if notify_callback:
                    try:
                        notify_callback(lap_record)
                    except Exception as e:
                        logger.error(f"Notify callback error: {e}")

            # DEBUG_VIDEO: write an annotated frame (lazy-create the writer).
            if DEBUG_VIDEO:
                try:
                    if debug_writer is None:
                        import os as _os
                        _os.makedirs(DEBUG_VIDEO_DIR, exist_ok=True)
                        h0, w0 = frame.shape[:2]
                        debug_path = str(Path(DEBUG_VIDEO_DIR) / f"{job_id}.mp4")
                        debug_writer = cv2.VideoWriter(
                            debug_path, cv2.VideoWriter_fourcc(*"mp4v"),
                            float(max(1, FPS_FOR_PROCESSING)), (w0, h0),
                        )
                        logger.info(f"DEBUG_VIDEO enabled -> {debug_path}")
                    annotated = draw_debug_overlay(
                        frame.copy(), detections, counter, voter,
                        s_line if two_line else s_line,
                        finish_line if two_line else None,
                        format_clock(clock_dt) or format_timestamp_hms(timestamp_sec),
                    )
                    debug_writer.write(annotated)
                except Exception as e:
                    logger.debug(f"DEBUG_VIDEO frame error: {e}")

            # Throttled progress report for the web UI.
            _report_progress(frame_idx, expected_total, len(lap_records), len(track_data))

            if frame_idx > 0 and frame_idx % 200 == 0:
                logger.info(
                    f"Processed {frame_idx} frames, {len(track_data)} tracks, "
                    f"{len(lap_records)} laps"
                )
    except ProcessingCancelled:
        logger.info("Processing stopped by the user")
        raise
    except Exception as e:
        logger.error(f"Error during streaming processing: {e}")
        raise
    finally:
        # Finish the background number reads before the final reconciliation.
        if async_reader is not None:
            async_reader.close()
        if debug_writer is not None:
            debug_writer.release()
            logger.info(f"DEBUG_VIDEO saved: {debug_path}")

    # Best photos of cars still in view at the end (lost ones were saved already).
    if CAR_PHOTO_ENABLED:
        for tid, m in track_data.items():
            _flush_photo(job_id, tid, m, keep=_keep_photo(tid), logger=logger)

    # Log cars that started a lap but never finished (incomplete at end of video).
    # Open laps dropped at an assembled-video gap are NOT counted as unpaired:
    # their cause (missing footage) is already known and shown elsewhere.
    unpaired_start = unpaired_finish = None
    ours_unpaired: Dict[str, int] = {}
    if two_line:
        for tid, st in counter.track_states.items():
            if st.get('in_lap'):
                logger.info(f"Track {tid} ended WAITING_FINISH (incomplete lap, not counted)")
        unpaired_start = counter.unpaired_start + counter.open_laps()
        unpaired_finish = counter.unpaired_finish

    # Which cars were recognised by the trunk digit, and when (proof frames).
    for tid in sorted(digit_views):
        v = digit_views[tid]
        logger.info(
            f"Track {tid}: trunk digit {v['num']} read at "
            f"{format_clock(v.get('clock')) or format_timestamp_hms(v.get('ts') or 0.0)} "
            f"(conf {v['conf']:.2f}, {number_voter.votes_total(tid)} read(s))"
        )

    # Join a START and a FINISH of the same car that landed on different
    # tracks (the car leaves the camera between the lines).
    if pairing:
        counter.take_open_starts()
        joined = _pair_loose_crossings(
            job_id, counter, track_data, number_voter, counted_laps,
            track_laps, lap_records, notify_callback, logger, digit_views=digit_views,
            leftover=ours_unpaired,
        )
        unpaired_start -= joined
        unpaired_finish -= joined
        logger.info(
            f"Self-check, recognised cars only: {ours_unpaired.get('start')} START without FINISH, "
            f"{ours_unpaired.get('finish')} FINISH without START"
        )

    if two_line:
        logger.info(
            f"Self-check: {unpaired_start} START without FINISH, "
            f"{unpaired_finish} FINISH without START (crossings not turned into laps)"
        )

    # Final progress tick (100%).
    _report_progress(
        max(processed_frames, expected_total_final),
        max(processed_frames, expected_total_final),
        len(lap_records), len(track_data), force=True,
    )

    # ===== Final reconciliation: assign each track its consensus plate =====
    # Using ALL frames, not just the crossing frame, is the highest-accuracy
    # signal we have. Every lap row of the track is updated to that plate and
    # linked to a car, so the report groups correctly by real plate.
    logger.info("Reconciling identities (body numbers + plates) from per-track votes...")
    if stitcher.stitches:
        logger.info(f"Track stitching: {len(stitcher.stitches)} tracker id switch(es) bridged")

    # Cross-track merge: tracks that are clearly the same car (same / OCR-near
    # plate, same body number) become one identity - unless they were on
    # camera at the same time, which proves they are two cars.
    merged: Dict[int, Dict[str, Any]] = {}
    if IDENTITY_MERGE_ENABLED and track_laps:
        candidates = []
        for tid in track_laps:
            plate, pconf, pvotes = voter.consensus(tid)
            number = None
            if CAR_NUMBER_ENABLED:
                number = _number_accepted(number_voter, tid)
            meta = track_data.get(tid, {})
            candidates.append({
                "cid": tid,
                "plate": plate if plate != "UNKNOWN" else None,
                "conf": float(pconf), "votes": int(pvotes), "number": number,
                "first_ts": float(meta.get('first_timestamp', 0.0)),
                "last_ts": float(meta.get('last_timestamp', 0.0)),
            })
        merged = merge_identities(candidates)
        seen_groups = set()
        for tid, info in merged.items():
            key = tuple(sorted(info["members"]))
            if len(key) > 1 and key not in seen_groups:
                seen_groups.add(key)
                logger.info(
                    f"Tracks {', '.join(map(str, key))} merged as one car {info['identity']} "
                    f"({info['votes']} votes, conf {info['conf']:.2f})"
                )

    reconciled = 0
    for track_id, laps_for_track in track_laps.items():
        if track_id in merged:
            info = merged[track_id]
            plate, conf, source = info["identity"], info["conf"], info["source"]
        else:
            plate, conf, source = _track_identity(track_id, voter, number_voter)
        if plate is None:
            # No body digit: the track's only truck gets its own group.
            plate, conf = _vehicle_type_identity(track_data.get(track_id, {}))
            source = "type"
            if plate is not None:
                logger.info(f"Track {track_id} identified as {plate} by vehicle type ({conf:.0%} of frames)")
        if plate is None:
            continue
        if source == "plate" and conf < MIN_PLATE_CONFIDENCE:
            continue
        if source == "number":
            logger.info(f"Track {track_id} identified as school car {plate} (conf {conf:.2f})")
        track_uuid = laps_for_track[0][1]
        now = utcnow()
        car_id = upsert_car(plate, first_seen=now, last_seen=now)
        update_track_plate(
            job_id=job_id,
            track_uuid=track_uuid,
            plate=plate,
            plate_confidence=conf,
            car_id=car_id,
        )
        reconciled += 1
        # Reflect the consensus in the in-memory records too, and log any change.
        for rec in lap_records:
            if rec['track_id'] == track_id:
                old = rec.get('plate')
                if old and old != "UNKNOWN" and old != plate:
                    logger.info(
                        f"Track {track_id} plate changed {old} -> {plate} after OCR voting"
                    )
                rec['plate'] = plate
                rec['plate_confidence'] = conf
                rec['car_id'] = car_id
    logger.info(f"Reconciled plates for {reconciled} track(s)")

    if idle_gate is not None and idle_gate.frames_seen:
        logger.info(
            f"Idle skip: YOLO skipped on {idle_gate.frames_skipped} of {idle_gate.frames_seen} "
            f"frames ({idle_gate.frames_skipped / idle_gate.frames_seen:.0%}) - "
            f"{idle_gate.quiet_periods} quiet period(s) without motion"
        )

    if clock.rejected_readings:
        logger.info(
            f"Clock OCR: {clock.rejected_readings} reading(s) disagreed with the running "
            f"clock and were not trusted without confirmation"
        )

    # Per-car summary straight from the DB (source of truth after reconciliation).
    cars_summary = get_car_lap_summary(job_id)

    # Session real-time window from the burned-in clock.
    session_start_clock = clock.clock_at(0.0)
    session_end_clock = clock.clock_at(last_ts)
    try:
        from db import set_session_clocks
        set_session_clocks(job_id, session_start_clock, session_end_clock)
    except Exception as e:
        logger.debug(f"set_session_clocks failed: {e}")

    unique_tracks = set(r['track_uuid'] for r in lap_records)
    result = {
        'status': 'completed',
        'total_tracks': len(unique_tracks),
        'total_laps': len(lap_records),
        'laps': lap_records,
        'cars': cars_summary,
        'session_start_clock': format_clock(session_start_clock),
        'session_end_clock': format_clock(session_end_clock),
        'clock_available': clock.has_anchor,
        'unpaired_start': unpaired_start,
        'unpaired_finish': unpaired_finish,
        # The same, for the cars recognised by body number / the truck only
        # (None when crossings were not joined by identity).
        'ours_unpaired_start': ours_unpaired.get('start'),
        'ours_unpaired_finish': ours_unpaired.get('finish'),
        # Our cars' STARTs whose FINISH was never recognised (listed in the report).
        'open_starts': ours_unpaired.get('open_starts'),
    }
    logger.info(
        f"Processing complete: {result['total_tracks']} tracks, "
        f"{result['total_laps']} laps, {len(cars_summary)} car(s) with plates. "
        f"Session {result['session_start_clock']} -> {result['session_end_clock']}"
    )
    return result
