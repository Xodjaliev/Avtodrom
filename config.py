"""Configuration for AvtoDrom Lap Counter."""
import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()

BASE_DIR = Path(__file__).parent.resolve()

# ============ Redis / RQ ============
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# RQ queue name shared by the web app (enqueue) and the worker (consume).
RQ_QUEUE_NAME = os.getenv("RQ_QUEUE_NAME", "avtodrom")

# ============ PostgreSQL ============
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://lapuser:lapsecret@localhost:5432/lapdb")

# ============ Storage ============
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
VIDEOS_DIR = DATA_DIR / "videos"
EVIDENCE_DIR = DATA_DIR / "evidence"
LOGS_DIR = DATA_DIR / "logs"
FRAMES_DIR = DATA_DIR / "frames"  # sample frames for line drawing

# Create directories
os.makedirs(VIDEOS_DIR, exist_ok=True)
os.makedirs(EVIDENCE_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(FRAMES_DIR, exist_ok=True)

# ============ Auth (simple single-user login) ============
AUTH_ENABLED = os.getenv("AUTH_ENABLED", "true").lower() in ("1", "true", "yes")
AUTH_USERNAME = os.getenv("AUTH_USERNAME", "admin")
# CHANGE THIS in production via the AUTH_PASSWORD env var.
AUTH_PASSWORD = os.getenv("AUTH_PASSWORD", "avtodrom")
AUTH_COOKIE_NAME = os.getenv("AUTH_COOKIE_NAME", "avtodrom_auth")
# Set true when serving over HTTPS so the cookie is only sent on secure connections.
AUTH_COOKIE_SECURE = os.getenv("AUTH_COOKIE_SECURE", "false").lower() in ("1", "true", "yes")
# "Remember this device" cookie lifetime (days).
REMEMBER_DAYS = int(os.getenv("REMEMBER_DAYS", 30))

# Secret key for signing auth cookies. Use SECRET_KEY env in production; otherwise
# we generate one and persist it so logins survive restarts ("remember device").
SECRET_KEY = os.getenv("SECRET_KEY")
if not SECRET_KEY:
    _secret_file = DATA_DIR / ".secret_key"
    try:
        if _secret_file.exists():
            SECRET_KEY = _secret_file.read_text().strip()
        else:
            SECRET_KEY = secrets.token_hex(32)
            _secret_file.write_text(SECRET_KEY)
    except Exception:
        SECRET_KEY = secrets.token_hex(32)  # last resort (not persisted)

# ============ Lap Counting Configuration ============

# Virtual line for lap counting (image coords). 
# Format: ((x1, y1), (x2, y2)) — endpoints of the line in pixels
# Coordinate system: (0,0) is top-left corner
LAP_LINE = (
    (int(os.getenv("LAP_LINE_X1", 100)), int(os.getenv("LAP_LINE_Y1", 500))),
    (int(os.getenv("LAP_LINE_X2", 1200)), int(os.getenv("LAP_LINE_Y2", 500)))
)

# Direction of crossing that counts as a lap
#  0 = auto: either direction counts (default). On a one-way track the strict
#      START -> FINISH sequence already rejects nonsense, and a wrong +1/-1
#      choice was the #1 reason for "zero laps counted".
# +1 = left-to-right or top-to-bottom (depending on line orientation)
# -1 = right-to-left or bottom-to-top
CROSSING_DIRECTION = int(os.getenv("CROSSING_DIRECTION", 0))

# Minimum time between laps for the same track (seconds)
# Prevents counting oscillations near the line
MIN_LAP_TIME = float(os.getenv("MIN_LAP_TIME", 10))

# Minimum number of frames a track must exist before lap can be counted
MIN_TRACK_FRAMES = int(os.getenv("MIN_TRACK_FRAMES", 5))

# Minimum consecutive frames confirming line crossing (anti-noise)
MIN_CROSSING_FRAMES = int(os.getenv("MIN_CROSSING_FRAMES", 3))

# ============ Video Processing ============

# FPS for frame extraction (lower = faster processing, less precision)
FPS_FOR_PROCESSING = int(os.getenv("FPS_FOR_PROCESSING", 5))

# ============ ANPR / OCR ============

# Minimum confidence for plate recognition to be considered valid
# If confidence < this threshold, plate will be marked as "UNKNOWN"
MIN_PLATE_CONFIDENCE = float(os.getenv("MIN_PLATE_CONFIDENCE", 0.4))

# OCR backend: "auto" | "easyocr" | "tesseract" | "none"
# auto = prefer EasyOCR (best for plates, no system binary), fall back to
# tesseract if its binary is installed, else disable plate reading.
OCR_ENGINE = os.getenv("OCR_ENGINE", "auto")

# Languages for EasyOCR. CIS/UZ plates use Latin letters + digits, so "en".
OCR_LANGUAGES = tuple(
    lang.strip() for lang in os.getenv("OCR_LANGUAGES", "en").split(",") if lang.strip()
)

# Use GPU for EasyOCR (requires CUDA). Off by default for portability.
OCR_USE_GPU = os.getenv("OCR_USE_GPU", "false").lower() in ("1", "true", "yes")

# How often to attempt a plate read per track (every N processed frames).
# Reading every frame is wasteful; the per-track voter only needs a steady
# stream of samples. Lower = more samples (more accurate, slower).
PLATE_READ_EVERY_N_FRAMES = int(os.getenv("PLATE_READ_EVERY_N_FRAMES", 3))

# Skip plate reads when the vehicle box is tiny (plate unreadable anyway).
# Expressed as the minimum bbox height in pixels.
PLATE_MIN_BBOX_HEIGHT = int(os.getenv("PLATE_MIN_BBOX_HEIGHT", 60))

# Max plate samples to keep voting on per track (cap work on long videos).
PLATE_MAX_SAMPLES_PER_TRACK = int(os.getenv("PLATE_MAX_SAMPLES_PER_TRACK", 40))

# ============ School-fleet car numbers (big digit on the body) ============

# The track has two kinds of cars: the school's own (a big 1/2/3... painted on
# the body - identify by THAT digit, ignore the plate) and everyone else
# (identify by license plate). When a track accumulates enough body-number
# votes, its report identity becomes "№<digit>" instead of the plate.
CAR_NUMBER_ENABLED = os.getenv("CAR_NUMBER_ENABLED", "true").lower() in ("1", "true", "yes")

# A digit token counts as a body number only if its height is at least this
# fraction of the vehicle crop (plate digits are far smaller).
CAR_NUMBER_MIN_REL_HEIGHT = float(os.getenv("CAR_NUMBER_MIN_REL_HEIGHT", 0.10))

# Minimum OCR confidence for a body-number reading.
CAR_NUMBER_MIN_CONF = float(os.getenv("CAR_NUMBER_MIN_CONF", 0.35))

# Votes needed before a track is labeled as a school car.
CAR_NUMBER_MIN_VOTES = int(os.getenv("CAR_NUMBER_MIN_VOTES", 2))

# ...or ONE read this confident (and no other digit read on that track). A car
# that only shows its trunk once - e.g. 25.11, 14:25 and 14:43 - is read once
# at 0.99-1.00 and was otherwise left anonymous, losing its laps. Weaker single
# reads (a "3" at 0.76) still need the second vote. 0 or >1 = off.
CAR_NUMBER_SINGLE_READ_CONF = float(os.getenv("CAR_NUMBER_SINGLE_READ_CONF", 0.95))

# Stop sampling the body number after this many successful reads per track.
CAR_NUMBER_MAX_SAMPLES = int(os.getenv("CAR_NUMBER_MAX_SAMPLES", 8))

# Body numbers of the cars that matter (comma-separated digits). Used as the
# default for a new job; each job stores its own list (editable on the line
# setup page). A reading of any other digit is rejected as an OCR error.
# Empty = accept any 1-2 digit body number (old behaviour).
TARGET_CAR_NUMBERS = os.getenv("TARGET_CAR_NUMBERS", "1,3")

# Once the leading body number of a track has this many votes, stop reading it:
# the car is identified and further OCR on it is wasted time.
CAR_NUMBER_CONFIRM_VOTES = int(os.getenv("CAR_NUMBER_CONFIRM_VOTES", 3))

# Body-number read attempts per track before giving up on it (a car without a
# digit is never confirmed; this bounds the work spent on it).
CAR_NUMBER_MAX_ATTEMPTS = int(os.getenv("CAR_NUMBER_MAX_ATTEMPTS", 30))

# When those attempts are used up, give the car this many more each time it is
# seen at least CAR_NUMBER_REOPEN_GROWTH times bigger than at its largest read
# so far: its close-up (where the digit is readable) is never skipped.
CAR_NUMBER_REOPEN_ATTEMPTS = int(os.getenv("CAR_NUMBER_REOPEN_ATTEMPTS", 8))
CAR_NUMBER_REOPEN_GROWTH = float(os.getenv("CAR_NUMBER_REOPEN_GROWTH", 1.25))

# Lone black digit on the trunk (next to the left tail light), seen from behind
# as the car drives away over the START line. EasyOCR's detector misses a lone
# "1", so marks of digit shape are found first and only those are read
# (utils/plate_ocr.find_digit_blobs). Mark height as a share of the car box,
# minimum read confidence, and how often (every N analysed frames) a car that
# is not identified yet gets this cheap look after its normal attempts ran out.
REAR_DIGIT_ENABLED = os.getenv("REAR_DIGIT_ENABLED", "true").lower() in ("1", "true", "yes")
REAR_DIGIT_MIN_REL = float(os.getenv("REAR_DIGIT_MIN_REL", 0.10))
REAR_DIGIT_MAX_REL = float(os.getenv("REAR_DIGIT_MAX_REL", 0.20))
REAR_DIGIT_MIN_CONF = float(os.getenv("REAR_DIGIT_MIN_CONF", 0.7))
REAR_DIGIT_EVERY_N_FRAMES = int(os.getenv("REAR_DIGIT_EVERY_N_FRAMES", 2))

# Also look for the body number as text anywhere on the car (the old way: a big
# number painted on the side). Off: the school cars' number is ONLY the trunk
# digit; a look-alike car has the same side livery but no trunk digit, and
# side stickers (phone numbers, logos) must never make a car "1" or "3".
CAR_NUMBER_SIDE_SCAN = os.getenv("CAR_NUMBER_SIDE_SCAN", "false").lower() in ("1", "true", "yes")

# A car leaves the camera between START and FINISH, so the two crossings land
# on different tracks. After the run, a START and a later FINISH that were not
# turned into a lap are joined when both tracks are the same car by body number
# (or the track's only truck), and the time between them is a plausible lap
# (a full lap takes 6-13 min; a 2-min "lap" seen on 01.12 was a short cut back).
NUMBER_PAIRING_ENABLED = os.getenv("NUMBER_PAIRING_ENABLED", "true").lower() in ("1", "true", "yes")
NUMBER_PAIR_MIN_SEC = float(os.getenv("NUMBER_PAIR_MIN_SEC", 300))
NUMBER_PAIR_MAX_SEC = float(os.getenv("NUMBER_PAIR_MAX_SEC", 1200))

# License-plate OCR. Off by default: the car without a body digit is identified
# by a person from its best-angle photo attached to every lap, which is both
# faster (plate OCR was the slowest stage) and more reliable.
# Read body numbers in a background thread, in parallel with YOLO
# (same reads, just not waiting for each other). false = old serial mode.
NUMBER_OCR_ASYNC = os.getenv("NUMBER_OCR_ASYNC", "true").lower() in ("1", "true", "yes")
PLATE_OCR_ENABLED = os.getenv("PLATE_OCR_ENABLED", "false").lower() in ("1", "true", "yes")

# Best-angle car photo attached to laps: the largest, sharpest view of the car
# seen while it was tracked. Margin around the box, as a fraction of its size.
CAR_PHOTO_ENABLED = os.getenv("CAR_PHOTO_ENABLED", "true").lower() in ("1", "true", "yes")
CAR_PHOTO_PADDING = float(os.getenv("CAR_PHOTO_PADDING", 0.12))


def parse_car_numbers(text) -> list:
    """'1, 3;12' -> ['1', '3', '12']: 1-2 digit tokens, de-duplicated, in order."""
    import re as _re
    out = []
    for tok in _re.split(r"[^0-9]+", str(text or "")):
        if not tok:
            continue
        tok = tok.lstrip("0") or "0"
        if len(tok) <= 2 and tok not in out:
            out.append(tok)
    return out

# ============ Timestamp OCR (burned-in CCTV clock) ============

# Read the real wall-clock time burned into the video (e.g. "05-26-2026 12:39:28")
# so the report shows real times (12:30 -> 13:00) instead of video offsets.
TIMESTAMP_OCR_ENABLED = os.getenv("TIMESTAMP_OCR_ENABLED", "true").lower() in ("1", "true", "yes")

# Region of the frame to scan for the clock, as fractions x1,y1,x2,y2 of width/height.
# Default = top strip (most DVRs print the time at the top).
_tr = os.getenv("TIMESTAMP_OCR_REGION", "0.0,0.0,1.0,0.12")
try:
    TIMESTAMP_OCR_REGION = tuple(float(x) for x in _tr.split(","))
    if len(TIMESTAMP_OCR_REGION) != 4:
        raise ValueError
except Exception:
    TIMESTAMP_OCR_REGION = (0.0, 0.0, 1.0, 0.12)

# Date component order in the overlay: "mdy" | "dmy" | "ymd" | "auto".
# Only decides AMBIGUOUS dates (05-06-2026); an impossible reading under this
# order (05-29-2026 as day-month) falls back to the order that is valid.
# Default "mdy": the track's DVR prints "05-29-2026 Fri 15:04:10".
TIMESTAMP_DATE_ORDER = os.getenv("TIMESTAMP_DATE_ORDER", "mdy")

# Camera-local timezone. Container ``creation_time`` tags are commonly UTC,
# while filenames and burned-in clocks are local; normalize them before
# ordering video parts.
CAMERA_TIMEZONE = os.getenv("CAMERA_TIMEZONE", "Asia/Samarkand")

# Re-OCR the clock to re-anchor every N video-seconds (corrects drift / gaps).
TIMESTAMP_REFRESH_SEC = float(os.getenv("TIMESTAMP_REFRESH_SEC", 60))

# DVR multi-part chain tolerances. Larger positive gaps are missing footage;
# larger negative gaps are duplicated/overlapping footage.
VIDEO_PART_GAP_TOLERANCE_SEC = float(os.getenv("VIDEO_PART_GAP_TOLERANCE_SEC", 10))
VIDEO_PART_OVERLAP_TOLERANCE_SEC = float(os.getenv("VIDEO_PART_OVERLAP_TOLERANCE_SEC", 2))

# ============ Detection ============

# YOLO model to use (yolov8n.pt, yolov8s.pt, yolov8m.pt, etc.)
# yolov8m provides better accuracy for lap counting (critical)
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8m.pt")

# Detection confidence threshold
DETECTION_CONFIDENCE = float(os.getenv("DETECTION_CONFIDENCE", 0.35))

# COCO classes for vehicles: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = [2, 3, 5, 7]

# The track has one truck without a body digit. A car without a digit whose
# frames YOLO mostly classified as truck (or bus - a big truck is sometimes
# taken for one) is labelled TRUCK_LABEL and gets its own group in the report.
TRUCK_GROUP_ENABLED = os.getenv("TRUCK_GROUP_ENABLED", "true").lower() in ("1", "true", "yes")
TRUCK_LABEL = os.getenv("TRUCK_LABEL", "Грузовая")
TRUCK_CLASSES = (5, 7)
# Share of the car's detections (confidence-weighted) that must say truck/bus.
TRUCK_MIN_SHARE = float(os.getenv("TRUCK_MIN_SHARE", 0.5))
# Fewer detections than this is too little evidence to call it a truck.
TRUCK_MIN_FRAMES = int(os.getenv("TRUCK_MIN_FRAMES", 5))

# ============ Skipping empty stretches (no motion -> no YOLO) ============
# See utils/idle_gate.py. YOLO is skipped only after IDLE_AFTER_SEC seconds
# without any motion AND with no car in the middle of a lap; any motion wakes
# it on that very frame, and YOLO still checks every IDLE_PROBE_SEC seconds.
IDLE_SKIP_ENABLED = os.getenv("IDLE_SKIP_ENABLED", "true").lower() in ("1", "true", "yes")
IDLE_AFTER_SEC = float(os.getenv("IDLE_AFTER_SEC", 5))
IDLE_PROBE_SEC = float(os.getenv("IDLE_PROBE_SEC", 2))
# Motion = at least MOTION_MIN_PIXELS pixels of a 320-px-wide grey copy changed
# by more than MOTION_PIXEL_DELTA (0-255). Lower = more sensitive.
MOTION_PIXEL_DELTA = int(os.getenv("MOTION_PIXEL_DELTA", 25))
MOTION_MIN_PIXELS = int(os.getenv("MOTION_MIN_PIXELS", 12))
# Area ignored by the motion check (fractions x1,y1,x2,y2): the camera clock.
# Defaults to the clock search area (TIMESTAMP_OCR_REGION).
_im = os.getenv("IDLE_MASK_REGION", "")
IDLE_MASK_REGION = tuple(float(x) for x in _im.split(",")) if _im.strip() else None

# ============ Tracking ============

# Maximum distance (pixels) between detections to associate with same track
MAX_TRACK_DISTANCE = int(os.getenv("MAX_TRACK_DISTANCE", 80))

# Number of frames a track can be "stale" (not detected) before removal
MAX_STALE_FRAMES = int(os.getenv("MAX_STALE_FRAMES", 50))

# --- ultralytics tracker (ByteTrack / BoT-SORT) ---
# "bytetrack" (default) or "botsort". BoT-SORT adds optional appearance ReID
# (TRACKER_REID) - useful when cars look different; the school fleet's identical
# cars gain little from it, so it is off by default.
TRACKER_TYPE = os.getenv("TRACKER_TYPE", "bytetrack").lower()
TRACKER_REID = os.getenv("TRACKER_REID", "false").lower() in ("1", "true", "yes")

# Confidence of boxes HANDED TO THE TRACKER. Must be low: ByteTrack's whole
# trick is matching existing tracks to low-score boxes (0.1-0.25) during blur /
# partial occlusion. Feeding it only >= DETECTION_CONFIDENCE boxes (the old
# behaviour) disables that stage and fragments tracks. Laps still only count
# for tracks that reached DETECTION_CONFIDENCE at least once.
TRACK_CONF = float(os.getenv("TRACK_CONF", 0.1))

# New tracks are spawned only from boxes at least this confident (junk boxes
# may keep an existing track alive but never start one).
TRACK_NEW_THRESH = float(os.getenv("TRACK_NEW_THRESH", DETECTION_CONFIDENCE))

# How long (seconds of video) a lost track stays alive for re-association
# before the tracker forgets it. Converted to frames at FPS_FOR_PROCESSING.
TRACK_BUFFER_SEC = float(os.getenv("TRACK_BUFFER_SEC", 15))

# IoU association threshold (ultralytics semantics: match if 1-IoU < this).
TRACK_MATCH_THRESH = float(os.getenv("TRACK_MATCH_THRESH", 0.8))

# Class-agnostic NMS: one car must not be emitted as both "car" and "truck"
# (two boxes -> two tracks -> every lap counted twice).
AGNOSTIC_NMS = os.getenv("AGNOSTIC_NMS", "true").lower() in ("1", "true", "yes")

# ============ Lap logic robustness ============

# After a car crosses a line, ignore re-crossings of the SAME line for this many
# seconds (protects against track jitter right at the line).
LINE_DEBOUNCE_SECONDS = float(os.getenv("LINE_DEBOUNCE_SECONDS", 3))

# Which point of the car box crosses the line: "bottom" (bottom-center, i.e.
# the wheels on the asphalt - matches lines drawn on the road) or "center".
LINE_ANCHOR = os.getenv("LINE_ANCHOR", "bottom")

# Track stitching (identity.TrackStitcher): when the tracker mints a NEW id
# within this many seconds and pixels of where a car was last seen (radius
# grows by RADIUS_PER_SEC for every second of gap and with the car's on-screen
# size), the new id inherits the car's canonical identity - lap state, lap
# count and plate votes continue instead of restarting.
TRACK_REASSOC_SECONDS = float(os.getenv("TRACK_REASSOC_SECONDS", 6))
TRACK_REASSOC_RADIUS = int(os.getenv("TRACK_REASSOC_RADIUS", 160))
TRACK_REASSOC_RADIUS_PER_SEC = float(os.getenv("TRACK_REASSOC_RADIUS_PER_SEC", 60))

# Only the DRAWN segment counts (plus this fraction of its length past each
# end, for imprecise drawing). Set to -1 to restore the legacy behaviour where
# the infinite extension of the line also counted - on a closed loop that
# extension cuts the opposite straight and fabricates crossings.
LINE_SEGMENT_MARGIN = float(os.getenv("LINE_SEGMENT_MARGIN", 0.25))

# A car cannot move faster than this on screen (px/s). A faster "move" between
# two frames is a tracker id swap and is not allowed to count as a crossing.
MAX_ANCHOR_SPEED_PX_S = float(os.getenv("MAX_ANCHOR_SPEED_PX_S", 4000))

# After the run, merge tracks that are clearly one car (same/near-identical
# plate or same body number) unless they were on camera simultaneously.
IDENTITY_MERGE_ENABLED = os.getenv("IDENTITY_MERGE_ENABLED", "true").lower() in ("1", "true", "yes")

# If a car crosses START but never crosses FINISH within this many seconds, its
# lap state is reset (car left the track / track lost). Logged when it happens.
# Default 1800s (30 min): a single lap can't take longer than that. Set 0 to
# disable.
MAX_LAP_TIME_SECONDS = float(os.getenv("MAX_LAP_TIME_SECONDS", 1800))

# ============ Debug ============

# When true, write an annotated .mp4 (lines, per-car boxes, state, lap, CCTV
# time) to data/debug/<job>.mp4. HEAVY - for tuning only, keep OFF in production.
DEBUG_VIDEO = os.getenv("DEBUG_VIDEO", "false").lower() in ("1", "true", "yes")
DEBUG_VIDEO_DIR = DATA_DIR / "debug"

# ============ Compute / Performance ============

# Device for inference: "auto" | "cuda" | "cpu" | "mps" | "0" (gpu index)
# auto = use CUDA GPU if available, else Apple MPS, else CPU. Resolved lazily
# in processor.get_device() so importing config stays light.
DEVICE = os.getenv("DEVICE", "auto")

# YOLO inference image size. Smaller = faster, larger = more accurate for small
# / distant plates. 640 is a good default; 960/1280 for far cameras (slower).
YOLO_IMGSZ = int(os.getenv("YOLO_IMGSZ", 640))

# Use half precision (FP16) on GPU - ~2x faster, negligible accuracy loss.
# Ignored on CPU.
YOLO_HALF = os.getenv("YOLO_HALF", "true").lower() in ("1", "true", "yes")

# Shrink each frame to YOLO_IMGSZ in the video-reader thread (in parallel with
# the GPU) instead of letting YOLO do it in the main loop: on 2560x1440 that
# resize was ~7 of the ~25 ms per frame. OCR crops still come from the full frame.
YOLO_PRESCALE = os.getenv("YOLO_PRESCALE", "true").lower() in ("1", "true", "yes")

# Use the TensorRT build of the model (tools/build_trt.py) when one exists for
# the video's frame size: the same network, 2-3x faster on an NVIDIA GPU.
YOLO_TENSORRT = os.getenv("YOLO_TENSORRT", "true").lower() in ("1", "true", "yes")
# Prepare the (prescaled) frame for YOLO on the GPU instead of the CPU:
# same pixels as ultralytics' letterbox, several ms less per frame.
YOLO_GPU_PREPROCESS = os.getenv("YOLO_GPU_PREPROCESS", "true").lower() in ("1", "true", "yes")

# Windows: don't let the laptop idle-sleep while a video is processed
# (utils/keep_awake.py). The lid or "Sleep" still put it to sleep.
KEEP_AWAKE_WHILE_PROCESSING = os.getenv("KEEP_AWAKE_WHILE_PROCESSING", "true").lower() in ("1", "true", "yes")

# How often the pipeline reports progress to the DB (seconds).
PROGRESS_UPDATE_INTERVAL = float(os.getenv("PROGRESS_UPDATE_INTERVAL", 3.0))

# ============ Web app ============

WEB_HOST = os.getenv("WEB_HOST", "0.0.0.0")
WEB_PORT = int(os.getenv("WEB_PORT", 8000))

# Max size for a browser upload (bytes). Huge files should use a server path or
# a URL instead of the browser. Default 5 GB.
UPLOAD_MAX_BYTES = int(os.getenv("UPLOAD_MAX_BYTES", 5 * 1024 * 1024 * 1024))

# Allow ingesting a video already present on the server/NAS by its path
# (the efficient route for very large day-long recordings).
ALLOW_SERVER_PATH = os.getenv("ALLOW_SERVER_PATH", "true").lower() in ("1", "true", "yes")

# Optional whitelist for server-path ingestion: comma-separated directories.
# Empty = any path allowed (single-admin setups). Set this when more than one
# person can log in, so the web UI can't be used to read arbitrary files.
ALLOWED_VIDEO_DIRS = [
    p.strip() for p in os.getenv("ALLOWED_VIDEO_DIRS", "").split(",") if p.strip()
]

# Auto-delete generated artifacts (frames/, evidence/, debug/) older than N days.
# Runs after each processed job. 0 = disabled. Source videos are governed
# separately by DELETE_VIDEO_AFTER_PROCESSING.
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", 30))

# Delete the raw source video after successful processing (keep evidence frames
# + DB results). Saves a lot of disk on day-long files.
DELETE_VIDEO_AFTER_PROCESSING = os.getenv(
    "DELETE_VIDEO_AFTER_PROCESSING", "false"
).lower() in ("1", "true", "yes")
