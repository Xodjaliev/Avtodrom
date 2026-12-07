"""
AvtoDrom web app (FastAPI).

The light, always-on half of the system: upload / point at a video, draw the
finish line, then watch progress and read the per-car (plate -> laps) report.
Heavy work is handed to an RQ worker (see web/tasks.py).

Run:
    uvicorn web.app:app --host 0.0.0.0 --port 8000
    rq worker avtodrom          # in a second process (the heavy worker)
"""
import csv
import hashlib
import io
import logging
import mimetypes
import queue
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

from starlette.concurrency import run_in_threadpool

from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse, JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from config import (
    VIDEOS_DIR, EVIDENCE_DIR, FRAMES_DIR, REDIS_URL, RQ_QUEUE_NAME,
    ALLOW_SERVER_PATH, ALLOWED_VIDEO_DIRS, UPLOAD_MAX_BYTES, CROSSING_DIRECTION,
    AUTH_ENABLED, AUTH_COOKIE_NAME, AUTH_COOKIE_SECURE, REMEMBER_DAYS,
    TIMESTAMP_OCR_ENABLED, TIMESTAMP_OCR_REGION, CAMERA_TIMEZONE,
    VIDEO_PART_GAP_TOLERANCE_SEC, VIDEO_PART_OVERLAP_TOLERANCE_SEC,
    TARGET_CAR_NUMBERS, parse_car_numbers, LOGS_DIR, DEBUG_VIDEO_DIR,
)
from db import (
    ensure_tables, create_web_job, list_jobs, get_job, set_job_lines,
    get_lap_report, update_job_status, set_job_parts, get_job_parts,
    claim_job_for_assembly, mutate_job_parts, set_job_car_numbers, last_car_numbers,
    set_job_title, set_job_control, delete_job, delete_laps_for_job, utcnow,
)
from utils.video_parts import (
    compute_boundary_issues, compute_chain, dt_to_epoch, extract_frame_for_lines,
    extract_clock_strip, extract_thumb, iso_to_dt, parse_time_from_filename, part_end, probe_part,
    set_part_time, sort_parts_by_time,
)
from web.auth import make_token, verify_token, check_credentials

logger = logging.getLogger("web")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

BASE_DIR = Path(__file__).parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

@asynccontextmanager
async def _lifespan(app: FastAPI):
    ensure_tables()
    logger.info("AvtoDrom web app started")
    try:
        _resume_queued_jobs()
    except Exception as e:
        logger.warning("could not resume queued jobs: %s", e)
    if not AUTH_ENABLED:
        logger.warning(
            "AUTH_ENABLED=false: login is OFF - anyone who can reach this port "
            "can use the site. Keep it on a trusted network only."
        )
    yield


app = FastAPI(title="Avtodrom Smart", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates.env.globals["auth_enabled"] = AUTH_ENABLED


def _fmt_span(sec: float) -> str:
    sec = int(max(0, sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} ч {m:02d} мин"
    if m:
        return f"{m} мин {s:02d} с"
    return f"{s} с"


def job_timing(job: dict, now=None) -> dict:
    """Timer for the job page / list: how long the run has been going, a
    rough time left (from the progress so far) and the expected finish clock;
    for a finished run, how long it took."""
    from datetime import datetime as _dt, timedelta as _td
    start = job.get("started_at")
    if not isinstance(start, _dt):
        return {}
    status = job.get("status")
    now = now or utcnow()
    if status in ("processing", "paused", "downloaded"):
        elapsed = max(0.0, (now - start).total_seconds())
        out = {"elapsed": _fmt_span(elapsed)}
        pct = float(job.get("progress_percent") or 0)
        if status == "processing" and 1.0 <= pct < 100 and elapsed >= 60:
            left = elapsed * (100.0 - pct) / pct
            out["left"] = _fmt_span(left)
            out["finish_at"] = (_dt.now() + _td(seconds=left)).strftime("%H:%M")
        return out
    finished = job.get("finished_at")
    if status == "completed" and isinstance(finished, _dt) and finished >= start:
        return {"took": _fmt_span((finished - start).total_seconds())}
    return {}


templates.env.globals["job_timing"] = job_timing
# Cache-busting token for /static assets: browsers otherwise keep serving a
# stale app.js / style.css after an update (the editor is pure JS).
try:
    _static_dir = BASE_DIR / "static"
    templates.env.globals["asset_v"] = str(int(max(
        (_static_dir / n).stat().st_mtime for n in ("app.js", "style.css")
    )))
except OSError:
    templates.env.globals["asset_v"] = "1"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v", ".flv", ".wmv"}


def _is_mac_junk(name: str) -> bool:
    """macOS 'AppleDouble' companions (._clip.mp4, 4 KB, no video inside) that a Mac
    leaves on flash drives. They look like videos by extension, so skip them, or
    one of them aborts a whole multi-part upload with an ffprobe error."""
    # Split on both separators: a Windows path (E:\._clip.mp4) must be
    # recognised on the Mac too, where a backslash is not a folder separator.
    return name.replace("\\", "/").rsplit("/", 1)[-1].startswith("._")


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Render a branded error page for browser requests; JSON for API/fragments."""
    accept = request.headers.get("accept", "")
    if "text/html" in accept and exc.status_code != 401:
        return templates.TemplateResponse(
            request, "error.html",
            {"code": exc.status_code, "detail": exc.detail},
            status_code=exc.status_code,
        )
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

# Paths reachable without a session.
_PUBLIC_PREFIXES = ("/login", "/logout", "/static", "/healthz", "/favicon")


@app.middleware("http")
async def auth_guard(request: Request, call_next):
    """Require a valid session cookie for everything except public paths."""
    if not AUTH_ENABLED or any(request.url.path.startswith(p) for p in _PUBLIC_PREFIXES):
        return await call_next(request)
    user = verify_token(request.cookies.get(AUTH_COOKIE_NAME))
    if not user:
        accept = request.headers.get("accept", "")
        if request.method == "GET" and "text/html" in accept:
            nxt = request.url.path
            return RedirectResponse(f"/login?next={nxt}", status_code=303)
        return JSONResponse({"detail": "authentication required"}, status_code=401)
    request.state.user = user
    return await call_next(request)

# Create the schema as early as possible (idempotent). Doing it at import - not
# only in the startup event - makes the app robust to how it is launched
# (uvicorn, tests via TestClient which may skip lifespan, embedded use).
try:
    ensure_tables()
except Exception as e:  # DB may be briefly unavailable at import; lifespan retries
    logger.warning("ensure_tables at import failed (will retry on startup): %s", e)


# --------------------------------------------------------------------------- #
# Queue helpers
# --------------------------------------------------------------------------- #

def _get_queue():
    """Return an RQ Queue, or None if Redis is unavailable."""
    try:
        from redis import Redis
        from rq import Queue
        conn = Redis.from_url(REDIS_URL)
        conn.ping()
        return Queue(RQ_QUEUE_NAME, connection=conn)
    except Exception as e:
        logger.warning("Redis/RQ unavailable (%s) - will run job inline as fallback", e)
        return None


# Video processing without Redis: ONE worker thread takes jobs in order.
# Two jobs at once would share the single YOLO model and its tracker state and
# corrupt each other's results, and fight over the GPU.
_PROCESSING_TASK = "web.tasks.run_processing_job"
_processing_queue: "queue.Queue[str]" = queue.Queue()
_processing_worker: Optional[threading.Thread] = None
_processing_lock = threading.Lock()


def _processing_loop() -> None:
    import importlib
    while True:
        job_id = _processing_queue.get()
        try:
            mod_name, fn_name = _PROCESSING_TASK.rsplit(".", 1)
            getattr(importlib.import_module(mod_name), fn_name)(job_id)
        except Exception:
            logger.exception("processing job %s failed", job_id)
        finally:
            _processing_queue.task_done()


def _submit_processing(job_id: str) -> None:
    global _processing_worker
    with _processing_lock:
        if _processing_worker is None or not _processing_worker.is_alive():
            _processing_worker = threading.Thread(
                target=_processing_loop, daemon=True, name="processing-queue")
            _processing_worker.start()
        _processing_queue.put(job_id)
    logger.info("%s queued for processing (%d waiting)", job_id, _processing_queue.qsize())


def _resume_queued_jobs() -> None:
    """After a restart: jobs still waiting in the queue go back into it, oldest first."""
    if _get_queue() is not None:
        return  # RQ keeps its own queue
    for job in reversed(list_jobs(limit=1000)):
        if job.get("status") == "queued":
            _submit_processing(job["job_id"])


def _enqueue_task(func_path: str, job_id: str, timeout: int, *extra_args) -> str:
    """Enqueue a worker function on RQ, or run it in a daemon thread (dev).
    Video processing goes through the one-at-a-time queue."""
    q = _get_queue()
    if q is not None:
        q.enqueue(func_path, job_id, *extra_args, job_timeout=timeout)
        logger.info("%s(%s) enqueued to RQ '%s'", func_path, job_id, RQ_QUEUE_NAME)
        return "queued"
    if func_path == _PROCESSING_TASK and not extra_args:
        _submit_processing(job_id)
        return "inline"
    import importlib
    mod_name, fn_name = func_path.rsplit(".", 1)
    fn = getattr(importlib.import_module(mod_name), fn_name)
    threading.Thread(target=fn, args=(job_id, *extra_args), daemon=True).start()
    logger.info("%s(%s) started inline (no Redis)", func_path, job_id)
    return "inline"


def _enqueue_job(job_id: str):
    """Queue full video processing (status -> queued first: the inline-thread
    fallback may otherwise finish a state transition we would then overwrite)."""
    update_job_status(job_id=job_id, status="queued")
    set_job_control(job_id, None)  # a stop/pause from an earlier run must not leak in
    # Generous timeout: a paused job keeps counting against it.
    return _enqueue_task("web.tasks.run_processing_job", job_id, timeout=7 * 24 * 3600)


# --------------------------------------------------------------------------- #
# Frame helper
# --------------------------------------------------------------------------- #

def _extract_sample_frame(video_path: str, job_id: str):
    """Grab a representative frame for line drawing. Returns (w, h) or None."""
    return extract_frame_for_lines(str(video_path), str(Path(FRAMES_DIR) / f"{job_id}.jpg"))


def _gen_job_id() -> str:
    return f"job{uuid.uuid4().hex[:8]}"


def _safe_next(nxt: Optional[str]) -> str:
    """Only allow local redirect targets (prevents open-redirect via ?next=)."""
    if not nxt or not nxt.startswith("/") or nxt.startswith("//"):
        return "/"
    return nxt


def _save_upload(src, out_path: Path, max_bytes: int) -> bool:
    """Stream an upload to disk (runs in a thread). False if it exceeds max_bytes."""
    size = 0
    with open(out_path, "wb") as f:
        while True:
            chunk = src.read(1024 * 1024)
            if not chunk:
                return True
            size += len(chunk)
            if size > max_bytes:
                f.close()
                out_path.unlink(missing_ok=True)
                return False
            f.write(chunk)


def _server_path_allowed(path: str) -> bool:
    """If ALLOWED_VIDEO_DIRS is configured, the path must live inside one of them."""
    if not ALLOWED_VIDEO_DIRS:
        return True  # single-admin default: any path
    real = Path(path).resolve()
    for d in ALLOWED_VIDEO_DIRS:
        base = Path(d).resolve()
        if base == real or base in real.parents:
            return True
    return False


def _is_video_file(path: Path) -> bool:
    """A regular file whose name AND symlink target carry a video extension.

    Server-path jobs are later streamed back by /video/<job>, so without this a
    path like /etc/passwd (or a .mp4 symlink pointing at it) could be read
    through the site - especially with login disabled.
    """
    if _is_mac_junk(path.name):
        return False
    try:
        real = path.resolve()
    except OSError:
        return False
    return (
        path.suffix.lower() in VIDEO_EXTENSIONS
        and real.suffix.lower() in VIDEO_EXTENSIONS
        and real.is_file()
    )


# --------------------------------------------------------------------------- #
# Multi-part helpers (DVR recordings split into ~1h files)
# --------------------------------------------------------------------------- #

_CAMERA_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:ch|cam|camera|channel|канал)[-_ ]*0*(\d+)(?!\d)",
    re.IGNORECASE,
)


# "D05_20261125070922.mp4": the DVR channel name in front of the date.
_DVR_CHANNEL_RE = re.compile(r"^([A-Za-z]{1,4}\d{1,3})[-_ ]+20\d{6}")


def _title_camera(name: str) -> Optional[str]:
    cam = _camera_hint(name)
    if cam:
        return cam
    m = _DVR_CHANNEL_RE.match(name or "")
    return m.group(1).upper() if m else None


def _safe_dt(iso):
    try:
        return iso_to_dt(iso) if iso else None
    except (TypeError, ValueError):
        return None


_MONTHS_GEN = ("января", "февраля", "марта", "апреля", "мая", "июня", "июля",
               "августа", "сентября", "октября", "ноября", "декабря")


def default_job_title(job_id: str) -> Optional[str]:
    """"25 ноября 2026 · D05" - the recording's date (earliest part, else the
    file name) and camera; None when no date can be found."""
    job = get_job(job_id) or {}
    data = get_job_parts(job_id) or {}
    starts, cameras = [], []
    for part in data.get("parts") or []:
        dt = _safe_dt(part.get("start")) or parse_time_from_filename(part.get("name") or "")
        if dt:
            starts.append(dt)
        cam = _title_camera(part.get("name") or "")
        if cam:
            cameras.append(cam)
    if not starts:
        for name in (job.get("original_filename"), job.get("video_path")):
            dt = parse_time_from_filename(Path(name).name) if name else None
            if dt:
                starts.append(dt)
                cam = _title_camera(Path(name).name)
                if cam:
                    cameras.append(cam)
                break
    if not starts:
        return None
    d = min(starts)
    title = f"{d.day} {_MONTHS_GEN[d.month - 1]} {d.year}"
    if cameras:
        title += " · " + max(set(cameras), key=cameras.count)
    return title


def _camera_hint(name: str) -> Optional[str]:
    match = _CAMERA_RE.search(name or "")
    return match.group(1) if match else None


def _bump_parts_revision(data: dict) -> None:
    data["revision"] = int(data.get("revision") or 0) + 1


def _normalize_parts_data(data: dict) -> bool:
    """Upgrade older JSON payloads in-place to stable part IDs/revisions."""
    changed = False
    if "revision" not in data:
        data["revision"] = 1
        changed = True
    seen = set()
    for part in data.get("parts") or []:
        part_id = str(part.get("id") or "")
        if not part_id or part_id in seen:
            part["id"] = f"p{uuid.uuid4().hex[:12]}"
            part_id = part["id"]
            changed = True
        seen.add(part_id)
        if "camera" not in part:
            part["camera"] = _camera_hint(part.get("name") or "")
            changed = True
        if part.get("thumb") and not part.get("thumb_start"):
            part["thumb_start"] = part["thumb"]
            changed = True
    return changed


def _load_parts_data(job_id: str, persist_upgrade: bool = True) -> Optional[dict]:
    data = get_job_parts(job_id)
    if data and _normalize_parts_data(data) and persist_upgrade:
        set_job_parts(job_id, data)
    return data

def _build_part(path: str, display_name: str, own: bool, job_id: str) -> dict:
    """Probe one part and detect its start time (filename > container tag)."""
    meta = probe_part(path, CAMERA_TIMEZONE)  # raises ValueError on a non-video file
    part_id = f"p{uuid.uuid4().hex[:12]}"
    part = {
        "id": part_id, "path": str(path), "name": display_name, "own": own,
        "dur": meta["dur"], "vcodec": meta["vcodec"],
        "width": meta["width"], "height": meta["height"],
        "camera": _camera_hint(display_name),
        "start": None, "src": None,
        "thumb": None, "thumb_start": None, "thumb_end": None,
    }
    set_part_time(part, parse_time_from_filename(display_name), "filename")
    set_part_time(part, meta.get("creation"), "meta")
    start_thumb = f"{job_id}_{part_id}_start"
    if extract_thumb(path, str(Path(FRAMES_DIR) / f"{start_thumb}.jpg"), at_sec=1.0):
        part["thumb"] = start_thumb
        part["thumb_start"] = start_thumb
    if meta["dur"] and meta["dur"] > 2:
        end_thumb = f"{job_id}_{part_id}_end"
        if extract_thumb(
            path, str(Path(FRAMES_DIR) / f"{end_thumb}.jpg"),
            at_sec=max(0.0, float(meta["dur"]) - 1.0),
        ):
            part["thumb_end"] = end_thumb
    # Readable crops of the DVR clock at the start and the end of the part, so
    # the operator can verify detected times against what the camera burned in.
    part["clock_start"] = part["clock_end"] = None
    c0 = f"{job_id}_{part_id}_clock0"
    if extract_clock_strip(path, str(Path(FRAMES_DIR) / f"{c0}.jpg"), 1.0, TIMESTAMP_OCR_REGION):
        part["clock_start"] = c0
    if meta["dur"] and meta["dur"] > 2:
        c1 = f"{job_id}_{part_id}_clock1"
        if extract_clock_strip(path, str(Path(FRAMES_DIR) / f"{c1}.jpg"),
                               max(0.0, float(meta["dur"]) - 1.0), TIMESTAMP_OCR_REGION):
            part["clock_end"] = c1
    return part


def _discard_uploaded_parts(parts: list) -> None:
    """Remove browser-uploaded copies when no DB job could be created."""
    parent_dirs = set()
    for part in parts:
        if part.get("own") and part.get("path"):
            path = Path(part["path"])
            parent_dirs.add(path.parent)
            path.unlink(missing_ok=True)
        for key in ("thumb_start", "thumb_end", "thumb", "clock_start", "clock_end"):
            name = part.get(key)
            if name:
                (Path(FRAMES_DIR) / f"{name}.jpg").unlink(missing_ok=True)
    for directory in parent_dirs:
        try:
            directory.rmdir()
        except OSError:
            pass


def _start_parts_analysis(job_id: str, data: dict) -> None:
    """Persist parts and queue clock-OCR refinement (when OCR is enabled)."""
    _normalize_parts_data(data)
    _bump_parts_revision(data)
    if TIMESTAMP_OCR_ENABLED:
        token = uuid.uuid4().hex
        data["analyzing"] = True
        data["analysis_token"] = token
        set_job_parts(job_id, data)
        _enqueue_task("web.tasks.run_analyze_job", job_id, 3600, token)
    else:
        data["analyzing"] = False
        data.pop("analysis_token", None)
        set_job_parts(job_id, data)


def _human_dur(sec) -> str:
    if not sec:
        return "—"
    sec = int(sec)
    h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
    if h:
        return f"{h} ч {m:02d} мин"
    if m:
        return f"{m} мин {s:02d} с"
    return f"{s} с"


def _parts_view(parts: list) -> list:
    """Enrich parts with display fields for the editor template."""
    fmt = "%d.%m.%Y %H:%M:%S"
    view = []
    for i, p in enumerate(parts):
        v = dict(p)
        v["idx"] = i
        v["epoch"] = None
        if p.get("start"):
            dt = iso_to_dt(p["start"])
            v["epoch"] = dt_to_epoch(dt)
            v["start_h"] = dt.strftime(fmt)
            v["start_input"] = dt.strftime("%Y-%m-%dT%H:%M:%S")
            end = part_end(p)
            if end:
                v["end_h"] = end.strftime(fmt)
        v["dur_h"] = _human_dur(p.get("dur"))
        view.append(v)
    return view


def _fmt_iso(iso: str) -> str:
    return iso_to_dt(iso).strftime("%d.%m.%Y %H:%M:%S")


def _issues_view(issues: list) -> list:
    """Humanize chain issues for the initial (server-rendered) editor state."""
    out = []
    for it in issues:
        t = it["type"]
        if t == "gap":
            text = (f"Не хватает записи: разрыв {_human_dur(it['seconds'])}"
                    f" ({_fmt_iso(it['from'])} – {_fmt_iso(it['to'])})")
        elif t == "overlap":
            text = f"Части перекрываются на {_human_dur(it['seconds'])}"
        elif t == "order":
            text = "Нарушен порядок времени — эта часть начинается раньше предыдущей"
        elif t == "unknown":
            text = "Время не распознано — проверьте порядок вручную"
        elif t == "outside":
            text = f"Запись выходит за ожидаемый интервал на {_human_dur(it['seconds'])}"
        else:
            text = "Стык ровный"
        row = dict(it)
        row["text"] = text
        out.append(row)
    return out


def _chain_context(data: dict) -> dict:
    parts = data.get("parts") or []
    issues = compute_chain(
        parts,
        gap_tolerance=VIDEO_PART_GAP_TOLERANCE_SEC,
        overlap_tolerance=VIDEO_PART_OVERLAP_TOLERANCE_SEC,
    )
    boundary = compute_boundary_issues(
        parts,
        data.get("expected_start"), data.get("expected_end"),
        gap_tolerance=VIDEO_PART_GAP_TOLERANCE_SEC,
        overlap_tolerance=VIDEO_PART_OVERLAP_TOLERANCE_SEC,
    )
    camera_ids = sorted({str(p["camera"]) for p in parts if p.get("camera")})
    profiles = sorted({
        (p.get("width"), p.get("height"), p.get("vcodec")) for p in parts
    }, key=str)
    blocking = any(i["type"] in ("order", "overlap") for i in issues) or len(camera_ids) > 1
    boundary_confirmable = any(i["type"] in ("gap", "unknown") for i in boundary)
    confirmable = any(i["type"] in ("gap", "unknown") for i in issues) or boundary_confirmable
    gap_seconds = sum(float(i.get("seconds") or 0) for i in issues + boundary if i["type"] == "gap")
    total_seconds = sum(float(p.get("dur") or 0) for p in parts)
    first_start = next((p.get("start") for p in parts if p.get("start")), None)
    last_end = part_end(parts[-1]).isoformat() if parts and part_end(parts[-1]) else None
    missing = []
    for i in boundary:
        if i["type"] == "gap" and i.get("position") == "start":
            missing.append({"kind": "edge", "from": i["from"], "to": i["to"], "seconds": i["seconds"],
                            "from_h": _fmt_iso(i["from"]), "to_h": _fmt_iso(i["to"]),
                            "dur_h": _human_dur(i["seconds"]), "label": "до первой части"})
    for i in issues:
        if i["type"] == "gap":
            missing.append({"kind": "inner", "from": i["from"], "to": i["to"], "seconds": i["seconds"],
                            "from_h": _fmt_iso(i["from"]), "to_h": _fmt_iso(i["to"]),
                            "dur_h": _human_dur(i["seconds"]),
                            "label": f"между частями {i['after'] + 1} и {i['after'] + 2}"})
    for i in boundary:
        if i["type"] == "gap" and i.get("position") == "end":
            missing.append({"kind": "edge", "from": i["from"], "to": i["to"], "seconds": i["seconds"],
                            "from_h": _fmt_iso(i["from"]), "to_h": _fmt_iso(i["to"]),
                            "dur_h": _human_dur(i["seconds"]), "label": "после последней части"})
    untimed = [p.get("name") for p in parts if not p.get("start")]
    timed_count = sum(1 for p in parts if p.get("start"))
    return {
        "issues": _issues_view(issues),
        "boundary_issues": _issues_view([i for i in boundary if i["type"] != "ok"]),
        "missing": missing,
        "untimed_names": untimed,
        "timed_count": timed_count,
        "expected_start_epoch": dt_to_epoch(iso_to_dt(data["expected_start"])) if data.get("expected_start") else "",
        "expected_end_epoch": dt_to_epoch(iso_to_dt(data["expected_end"])) if data.get("expected_end") else "",
        "blocking": blocking,
        "confirmable": confirmable,
        "boundary_confirmable": boundary_confirmable,
        "camera_conflict": len(camera_ids) > 1,
        "camera_ids": camera_ids,
        "profile_mismatch": len(profiles) > 1,
        "gap_seconds": gap_seconds,
        "gap_h": _human_dur(gap_seconds) if gap_seconds else "0 с",
        "total_h": _human_dur(total_seconds),
        "first_h": _fmt_iso(first_start) if first_start else "—",
        "last_h": _fmt_iso(last_end) if last_end else "—",
        "expected_start_input": (
            iso_to_dt(data["expected_start"]).strftime("%Y-%m-%dT%H:%M:%S")
            if data.get("expected_start") else ""
        ),
        "expected_end_input": (
            iso_to_dt(data["expected_end"]).strftime("%Y-%m-%dT%H:%M:%S")
            if data.get("expected_end") else ""
        ),
    }


def _parts_rev(job: dict) -> str:
    """Cheap change token: the editor only re-renders when this changes."""
    raw = f'{job.get("parts_json") or ""}|{job.get("status")}'
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def _assemble_next_url(job: dict, data: Optional[dict]) -> Optional[str]:
    """Where the assemble page should send the user once its work is done."""
    status = job["status"]
    if status == "created":
        return f'/jobs/{job["job_id"]}/configure'
    if status in ("queued", "downloaded", "processing", "completed"):
        return f'/jobs/{job["job_id"]}'
    if status == "failed" and data and data.get("assembled"):
        return f'/jobs/{job["job_id"]}'  # processing failed, not the concat
    return None


def _render_parts_fragment(request: Request, job: dict):
    data = _load_parts_data(job["job_id"]) or {}
    job = get_job(job["job_id"]) or job  # normalization may have changed parts_json
    chain = _chain_context(data)
    return templates.TemplateResponse(
        request, "_parts_list.html",
        {
            "job": job,
            "parts": _parts_view(data.get("parts") or []),
            **chain,
            "analyzing": bool(data.get("analyzing")),
            "assembly_phase": data.get("assembly_phase"),
            "rev": _parts_rev(job),
            "next_url": _assemble_next_url(job, data),
            "gap_tolerance": int(VIDEO_PART_GAP_TOLERANCE_SEC),
            "overlap_tolerance": int(VIDEO_PART_OVERLAP_TOLERANCE_SEC),
            "allow_server_path": ALLOW_SERVER_PATH,
        },
    )


async def _save_upload_parts(job_id: str, files: List[UploadFile]) -> List[dict]:
    """Store several browser-uploaded parts and probe each. Raises HTTP 400/413."""
    parts_dir = Path(VIDEOS_DIR) / f"{job_id}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    saved: List[Path] = []
    try:
        for i, uf in enumerate(files):
            ext = Path(uf.filename).suffix.lower()
            if ext not in VIDEO_EXTENSIONS:
                raise HTTPException(400, f"Неподдерживаемый формат: {uf.filename}")
            out_path = parts_dir / f"{i:03d}_{Path(uf.filename).name}"
            ok = await run_in_threadpool(_save_upload, uf.file, out_path, UPLOAD_MAX_BYTES)
            if not ok:
                raise HTTPException(413, f"Файл {uf.filename} превышает лимит загрузки")
            saved.append(out_path)
            try:
                part = await run_in_threadpool(_build_part, str(out_path), uf.filename, True, job_id)
            except Exception as e:
                raise HTTPException(400, f"{uf.filename}: не удалось прочитать видео ({e})")
            parts.append(part)
        return parts
    except Exception:
        # No DB job exists yet, so a failed Nth upload must not strand the
        # first N-1 multi-gigabyte files on disk.
        for path in saved:
            path.unlink(missing_ok=True)
        _discard_uploaded_parts(parts)
        try:
            parts_dir.rmdir()
        except OSError:
            pass
        raise


def _list_dir_videos(dir_path: Path) -> List[Path]:
    return sorted(p for p in dir_path.iterdir() if _is_video_file(p))


def _parse_part_order(raw: str, parts: list) -> list:
    ids = [x.strip() for x in (raw or "").split(",") if x.strip()]
    expected = [str(p.get("id")) for p in parts]
    if len(ids) != len(expected) or len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise HTTPException(400, "Порядок должен включать каждую часть ровно один раз")
    by_id = {str(p["id"]): p for p in parts}
    return [by_id[part_id] for part_id in ids]


def _parse_local_datetime(raw: Optional[str], label: str) -> Optional[str]:
    if not raw:
        return None
    try:
        value = datetime.fromisoformat(raw.strip())
    except (TypeError, ValueError):
        raise HTTPException(400, f"Некорректное поле «{label}»")
    if value.tzinfo is not None:
        value = value.replace(tzinfo=None)
    return value.isoformat()


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.get("/login", response_class=HTMLResponse)
def login_form(request: Request, next: str = "/"):
    next = _safe_next(next)
    if not AUTH_ENABLED or verify_token(request.cookies.get(AUTH_COOKIE_NAME)):
        return RedirectResponse(next, status_code=303)
    return templates.TemplateResponse(request, "login.html", {"next": next, "error": None})


@app.post("/login")
def login_submit(
    request: Request,
    password: str = Form(...),
    username: str = Form(""),
    remember: Optional[str] = Form(None),
    next: str = Form("/"),
):
    next = _safe_next(next)
    if not check_credentials(username, password):
        # Slow down brute force: ~1s penalty per failed attempt (sync handler,
        # so this only occupies a threadpool thread, not the event loop).
        time.sleep(1.0)
        return templates.TemplateResponse(
            request, "login.html",
            {"next": next, "error": "Неверный логин или пароль"},
            status_code=401,
        )
    resp = RedirectResponse(next, status_code=303)
    # "Remember this device" -> persistent cookie; otherwise a session cookie.
    max_age = REMEMBER_DAYS * 86400 if remember else None
    resp.set_cookie(
        AUTH_COOKIE_NAME, make_token(username or "admin"),
        max_age=max_age, httponly=True, samesite="lax",
        secure=AUTH_COOKIE_SECURE, path="/",
    )
    return resp


@app.get("/logout")
def logout():
    resp = RedirectResponse("/login", status_code=303)
    resp.delete_cookie(AUTH_COOKIE_NAME, path="/")
    return resp


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    jobs = list_jobs(limit=100)
    return templates.TemplateResponse(
        request, "index.html",
        {"jobs": jobs, "allow_server_path": ALLOW_SERVER_PATH},
    )


@app.get("/jobs/partial", response_class=HTMLResponse)
def jobs_partial(request: Request):
    """Jobs table fragment for periodic refresh on the dashboard."""
    jobs = list_jobs(limit=100)
    return templates.TemplateResponse(
        request, "_jobs_table.html", {"jobs": jobs}
    )


@app.post("/upload")
async def upload(
    request: Request,
    mode: str = Form("file"),
    file: Optional[List[UploadFile]] = File(None),
    server_path: Optional[str] = Form(None),
    url: Optional[str] = Form(None),
    title: Optional[str] = Form(None),
):
    """Create a job from an upload / server path / URL, with an optional name."""
    job_id = _gen_job_id()
    response = await _upload_impl(job_id, mode, file, server_path, url)
    if get_job(job_id):
        if not (title and title.strip()):
            title = await run_in_threadpool(default_job_title, job_id)
        if title:
            await run_in_threadpool(set_job_title, job_id, title)
    return response


async def _upload_impl(
    job_id: str,
    mode: str,
    file: Optional[List[UploadFile]],
    server_path: Optional[str],
    url: Optional[str],
):
    """
    Ingest a video three ways:
      - file:        browser upload; SEVERAL files = parts of one recording,
                     they go through the assembly editor (time-ordered concat)
      - server_path: a file OR A FOLDER OF PARTS already on the server/NAS
      - url:         http(s) link or Google Drive (downloaded by the worker)
    """

    if mode == "file":
        files = [f for f in (file or []) if f is not None and f.filename
                 and not _is_mac_junk(f.filename)]
        if not files:
            raise HTTPException(400, "No file provided")

        if len(files) == 1:
            f0 = files[0]
            ext = Path(f0.filename).suffix.lower()
            if ext not in VIDEO_EXTENSIONS:
                raise HTTPException(400, f"Unsupported format: {ext}")
            out_path = Path(VIDEOS_DIR) / f"{job_id}_{Path(f0.filename).name}"
            # Copy in a worker thread so a multi-GB upload doesn't block the event loop.
            ok = await run_in_threadpool(_save_upload, f0.file, out_path, UPLOAD_MAX_BYTES)
            if not ok:
                raise HTTPException(413, "File exceeds upload limit; use a server path instead")
            try:
                await run_in_threadpool(
                    create_web_job, job_id, str(out_path), f0.filename, source="web_upload"
                )
            except Exception:
                out_path.unlink(missing_ok=True)
                raise
            # ffmpeg frame grab: off the event loop, other requests keep flowing.
            await run_in_threadpool(_extract_sample_frame, str(out_path), job_id)
            return RedirectResponse(f"/jobs/{job_id}/configure", status_code=303)

        # Several files: parts of one long recording -> the assembly editor.
        parts = await _save_upload_parts(job_id, files)
        parts = sort_parts_by_time(parts)
        try:
            await run_in_threadpool(
                create_web_job, job_id, None, f"Запись из {len(parts)} частей",
                source="web_upload", status="parts",
            )
        except Exception:
            _discard_uploaded_parts(parts)
            raise
        await run_in_threadpool(_start_parts_analysis, job_id, {"parts": parts})
        return RedirectResponse(f"/jobs/{job_id}/assemble", status_code=303)

    if mode == "server_path":
        if not ALLOW_SERVER_PATH:
            raise HTTPException(403, "Server-path ingestion is disabled")
        # Windows Explorer's "Copy as path" wraps the path in quotes.
        server_path = (server_path or "").strip().strip('"').strip("'").strip()
        if not server_path:
            raise HTTPException(400, "No path provided")
        src = Path(server_path).expanduser()
        if not _server_path_allowed(server_path):
            raise HTTPException(403, "Path outside of allowed video directories")

        if await run_in_threadpool(src.is_dir):
            # A folder of DVR parts -> the assembly editor (files stay in place).
            candidates = await run_in_threadpool(_list_dir_videos, src)
            if not candidates:
                raise HTTPException(400, f"В папке нет видеофайлов: {server_path}")
            if len(candidates) > 1:
                parts = []
                for p in candidates:
                    try:
                        parts.append(
                            await run_in_threadpool(_build_part, str(p), p.name, False, job_id)
                        )
                    except Exception as e:
                        raise HTTPException(400, f"{p.name}: не удалось прочитать видео ({e})")
                parts = sort_parts_by_time(parts)
                await run_in_threadpool(
                    create_web_job, job_id, None, f"{src.name}: запись из {len(parts)} частей",
                    source="server_path", status="parts",
                )
                await run_in_threadpool(_start_parts_analysis, job_id, {"parts": parts})
                return RedirectResponse(f"/jobs/{job_id}/assemble", status_code=303)
            src = candidates[0]  # a folder with a single video = the single flow

        if not await run_in_threadpool(src.is_file):
            raise HTTPException(400, f"File not found on server: {server_path}")
        if not await run_in_threadpool(_is_video_file, src):
            raise HTTPException(
                400, f"Это не видеофайл ({', '.join(sorted(VIDEO_EXTENSIONS))}): {server_path}"
            )
        await run_in_threadpool(create_web_job, job_id, str(src), src.name, source="server_path")
        await run_in_threadpool(_extract_sample_frame, str(src), job_id)
        return RedirectResponse(f"/jobs/{job_id}/configure", status_code=303)

    if mode == "url":
        if not url:
            raise HTTPException(400, "No URL provided")
        # We can't preview a frame before download; store URL and use the default
        # line (it can be adjusted via env / re-run). Enqueue straight away.
        await run_in_threadpool(create_web_job, job_id, url, url, source="url")
        await run_in_threadpool(_enqueue_job, job_id)
        return RedirectResponse(f"/jobs/{job_id}", status_code=303)

    raise HTTPException(400, f"Unknown mode: {mode}")


@app.get("/jobs/{job_id}/configure", response_class=HTMLResponse)
def configure(request: Request, job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    # A multi-part job must be assembled into one video before drawing lines.
    if job["status"] in ("parts", "assembling") or (
        not job.get("video_path") and get_job_parts(job_id)
    ):
        return RedirectResponse(f"/jobs/{job_id}/assemble", status_code=303)
    frame_path = Path(FRAMES_DIR) / f"{job_id}.jpg"
    have_frame = frame_path.exists()
    return templates.TemplateResponse(
        request, "configure.html",
        {
            "job": job,
            "have_frame": have_frame,
            "default_direction": CROSSING_DIRECTION,
            "prev_lines": _previous_lines(job),
            "video_available": _video_available(job),
            "car_numbers": _default_car_numbers(job),
        },
    )


def _default_car_numbers(job: dict) -> str:
    """Prefill for the "body numbers" field: this job's own list on a re-run,
    else the list used last time, else the configured default."""
    raw = job.get("car_numbers")
    if raw is None:
        try:
            raw = last_car_numbers()
        except Exception:
            raw = None
    if raw is None:
        raw = TARGET_CAR_NUMBERS
    return ", ".join(parse_car_numbers(raw))


def _previous_lines(job: dict) -> Optional[dict]:
    """START/FINISH lines saved by an earlier run of this job, prefilled in the
    line editor so a re-run ("Пересчитать заново") needs no redrawing."""
    keys = ("sline_x1", "sline_y1", "sline_x2", "sline_y2",
            "fline_x1", "fline_y1", "fline_x2", "fline_y2")
    if not all(job.get(k) is not None for k in keys):
        return None
    return {
        "start": [[job["sline_x1"], job["sline_y1"]], [job["sline_x2"], job["sline_y2"]]],
        "finish": [[job["fline_x1"], job["fline_y1"]], [job["fline_x2"], job["fline_y2"]]],
    }


@app.post("/jobs/{job_id}/start")
def start(
    job_id: str,
    # START line (green)
    sx1: int = Form(...), sy1: int = Form(...), sx2: int = Form(...), sy2: int = Form(...),
    sdir: int = Form(1),
    # FINISH line (red)
    fx1: int = Form(...), fy1: int = Form(...), fx2: int = Form(...), fy2: int = Form(...),
    fdir: int = Form(1),
    # Body numbers of the cars that matter ("1, 3"); empty = any number.
    car_numbers: Optional[str] = Form(None),
):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    # Guard against double-submit / re-enqueue while a run is already active
    # (a second run would race the first one on the same job).
    if job["status"] in ("queued", "downloaded", "processing", "paused"):
        return RedirectResponse(f"/jobs/{job_id}", status_code=303)
    # Parts not assembled into a single video yet -> back to the editor.
    if job["status"] in ("parts", "assembling") or (
        not job.get("video_path") and get_job_parts(job_id)
    ):
        return RedirectResponse(f"/jobs/{job_id}/assemble", status_code=303)
    set_job_lines(job_id, (sx1, sy1, sx2, sy2), sdir, (fx1, fy1, fx2, fy2), fdir)
    # A form without the field (old page) keeps the default list.
    numbers = parse_car_numbers(TARGET_CAR_NUMBERS if car_numbers is None else car_numbers)
    set_job_car_numbers(job_id, ",".join(numbers))
    _enqueue_job(job_id)
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


# --------------------------------------------------------------------------- #
# Job management: name, pause / resume / stop, delete
# --------------------------------------------------------------------------- #

_RUNNING = ("queued", "downloaded", "processing", "paused")


def _back(nxt: str, job_id: str) -> RedirectResponse:
    """Return to the page the button was pressed on (list or job page)."""
    return RedirectResponse(_safe_next(nxt) if nxt else f"/jobs/{job_id}", status_code=303)


@app.post("/jobs/{job_id}/rename")
def rename_job(job_id: str, title: str = Form("")):
    if not get_job(job_id):
        raise HTTPException(404, "Job not found")
    set_job_title(job_id, title)
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


@app.post("/jobs/{job_id}/pause")
def pause_job(job_id: str, next: str = Form("")):
    """Hold a running job; the worker keeps its state and waits for resume."""
    if not get_job(job_id):
        raise HTTPException(404, "Job not found")
    set_job_control(job_id, "pause", status="paused", only_if_status=("processing",))
    return _back(next, job_id)


@app.post("/jobs/{job_id}/resume")
def resume_job(job_id: str, next: str = Form("")):
    if not get_job(job_id):
        raise HTTPException(404, "Job not found")
    set_job_control(job_id, None, status="processing", only_if_status=("paused",))
    return _back(next, job_id)


@app.post("/jobs/{job_id}/stop")
def stop_job(job_id: str, next: str = Form("")):
    """Stop for good. The worker notices within a second and discards partial
    laps; a job no worker is running (left over after a crash) is closed here."""
    if not get_job(job_id):
        raise HTTPException(404, "Job not found")
    if set_job_control(job_id, "cancel", status="cancelled", only_if_status=_RUNNING + ("pending",)):
        delete_laps_for_job(job_id)
    return _back(next, job_id)


def _delete_job_files(job: dict) -> int:
    """Delete everything this app stored for a job. Only files inside our own
    data folders are touched - a video given by server path is never deleted."""
    job_id = job["job_id"]
    removed = 0

    def _rm(p: Path) -> None:
        nonlocal removed
        try:
            if p.is_file():
                p.unlink()
                removed += 1
        except OSError as e:
            logger.warning("could not delete %s: %s", p, e)

    for folder in (EVIDENCE_DIR, FRAMES_DIR):
        for p in Path(folder).glob(f"{job_id}_*"):
            _rm(p)
    _rm(Path(FRAMES_DIR) / f"{job_id}.jpg")
    _rm(Path(LOGS_DIR) / f"{job_id}.log")
    _rm(Path(DEBUG_VIDEO_DIR) / f"{job_id}.mp4")
    videos = Path(VIDEOS_DIR).resolve()
    vp = job.get("video_path")
    if vp:
        p = Path(vp).resolve()
        if videos in p.parents:
            _rm(p)
    parts_dir = Path(VIDEOS_DIR) / f"{job_id}_parts"
    if parts_dir.is_dir():
        for p in parts_dir.iterdir():
            _rm(p)
        try:
            parts_dir.rmdir()
        except OSError:
            pass
    return removed


@app.post("/jobs/{job_id}/delete")
def delete_job_route(job_id: str):
    job = get_job(job_id)
    if not job:
        return RedirectResponse("/", status_code=303)
    if job["status"] in _RUNNING + ("assembling",):
        raise HTTPException(409, "Сначала остановите обработку задачи")
    files = _delete_job_files(job)
    laps_n = delete_job(job_id)
    logger.info("job %s deleted (%d laps, %d files)", job_id, laps_n, files)
    return RedirectResponse("/", status_code=303)


# --------------------------------------------------------------------------- #
# Multi-part assembly editor
# --------------------------------------------------------------------------- #

@app.get("/jobs/{job_id}/assemble", response_class=HTMLResponse)
def assemble_page(request: Request, job_id: str):
    """Order-check editor for recordings uploaded as several DVR parts."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    data = _load_parts_data(job_id)
    if not data or not data.get("parts"):
        # Not a multi-part job - send the user to the right place.
        return RedirectResponse(f"/jobs/{job_id}", status_code=303)
    job = get_job(job_id) or job
    chain = _chain_context(data)
    return templates.TemplateResponse(
        request, "assemble.html",
        {
            "job": job,
            "parts": _parts_view(data["parts"]),
            **chain,
            "analyzing": bool(data.get("analyzing")),
            "assembly_phase": data.get("assembly_phase"),
            "rev": _parts_rev(job),
            "next_url": _assemble_next_url(job, data),
            "gap_tolerance": int(VIDEO_PART_GAP_TOLERANCE_SEC),
            "overlap_tolerance": int(VIDEO_PART_OVERLAP_TOLERANCE_SEC),
            "allow_server_path": ALLOW_SERVER_PATH,
        },
    )


@app.get("/jobs/{job_id}/assemble/partial", response_class=HTMLResponse)
def assemble_partial(request: Request, job_id: str):
    """Editor fragment polled by the assemble page (OCR refinement, concat)."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return _render_parts_fragment(request, job)


@app.post("/jobs/{job_id}/parts/order")
def parts_order(job_id: str, order: str = Form(...), rev: str = Form(...)):
    """Persist a draft order immediately so refreshes cannot lose it."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] not in ("parts", "failed"):
        raise HTTPException(409, "Задача уже в работе")
    if rev != _parts_rev(job):
        raise HTTPException(409, "Список частей обновился — перезагрузите страницу")
    data = _load_parts_data(job_id, persist_upgrade=False)
    if not data or not data.get("parts"):
        raise HTTPException(400, "У задачи нет частей")
    if data.get("analyzing"):
        raise HTTPException(409, "Дождитесь окончания распознавания времени")
    data["parts"] = _parse_part_order(order, data["parts"])
    data["manual_order"] = True
    _bump_parts_revision(data)
    set_job_parts(job_id, data)
    new_job = get_job(job_id)
    return JSONResponse({"ok": True, "rev": _parts_rev(new_job)})


@app.post("/jobs/{job_id}/parts/time")
def parts_time(
    job_id: str,
    part_id: str = Form(...),
    start: str = Form(...),
    rev: str = Form(...),
):
    """Operator correction has higher priority than OCR/filename metadata."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] not in ("parts", "failed"):
        raise HTTPException(409, "Задача уже в работе")
    if rev != _parts_rev(job):
        raise HTTPException(409, "Список частей обновился — повторите изменение")
    data = _load_parts_data(job_id, persist_upgrade=False)
    if not data or not data.get("parts"):
        raise HTTPException(400, "У задачи нет частей")
    start_iso = _parse_local_datetime(start, "время начала")
    target = next((p for p in data["parts"] if str(p.get("id")) == part_id), None)
    if target is None:
        raise HTTPException(404, "Часть не найдена")
    target["start"] = start_iso
    target["src"] = "manual"
    target.pop("end", None)
    data["parts"] = sort_parts_by_time(data["parts"])
    data["manual_order"] = False
    _bump_parts_revision(data)
    set_job_parts(job_id, data)
    return RedirectResponse(f"/jobs/{job_id}/assemble", status_code=303)


@app.post("/jobs/{job_id}/parts/window")
def parts_window(
    job_id: str,
    expected_start: Optional[str] = Form(None),
    expected_end: Optional[str] = Form(None),
    rev: str = Form(...),
):
    """Save the expected shift/day interval to catch missing edge clips."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] not in ("parts", "failed"):
        raise HTTPException(409, "Задача уже в работе")
    if rev != _parts_rev(job):
        raise HTTPException(409, "Список частей обновился — повторите изменение")
    start_iso = _parse_local_datetime(expected_start, "ожидаемое начало")
    end_iso = _parse_local_datetime(expected_end, "ожидаемый конец")
    if start_iso and end_iso and iso_to_dt(end_iso) <= iso_to_dt(start_iso):
        raise HTTPException(400, "Ожидаемый конец должен быть позже начала")
    data = _load_parts_data(job_id, persist_upgrade=False)
    if not data:
        raise HTTPException(400, "У задачи нет частей")
    data["expected_start"] = start_iso
    data["expected_end"] = end_iso
    _bump_parts_revision(data)
    set_job_parts(job_id, data)
    return RedirectResponse(f"/jobs/{job_id}/assemble", status_code=303)


@app.post("/jobs/{job_id}/parts/remove")
def parts_remove(job_id: str, part_id: str = Form(...), rev: str = Form(...)):
    """Exclude an accidental duplicate without deleting the source file."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] not in ("parts", "failed"):
        raise HTTPException(409, "Задача уже в работе")
    if rev != _parts_rev(job):
        raise HTTPException(409, "Список частей обновился — повторите изменение")
    data = _load_parts_data(job_id, persist_upgrade=False)
    if not data or not data.get("parts"):
        raise HTTPException(400, "У задачи нет частей")
    remaining = [p for p in data["parts"] if str(p.get("id")) != part_id]
    if len(remaining) == len(data["parts"]):
        raise HTTPException(404, "Часть не найдена")
    if not remaining:
        raise HTTPException(400, "Нельзя исключить последнюю часть")
    removed = next(p for p in data["parts"] if str(p.get("id")) == part_id)
    data.setdefault("excluded_parts", []).append(removed)
    data["parts"] = remaining
    _bump_parts_revision(data)
    set_job_parts(job_id, data)
    return RedirectResponse(f"/jobs/{job_id}/assemble", status_code=303)


@app.post("/jobs/{job_id}/parts/add")
async def parts_add(
    request: Request,
    job_id: str,
    file: Optional[List[UploadFile]] = File(None),
    server_path: Optional[str] = Form(None),
):
    """Add missing parts to an existing multi-part job (found the lost hour)."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] not in ("parts", "failed"):
        raise HTTPException(409, "Задача уже в работе — добавить части нельзя")
    data = _load_parts_data(job_id)
    if not data or not data.get("parts"):
        raise HTTPException(400, "У задачи нет частей")

    added: List[dict] = []
    saved: List[Path] = []
    try:
        files = [f for f in (file or []) if f is not None and f.filename
                 and not _is_mac_junk(f.filename)]
        if files:
            parts_dir = Path(VIDEOS_DIR) / f"{job_id}_parts"
            parts_dir.mkdir(parents=True, exist_ok=True)
            # Unique prefix: a later add must never overwrite an earlier upload.
            batch = uuid.uuid4().hex[:6]
            for i, uf in enumerate(files):
                ext = Path(uf.filename).suffix.lower()
                if ext not in VIDEO_EXTENSIONS:
                    raise HTTPException(400, f"Неподдерживаемый формат: {uf.filename}")
                out_path = parts_dir / f"add{batch}_{i:03d}_{Path(uf.filename).name}"
                ok = await run_in_threadpool(_save_upload, uf.file, out_path, UPLOAD_MAX_BYTES)
                if not ok:
                    raise HTTPException(413, f"Файл {uf.filename} превышает лимит загрузки")
                saved.append(out_path)
                try:
                    added.append(await run_in_threadpool(_build_part, str(out_path), uf.filename, True, job_id))
                except Exception as e:
                    raise HTTPException(400, f"{uf.filename}: не удалось прочитать видео ({e})")

        server_path = (server_path or "").strip().strip('"').strip("'").strip()
        if server_path:
            if not ALLOW_SERVER_PATH:
                raise HTTPException(403, "Server-path ingestion is disabled")
            if not _server_path_allowed(server_path):
                raise HTTPException(403, "Path outside of allowed video directories")
            src = Path(server_path).expanduser()

            def _find_candidates() -> List[Path]:
                if src.is_dir():
                    return _list_dir_videos(src)
                return [src] if _is_video_file(src) else []

            candidates = await run_in_threadpool(_find_candidates)
            if not candidates:
                raise HTTPException(400, f"Не найдено видео по пути: {server_path}")
            existing_paths = {
                str(Path(p.get("path") or "").resolve()) for p in data["parts"] if p.get("path")
            }
            candidates = [p for p in candidates if str(p.resolve()) not in existing_paths]
            if not candidates:
                raise HTTPException(409, "Все найденные файлы уже есть в этой цепочке")
            for p in candidates:
                try:
                    added.append(await run_in_threadpool(_build_part, str(p), p.name, False, job_id))
                except Exception as e:
                    raise HTTPException(400, f"{p.name}: не удалось прочитать видео ({e})")

        if not added:
            return RedirectResponse(f"/jobs/{job_id}/assemble", status_code=303)

        # The uploads above can take minutes: re-check that nobody started the
        # assembly meanwhile, then merge into the CURRENT payload atomically so
        # OCR results / order edits made during the upload are not overwritten.
        job = await run_in_threadpool(get_job, job_id)
        if not job or job["status"] not in ("parts", "failed"):
            raise HTTPException(409, "Задача уже в работе — добавить части нельзя")
        token = uuid.uuid4().hex if TIMESTAMP_OCR_ENABLED else None

        def _merge(current: dict) -> dict:
            current["parts"] = sort_parts_by_time((current.get("parts") or []) + added)
            current["manual_order"] = False
            _normalize_parts_data(current)
            _bump_parts_revision(current)
            if token:
                current["analyzing"] = True
                current["analysis_token"] = token
            else:
                current["analyzing"] = False
                current.pop("analysis_token", None)
            return current

        if await run_in_threadpool(mutate_job_parts, job_id, _merge) is None:
            raise HTTPException(409, "Список частей пропал — перезагрузите страницу")
    except Exception:
        # Do not strand multi-gigabyte uploads the chain never got to reference.
        for path in saved:
            path.unlink(missing_ok=True)
        _discard_uploaded_parts(added)
        raise

    if job["status"] == "failed":
        update_job_status(job_id=job_id, status="parts", error_message=None)
    if token:
        _enqueue_task("web.tasks.run_analyze_job", job_id, 3600, token)
    return RedirectResponse(f"/jobs/{job_id}/assemble", status_code=303)


@app.post("/jobs/{job_id}/assemble/start")
def assemble_start(
    job_id: str,
    order: str = Form(...),
    rev: str = Form(...),
    acknowledge_issues: Optional[str] = Form(None),
):
    """Fix the confirmed order and queue the time-chain concatenation."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] == "assembling":
        return RedirectResponse(f"/jobs/{job_id}/assemble", status_code=303)
    if job["status"] not in ("parts", "failed"):
        raise HTTPException(409, "Задача уже в работе")
    if rev != _parts_rev(job):
        raise HTTPException(409, "Таймкоды обновились — проверьте цепочку ещё раз")

    # Parse the exact JSON snapshot represented by ``rev``. A second DB read
    # could already contain OCR changes and make stable IDs point elsewhere.
    import json
    try:
        data = json.loads(job.get("parts_json") or "")
    except Exception:
        data = None
    if not data or not data.get("parts"):
        raise HTTPException(400, "У задачи нет частей")
    _normalize_parts_data(data)
    if data.get("analyzing"):
        raise HTTPException(409, "Дождитесь окончания распознавания времени")

    data["parts"] = _parse_part_order(order, data["parts"])
    chain = _chain_context(data)
    if chain["camera_conflict"]:
        raise HTTPException(409, "Обнаружены части от разных камер — разделите их на разные задачи")
    raw_issues = compute_chain(
        data["parts"],
        gap_tolerance=VIDEO_PART_GAP_TOLERANCE_SEC,
        overlap_tolerance=VIDEO_PART_OVERLAP_TOLERANCE_SEC,
    )
    hard = [i for i in raw_issues if i["type"] in ("order", "overlap")]
    if hard:
        kind = "неверный порядок" if any(i["type"] == "order" for i in hard) else "перекрытие частей"
        raise HTTPException(409, f"Сборка остановлена: {kind}. Исправьте временную цепочку")
    if chain["confirmable"] and acknowledge_issues != "yes":
        raise HTTPException(409, "Подтвердите, что хотите продолжить с отмеченными пропусками")

    data["analyzing"] = False
    data.pop("analysis_token", None)
    data["review"] = {
        "acknowledged_issues": bool(chain["confirmable"]),
        "issues": raw_issues,
        "boundary_issues": compute_boundary_issues(
            data["parts"], data.get("expected_start"), data.get("expected_end"),
            gap_tolerance=VIDEO_PART_GAP_TOLERANCE_SEC,
            overlap_tolerance=VIDEO_PART_OVERLAP_TOLERANCE_SEC,
        ),
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }
    _bump_parts_revision(data)
    if not claim_job_for_assembly(job_id, job["parts_json"], data):
        raise HTTPException(409, "Задача уже запущена или список частей изменился")
    _enqueue_task("web.tasks.run_assemble_job", job_id, timeout=6 * 3600)
    return RedirectResponse(f"/jobs/{job_id}/assemble", status_code=303)


def _video_available(job) -> bool:
    """The uploaded recording still exists on disk and can be played back."""
    p = job.get("video_path")
    return bool(p) and Path(p).is_file()


def _job_page_ctx(job: dict) -> dict:
    report = get_lap_report(job["job_id"]) if job["status"] == "completed" else None
    data = get_job_parts(job["job_id"])
    # A failure BEFORE assembly finished belongs to the assemble editor, not
    # to the processing pipeline - the job page words it differently.
    assemble_failed = (
        job["status"] == "failed" and bool(data) and not data.get("assembled")
    )
    return {
        "job": job,
        "report": report,
        "video_available": _video_available(job),
        "assemble_failed": assemble_failed,
    }


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_detail(request: Request, job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return templates.TemplateResponse(request, "job.html", _job_page_ctx(job))


@app.get("/jobs/{job_id}/status", response_class=HTMLResponse)
def job_status(request: Request, job_id: str):
    """Fragment polled by the job page: progress bar or final report."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return templates.TemplateResponse(request, "_job_status.html", _job_page_ctx(job))


@app.get("/video/{job_id}")
def serve_video(job_id: str):
    """Stream the uploaded recording for in-browser playback.

    FileResponse handles HTTP Range requests, so the <video> player can seek
    straight to a lap's timecode without downloading the whole file.
    """
    job = get_job(job_id)
    if not job or not _video_available(job):
        raise HTTPException(404, "Video not found")
    path = job["video_path"]
    media_type = mimetypes.guess_type(path)[0] or "video/mp4"
    if media_type == "video/quicktime":
        media_type = "video/mp4"  # let browsers try the H.264 stream in .mov
    return FileResponse(path, media_type=media_type)


@app.get("/jobs/{job_id}/parts/{part_id}/video")
def serve_part_video(job_id: str, part_id: str):
    """Authenticated preview of one source clip from the assembly editor."""
    job = get_job(job_id)
    data = _load_parts_data(job_id, persist_upgrade=False) if job else None
    if not job or not data:
        raise HTTPException(404, "Job not found")
    part = next((p for p in data.get("parts") or [] if str(p.get("id")) == part_id), None)
    if not part:
        raise HTTPException(404, "Часть не найдена")
    path = Path(part.get("path") or "")
    if not path.is_file():
        raise HTTPException(404, "Видеофайл части не найден")
    media_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    if media_type == "video/quicktime":
        media_type = "video/mp4"
    return FileResponse(str(path), media_type=media_type)


@app.get("/jobs/{job_id}/report.csv")
def report_csv(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    report = get_lap_report(job_id)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["car", "lap", "start", "finish", "lap_time", "photo", "group"])
    for group, cars in (("ours", report["cars"]), ("other", report.get("other_cars") or [])):
        for car in cars:
            for r in car["rows"]:
                w.writerow([car["plate"], r["n"], r["start"], r["finish"], r["duration"],
                            r.get("photo") or "", group])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="report_{job_id}.csv"'},
    )


@app.get("/frame/{job_id}.jpg")
def serve_frame(job_id: str):
    # Guard against traversal (e.g. job_id containing ".."): resolve and confirm
    # the file sits directly inside FRAMES_DIR.
    p = (Path(FRAMES_DIR) / f"{job_id}.jpg").resolve()
    if Path(FRAMES_DIR).resolve() not in p.parents or not p.exists():
        raise HTTPException(404, "Frame not found")
    return FileResponse(str(p))


@app.get("/evidence/{name}")
def serve_evidence(name: str):
    # Prevent path traversal; only serve files directly in EVIDENCE_DIR.
    p = (Path(EVIDENCE_DIR) / name).resolve()
    if Path(EVIDENCE_DIR).resolve() not in p.parents or not p.exists():
        raise HTTPException(404, "Evidence not found")
    return FileResponse(str(p))


_FAVICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
    "<text y='.9em' font-size='90'>🏁</text></svg>"
)


@app.get("/favicon.ico")
def favicon():
    logo = BASE_DIR / "static" / "logo.png"
    if logo.exists():
        return FileResponse(str(logo))
    return Response(content=_FAVICON_SVG, media_type="image/svg+xml")


@app.get("/healthz")
def healthz():
    q = _get_queue()
    return JSONResponse({"ok": True, "redis": q is not None})


if __name__ == "__main__":
    import uvicorn
    from config import WEB_HOST, WEB_PORT
    uvicorn.run("web.app:app", host=WEB_HOST, port=WEB_PORT, reload=False)
