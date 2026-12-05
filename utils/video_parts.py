"""
Multi-part CCTV recordings: probing, start-time detection, time-chain
validation and ffmpeg concatenation.

DVRs export a day as many ~1h files. To count laps across the whole day the
parts must be joined IN TIME ORDER. Start time of a part is detected, in order
of trust:
  1. "ocr"      - the wall clock burned into the frame (worker-side, needs the
                  heavy OCR stack; see web/tasks.run_analyze_job),
  2. "filename" - a datetime embedded in the file name (most DVRs do this),
  3. "meta"     - the container's creation_time tag (least reliable: some DVRs
                  stamp the END of recording).

Everything in this module is torch-free; cv2 is imported lazily so the web
process stays light.
"""
from __future__ import annotations

import calendar
import logging
import re
import shutil
import subprocess
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger(__name__)

# Slack when checking that part N+1 starts where part N ended. DVR chunks
# rarely align to the second (dropped frames, rounded durations).
# Library-level backwards-compatible default. The web application passes its
# stricter configurable value (10s by default) explicitly.
GAP_TOLERANCE_SEC = 120.0
OVERLAP_TOLERANCE_SEC = 2.0

# Sources ranked by trust; a lower-trust source never overwrites a higher one.
TIME_SOURCE_RANK = {"manual": 4, "ocr": 3, "filename": 2, "meta": 1, None: 0}

# Datetime patterns DVRs put into file names, most specific first:
#   ch01_20260526080000.mp4, 2026-05-26_08-00-00.avi, 20260526-0800.mp4 ...
_FN_WITH_SECONDS = re.compile(
    r"(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})[-_ .T]?(\d{2})[-_.:h]?(\d{2})[-_.:m]?(\d{2})(?!\d)"
)
_FN_NO_SECONDS = re.compile(
    r"(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})[-_ .T]?(\d{2})[-_.:h]?(\d{2})(?!\d)"
)


def parse_time_from_filename(name: str) -> Optional[datetime]:
    """Extract a plausible datetime from a DVR file name, or None."""
    for rx, has_sec in ((_FN_WITH_SECONDS, True), (_FN_NO_SECONDS, False)):
        for m in rx.finditer(name):
            g = [int(x) for x in m.groups()]
            if not has_sec:
                g.append(0)
            y, mo, d, h, mi, s = g
            if h > 23 or mi > 59 or s > 59:
                continue
            try:
                return datetime(y, mo, d, h, mi, s)
            except ValueError:
                continue
    return None


def _parse_creation_time(raw: str, camera_timezone: str = "Asia/Samarkand") -> Optional[datetime]:
    """Parse a container creation_time tag like '2026-05-26T08:00:00.000000Z'."""
    if not raw:
        return None
    raw = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    # Container tags are often UTC (``...Z``), while filenames and burned-in
    # clocks use camera-local time.  Convert aware values before dropping the
    # timezone so all sources share one naive, camera-local convention.
    if dt.tzinfo is not None:
        try:
            dt = dt.astimezone(ZoneInfo(camera_timezone))
        except ZoneInfoNotFoundError:
            logger.warning("unknown CAMERA_TIMEZONE %r; keeping container timezone", camera_timezone)
    return dt.replace(tzinfo=None)


def probe_part(path: str, camera_timezone: str = "Asia/Samarkand") -> Dict[str, Any]:
    """ffprobe one part: duration, geometry, codec, container creation_time."""
    import ffmpeg  # thin wrapper, cheap import

    info = ffmpeg.probe(str(path))
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if v is None:
        raise ValueError("в файле нет видеопотока")
    fmt = info.get("format", {})
    dur = float(v.get("duration") or fmt.get("duration") or 0)
    tags = {**(fmt.get("tags") or {}), **(v.get("tags") or {})}
    return {
        "dur": dur,
        "width": int(v.get("width", 0)),
        "height": int(v.get("height", 0)),
        "vcodec": v.get("codec_name", "?"),
        "creation": _parse_creation_time(tags.get("creation_time", ""), camera_timezone),
    }


def extract_thumb(video_path: str, out_jpg: str, at_sec: float = 1.0,
                  width: int = 320, quality: int = 80) -> bool:
    """Small first-look thumbnail for the parts editor. Best-effort."""
    import cv2  # lazy: keep the web process light until needed

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, at_sec * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            return False
        h, w = frame.shape[:2]
        if w > width:
            frame = cv2.resize(frame, (width, max(1, int(h * width / w))))
        cv2.imwrite(str(out_jpg), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return True
    finally:
        cap.release()


def extract_clock_strip(video_path: str, out_jpg: str, at_sec: float,
                        region_frac=(0.0, 0.0, 1.0, 0.12), width: int = 640,
                        quality: int = 85) -> bool:
    """Crop the DVR's burned-in clock region from one frame, upscaled so the
    operator can READ the on-screen time and check it against the detected
    start/end of the part. Best-effort; region_frac = (x1, y1, x2, y2) as
    fractions of the frame (same convention as TIMESTAMP_OCR_REGION)."""
    import cv2  # lazy

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, at_sec) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            return False
        h, w = frame.shape[:2]
        x1 = max(0, int(region_frac[0] * w)); y1 = max(0, int(region_frac[1] * h))
        x2 = min(w, int(region_frac[2] * w)); y2 = min(h, int(region_frac[3] * h))
        if x2 - x1 < 8 or y2 - y1 < 4:
            return False
        crop = frame[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        if cw != width:
            crop = cv2.resize(crop, (width, max(8, int(ch * width / cw))),
                              interpolation=cv2.INTER_CUBIC if cw < width else cv2.INTER_AREA)
        cv2.imwrite(str(out_jpg), crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return True
    finally:
        cap.release()


def extract_frame_for_lines(video_path: str, out_jpg: str) -> Optional[tuple]:
    """Full-size representative frame for the line editor. Returns (w, h) or None.

    Same policy as the original web-app helper: take a frame ~10% into the
    video (the very first frames are often black/IDR garbage on DVRs).
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, max(0, total // 10)))
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            return None
        h, w = frame.shape[:2]
        cv2.imwrite(str(out_jpg), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return w, h
    finally:
        cap.release()


def read_part_clock(video_path: str, recognizer, region_frac, date_order="auto",
                    try_at=(1.0, 5.0, 15.0)) -> Optional[datetime]:
    """OCR the burned-in clock near the start of a part -> its real start time.

    Reads a frame at `t` seconds, parses the clock, returns clock - t (i.e. the
    time at offset 0). Worker-side only: the recognizer is the heavy OCR stack.
    """
    import cv2

    from utils.timestamp_ocr import parse_datetime

    if recognizer is None or not recognizer.available:
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    candidates: List[datetime] = []
    try:
        for t in try_at:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            x1 = max(0, int(region_frac[0] * w)); y1 = max(0, int(region_frac[1] * h))
            x2 = min(w, int(region_frac[2] * w)); y2 = min(h, int(region_frac[3] * h))
            crop = frame[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else frame
            dt = parse_datetime(recognizer.read_raw_text(crop), date_order)
            if dt:
                candidates.append(dt - timedelta(seconds=t))
    finally:
        cap.release()
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # A single OCR digit error must not move an hour-long clip to another day.
    # Choose the largest cluster whose inferred offset-0 clocks agree within
    # three seconds; if several samples exist but none agree, keep the safer
    # filename/metadata time instead.
    clusters = [
        [other for other in candidates if abs((other - center).total_seconds()) <= 3.0]
        for center in candidates
    ]
    best = max(clusters, key=len)
    if len(best) < 2:
        return None
    best.sort()
    return best[len(best) // 2]


# --------------------------------------------------------------------------- #
# Ordering & the time chain
# --------------------------------------------------------------------------- #

def iso_to_dt(iso: str) -> datetime:
    return datetime.fromisoformat(iso)


def dt_to_epoch(dt: datetime) -> float:
    """Naive camera-local datetime -> epoch seconds (treated as UTC).

    Used only as a monotonic scale for the editor UI and chain math, so the
    'pretend it is UTC' convention is fine and DST-proof.
    """
    return float(calendar.timegm(dt.timetuple()))


def set_part_time(part: Dict[str, Any], dt: Optional[datetime], source: str) -> bool:
    """Set a part's start time if `source` outranks the current one."""
    if dt is None:
        return False
    if TIME_SOURCE_RANK.get(source, 0) <= TIME_SOURCE_RANK.get(part.get("src"), 0):
        return False
    part["start"] = dt.isoformat()
    part["src"] = source
    return True


def part_end(part: Dict[str, Any]) -> Optional[datetime]:
    """Return the best known end time for a part.

    A future DVR-specific analyzer may store an OCR-derived ``end``.  Until
    then the reliable fallback is start + probed media duration.
    """
    if part.get("end"):
        return iso_to_dt(part["end"])
    if not part.get("start") or part.get("dur") is None:
        return None
    return iso_to_dt(part["start"]) + timedelta(seconds=float(part["dur"]))


def sort_parts_by_time(parts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Timed parts sorted by start time; untimed parts keep their relative
    order and go to the end (the editor flags them for manual placement)."""
    timed = [p for p in parts if p.get("start")]
    untimed = [p for p in parts if not p.get("start")]
    timed.sort(key=lambda p: p["start"])
    return timed + untimed


def compute_chain(
    parts: List[Dict[str, Any]],
    tolerance: Optional[float] = None,
    gap_tolerance: float = GAP_TOLERANCE_SEC,
    overlap_tolerance: float = OVERLAP_TOLERANCE_SEC,
) -> List[Dict[str, Any]]:
    """Issues between consecutive parts in the CURRENT order.

    Returns one entry per junction i-1 -> i:
      {"after": i-1, "type": "ok" | "gap" | "overlap" | "order" | "unknown",
       "seconds": <gap/overlap size>, "from": iso, "to": iso}
    "order" = the next part starts BEFORE the previous one (wrong order).
    "unknown" = either side has no detected time; the chain can't be checked.
    """
    # Backwards-compatible shorthand used by older callers/tests.
    if tolerance is not None:
        gap_tolerance = overlap_tolerance = float(tolerance)

    issues: List[Dict[str, Any]] = []
    for i in range(1, len(parts)):
        a, b = parts[i - 1], parts[i]
        if not a.get("start") or not b.get("start"):
            issues.append({"after": i - 1, "type": "unknown"})
            continue
        a_start = iso_to_dt(a["start"])
        a_end = part_end(a)
        if a_end is None:
            issues.append({"after": i - 1, "type": "unknown"})
            continue
        b_start = iso_to_dt(b["start"])
        delta = (b_start - a_end).total_seconds()
        if b_start < a_start:
            issues.append({"after": i - 1, "type": "order", "seconds": -delta})
        elif delta > gap_tolerance:
            issues.append({
                "after": i - 1, "type": "gap", "seconds": delta,
                "from": a_end.isoformat(), "to": b_start.isoformat(),
            })
        elif delta < -overlap_tolerance:
            issues.append({"after": i - 1, "type": "overlap", "seconds": -delta})
        else:
            issues.append({"after": i - 1, "type": "ok", "seconds": delta})
    return issues


def compute_boundary_issues(
    parts: List[Dict[str, Any]],
    expected_start: Optional[str] = None,
    expected_end: Optional[str] = None,
    gap_tolerance: float = GAP_TOLERANCE_SEC,
    overlap_tolerance: float = OVERLAP_TOLERANCE_SEC,
) -> List[Dict[str, Any]]:
    """Check whether the selected parts cover an optional expected window.

    Internal gaps can be inferred from adjacent clips.  Missing first/last
    clips are unknowable unless the operator supplies the expected recording
    window, e.g. 08:00–20:00; this helper makes those edge gaps explicit.
    """
    if not parts:
        return []
    issues: List[Dict[str, Any]] = []
    first, last = parts[0], parts[-1]

    if expected_start:
        if not first.get("start"):
            issues.append({"position": "start", "type": "unknown"})
        else:
            exp = iso_to_dt(expected_start)
            actual = iso_to_dt(first["start"])
            delta = (actual - exp).total_seconds()
            if delta > gap_tolerance:
                issues.append({
                    "position": "start", "type": "gap", "seconds": delta,
                    "from": exp.isoformat(), "to": actual.isoformat(),
                })
            elif delta < -overlap_tolerance:
                issues.append({
                    "position": "start", "type": "outside", "seconds": -delta,
                    "from": actual.isoformat(), "to": exp.isoformat(),
                })
            else:
                issues.append({"position": "start", "type": "ok", "seconds": delta})

    if expected_end:
        actual = part_end(last)
        if actual is None:
            issues.append({"position": "end", "type": "unknown"})
        else:
            exp = iso_to_dt(expected_end)
            delta = (exp - actual).total_seconds()
            if delta > gap_tolerance:
                issues.append({
                    "position": "end", "type": "gap", "seconds": delta,
                    "from": actual.isoformat(), "to": exp.isoformat(),
                })
            elif delta < -overlap_tolerance:
                issues.append({
                    "position": "end", "type": "outside", "seconds": -delta,
                    "from": exp.isoformat(), "to": actual.isoformat(),
                })
            else:
                issues.append({"position": "end", "type": "ok", "seconds": delta})
    return issues


def validate_order(order: List[int], n: int) -> bool:
    """The submitted order must be a permutation of range(n)."""
    return sorted(order) == list(range(n))


# --------------------------------------------------------------------------- #
# Concatenation
# --------------------------------------------------------------------------- #

def _ffmpeg_bin() -> Optional[str]:
    return shutil.which("ffmpeg")


# Keys ffmpeg emits on stdout in `-progress` mode; anything else on the merged
# stream is treated as error/log text.
_PROGRESS_KEYS = (
    "frame=", "fps=", "stream_", "bitrate=", "total_size=", "out_time_us=",
    "out_time_ms=", "out_time=", "dup_frames=", "drop_frames=", "speed=",
    "progress=",
)


def parse_ffmpeg_progress_line(line: str) -> Optional[float]:
    """One `-progress` key=value line -> encoded position in SECONDS, or None.

    ffmpeg quirk: both out_time_us and out_time_ms carry MICROseconds (the
    "_ms" name is historical). out_time=HH:MM:SS.micro is the readable twin.
    Values may be "N/A" while the muxer warms up.
    """
    line = line.strip()
    if line.startswith(("out_time_us=", "out_time_ms=")):
        raw = line.split("=", 1)[1].strip()
        if not raw or raw == "N/A":
            return None
        try:
            return max(0.0, int(raw) / 1_000_000.0)
        except ValueError:
            return None
    if line.startswith("out_time="):
        raw = line.split("=", 1)[1].strip()
        m = re.match(r"(\d+):(\d{2}):(\d{2})(?:\.(\d+))?$", raw)
        if not m:
            return None
        frac = float("0." + m.group(4)) if m.group(4) else 0.0
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + frac
    return None


def _concat_list_file(paths: List[str], list_path: Path) -> None:
    # ffmpeg concat demuxer quoting: wrap in single quotes, escape inner ones.
    lines = []
    for p in paths:
        if "\n" in str(p) or "\r" in str(p):
            raise ValueError("имя файла содержит перевод строки")
        escaped = str(Path(p).resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def concat_videos(paths: List[str], out_path: str,
                  log: Optional[logging.Logger] = None,
                  progress_callback=None) -> Dict[str, Any]:
    """Join parts into one file, preserving the given order.

    Tries a lossless stream copy first (instant even for a full day when all
    parts come from the same camera); if the copy fails or the resulting
    duration is off, falls back to re-encoding (slow but always works).

    progress_callback, when given, is called as (percent, done_sec, total_sec,
    method) - throttled - so a UI can show a live bar during the slow re-encode
    path. Exceptions from the callback are swallowed.
    Returns {"success", "method", "duration", "error"}.
    """
    log = log or logger
    ffmpeg_bin = _ffmpeg_bin()
    if not ffmpeg_bin:
        return {"success": False, "error": "ffmpeg не найден в PATH"}

    from utils.ffmpeg_utils import get_video_metadata

    expected = 0.0
    for p in paths:
        if not Path(p).is_file():
            return {"success": False, "error": f"часть не найдена: {p}"}
        expected += get_video_metadata(str(p)).get("duration", 0) or 0

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(f".{out.stem}.{uuid.uuid4().hex[:8]}.partial{out.suffix}")
    list_path = tmp_out.with_suffix(tmp_out.suffix + ".concat.txt")
    try:
        _concat_list_file(paths, list_path)
    except (OSError, ValueError) as exc:
        list_path.unlink(missing_ok=True)
        return {"success": False, "error": f"не удалось подготовить список частей: {exc}"}

    def _emit(pct: float, done: float, method: str) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(pct, done, expected, method)
        except Exception:
            pass

    def _run(extra: List[str], method: str) -> tuple:
        """Run ffmpeg streaming its -progress feed; returns (returncode, err_text).

        stderr is merged into stdout (single pipe - no deadlock risk); progress
        key=value lines drive the callback, everything else is kept as the
        error text for diagnostics.
        """
        cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
               "-f", "concat", "-safe", "0", "-i", str(list_path)] + extra + \
              ["-progress", "pipe:1", str(tmp_out)]
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        err_lines: List[str] = []
        # Throttle: at most one callback per ~0.5% of the total (min 2s of video).
        step = max(2.0, expected / 200.0) if expected > 0 else 2.0
        last = -step
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                sec = parse_ffmpeg_progress_line(line)
                if sec is not None:
                    if expected > 0 and sec - last >= step:
                        last = sec
                        _emit(min(99.0, sec / expected * 100.0), sec, method)
                    continue
                if line.strip() and not line.startswith(_PROGRESS_KEYS):
                    err_lines.append(line)
                    del err_lines[:-60]  # keep the tail only
        finally:
            rc = proc.wait()
        return rc, "".join(err_lines).strip()

    def _duration_ok() -> bool:
        got = get_video_metadata(str(tmp_out)).get("duration", 0) or 0
        # A percentage-only tolerance is dangerous for a 24-hour recording:
        # 2% would silently accept almost 29 missing minutes.  Allow a small
        # per-junction rounding budget, capped at 30 seconds total.
        allowed = max(2.0, min(30.0, len(paths) * 1.5))
        return got > 0 and (expected <= 0 or abs(got - expected) <= allowed)

    def _junctions_decode() -> bool:
        """Decode a short sample around every join before publishing output."""
        if not paths:
            return False
        offsets = []
        acc = 0.0
        for p in paths[:-1]:
            acc += get_video_metadata(str(p)).get("duration", 0) or 0
            if acc > 0:
                offsets.append(acc)
        # Include the start/end so a truncated but duration-shaped file cannot
        # be mistaken for a valid result.  Fast input seeking keeps this cheap.
        probes = [0.0] + offsets
        if expected > 1:
            probes.append(max(0.0, expected - 1.0))
        for at in probes:
            cmd = [
                ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-ss",
                f"{max(0.0, at - 0.25):.3f}", "-i", str(tmp_out), "-t", "0.5",
                "-map", "0:v:0", "-f", "null", "-",
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                log.warning("concat validation failed near %.3fs: %s", at, (r.stderr or "")[-400:])
                return False
        return True

    def _publish(method: str) -> Optional[Dict[str, Any]]:
        # Validation can take a moment on a day-long file - show it as the tail
        # of the bar rather than a freeze at the last encode percent.
        _emit(99.0, expected, method)
        if not _duration_ok() or not _junctions_decode():
            return None
        got = get_video_metadata(str(tmp_out)).get("duration", 0)
        tmp_out.replace(out)  # same directory -> atomic publication
        _emit(100.0, got or expected, method)
        log.info("concat: %s ok, %.1fs (expected %.1fs)", method, got, expected)
        return {"success": True, "method": method, "duration": got, "verified": True}

    try:
        rc, err_text = _run(["-c", "copy"], "copy")
        if rc == 0 and tmp_out.is_file():
            published = _publish("copy")
            if published:
                return published
        log.warning("concat: stream copy failed or duration off (%s) - re-encoding",
                    err_text[-400:] or "duration mismatch")

        tmp_out.unlink(missing_ok=True)
        _emit(0.0, 0.0, "reencode")  # bar restarts for the slow path
        rc, err_text = _run(["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-an"], "reencode")
        if rc == 0 and tmp_out.is_file():
            published = _publish("reencode")
            if published:
                return published
        err = err_text[-800:] or "ffmpeg завершился с ошибкой"
        tmp_out.unlink(missing_ok=True)
        return {"success": False, "error": err}
    finally:
        list_path.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
