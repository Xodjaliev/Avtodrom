"""
Background processing job for the web app (run by an RQ worker).

This is the "heavy worker" half of the architecture: the FastAPI site enqueues
`run_processing_job(job_id)` and a separate `rq worker` process runs it. It has
NO Telegram dependency - results live in the DB and on disk for the dashboard.

Run a worker with:
    rq worker avtodrom            # (queue name from config / default)
"""
import asyncio
import logging
import traceback
from datetime import datetime
from pathlib import Path

import time

from config import (
    LOGS_DIR, VIDEOS_DIR, FRAMES_DIR, EVIDENCE_DIR, DEBUG_VIDEO_DIR,
    DELETE_VIDEO_AFTER_PROCESSING, RETENTION_DAYS,
    TIMESTAMP_OCR_REGION, TIMESTAMP_DATE_ORDER,
    VIDEO_PART_GAP_TOLERANCE_SEC, VIDEO_PART_OVERLAP_TOLERANCE_SEC,
)
from db import (
    ensure_tables, get_job, update_job_status, set_progress, delete_laps_for_job,
    set_job_parts, get_job_parts, set_job_video_path,
    mutate_job_parts, utcnow, set_job_self_check, get_job_control, set_job_control,
    get_lap_report, set_job_open_starts,
)
# processor (torch + ultralytics) is imported lazily in run_processing_job:
# assembly / clock-analysis jobs and the web tests don't need it, and the
# import alone can take minutes on a cold machine.


def _cleanup_old_artifacts(logger) -> None:
    """Delete generated artifacts older than RETENTION_DAYS (0 = disabled).

    Keeps the disk from filling up on day-long recordings: sample frames,
    evidence screenshots and debug videos all accumulate per job otherwise.
    """
    if RETENTION_DAYS <= 0:
        return
    cutoff = time.time() - RETENTION_DAYS * 86400
    removed = 0
    for d in (FRAMES_DIR, EVIDENCE_DIR, DEBUG_VIDEO_DIR):
        try:
            for p in Path(d).iterdir():
                if p.is_file() and p.stat().st_mtime < cutoff:
                    p.unlink(missing_ok=True)
                    removed += 1
        except FileNotFoundError:
            continue
        except Exception as e:
            logger.warning(f"retention cleanup error in {d}: {e}")
    if removed:
        logger.info(f"Retention cleanup: removed {removed} file(s) older than {RETENTION_DAYS}d")


def _setup_job_logger(job_id: str):
    """Logger that writes to console + data/logs/<job>.log."""
    logger = logging.getLogger(f"webjob.{job_id}")
    logger.setLevel(logging.DEBUG)
    logger.handlers = []

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(console)

    log_path = Path(LOGS_DIR) / f"{job_id}.log"
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)
    return logger, str(log_path)


def _resolve_source_to_local(job: dict, logger) -> str:
    """
    Return a local video path for the job, downloading first if the source is a
    URL. Upload / server-path jobs already have a local video_path.
    """
    source = job.get("source") or "web_upload"
    video_path = job.get("video_path")

    if source in ("web_upload", "server_path"):
        if not video_path or not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        return video_path

    if source == "url":
        # Lazy import so non-URL deployments don't need aiohttp/rclone.
        from utils.video_downloader import download_video, extract_google_drive_id
        url = video_path  # for url jobs we stored the URL in video_path
        out_path = str(Path(VIDEOS_DIR) / f"{job['job_id']}.mp4")
        file_id = extract_google_drive_id(url)
        if file_id:
            from utils.rclone_downloader import download_with_rclone, check_rclone_health
            logger.info("URL is Google Drive -> rclone")
            health = asyncio.run(check_rclone_health())
            if health.get("status") != "ready":
                raise RuntimeError(f"rclone not ready: {health}")
            res = asyncio.run(download_with_rclone(
                file_id=file_id, output_path=out_path,
                remote_name=health["remote_name"],
            ))
        else:
            logger.info("URL is direct HTTP -> streaming download")
            res = asyncio.run(download_video(url=url, output_path=out_path, max_bytes=None))
        if not res.get("success"):
            raise RuntimeError(f"Download failed: {res.get('error')}")
        # Persist the resolved local path back onto the job.
        update_job_status(job_id=job["job_id"], status="downloaded")
        from db import engine, jobs
        from sqlalchemy import update as _update
        with engine.begin() as conn:
            conn.execute(_update(jobs).where(jobs.c.job_id == job["job_id"]).values(video_path=out_path))
        return out_path

    raise ValueError(f"Unknown job source: {source}")


def run_analyze_job(job_id: str, analysis_token: str = None) -> dict:
    """Refine part start times by OCR-ing the burned-in CCTV clock.

    Enqueued right after a multi-part upload. The web app has already filled
    times from file names / container metadata; here the heavy OCR stack reads
    the actual wall clock in each part's first frames - the most trustworthy
    source - and re-sorts the parts. Best-effort: parts whose clock can't be
    read keep their previous time source.
    """
    ensure_tables()
    logger, _ = _setup_job_logger(job_id)
    data = get_job_parts(job_id)
    if not data or not data.get("parts"):
        logger.warning("analyze: job %s has no parts payload", job_id)
        return {"analyzed": 0}

    from utils.plate_ocr import get_recognizer
    from utils.video_parts import read_part_clock, set_part_time, sort_parts_by_time

    analysis_token = analysis_token or data.get("analysis_token")
    parts = [dict(p) for p in data["parts"]]
    found = {}
    refined = 0
    try:
        recognizer = get_recognizer()
        if recognizer.available:
            for p in parts:
                if p.get("src") in ("manual", "ocr"):
                    continue
                try:
                    dt = read_part_clock(
                        p["path"], recognizer, TIMESTAMP_OCR_REGION, TIMESTAMP_DATE_ORDER
                    )
                except Exception as e:
                    logger.warning("analyze: %s: clock OCR failed: %s", p.get("name"), e)
                    continue
                if dt and p.get("start"):
                    try:
                        previous = datetime.fromisoformat(p["start"])
                        if abs((dt - previous).total_seconds()) > 24 * 3600:
                            logger.warning(
                                "analyze: %s: rejecting OCR outlier %s (previous %s)",
                                p.get("name"), dt, previous,
                            )
                            dt = None
                    except Exception:
                        pass
                if dt:
                    key = str(p.get("id") or p.get("path"))
                    found[key] = dt
                    logger.info("analyze: %s starts at %s (clock OCR)", p.get("name"), dt)
        else:
            logger.info("analyze: OCR backend unavailable - keeping filename/metadata times")
    except Exception as e:
        # The merge/finalizer below still clears the spinner for this token.
        logger.exception("analyze: OCR initialization failed: %s", e)
    finally:
        def _merge(current: dict) -> dict:
            nonlocal refined
            token_matches = not analysis_token or current.get("analysis_token") == analysis_token
            changed = False
            for part in current.get("parts") or []:
                key = str(part.get("id") or part.get("path"))
                dt = found.get(key)
                if dt and set_part_time(part, dt, "ocr"):
                    refined += 1
                    changed = True
            # A newer upload may have started another analysis. Merge safe
            # per-part findings, but only the matching worker may clear/sort it.
            if token_matches:
                if changed and not current.get("manual_order"):
                    current["parts"] = sort_parts_by_time(current.get("parts") or [])
                current["analyzing"] = False
                current.pop("analysis_token", None)
            if changed or token_matches:
                current["revision"] = int(current.get("revision") or 0) + 1
            return current

        merged = mutate_job_parts(job_id, _merge)
        if merged is None:
            logger.warning("analyze: parts disappeared before results could be merged")

    job = get_job(job_id)
    logger.info("analyze: refined %d of %d part(s); job status %s",
                refined, len(parts), job and job.get("status"))
    return {"analyzed": refined}


def run_assemble_job(job_id: str) -> dict:
    """Concatenate the parts in their confirmed order into one recording.

    On success: the job's video_path points at the assembled file, our own
    uploaded part files are deleted (server files referenced by path are never
    touched), a line-editor frame is extracted, and the job returns to the
    normal 'created' flow (configure lines -> process).
    """
    ensure_tables()
    logger, log_path = _setup_job_logger(job_id)
    logger.info("=== Assemble job %s starting ===", job_id)
    data = get_job_parts(job_id)
    if not data or not data.get("parts"):
        update_job_status(job_id=job_id, status="failed",
                          finished_at=utcnow(), error_message="нет частей для склейки")
        raise RuntimeError(f"Job {job_id} has no parts")

    from utils.video_parts import (
        compute_boundary_issues, compute_chain, concat_videos, extract_frame_for_lines,
    )

    parts = data["parts"]
    issues = compute_chain(
        parts,
        gap_tolerance=VIDEO_PART_GAP_TOLERANCE_SEC,
        overlap_tolerance=VIDEO_PART_OVERLAP_TOLERANCE_SEC,
    )
    boundary_issues = compute_boundary_issues(
        parts, data.get("expected_start"), data.get("expected_end"),
        gap_tolerance=VIDEO_PART_GAP_TOLERANCE_SEC,
        overlap_tolerance=VIDEO_PART_OVERLAP_TOLERANCE_SEC,
    )
    hard = [issue for issue in issues if issue["type"] in ("order", "overlap")]
    if hard:
        update_job_status(
            job_id=job_id, status="failed", finished_at=utcnow(),
            error_message="Сборка остановлена: нарушен порядок или части перекрываются",
        )
        raise RuntimeError("unsafe time chain: order/overlap")
    needs_ack = any(
        issue["type"] in ("gap", "unknown") for issue in issues + boundary_issues
    )
    review = data.get("review") or {}
    if needs_ack and not review.get("acknowledged_issues"):
        update_job_status(
            job_id=job_id, status="failed", finished_at=utcnow(),
            error_message="Найдены пропуски или неизвестные таймкоды без подтверждения",
        )
        raise RuntimeError("unacknowledged gap/unknown in time chain")

    camera_ids = {str(p.get("camera")) for p in parts if p.get("camera")}
    if len(camera_ids) > 1:
        update_job_status(
            job_id=job_id, status="failed", finished_at=utcnow(),
            error_message="В одной цепочке обнаружены записи разных камер",
        )
        raise RuntimeError("mixed camera channels")

    for issue in issues:
        if issue["type"] == "gap":
            logger.warning(
                "chain: разрыв %.0f мин между частями %d и %d (%s -> %s)",
                issue["seconds"] / 60, issue["after"] + 1, issue["after"] + 2,
                issue.get("from"), issue.get("to"),
            )
        elif issue["type"] in ("overlap", "order", "unknown"):
            logger.warning("chain: %s после части %d", issue["type"], issue["after"] + 1)

    # Persist a map from source clips to the compact output timeline. At a
    # confirmed gap, processing resets tracking/lap state at this boundary so
    # a car cannot complete a fictitious lap across missing footage.
    manifest_parts = []
    discontinuities = []
    output_offset = 0.0
    for i, part in enumerate(parts):
        if i:
            issue = issues[i - 1]
            if issue["type"] in ("gap", "unknown"):
                discontinuities.append(output_offset)
        duration = float(part.get("dur") or 0)
        manifest_parts.append({
            "id": part.get("id"), "name": part.get("name"),
            "source_start": part.get("start"),
            "output_start": output_offset, "duration": duration,
        })
        output_offset += duration

    out_path = str(Path(VIDEOS_DIR) / f"{job_id}_assembled.mp4")

    # Live progress for the assemble page. The stream-copy path finishes in
    # seconds; the bar matters for the slow re-encode fallback on day-long
    # recordings. progress_frames/total_frames carry SECONDS of video here.
    expected_total = sum(float(p.get("dur") or 0) for p in parts)
    data.pop("assembly_phase", None)  # a retry must not show last run's phase
    set_job_parts(job_id, data)
    set_progress(job_id, 0.0, 0, int(round(expected_total)))
    phase = {"m": None}

    def on_concat_progress(pct: float, done: float, total: float, method: str):
        if method != phase["m"]:
            phase["m"] = method
            data["assembly_phase"] = method
            set_job_parts(job_id, data)
            if method == "reencode":
                logger.info("assembly fell back to re-encode - slow path, bar restarts")
        set_progress(job_id, pct, int(done), int(round(total or expected_total)))

    try:
        res = concat_videos(
            [p["path"] for p in parts], out_path, log=logger,
            progress_callback=on_concat_progress,
        )
        if not res.get("success") or not res.get("verified"):
            raise RuntimeError(f"Склейка не удалась: {res.get('error')}")

        set_job_video_path(job_id, out_path)
        data["assembled"] = True
        data["method"] = res.get("method")
        data["cleanup_pending"] = True
        data["assembly_manifest"] = {
            "parts": manifest_parts,
            "issues": issues,
            "boundary_issues": boundary_issues,
            "discontinuities": discontinuities,
            "output_duration": res.get("duration"),
            "verified": True,
        }
        data["revision"] = int(data.get("revision") or 0) + 1
        set_job_parts(job_id, data)

        # Keep uploaded originals until lap processing also succeeds. A valid
        # duration alone cannot prove a full-day result is semantically intact,
        # and deleting the sources here would make a retry impossible.
        logger.info("source parts retained until processing completes")

        if extract_frame_for_lines(out_path, str(Path(FRAMES_DIR) / f"{job_id}.jpg")) is None:
            logger.warning("could not extract a line-editor frame from the assembled video")

        update_job_status(
            job_id=job_id, status="created", log_path=log_path, error_message=None
        )
        logger.info("=== Assemble job %s done: %s, %.1f s of video ===",
                    job_id, res.get("method"), res.get("duration") or 0)
        return res
    except Exception as e:
        logger.error("Assemble job %s failed: %s", job_id, e)
        logger.error(traceback.format_exc())
        update_job_status(job_id=job_id, status="failed",
                          finished_at=utcnow(), error_message=str(e))
        raise


def run_processing_job(job_id: str) -> dict:
    """Entry point enqueued by the web app. Processes one video end-to-end,
    keeping the computer from idle-sleeping meanwhile."""
    from config import KEEP_AWAKE_WHILE_PROCESSING
    from utils.keep_awake import keep_awake
    with keep_awake(KEEP_AWAKE_WHILE_PROCESSING):
        return _run_processing_job(job_id)


def _run_processing_job(job_id: str) -> dict:
    from processor import process_video, ProcessingCancelled

    ensure_tables()
    logger, log_path = _setup_job_logger(job_id)
    logger.info(f"=== Web job {job_id} starting ===")

    job = get_job(job_id)
    if not job:
        raise RuntimeError(f"Job {job_id} not found in DB")
    # Stopped from the UI while it was still waiting in the queue.
    if job.get("control") == "cancel" or job.get("status") == "cancelled":
        logger.info(f"Job {job_id} was stopped before it started - skipping")
        set_job_control(job_id, None)
        return {"status": "cancelled"}

    try:
        video_path = _resolve_source_to_local(job, logger)

        # Per-job START (green) and FINISH (red) lines drawn in the UI.
        start_line = finish_line = None
        start_dir = finish_dir = 1
        # NOTE: direction 0 means "either way" - must not be coerced to 1.
        if all(job.get(k) is not None for k in ("sline_x1", "sline_y1", "sline_x2", "sline_y2")):
            start_line = ((job["sline_x1"], job["sline_y1"]), (job["sline_x2"], job["sline_y2"]))
            start_dir = job["sdir"] if job.get("sdir") is not None else 1
        if all(job.get(k) is not None for k in ("fline_x1", "fline_y1", "fline_x2", "fline_y2")):
            finish_line = ((job["fline_x1"], job["fline_y1"]), (job["fline_x2"], job["fline_y2"]))
            finish_dir = job["fdir"] if job.get("fdir") is not None else 1
        # Legacy single-line fallback.
        if start_line is None and all(job.get(k) is not None for k in ("line_x1", "line_y1", "line_x2", "line_y2")):
            start_line = ((job["line_x1"], job["line_y1"]), (job["line_x2"], job["line_y2"]))
            start_dir = job["crossing_direction"] if job.get("crossing_direction") is not None else 1
        logger.info(f"start_line={start_line} dir={start_dir} | finish_line={finish_line} dir={finish_dir}")
        # Body numbers of the cars that matter; NULL (job made before this
        # setting existed) = the configured default.
        from config import TARGET_CAR_NUMBERS, parse_car_numbers
        raw_numbers = job.get("car_numbers")
        target_numbers = parse_car_numbers(TARGET_CAR_NUMBERS if raw_numbers is None else raw_numbers)
        logger.info(f"target car numbers: {', '.join(target_numbers) or 'any'}")

        update_job_status(job_id=job_id, status="processing",
                          started_at=utcnow(), log_path=log_path)

        # CRITICAL: wipe laps from any previous run of this job, otherwise a
        # re-run (retry after failure, manual restart) would double-count.
        wiped = delete_laps_for_job(job_id)
        if wiped:
            logger.info(f"Removed {wiped} lap(s) from a previous run of {job_id}")
        set_job_self_check(job_id, None, None)  # previous run's numbers are stale
        set_job_open_starts(job_id, None)

        def on_progress(p: dict):
            set_progress(
                job_id=job_id,
                percent=p["percent"],
                frames_done=p["frames_done"],
                frames_total=p["frames_total"],
                total_laps=p["laps"],
                total_tracks=p["tracks"],
            )

        parts_data = get_job_parts(job_id) or {}
        manifest = parts_data.get("assembly_manifest") or {}
        discontinuities = [
            float(x) for x in manifest.get("discontinuities") or []
            if x is not None
        ]

        result = process_video(
            video_path=video_path,
            job_id=job_id,
            notify_callback=None,
            logger=logger,
            progress_callback=on_progress,
            start_line=start_line,
            start_direction=start_dir,
            finish_line=finish_line,
            finish_direction=finish_dir,
            discontinuities=discontinuities,
            target_numbers=target_numbers,
            control_check=lambda: get_job_control(job_id),
        )
        # Stop pressed during the final reconciliation (after the frame loop).
        if get_job_control(job_id) == "cancel":
            raise ProcessingCancelled("stopped by user")

        set_job_self_check(
            job_id, result.get("unpaired_start"), result.get("unpaired_finish"),
            result.get("ours_unpaired_start"), result.get("ours_unpaired_finish"),
        )
        set_job_open_starts(job_id, result.get("open_starts"))
        # The job list shows the laps of the job's own cars (other vehicles
        # on the track are listed separately in the report).
        update_job_status(
            job_id=job_id,
            status="completed",
            finished_at=utcnow(),
            total_tracks=result["total_tracks"],
            total_laps=get_lap_report(job_id)["total_laps"],
        )
        # process_video already emitted a final 100% progress tick via the
        # callback, so we don't overwrite the frame counters here.
        logger.info(f"=== Web job {job_id} completed: "
                    f"{result['total_tracks']} tracks, {result['total_laps']} laps ===")

        # The assembled output is now proven usable by the actual processing
        # pipeline; browser-uploaded source parts can finally be removed. NAS /
        # server-path sources are never touched.
        if parts_data.get("cleanup_pending"):
            removed = 0
            cleanup_parts = (parts_data.get("parts") or []) + (parts_data.get("excluded_parts") or [])
            for part in cleanup_parts:
                if not part.get("own"):
                    continue
                try:
                    Path(part["path"]).unlink(missing_ok=True)
                    removed += 1
                except Exception as e:
                    logger.warning("could not delete source part %s: %s", part.get("path"), e)
            parts_dir = Path(VIDEOS_DIR) / f"{job_id}_parts"
            try:
                if parts_dir.is_dir() and not any(parts_dir.iterdir()):
                    parts_dir.rmdir()
            except OSError:
                pass
            parts_data["cleanup_pending"] = False
            parts_data["source_parts_cleaned"] = removed
            parts_data["revision"] = int(parts_data.get("revision") or 0) + 1
            set_job_parts(job_id, parts_data)
            logger.info("deleted %d uploaded source part(s) after successful processing", removed)

        # Only delete videos WE produced (uploads / URL downloads). NEVER delete
        # a user's own file referenced by server_path.
        if DELETE_VIDEO_AFTER_PROCESSING and job.get("source") in ("web_upload", "url"):
            try:
                Path(video_path).unlink(missing_ok=True)
                logger.info(f"Deleted source video {video_path} (retention policy)")
            except Exception as e:
                logger.warning(f"Could not delete source video: {e}")

        _cleanup_old_artifacts(logger)
        return result

    except ProcessingCancelled:
        # Partial results of a stopped run would look like a finished report.
        wiped = delete_laps_for_job(job_id)
        set_job_self_check(job_id, None, None)
        set_job_control(job_id, None, status="cancelled")
        set_progress(job_id, percent=0.0, frames_done=0, frames_total=0, total_laps=0, total_tracks=0)
        logger.info(f"=== Web job {job_id} stopped by the user ({wiped} partial lap(s) discarded) ===")
        return {"status": "cancelled"}

    except Exception as e:
        err = str(e)
        logger.error(f"Job {job_id} failed: {err}")
        logger.error(traceback.format_exc())
        update_job_status(
            job_id=job_id, status="failed",
            finished_at=utcnow(), error_message=err,
        )
        raise
