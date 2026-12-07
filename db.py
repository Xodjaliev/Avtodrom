"""Database models and operations for AvtoDrom Lap Counter."""
import json
import logging
import os
from sqlalchemy import (
    create_engine, MetaData, Table, Column,
    Integer, BigInteger, String, DateTime, Float, Text,
    select, insert, update, delete, inspect, text
)
from sqlalchemy.engine import Engine
from datetime import datetime, timezone
from typing import Optional, Tuple, List, Dict, Any, Callable
from config import DATABASE_URL

logger = logging.getLogger(__name__)


def utcnow() -> datetime:
    """Naive UTC now. Columns are tz-naive, so we keep storing naive UTC values
    (same as the deprecated datetime.utcnow this replaces)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)

engine = create_engine(DATABASE_URL, future=True)
metadata = MetaData()

# ============ Table Definitions ============

cars = Table(
    "cars", metadata,
    Column("id", Integer, primary_key=True),
    Column("plate", String(64), unique=True, nullable=False),
    Column("first_seen", DateTime, nullable=False),
    Column("last_seen", DateTime, nullable=False),
    Column("total_laps", Integer, default=0)
)

laps = Table(
    "laps", metadata,
    Column("id", Integer, primary_key=True),
    Column("car_id", Integer, nullable=True),
    Column("job_id", String(64), nullable=False),
    Column("track_uuid", String(128), nullable=False),
    Column("lap_number", Integer, nullable=False),
    Column("lap_time_seconds", Float, nullable=False),
    Column("lap_time_mmss", String(10), nullable=False),
    Column("timestamp_utc", DateTime, nullable=False),
    Column("plate_estimate", String(64)),
    Column("plate_confidence", Float, default=0.0),
    Column("evidence_path", Text),
    # Two-line timing: when the car crossed START and FINISH, and the duration.
    Column("start_time_seconds", Float),       # video offset at START crossing
    Column("finish_time_seconds", Float),      # video offset at FINISH crossing
    Column("lap_duration_seconds", Float),     # finish - start
    Column("start_clock", DateTime),           # real wall-clock at START (from CCTV)
    Column("finish_clock", DateTime),          # real wall-clock at FINISH
    # JSON list of quality flags ("stitched", "near_end", "low_conf") set by
    # the pipeline; the report adds statistical ones ("outlier", "ident_weak").
    Column("flags", Text),
    # Best-angle photo of the car (crop), shared by all laps of one track.
    Column("photo_path", Text),
    Column("created_at", DateTime, default=utcnow)
)

jobs = Table(
    "jobs", metadata,
    Column("id", Integer, primary_key=True),
    Column("job_id", String(64), unique=True, nullable=False),
    # Telegram fields are optional now that the web UI is the primary entry point.
    Column("user_id", BigInteger, nullable=True),
    Column("chat_id", BigInteger, nullable=True),
    Column("video_path", Text, nullable=True),
    Column("original_filename", String(255)),
    Column("file_checksum", String(64)),
    Column("status", String(32), default="pending"),
    Column("source", String(32), default="web"),  # web_upload | server_path | url
    Column("created_at", DateTime, default=utcnow),
    Column("started_at", DateTime),
    Column("finished_at", DateTime),
    Column("total_tracks", Integer, default=0),
    Column("total_laps", Integer, default=0),
    # Progress for the web UI on long videos.
    Column("progress_percent", Float, default=0.0),
    Column("progress_frames", Integer, default=0),
    Column("total_frames", Integer, default=0),
    # Per-job control line (single-line fallback mode).
    Column("line_x1", Integer),
    Column("line_y1", Integer),
    Column("line_x2", Integer),
    Column("line_y2", Integer),
    Column("crossing_direction", Integer, default=1),
    # Two-line mode: START (green) + FINISH (red) lines, each with a direction.
    Column("sline_x1", Integer),
    Column("sline_y1", Integer),
    Column("sline_x2", Integer),
    Column("sline_y2", Integer),
    Column("sdir", Integer, default=1),
    Column("fline_x1", Integer),
    Column("fline_y1", Integer),
    Column("fline_x2", Integer),
    Column("fline_y2", Integer),
    Column("fdir", Integer, default=1),
    # Real-time window of the session (from the burned-in CCTV clock).
    Column("session_start_clock", DateTime),
    Column("session_end_clock", DateTime),
    # Self-check of the two-line counter: crossings that never became a lap
    # (START without FINISH / FINISH without START). NULL = not measured.
    Column("unpaired_start", Integer),
    Column("unpaired_finish", Integer),
    # The same, counting only the job's own recognised cars (body number /
    # the truck): other vehicles' crossings can never be joined. NULL = old run.
    Column("ours_unpaired_start", Integer),
    Column("ours_unpaired_finish", Integer),
    # JSON [{car, start_sec, start_clock}]: our cars' STARTs whose FINISH was
    # never recognised (the car drove off without showing its number). NULL = old run.
    Column("open_starts_json", Text),
    # Body numbers of the cars that matter for this job ("1,3"); NULL = any.
    Column("car_numbers", Text),
    # Human name of the job shown in the UI instead of the job id.
    Column("title", String(200)),
    # Control request from the UI to the running worker: NULL | "pause" | "cancel".
    Column("control", String(16)),
    # Multi-part recordings: JSON {"parts": [...], "analyzing": bool} while the
    # job is being assembled from several DVR files (see utils/video_parts.py).
    Column("parts_json", Text),
    Column("log_path", Text),
    Column("error_message", Text)
)


def ensure_tables():
    """Create tables if missing, then add any columns added since the DB was made.

    create_all() never ALTERs existing tables, so when the schema gains a column
    an old DB would 500 with 'no such column'. This lightweight auto-migration
    adds the missing (nullable) columns instead - safe on SQLite and Postgres.
    """
    metadata.create_all(engine)
    try:
        _auto_migrate()
    except Exception as e:
        logger.warning("auto-migrate skipped: %s", e)


def _auto_migrate():
    """Best-effort ADD COLUMN for any model columns missing from the live DB."""
    insp = inspect(engine)
    existing_tables = set(insp.get_table_names())
    for table in metadata.tables.values():
        if table.name not in existing_tables:
            continue
        live_cols = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name in live_cols:
                continue
            coltype = col.type.compile(dialect=engine.dialect)
            ddl = f'ALTER TABLE {table.name} ADD COLUMN {col.name} {coltype}'
            try:
                with engine.begin() as conn:
                    conn.execute(text(ddl))
                logger.info("auto-migrate: added %s.%s", table.name, col.name)
            except Exception as e:
                logger.warning("auto-migrate: could not add %s.%s: %s", table.name, col.name, e)

    # Legacy Telegram-era schemas made these three fields NOT NULL. Web jobs
    # have no Telegram user/chat, and multi-part jobs do not get video_path
    # until assembly finishes. PostgreSQL can relax those constraints in-place.
    if engine.dialect.name == "postgresql" and "jobs" in existing_tables:
        legacy_nullable = {"user_id", "chat_id", "video_path"}
        live = {c["name"]: c for c in inspect(engine).get_columns("jobs")}
        for name in legacy_nullable:
            if name not in live or live[name].get("nullable", True):
                continue
            try:
                with engine.begin() as conn:
                    conn.execute(text(f'ALTER TABLE jobs ALTER COLUMN "{name}" DROP NOT NULL'))
                logger.info("auto-migrate: relaxed jobs.%s NOT NULL", name)
            except Exception as e:
                logger.warning("auto-migrate: could not relax jobs.%s: %s", name, e)


# ============ Job Operations ============

def create_web_job(
    job_id: str,
    video_path: Optional[str],
    original_filename: str,
    source: str = "web_upload",
    file_checksum: Optional[str] = None,
    status: str = "created",
) -> int:
    """Create a job from the web UI (no Telegram user/chat)."""
    with engine.begin() as conn:
        result = conn.execute(insert(jobs).values(
            job_id=job_id,
            # Sentinels keep web jobs compatible even if a legacy DB user is
            # not allowed to ALTER TABLE. Current schemas accept them too.
            user_id=0,
            chat_id=0,
            video_path=video_path or "",
            original_filename=original_filename,
            file_checksum=file_checksum,
            source=source,
            status=status,
            created_at=utcnow(),
        ))
        return result.inserted_primary_key[0]


def list_jobs(limit: int = 100) -> List[Dict[str, Any]]:
    """Most recent jobs first, for the dashboard."""
    with engine.begin() as conn:
        rows = conn.execute(
            select(jobs).order_by(jobs.c.created_at.desc()).limit(limit)
        ).fetchall()
        return [dict(row._mapping) for row in rows]


def set_progress(
    job_id: str,
    percent: float,
    frames_done: int,
    frames_total: int,
    total_laps: Optional[int] = None,
    total_tracks: Optional[int] = None,
) -> None:
    """Update progress fields for the web UI (called periodically by the worker)."""
    values = {
        "progress_percent": percent,
        "progress_frames": frames_done,
        "total_frames": frames_total,
    }
    if total_laps is not None:
        values["total_laps"] = total_laps
    if total_tracks is not None:
        values["total_tracks"] = total_tracks
    with engine.begin() as conn:
        conn.execute(update(jobs).where(jobs.c.job_id == job_id).values(**values))


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Get job by job_id."""
    with engine.begin() as conn:
        row = conn.execute(
            select(jobs).where(jobs.c.job_id == job_id)
        ).fetchone()
        if row:
            return dict(row._mapping)
        return None


def update_job_status(
    job_id: str,
    status: str,
    started_at: Optional[datetime] = None,
    finished_at: Optional[datetime] = None,
    total_tracks: Optional[int] = None,
    total_laps: Optional[int] = None,
    log_path: Optional[str] = None,
    error_message: Optional[str] = None
):
    """Update job status and related fields."""
    values = {"status": status}
    if started_at:
        values["started_at"] = started_at
    if finished_at:
        values["finished_at"] = finished_at
    if total_tracks is not None:
        values["total_tracks"] = total_tracks
    if total_laps is not None:
        values["total_laps"] = total_laps
    if log_path:
        values["log_path"] = log_path
    if error_message is not None:
        values["error_message"] = error_message
    
    with engine.begin() as conn:
        conn.execute(
            update(jobs).where(jobs.c.job_id == job_id).values(**values)
        )


def set_job_lines(
    job_id: str,
    start: Tuple[int, int, int, int],
    start_dir: int,
    finish: Tuple[int, int, int, int],
    finish_dir: int,
) -> None:
    """Store the two control lines (START + FINISH) drawn for a job."""
    with engine.begin() as conn:
        conn.execute(
            update(jobs).where(jobs.c.job_id == job_id).values(
                sline_x1=start[0], sline_y1=start[1], sline_x2=start[2], sline_y2=start[3],
                sdir=start_dir,
                fline_x1=finish[0], fline_y1=finish[1], fline_x2=finish[2], fline_y2=finish[3],
                fdir=finish_dir,
            )
        )


def set_job_title(job_id: str, title: Optional[str]) -> None:
    """Rename a job (None / empty = no name, the UI falls back to the file name)."""
    title = (title or "").strip()[:200] or None
    with engine.begin() as conn:
        conn.execute(update(jobs).where(jobs.c.job_id == job_id).values(title=title))


def set_job_control(job_id: str, control: Optional[str], status: Optional[str] = None,
                    only_if_status: Optional[Tuple[str, ...]] = None) -> bool:
    """Set the UI->worker control flag (and optionally the status) atomically.

    only_if_status: change nothing unless the job is currently in one of these
    statuses (guards against racing the worker). Returns True if a row changed.
    """
    values: Dict[str, Any] = {"control": control}
    if status is not None:
        values["status"] = status
        if status == "cancelled":
            values["finished_at"] = utcnow()
    stmt = update(jobs).where(jobs.c.job_id == job_id)
    if only_if_status:
        stmt = stmt.where(jobs.c.status.in_(only_if_status))
    with engine.begin() as conn:
        return (conn.execute(stmt.values(**values)).rowcount or 0) > 0


def get_job_control(job_id: str) -> Optional[str]:
    """The pending control request for a job ("pause" / "cancel") or None."""
    with engine.begin() as conn:
        row = conn.execute(select(jobs.c.control).where(jobs.c.job_id == job_id)).first()
    return row[0] if row else None


def delete_job(job_id: str) -> int:
    """Remove a job and its laps from the DB. Returns the number of laps removed.
    Files on disk are the caller's business (see web.app._delete_job_files)."""
    with engine.begin() as conn:
        n = conn.execute(delete(laps).where(laps.c.job_id == job_id)).rowcount or 0
        conn.execute(delete(jobs).where(jobs.c.job_id == job_id))
    return n


def set_job_car_numbers(job_id: str, numbers: Optional[str]) -> None:
    """Store the body numbers ("1,3") of the cars that matter for a job."""
    with engine.begin() as conn:
        conn.execute(update(jobs).where(jobs.c.job_id == job_id).values(car_numbers=numbers))


def last_car_numbers() -> Optional[str]:
    """Body-number list of the most recently configured job (form default)."""
    with engine.begin() as conn:
        row = conn.execute(
            select(jobs.c.car_numbers)
            .where(jobs.c.car_numbers.isnot(None))
            .order_by(jobs.c.id.desc())
            .limit(1)
        ).first()
    return row[0] if row else None


def set_job_parts(job_id: str, parts_data: Dict[str, Any]) -> None:
    """Store the multi-part payload ({"parts": [...], "analyzing": bool})."""
    import json
    with engine.begin() as conn:
        conn.execute(
            update(jobs).where(jobs.c.job_id == job_id).values(
                parts_json=json.dumps(parts_data, ensure_ascii=False)
            )
        )


def mutate_job_parts(
    job_id: str,
    mutator: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    """Atomically read/modify/write a job's parts payload.

    PostgreSQL locks the row via ``FOR UPDATE``. SQLite serializes the write
    transaction. This prevents the long-running OCR worker from replacing a
    newer order or dropping parts that the operator added meanwhile.
    """
    import json
    with engine.begin() as conn:
        row = conn.execute(
            select(jobs.c.parts_json)
            .where(jobs.c.job_id == job_id)
            .with_for_update()
        ).fetchone()
        if not row or not row.parts_json:
            return None
        try:
            data = json.loads(row.parts_json)
        except Exception:
            return None
        result = mutator(data)
        updated = data if result is None else result
        conn.execute(
            update(jobs).where(jobs.c.job_id == job_id).values(
                parts_json=json.dumps(updated, ensure_ascii=False)
            )
        )
        return updated


def claim_job_for_assembly(
    job_id: str,
    expected_parts_json: str,
    parts_data: Dict[str, Any],
) -> bool:
    """Atomically freeze a reviewed timeline and claim its assembly job.

    The exact JSON snapshot and current status must still match what the user
    reviewed. Two simultaneous submits therefore enqueue at most one worker,
    and an OCR update turns the other form into a stale request instead of
    silently changing its order.
    """
    import json
    payload = json.dumps(parts_data, ensure_ascii=False)
    with engine.begin() as conn:
        result = conn.execute(
            update(jobs)
            .where(
                jobs.c.job_id == job_id,
                jobs.c.status.in_(("parts", "failed")),
                jobs.c.parts_json == expected_parts_json,
            )
            .values(status="assembling", parts_json=payload, error_message=None)
        )
        return result.rowcount == 1


def get_job_parts(job_id: str) -> Optional[Dict[str, Any]]:
    """Parse a job's parts payload, or None when the job has no parts."""
    import json
    job = get_job(job_id)
    if not job or not job.get("parts_json"):
        return None
    try:
        return json.loads(job["parts_json"])
    except Exception:
        return None


def set_job_video_path(job_id: str, video_path: str) -> None:
    """Point the job at its (assembled) video file."""
    with engine.begin() as conn:
        conn.execute(
            update(jobs).where(jobs.c.job_id == job_id).values(video_path=video_path)
        )


def set_session_clocks(
    job_id: str,
    start_clock: Optional[datetime],
    end_clock: Optional[datetime],
) -> None:
    """Store the real-time window of the session (from the burned-in clock)."""
    with engine.begin() as conn:
        conn.execute(
            update(jobs).where(jobs.c.job_id == job_id).values(
                session_start_clock=start_clock,
                session_end_clock=end_clock,
            )
        )


def set_job_self_check(
    job_id: str,
    unpaired_start: Optional[int],
    unpaired_finish: Optional[int],
    ours_unpaired_start: Optional[int] = None,
    ours_unpaired_finish: Optional[int] = None,
) -> None:
    """Store the counter's unpaired-crossing totals (None = not measured)."""
    with engine.begin() as conn:
        conn.execute(
            update(jobs).where(jobs.c.job_id == job_id).values(
                unpaired_start=unpaired_start,
                unpaired_finish=unpaired_finish,
                ours_unpaired_start=ours_unpaired_start,
                ours_unpaired_finish=ours_unpaired_finish,
            )
        )


def set_job_open_starts(job_id: str, items: Optional[List[Dict[str, Any]]]) -> None:
    """Store our cars' STARTs without a recognised FINISH (None = not measured)."""
    with engine.begin() as conn:
        conn.execute(
            update(jobs).where(jobs.c.job_id == job_id).values(
                open_starts_json=json.dumps(items, ensure_ascii=False) if items is not None else None
            )
        )


# ============ Car Operations ============

def upsert_car(plate: str, first_seen: datetime = None, last_seen: datetime = None) -> int:
    """
    Insert or update car by plate.
    Returns car_id.
    """
    first_seen = first_seen or utcnow()
    last_seen = last_seen or utcnow()
    
    with engine.begin() as conn:
        row = conn.execute(
            select(cars).where(cars.c.plate == plate)
        ).fetchone()
        
        if row:
            conn.execute(
                update(cars)
                .where(cars.c.id == row.id)
                .values(last_seen=last_seen)
            )
            return row.id
    # New plate. Two workers can meet the same new plate at once: the second
    # INSERT then violates the UNIQUE(plate) constraint - re-read instead of
    # crashing the whole processing job.
    from sqlalchemy.exc import IntegrityError
    try:
        with engine.begin() as conn:
            result = conn.execute(insert(cars).values(
                plate=plate,
                first_seen=first_seen,
                last_seen=last_seen,
                total_laps=0
            ))
            return result.inserted_primary_key[0]
    except IntegrityError:
        with engine.begin() as conn:
            row = conn.execute(select(cars.c.id).where(cars.c.plate == plate)).fetchone()
            if row is None:
                raise
            conn.execute(update(cars).where(cars.c.id == row.id).values(last_seen=last_seen))
            return row.id


# ============ Lap Operations ============

def delete_laps_for_job(job_id: str) -> int:
    """
    Remove all laps previously recorded for a job.

    Called at the start of (re)processing so a re-run never duplicates laps
    on top of the previous run's results. Returns the number of rows deleted.
    """
    with engine.begin() as conn:
        result = conn.execute(delete(laps).where(laps.c.job_id == job_id))
        return result.rowcount or 0

def record_lap(
    job_id: str,
    track_uuid: str,
    lap_number: int,
    lap_time_seconds: float,
    lap_time_mmss: str,
    timestamp_utc: datetime,
    plate_estimate: Optional[str],
    plate_confidence: float,
    evidence_path: str,
    car_id: Optional[int] = None,
    start_time_seconds: Optional[float] = None,
    finish_time_seconds: Optional[float] = None,
    lap_duration_seconds: Optional[float] = None,
    start_clock: Optional[datetime] = None,
    finish_clock: Optional[datetime] = None,
    flags: Optional[str] = None,
    photo_path: Optional[str] = None,
) -> int:
    """
    Record a lap crossing (with optional START/FINISH times and real clocks).
    Returns lap_id.
    """
    with engine.begin() as conn:
        result = conn.execute(insert(laps).values(
            car_id=car_id,
            job_id=job_id,
            track_uuid=track_uuid,
            lap_number=lap_number,
            lap_time_seconds=lap_time_seconds,
            lap_time_mmss=lap_time_mmss,
            timestamp_utc=timestamp_utc,
            plate_estimate=plate_estimate,
            plate_confidence=plate_confidence,
            evidence_path=evidence_path,
            start_time_seconds=start_time_seconds,
            finish_time_seconds=finish_time_seconds,
            lap_duration_seconds=lap_duration_seconds,
            start_clock=start_clock,
            finish_clock=finish_clock,
            flags=flags,
            photo_path=photo_path,
        ))
        # NOTE: cars.total_laps is intentionally NOT maintained here - reports
        # aggregate from the laps table directly, and plate reconciliation can
        # reassign laps to another car after the fact.
        return result.inserted_primary_key[0]


def get_laps_by_job(job_id: str) -> List[Dict[str, Any]]:
    """Get all laps for a job."""
    with engine.begin() as conn:
        rows = conn.execute(
            select(laps).where(laps.c.job_id == job_id).order_by(laps.c.lap_time_seconds)
        ).fetchall()
        return [dict(row._mapping) for row in rows]


def update_track_plate(
    job_id: str,
    track_uuid: str,
    plate: str,
    plate_confidence: float,
    car_id: Optional[int] = None,
) -> int:
    """
    Assign a final (consensus) plate to every lap of one track.

    Called during post-processing reconciliation so the report groups laps by
    the real, voted-across-all-frames plate instead of a single noisy read.
    Returns the number of lap rows updated.
    """
    values = {"plate_estimate": plate, "plate_confidence": plate_confidence}
    if car_id is not None:
        values["car_id"] = car_id

    with engine.begin() as conn:
        result = conn.execute(
            update(laps)
            .where(laps.c.job_id == job_id)
            .where(laps.c.track_uuid == track_uuid)
            .values(**values)
        )
        return result.rowcount or 0


def get_car_lap_summary(job_id: str) -> List[Dict[str, Any]]:
    """
    Per-car summary for a job: how many laps each plate completed.

    Laps are grouped by their (reconciled) plate. Laps whose plate could not be
    read are collapsed into a single "UNKNOWN" entry so the totals still add up.
    Sorted by lap count descending. Each entry:
        plate, laps, confidence, tracks,
        first_seen_sec, last_seen_sec, first_seen_hms, last_seen_hms,
        evidence_path
    """
    rows = get_laps_by_job(job_id)  # already ordered by lap_time_seconds

    groups: Dict[str, Dict[str, Any]] = {}
    for lap in rows:
        plate = lap.get("plate_estimate") or "UNKNOWN"
        g = groups.get(plate)
        if g is None:
            g = {
                "plate": plate,
                "laps": 0,
                "confidence": 0.0,
                "tracks": set(),
                "first_seen_sec": lap["lap_time_seconds"],
                "last_seen_sec": lap["lap_time_seconds"],
                "first_seen_hms": lap["lap_time_mmss"],
                "last_seen_hms": lap["lap_time_mmss"],
                "evidence_path": lap.get("evidence_path"),
            }
            groups[plate] = g
        g["laps"] += 1
        g["tracks"].add(lap["track_uuid"])
        g["confidence"] = max(g["confidence"], lap.get("plate_confidence") or 0.0)
        if lap["lap_time_seconds"] >= g["last_seen_sec"]:
            g["last_seen_sec"] = lap["lap_time_seconds"]
            g["last_seen_hms"] = lap["lap_time_mmss"]
        if lap["lap_time_seconds"] <= g["first_seen_sec"]:
            g["first_seen_sec"] = lap["lap_time_seconds"]
            g["first_seen_hms"] = lap["lap_time_mmss"]

    summary = []
    for g in groups.values():
        g["tracks"] = len(g["tracks"])
        summary.append(g)

    # Known plates first (by lap count desc), UNKNOWN last.
    summary.sort(key=lambda x: (x["plate"] == "UNKNOWN", -x["laps"]))
    return summary


def _fmt_clock(dt: Optional[datetime]) -> Optional[str]:
    return dt.strftime("%H:%M:%S") if dt else None


def _fmt_offset(sec: Optional[float]) -> Optional[str]:
    if sec is None:
        return None
    h = int(sec // 3600); m = int((sec % 3600) // 60); s = int(sec % 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _fmt_duration(sec: Optional[float]) -> str:
    if sec is None or sec < 0:
        return "—"
    m = int(sec // 60); s = sec % 60
    return f"{m}:{s:06.3f}"


def _parse_flags(raw: Optional[str]) -> List[str]:
    """Lap flags are stored as a JSON list; tolerate empty / broken values."""
    if not raw:
        return []
    import json
    try:
        value = json.loads(raw)
    except Exception:
        return []
    return [str(f) for f in value] if isinstance(value, list) else []


def get_lap_report(job_id: str) -> Dict[str, Any]:
    """
    Detailed per-car report with START/FINISH times and lap durations.

    Each car: plate, lap count, and rows [{n, start, finish, duration, flags}]
    where start/finish are real clock times (HH:MM:SS) when the CCTV clock was
    read, otherwise video offsets. Laps are numbered per car in time order
    (several merged tracks of one car would otherwise each restart at 1).
    Flags = the pipeline's own ("stitched", "near_end", "low_conf") plus the
    report's statistical ones ("outlier", "ident_weak"). Also returns the
    session real-time window and how many laps need a look.

    When the job names its cars (car_numbers, e.g. "1,3"), "cars" holds only
    those cars and the truck; laps of every other vehicle on the track go to
    "other_cars" and are not part of the totals, the best lap or the
    "to check" count.
    """
    from config import MIN_PLATE_CONFIDENCE, TRUCK_LABEL
    from identity import FLAG_TEXT, duration_outliers

    rows = get_laps_by_job(job_id)
    job = get_job(job_id)

    groups: Dict[str, Dict[str, Any]] = {}
    for lap in rows:
        plate = lap.get("plate_estimate") or "UNKNOWN"
        g = groups.get(plate)
        if g is None:
            g = {"plate": plate, "laps": 0, "confidence": 0.0, "rows": []}
            groups[plate] = g
        g["laps"] += 1
        plate_conf = lap.get("plate_confidence") or 0.0
        g["confidence"] = max(g["confidence"], plate_conf)
        flags = _parse_flags(lap.get("flags"))
        # A plate (not a school-car body number) read below the trust threshold.
        if plate != "UNKNOWN" and not plate.startswith("№") and plate != TRUCK_LABEL \
                and plate_conf < MIN_PLATE_CONFIDENCE and "ident_weak" not in flags:
            flags.append("ident_weak")
        # Real clock when the CCTV time was read; otherwise the video offset -
        # formatted identically for start and finish so the row reads cleanly.
        start = _fmt_clock(lap.get("start_clock")) or _fmt_offset(lap.get("start_time_seconds"))
        finish = _fmt_clock(lap.get("finish_clock")) or _fmt_offset(lap.get("finish_time_seconds")) \
            or _fmt_offset(lap.get("lap_time_seconds"))
        evidence = lap.get("evidence_path")
        # Player seek target: a couple of seconds before the lap started (or
        # before the finish crossing when start wasn't seen), in VIDEO time.
        seek_base = lap.get("start_time_seconds")
        if seek_base is None:
            seek_base = lap.get("lap_time_seconds")
        seek = max(0.0, float(seek_base) - 2.0) if seek_base is not None else None
        # ...and a few seconds before the FINISH crossing (the car comes
        # towards the camera there), so the end of the lap can be checked too.
        fin_base = lap.get("finish_time_seconds")
        if fin_base is None:
            fin_base = lap.get("lap_time_seconds")
        seek_finish = max(0.0, float(fin_base) - 5.0) if fin_base is not None else None
        g["rows"].append({
            # Rows arrive ordered by finish time: number them per car.
            "n": g["laps"],
            "start": start or "—",
            "finish": finish or "—",
            "duration": _fmt_duration(lap.get("lap_duration_seconds")),
            "duration_s": lap.get("lap_duration_seconds"),
            "evidence": os.path.basename(evidence) if evidence else None,
            "photo": os.path.basename(lap["photo_path"]) if lap.get("photo_path") else None,
            "seek": seek,
            "seek_finish": seek_finish,
            "flags": flags,
        })

    for g in groups.values():
        outliers = duration_outliers([r["duration_s"] for r in g["rows"]])
        for r, is_outlier in zip(g["rows"], outliers):
            if is_outlier and "outlier" not in r["flags"]:
                r["flags"].append("outlier")
            r["flag_text"] = "; ".join(FLAG_TEXT.get(f, f) for f in r["flags"])

    # STARTs of our cars whose FINISH was not recognised: listed, not counted.
    try:
        open_items = json.loads(job.get("open_starts_json") or "[]") if job else []
    except (TypeError, ValueError):
        open_items = []
    for item in open_items or []:
        car = item.get("car")
        if not car:
            continue
        g = groups.setdefault(car, {"plate": car, "laps": 0, "confidence": 0.0, "rows": []})
        clock = None
        if item.get("start_clock"):
            try:
                clock = datetime.fromisoformat(item["start_clock"])
            except ValueError:
                clock = None
        sec = item.get("start_sec")
        g.setdefault("open_starts", []).append({
            "start": _fmt_clock(clock) or _fmt_offset(sec) or "—",
            "seek": max(0.0, float(sec) - 2.0) if sec is not None else None,
        })

    # Our cars (body number or the truck) vs everything else on the track.
    named = bool(job and (job.get("car_numbers") or "").strip())
    ours = {k: g for k, g in groups.items()
            if not named or k.startswith("№") or k == TRUCK_LABEL}
    others = {k: g for k, g in groups.items() if k not in ours}
    flagged_laps = sum(1 for g in ours.values() for r in g["rows"] if r["flags"])

    # Fastest lap per car (only meaningful with 2+ timed laps) and overall.
    best_overall = None  # (duration_s, plate)
    for g in groups.values():
        timed = [r for r in g["rows"] if r["duration_s"] is not None]
        if timed:
            fastest = min(timed, key=lambda r: r["duration_s"])
            if len(timed) >= 2:
                for r in g["rows"]:
                    r["is_best"] = r is fastest
                g["best"] = fastest["duration"]
            if g["plate"] in ours and (best_overall is None or fastest["duration_s"] < best_overall[0]):
                best_overall = (fastest["duration_s"], g["plate"], fastest["duration"])

    def _order(gs):
        return sorted(gs.values(), key=lambda x: (x["plate"] == "UNKNOWN", -x["laps"]))
    cars, other_cars = _order(ours), _order(others)
    total_laps = sum(g["laps"] for g in cars)
    open_total = sum(len(g.get("open_starts", [])) for g in cars)

    # Self-check: crossings of a line that never became a lap. Each one is a
    # candidate lost lap (or a car entering / leaving mid-route, or the very
    # start / end of the recording) - a hint, not a proven error count.
    self_check = None
    if job and job.get("unpaired_start") is not None:
        us = int(job.get("unpaired_start") or 0)
        uf = int(job.get("unpaired_finish") or 0)
        unpaired = us + uf
        share = unpaired / (len(rows) + unpaired) if (len(rows) + unpaired) else 0.0  # all vehicles
        self_check = {
            "scope": "all",
            "unpaired_start": us,
            "unpaired_finish": uf,
            "unpaired": unpaired,
            "share_pct": int(round(share * 100)),
            # >= 10 % of all crossing events left unpaired: worth a look.
            "level": "ok" if unpaired == 0 else ("warn" if share >= 0.10 else "info"),
        }
        if job.get("car_numbers"):
            # Only our own cars matter: other vehicles look alike, so their
            # START and FINISH can never be joined and would drown the signal.
            self_check["all_unpaired"] = unpaired
            if job.get("ours_unpaired_start") is not None:
                os_ = int(job.get("ours_unpaired_start") or 0)
                of_ = int(job.get("ours_unpaired_finish") or 0)
                ours = os_ + of_
                events = 2 * total_laps + ours
                share = ours / events if events else 0.0
                self_check.update(
                    scope="ours", unpaired_start=os_, unpaired_finish=of_, unpaired=ours,
                    share_pct=int(round(share * 100)),
                    level="ok" if ours == 0 else ("warn" if share >= 0.10 else "info"),
                )
            else:
                # Measured before the own-cars count existed: the number mixes
                # in other vehicles, so it is no sign of our laps being lost.
                self_check.update(scope="mixed", level="info")

    return {
        "self_check": self_check,
        "cars": cars,
        "other_cars": other_cars,
        "total_laps": total_laps,
        "open_starts": open_total,
        "other_laps": len(rows) - total_laps,
        "flagged_laps": flagged_laps,
        "best_lap": {"plate": best_overall[1], "duration": best_overall[2]} if best_overall else None,
        "session_start": _fmt_clock(job.get("session_start_clock")) if job else None,
        "session_end": _fmt_clock(job.get("session_end_clock")) if job else None,
        "car_numbers": (job.get("car_numbers") or "") if job else "",
        "truck_label": TRUCK_LABEL,
    }


def get_job_stats(job_id: str) -> Dict[str, int]:
    """Get statistics for a job."""
    with engine.begin() as conn:
        rows = conn.execute(
            select(laps.c.track_uuid, laps.c.lap_number)
            .where(laps.c.job_id == job_id)
        ).fetchall()
        
        tracks = set()
        total_laps = 0
        for row in rows:
            tracks.add(row.track_uuid)
            total_laps += 1
        
        return {
            "total_tracks": len(tracks),
            "total_laps": total_laps
        }
