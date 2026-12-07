"""Regression tests for the review fixes: report flags/numbering, login with
non-ASCII input, server-path restrictions, safe "add parts"."""
from datetime import datetime
import json
import os
from pathlib import Path
import uuid

from fastapi.testclient import TestClient

import web.app as web_app
from db import (
    create_web_job, ensure_tables, get_job, get_job_parts, get_lap_report,
    record_lap, set_job_parts, set_job_self_check, update_job_status, utcnow,
)
from web.auth import check_credentials


client = TestClient(web_app.app)


def _lap(job_id, track, n, finish, duration, plate, conf=0.9, flags=None):
    record_lap(
        job_id=job_id, track_uuid=f"{job_id}_track{track}", lap_number=n,
        lap_time_seconds=finish, lap_time_mmss="00:00:00.000",
        timestamp_utc=utcnow(), plate_estimate=plate, plate_confidence=conf,
        evidence_path=None, start_time_seconds=finish - duration,
        finish_time_seconds=finish, lap_duration_seconds=duration,
        flags=json.dumps(flags) if flags else None,
    )


def _new_job(**kwargs):
    ensure_tables()
    job_id = f"rf{uuid.uuid4().hex[:10]}"
    create_web_job(job_id, kwargs.pop("video_path", None), "test", **kwargs)
    return job_id


# ---------------------------------------------------------------- report ----

def test_report_numbers_laps_per_car_across_merged_tracks():
    job_id = _new_job()
    # One car seen as two tracker tracks: each track numbered its laps from 1.
    _lap(job_id, 1, 1, 100, 60, "01A777BC")
    _lap(job_id, 1, 2, 160, 60, "01A777BC")
    _lap(job_id, 2, 1, 220, 60, "01A777BC")
    _lap(job_id, 2, 2, 280, 60, "01A777BC")
    car = get_lap_report(job_id)["cars"][0]
    assert [r["n"] for r in car["rows"]] == [1, 2, 3, 4]


def test_report_shows_pipeline_and_statistical_flags():
    job_id = _new_job()
    _lap(job_id, 1, 1, 100, 60, "01A777BC", flags=["stitched"])
    _lap(job_id, 1, 2, 160, 61, "01A777BC")
    _lap(job_id, 1, 3, 220, 59, "01A777BC")
    _lap(job_id, 1, 4, 420, 200, "01A777BC")     # > 2x median -> outlier
    _lap(job_id, 3, 1, 500, 60, "XX123", conf=0.1)  # weak plate read
    _lap(job_id, 4, 1, 600, 60, "№2", conf=0.1)     # body number: not "weak plate"

    report = get_lap_report(job_id)
    cars = {c["plate"]: c for c in report["cars"]}
    rows = cars["01A777BC"]["rows"]
    assert rows[0]["flags"] == ["stitched"]
    assert "пропадала" in rows[0]["flag_text"]
    assert rows[1]["flags"] == [] and rows[2]["flags"] == []
    assert rows[3]["flags"] == ["outlier"]
    assert cars["XX123"]["rows"][0]["flags"] == ["ident_weak"]
    assert cars["№2"]["rows"][0]["flags"] == []
    assert report["flagged_laps"] == 3


def test_report_page_renders_flag_badge():
    job_id = _new_job()
    _lap(job_id, 1, 1, 100, 60, "01A777BC", flags=["near_end"])
    update_job_status(job_id=job_id, status="completed")
    html = client.get(f"/jobs/{job_id}/status").text
    assert "⚠ проверить" in html
    assert "края линии" in html


# ----------------------------------------------------------------- login ----

def test_non_ascii_credentials_are_rejected_not_crashing():
    assert check_credentials("админ", "пароль") is False


def test_login_page_skipped_when_auth_disabled():
    r = client.get("/login?next=/jobs/x", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == "/jobs/x"


# ----------------------------------------------------------- server path ----

def test_server_path_rejects_non_video_file(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("x")
    r = client.post("/upload", data={"mode": "server_path", "server_path": str(secret)})
    assert r.status_code == 400


def test_server_path_rejects_video_named_symlink_to_other_file(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("x")
    link = tmp_path / "clip.mp4"
    os.symlink(secret, link)
    r = client.post("/upload", data={"mode": "server_path", "server_path": str(link)})
    assert r.status_code == 400
    assert web_app._list_dir_videos(tmp_path) == []


# ------------------------------------------------------------- add parts ----

def _part(part_id, start):
    return {
        "id": part_id, "path": f"/tmp/{part_id}.mp4", "name": f"cam1_{part_id}.mp4",
        "own": False, "dur": 3600, "width": 1920, "height": 1080, "vcodec": "h264",
        "camera": "1", "start": start.isoformat(), "src": "filename",
        "thumb": None, "thumb_start": None, "thumb_end": None,
    }


def _fake_build_part(path, name, own, job_id):
    return {**_part(f"p{uuid.uuid4().hex[:12]}", datetime(2026, 7, 10, 9, 0)),
            "path": str(path), "name": name, "own": own}


def test_add_parts_keeps_changes_made_during_upload(monkeypatch, tmp_path):
    job_id = _new_job(status="parts")
    set_job_parts(job_id, {"parts": [_part("p08", datetime(2026, 7, 10, 8, 0))],
                           "revision": 1, "analyzing": False})

    def build_and_race(path, name, own, jid):
        # Meanwhile another request stores something in the payload.
        data = get_job_parts(jid)
        data["expected_start"] = "2026-07-10T08:00:00"
        set_job_parts(jid, data)
        return _fake_build_part(path, name, own, jid)

    monkeypatch.setattr(web_app, "_build_part", build_and_race)
    clip = tmp_path / "cam1_09.mp4"
    clip.write_bytes(b"\0")
    r = client.post(f"/jobs/{job_id}/parts/add", data={"server_path": str(clip)},
                    follow_redirects=False)
    assert r.status_code == 303
    data = get_job_parts(job_id)
    assert [p["name"] for p in data["parts"]] == ["cam1_p08.mp4", "cam1_09.mp4"]
    assert data["expected_start"] == "2026-07-10T08:00:00"


def test_add_parts_refused_and_cleaned_if_assembly_started(monkeypatch):
    job_id = _new_job(status="parts")
    set_job_parts(job_id, {"parts": [_part("p08", datetime(2026, 7, 10, 8, 0))],
                           "revision": 1, "analyzing": False})
    saved = []

    def build_and_start_assembly(path, name, own, jid):
        saved.append(Path(path))
        update_job_status(job_id=jid, status="assembling")
        return _fake_build_part(path, name, own, jid)

    monkeypatch.setattr(web_app, "_build_part", build_and_start_assembly)
    r = client.post(
        f"/jobs/{job_id}/parts/add",
        files={"file": ("cam1_09.mp4", b"\0\0", "video/mp4")},
        follow_redirects=False,
    )
    assert r.status_code == 409
    assert saved and not saved[0].exists()
    assert len(get_job_parts(job_id)["parts"]) == 1
    assert get_job(job_id)["status"] == "assembling"


# ------------------------------------------------------------ self-check ----

def test_report_self_check_levels():
    job_id = _new_job()
    for i in range(9):
        _lap(job_id, i, 1, 100 + 50 * i, 30, f"0{i}A111AA")
    assert get_lap_report(job_id)["self_check"] is None   # old job: not measured

    set_job_self_check(job_id, 0, 0)
    assert get_lap_report(job_id)["self_check"]["level"] == "ok"
    set_job_self_check(job_id, 0, 1)                      # 1 of 10 events = 10 %
    sc = get_lap_report(job_id)["self_check"]
    assert (sc["unpaired"], sc["share_pct"], sc["level"]) == (1, 10, "warn")


def test_report_page_shows_self_check_warning():
    job_id = _new_job()
    _lap(job_id, 1, 1, 100, 60, "01A777BC")
    set_job_self_check(job_id, 1, 3)
    update_job_status(job_id=job_id, status="completed")
    html = client.get(f"/jobs/{job_id}/status").text
    assert "Без пары" in html
    assert "Возможно, часть кругов потеряна" in html
    assert "СТАРТ без ФИНИША — 1" in html.replace("ФИНИШа", "ФИНИША")


def test_report_self_check_counts_only_own_cars():
    from db import set_job_car_numbers
    job_id = _new_job()
    set_job_car_numbers(job_id, "1,3")
    for i in range(4):
        _lap(job_id, i, 1, 100 + 900 * i, 600, "№1")
    # Old run: only the all-vehicles number is known -> a hint, never a warning.
    set_job_self_check(job_id, 300, 320)
    sc = get_lap_report(job_id)["self_check"]
    assert (sc["scope"], sc["level"], sc["all_unpaired"]) == ("mixed", "info", 620)
    # New run: own cars 1 of 9 events (4 laps = 8 crossings) -> warn.
    set_job_self_check(job_id, 300, 320, 1, 0)
    sc = get_lap_report(job_id)["self_check"]
    assert (sc["scope"], sc["unpaired"], sc["share_pct"], sc["level"]) == ("ours", 1, 11, "warn")
    update_job_status(job_id=job_id, status="completed")
    html = client.get(f"/jobs/{job_id}/status").text
    assert "Возможно, потеряны круги наших машин" in html and "№1, №3" in html
    assert "620 их пересечений" in html
    set_job_self_check(job_id, 300, 320, 0, 0)
    html = client.get(f"/jobs/{job_id}/status").text
    assert "все пересечения линий сложились в круги" in html
    assert "Возможно" not in html


def test_report_lists_starts_without_finish():
    from db import set_job_car_numbers, set_job_open_starts
    job_id = _new_job()
    set_job_car_numbers(job_id, "1,3")
    _lap(job_id, 1, 1, 700, 600, "№1")
    set_job_open_starts(job_id, [
        {"car": "№1", "start_sec": 760.0, "start_clock": "2026-12-01T12:10:53"},
        {"car": "№3", "start_sec": 900.0, "start_clock": None},
    ])
    rep = get_lap_report(job_id)
    assert rep["open_starts"] == 2 and rep["total_laps"] == 1
    by = {g["plate"]: g for g in rep["cars"]}
    assert by["№1"]["open_starts"] == [{"start": "12:10:53", "seek": 758.0}]
    assert by["№3"]["laps"] == 0 and len(by["№3"]["open_starts"]) == 1  # a car with only an open start
    update_job_status(job_id=job_id, status="completed")
    html = client.get(f"/jobs/{job_id}/status").text
    assert "+1 старт без финиша" in html and "Старт в 12:10:53" in html
    assert "не засчитан" in html
    # Old runs (nothing stored) show nothing extra.
    set_job_open_starts(job_id, None)
    assert "старт без финиша" not in client.get(f"/jobs/{job_id}/status").text
