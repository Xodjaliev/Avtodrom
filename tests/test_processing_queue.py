"""Video processing runs strictly one job at a time (no Redis): two jobs at
once would share the YOLO model / tracker and corrupt each other."""
import threading
import time
import uuid

import pytest

import web.app as web_app
from db import create_web_job, ensure_tables, get_job, update_job_status


def _new_job(**kw):
    ensure_tables()
    job_id = f"q{uuid.uuid4().hex[:10]}"
    create_web_job(job_id, kw.pop("video_path", None), kw.pop("name", "x.mp4"), **kw)
    return job_id


@pytest.fixture
def fake_worker(monkeypatch):
    """Replace the real processing with a recorder that can be held open."""
    log, running, gate = [], [], threading.Event()
    peak = {"n": 0}

    def fake(job_id):
        running.append(job_id)
        peak["n"] = max(peak["n"], len(running))
        log.append(("start", job_id))
        gate.wait(5)
        log.append(("end", job_id))
        running.remove(job_id)

    import web.tasks
    monkeypatch.setattr(web.tasks, "run_processing_job", fake)
    monkeypatch.setattr(web_app, "_get_queue", lambda: None)
    yield log, gate, peak
    gate.set()
    web_app._processing_queue.join()


def _wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_jobs_run_one_after_another_in_order(fake_worker):
    log, gate, peak = fake_worker
    a, b, c = _new_job(), _new_job(), _new_job()
    for j in (a, b, c):
        web_app._enqueue_job(j)
    assert _wait(lambda: ("start", a) in log)
    time.sleep(0.2)
    assert ("start", b) not in log            # b waits while a runs
    assert get_job(b)["status"] == "queued"
    gate.set()
    assert _wait(lambda: ("end", c) in log)
    assert [j for kind, j in log if kind == "start"] == [a, b, c]
    assert peak["n"] == 1


def test_jobs_still_queued_after_a_restart_are_resumed(fake_worker, monkeypatch):
    log, gate, _ = fake_worker
    gate.set()
    waiting = _new_job()
    update_job_status(waiting, "queued")
    done = _new_job()
    update_job_status(done, "completed")
    web_app._resume_queued_jobs()
    assert _wait(lambda: ("end", waiting) in log)
    assert ("start", done) not in log


# ------------------------------------------------------- default title ----

def test_default_title_is_the_recording_date_and_camera():
    from db import set_job_parts
    job_id = _new_job(name="Запись из 2 частей", status="parts")
    set_job_parts(job_id, {"parts": [
        {"name": "D05_20261125081719.mp4", "start": "2026-11-25T08:17:19"},
        {"name": "D05_20261125070922.mp4", "start": "2026-11-25T07:09:22"},
    ]})
    assert web_app.default_job_title(job_id) == "25 ноября 2026 · D05"


def test_default_title_from_a_single_file_name():
    job_id = _new_job(name="ch02_20261201075000.mp4", video_path="/v/x.mp4")
    assert web_app.default_job_title(job_id) == "1 декабря 2026 · 2"
    assert web_app.default_job_title(_new_job(name="video.mp4")) is None


def test_upload_without_a_name_gets_the_date(monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(web_app, "_extract_sample_frame", lambda *a, **k: None)
    client = TestClient(web_app.app)
    r = client.post("/upload", data={"mode": "file", "title": ""},
                    files={"file": ("D05_20261125070922.mp4", b"0" * 64, "video/mp4")},
                    follow_redirects=False)
    job_id = r.headers["location"].split("/")[2]
    assert get_job(job_id)["title"] == "25 ноября 2026 · D05"
    r = client.post("/upload", data={"mode": "file", "title": "Моё имя"},
                    files={"file": ("D05_20261125070922.mp4", b"0" * 64, "video/mp4")},
                    follow_redirects=False)
    assert get_job(r.headers["location"].split("/")[2])["title"] == "Моё имя"


# ---------------------------------------------------------------- timer ----

def test_timer_shows_elapsed_and_time_left():
    from datetime import datetime, timedelta
    start = datetime(2026, 12, 7, 9, 0, 0)
    job = {"status": "processing", "started_at": start, "progress_percent": 25.0}
    t = web_app.job_timing(job, now=start + timedelta(minutes=30))
    assert t["elapsed"] == "30 мин 00 с"
    assert t["left"] == "1 ч 30 мин" and len(t["finish_at"]) == 5


def test_timer_without_enough_progress_has_no_guess():
    from datetime import datetime, timedelta
    start = datetime(2026, 12, 7, 9, 0, 0)
    t = web_app.job_timing({"status": "processing", "started_at": start, "progress_percent": 0.5},
                           now=start + timedelta(seconds=40))
    assert t == {"elapsed": "40 с"}
    assert web_app.job_timing({"status": "queued", "started_at": start}) == {}


def test_finished_job_shows_how_long_it_took():
    from datetime import datetime, timedelta
    start = datetime(2026, 12, 7, 9, 0, 0)
    t = web_app.job_timing({"status": "completed", "started_at": start,
                            "finished_at": start + timedelta(hours=1, minutes=5)})
    assert t == {"took": "1 ч 05 мин"}


def test_timer_is_on_the_job_page_and_list():
    from datetime import timedelta
    from fastapi.testclient import TestClient
    from db import set_progress, utcnow
    client = TestClient(web_app.app)
    job_id = _new_job()
    update_job_status(job_id, "processing", started_at=utcnow() - timedelta(minutes=10))
    set_progress(job_id, percent=50.0, frames_done=10, frames_total=20, total_laps=0, total_tracks=0)
    page = client.get(f"/jobs/{job_id}/status").text
    assert "Идёт 10 мин" in page and "осталось ≈ 10 мин" in page
    assert "⏱ 10 мин" in client.get("/jobs/partial").text
