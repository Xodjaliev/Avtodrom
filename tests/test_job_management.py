"""Job names, pause / resume / stop and deleting jobs from the history."""
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web.app as web_app
from config import EVIDENCE_DIR, FRAMES_DIR, LOGS_DIR, VIDEOS_DIR
from db import (
    create_web_job, ensure_tables, get_job, get_job_control, get_laps_by_job,
    record_lap, set_job_title, update_job_status, utcnow,
)

client = TestClient(web_app.app)


def _new_job(status="created", video_path=None, **kw):
    ensure_tables()
    job_id = f"jm{uuid.uuid4().hex[:10]}"
    create_web_job(job_id, video_path, "clip.mp4", **kw)
    if status != "created":
        update_job_status(job_id, status)
    return job_id


def _lap(job_id):
    record_lap(
        job_id=job_id, track_uuid=f"{job_id}_track1", lap_number=1,
        lap_time_seconds=100, lap_time_mmss="00:01:40.000", timestamp_utc=utcnow(),
        plate_estimate="№1", plate_confidence=0.9, evidence_path=None,
    )


# ------------------------------------------------------------------ names ----

def test_rename_and_name_shown_in_list_and_page():
    job_id = _new_job()
    r = client.post(f"/jobs/{job_id}/rename", data={"title": "  Камера 06, утро  "},
                    follow_redirects=False)
    assert r.status_code == 303
    assert get_job(job_id)["title"] == "Камера 06, утро"
    assert "Камера 06, утро" in client.get("/jobs/partial").text
    assert "<h1 class=\"ellipsis\">Камера 06, утро</h1>" in client.get(f"/jobs/{job_id}").text
    client.post(f"/jobs/{job_id}/rename", data={"title": "   "})
    assert get_job(job_id)["title"] is None                       # cleared -> file name again


def test_upload_with_title(monkeypatch):
    monkeypatch.setattr(web_app, "_enqueue_task", lambda *a, **k: "queued")
    r = client.post("/upload", data={"mode": "url", "url": "https://example.com/v.mp4",
                                     "title": "Тестовый заезд"}, follow_redirects=False)
    assert r.status_code == 303
    job_id = r.headers["location"].split("/")[2]
    assert get_job(job_id)["title"] == "Тестовый заезд"


# --------------------------------------------------------- pause / stop ----

def test_pause_resume_stop_transitions():
    job_id = _new_job("processing")
    client.post(f"/jobs/{job_id}/pause", data={"next": "/"})
    job = get_job(job_id)
    assert job["status"] == "paused" and job["control"] == "pause"
    assert "Продолжить" in client.get(f"/jobs/{job_id}/status").text

    client.post(f"/jobs/{job_id}/resume")
    job = get_job(job_id)
    assert job["status"] == "processing" and job["control"] is None

    _lap(job_id)
    r = client.post(f"/jobs/{job_id}/stop", data={"next": "/"}, follow_redirects=False)
    assert r.headers["location"] == "/"
    job = get_job(job_id)
    assert job["status"] == "cancelled" and job["control"] == "cancel"
    assert get_laps_by_job(job_id) == []
    assert "Обработка остановлена" in client.get(f"/jobs/{job_id}/status").text


def test_controls_ignore_wrong_state():
    done = _new_job("completed")
    client.post(f"/jobs/{done}/pause")
    client.post(f"/jobs/{done}/stop")
    assert get_job(done)["status"] == "completed" and get_job(done)["control"] is None
    queued = _new_job("queued")
    client.post(f"/jobs/{queued}/pause")                            # pause only while processing
    assert get_job(queued)["status"] == "queued"


def test_restart_clears_stop_flag(monkeypatch):
    monkeypatch.setattr(web_app, "_enqueue_task", lambda *a, **k: "queued")
    job_id = _new_job("processing", video_path="/tmp/x.mp4")
    client.post(f"/jobs/{job_id}/stop")
    form = dict(sx1=0, sy1=0, sx2=10, sy2=0, fx1=0, fy1=5, fx2=10, fy2=5)
    client.post(f"/jobs/{job_id}/start", data=form)
    job = get_job(job_id)
    assert job["status"] == "queued" and job["control"] is None


@pytest.mark.slow
def test_worker_discards_partial_laps_on_stop(monkeypatch):
    import processor
    import web.tasks as tasks
    job_id = _new_job("queued", video_path="/tmp/x.mp4")

    def fake_process(**kw):
        _lap(job_id)
        assert kw["control_check"]() is None
        web_app.set_job_control(job_id, "cancel", status="cancelled")
        assert kw["control_check"]() == "cancel"
        raise processor.ProcessingCancelled("stopped by user")

    monkeypatch.setattr(processor, "process_video", fake_process)
    monkeypatch.setattr(tasks, "_resolve_source_to_local", lambda job, logger: "/tmp/x.mp4")
    assert tasks.run_processing_job(job_id) == {"status": "cancelled"}
    job = get_job(job_id)
    assert job["status"] == "cancelled" and job["control"] is None
    assert get_laps_by_job(job_id) == []


@pytest.mark.slow
def test_worker_skips_job_stopped_in_queue(monkeypatch):
    import processor
    import web.tasks as tasks
    job_id = _new_job("queued")
    web_app.set_job_control(job_id, "cancel", status="cancelled")
    monkeypatch.setattr(processor, "process_video", lambda **kw: pytest.fail("must not run"))
    assert tasks.run_processing_job(job_id) == {"status": "cancelled"}
    assert get_job_control(job_id) is None


# ----------------------------------------------------------------- delete ----

def test_delete_removes_job_laps_and_own_files(tmp_path):
    for d in (VIDEOS_DIR, EVIDENCE_DIR, FRAMES_DIR, LOGS_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)
    job_id = _new_job("completed", video_path=None)
    video = Path(VIDEOS_DIR) / f"{job_id}_clip.mp4"
    video.write_bytes(b"x")
    from db import set_job_video_path
    set_job_video_path(job_id, str(video))
    own = [Path(EVIDENCE_DIR) / f"{job_id}_car1.jpg", Path(FRAMES_DIR) / f"{job_id}.jpg",
           Path(LOGS_DIR) / f"{job_id}.log"]
    for p in own:
        p.write_bytes(b"x")
    other = Path(EVIDENCE_DIR) / "jobother_car1.jpg"
    other.write_bytes(b"x")
    _lap(job_id)

    r = client.post(f"/jobs/{job_id}/delete", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert get_job(job_id) is None and get_laps_by_job(job_id) == []
    assert not video.exists() and not any(p.exists() for p in own)
    assert other.exists()                                          # other jobs untouched


def test_delete_keeps_server_path_video_and_refuses_running(tmp_path):
    original = tmp_path / "camera.mp4"
    original.write_bytes(b"x")
    job_id = _new_job("completed", video_path=str(original), source="server_path")
    client.post(f"/jobs/{job_id}/delete")
    assert get_job(job_id) is None and original.exists()           # user's own file stays

    running = _new_job("processing")
    assert client.post(f"/jobs/{running}/delete").status_code == 409
    assert get_job(running) is not None


def test_list_shows_controls_per_status():
    p = _new_job("processing")
    set_job_title(p, "Идёт сейчас")
    html = client.get("/jobs/partial").text
    row = html[html.index("Идёт сейчас"):]
    row = row[:row.index("</tr>")]
    assert f"/jobs/{p}/pause" in row and f"/jobs/{p}/stop" in row
    assert f"/jobs/{p}/delete" not in row                          # running: no delete
    d = _new_job("completed")
    set_job_title(d, "Готовая")
    html = client.get("/jobs/partial").text
    row = html[html.index("Готовая"):]
    row = row[:row.index("</tr>")]
    # Finished: the list only links to the guarded delete block on the job page.
    assert f"/jobs/{d}#delete" in row and f"/jobs/{d}/delete" not in row
    assert f"/jobs/{d}/stop" not in row
    page = client.get(f"/jobs/{d}").text
    block = page[page.index('<details id="delete"'):]
    assert f"/jobs/{d}/delete" in block and 'type="checkbox" required' in block
    assert "<button class=\"btn small danger\" disabled>" in block


def _tiny_video(path):
    import cv2
    import numpy as np
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for i in range(20):
        wr.write(np.full((120, 160, 3), 40 + i, np.uint8))
    wr.release()


@pytest.mark.slow
def test_process_video_pauses_then_continues_and_stops(tmp_path, monkeypatch):
    import processor
    monkeypatch.setattr(processor.time, "sleep", lambda s: None)
    video = tmp_path / "v.avi"
    _tiny_video(video)
    lines = dict(start_line=((0, 40), (160, 40)), start_direction=0,
                 finish_line=((0, 80), (160, 80)), finish_direction=0)

    answers = iter(["pause", "pause", "pause", None])
    calls = []

    def ctl():
        calls.append(1)
        return next(answers, None)

    res = processor.process_video(video_path=str(video), job_id=_new_job(), control_check=ctl, **lines)
    assert res["status"] == "completed" and len(calls) >= 4          # held, then went on

    with pytest.raises(processor.ProcessingCancelled):
        processor.process_video(video_path=str(video), job_id=_new_job(),
                                control_check=lambda: "cancel", **lines)
