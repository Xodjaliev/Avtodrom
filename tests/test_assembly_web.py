"""Server-side guarantees for the multi-part timeline editor."""
from datetime import datetime
import uuid

from fastapi.testclient import TestClient

import web.app as web_app
import web.tasks as web_tasks
import utils.plate_ocr as plate_ocr
import utils.video_parts as video_parts
from db import create_web_job, get_job, get_job_parts, set_job_parts


client = TestClient(web_app.app)


def _part(part_id, start, duration=3600, name=None, camera="1"):
    return {
        "id": part_id,
        "path": f"/tmp/{part_id}.mp4",
        "name": name or f"cam{camera}_{part_id}.mp4",
        "own": False,
        "dur": duration,
        "width": 1920,
        "height": 1080,
        "vcodec": "h264",
        "camera": camera,
        "start": start.isoformat() if start else None,
        "src": "filename" if start else None,
        "thumb": None,
        "thumb_start": None,
        "thumb_end": None,
    }


def _job(parts):
    job_id = f"test{uuid.uuid4().hex[:10]}"
    create_web_job(job_id, None, "parts", source="web_upload", status="parts")
    set_job_parts(job_id, {"parts": parts, "revision": 1, "analyzing": False})
    job = get_job(job_id)
    return job_id, web_app._parts_rev(job)


def test_web_job_is_compatible_with_legacy_not_null_columns():
    job_id, _ = _job([_part("p08", datetime(2026, 7, 10, 8, 0))])
    job = get_job(job_id)
    assert job["user_id"] == 0
    assert job["chat_id"] == 0
    assert job["video_path"] == ""


def test_gap_requires_explicit_confirmation(monkeypatch):
    job_id, rev = _job([
        _part("p08", datetime(2026, 7, 10, 8, 0)),
        _part("p16", datetime(2026, 7, 10, 16, 0)),
    ])
    enqueued = []
    monkeypatch.setattr(web_app, "_enqueue_task", lambda *args, **kwargs: enqueued.append(args))

    response = client.post(
        f"/jobs/{job_id}/assemble/start",
        data={"order": "p08,p16", "rev": rev},
        follow_redirects=False,
    )
    assert response.status_code == 409
    assert not enqueued
    assert get_job(job_id)["status"] == "parts"

    response = client.post(
        f"/jobs/{job_id}/assemble/start",
        data={"order": "p08,p16", "rev": rev, "acknowledge_issues": "yes"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert len(enqueued) == 1
    assert get_job(job_id)["status"] == "assembling"


def test_time_inversion_is_blocked_even_when_acknowledged(monkeypatch):
    job_id, rev = _job([
        _part("p08", datetime(2026, 7, 10, 8, 0)),
        _part("p09", datetime(2026, 7, 10, 9, 0)),
    ])
    enqueued = []
    monkeypatch.setattr(web_app, "_enqueue_task", lambda *args, **kwargs: enqueued.append(args))
    response = client.post(
        f"/jobs/{job_id}/assemble/start",
        data={"order": "p09,p08", "rev": rev, "acknowledge_issues": "yes"},
        follow_redirects=False,
    )
    assert response.status_code == 409
    assert not enqueued
    assert get_job(job_id)["status"] == "parts"


def test_overlap_and_mixed_cameras_are_hard_blocks(monkeypatch):
    cases = [
        [
            _part("p08", datetime(2026, 7, 10, 8, 0), duration=3600),
            _part("p0859", datetime(2026, 7, 10, 8, 59), duration=3600),
        ],
        [
            _part("pcam1", datetime(2026, 7, 10, 8, 0), camera="1"),
            _part("pcam2", datetime(2026, 7, 10, 9, 0), camera="2"),
        ],
    ]
    for parts in cases:
        job_id, rev = _job(parts)
        enqueued = []
        monkeypatch.setattr(web_app, "_enqueue_task", lambda *args, **kwargs: enqueued.append(args))
        response = client.post(
            f"/jobs/{job_id}/assemble/start",
            data={
                "order": ",".join(part["id"] for part in parts),
                "rev": rev,
                "acknowledge_issues": "yes",
            },
            follow_redirects=False,
        )
        assert response.status_code == 409
        assert not enqueued


def test_missing_edge_clip_from_expected_window_requires_ack(monkeypatch):
    job_id, _ = _job([
        _part("p09", datetime(2026, 7, 10, 9, 0)),
        _part("p10", datetime(2026, 7, 10, 10, 0)),
    ])
    data = get_job_parts(job_id)
    data["expected_start"] = "2026-07-10T08:00:00"
    data["expected_end"] = "2026-07-10T11:00:00"
    set_job_parts(job_id, data)
    rev = web_app._parts_rev(get_job(job_id))
    enqueued = []
    monkeypatch.setattr(web_app, "_enqueue_task", lambda *args, **kwargs: enqueued.append(args))
    response = client.post(
        f"/jobs/{job_id}/assemble/start",
        data={"order": "p09,p10", "rev": rev},
        follow_redirects=False,
    )
    assert response.status_code == 409
    assert not enqueued


def test_stale_revision_cannot_start_a_different_snapshot(monkeypatch):
    parts = [
        _part("p08", datetime(2026, 7, 10, 8, 0)),
        _part("p09", datetime(2026, 7, 10, 9, 0)),
    ]
    job_id, stale_rev = _job(parts)
    set_job_parts(job_id, {"parts": list(reversed(parts)), "revision": 2, "analyzing": False})
    enqueued = []
    monkeypatch.setattr(web_app, "_enqueue_task", lambda *args, **kwargs: enqueued.append(args))
    response = client.post(
        f"/jobs/{job_id}/assemble/start",
        data={"order": "p08,p09", "rev": stale_rev},
        follow_redirects=False,
    )
    assert response.status_code == 409
    assert not enqueued


def test_manual_time_has_highest_priority_and_resorts_parts():
    job_id, rev = _job([
        _part("p16", datetime(2026, 7, 10, 16, 0)),
        _part("p09", datetime(2026, 7, 10, 9, 0)),
    ])
    response = client.post(
        f"/jobs/{job_id}/parts/time",
        data={"part_id": "p16", "start": "2026-07-10T08:00:00", "rev": rev},
        follow_redirects=False,
    )
    assert response.status_code == 303
    data = get_job_parts(job_id)
    assert [part["id"] for part in data["parts"]] == ["p16", "p09"]
    assert data["parts"][0]["src"] == "manual"
    assert data["parts"][0]["start"] == "2026-07-10T08:00:00"


def test_editor_renders_preview_manual_time_and_expected_window_controls():
    job_id, _ = _job([
        _part("p08", datetime(2026, 7, 10, 8, 0)),
        _part("p09", datetime(2026, 7, 10, 9, 0)),
    ])
    response = client.get(f"/jobs/{job_id}/assemble")
    assert response.status_code == 200
    assert "Просмотреть" in response.text
    assert "Исправить время начала" in response.text
    assert "Ожидаемое начало" in response.text
    assert "acknowledge_issues" in response.text


def test_double_submit_enqueues_only_one_worker(monkeypatch):
    job_id, rev = _job([
        _part("p08", datetime(2026, 7, 10, 8, 0)),
        _part("p09", datetime(2026, 7, 10, 9, 0)),
    ])
    enqueued = []
    monkeypatch.setattr(web_app, "_enqueue_task", lambda *args, **kwargs: enqueued.append(args))
    payload = {"order": "p08,p09", "rev": rev}
    first = client.post(f"/jobs/{job_id}/assemble/start", data=payload, follow_redirects=False)
    second = client.post(f"/jobs/{job_id}/assemble/start", data=payload, follow_redirects=False)
    assert first.status_code == 303
    assert second.status_code == 303
    assert len(enqueued) == 1


def test_ocr_merge_does_not_drop_new_parts_or_override_manual_time(monkeypatch):
    p08 = _part("p08", datetime(2026, 7, 10, 8, 0))
    job_id, _ = _job([p08])
    data = get_job_parts(job_id)
    data.update({"analyzing": True, "analysis_token": "old-token"})
    set_job_parts(job_id, data)

    class Recognizer:
        available = True

    monkeypatch.setattr(plate_ocr, "get_recognizer", lambda: Recognizer())

    def fake_clock(*args, **kwargs):
        newer = get_job_parts(job_id)
        newer["parts"][0]["start"] = "2026-07-10T08:30:00"
        newer["parts"][0]["src"] = "manual"
        newer["parts"].append(_part("p09", datetime(2026, 7, 10, 9, 0)))
        newer["analysis_token"] = "new-token"
        newer["analyzing"] = True
        set_job_parts(job_id, newer)
        return datetime(2026, 7, 10, 7, 0)

    monkeypatch.setattr(video_parts, "read_part_clock", fake_clock)
    web_tasks.run_analyze_job(job_id, "old-token")
    merged = get_job_parts(job_id)
    assert [part["id"] for part in merged["parts"]] == ["p08", "p09"]
    assert merged["parts"][0]["src"] == "manual"
    assert merged["parts"][0]["start"] == "2026-07-10T08:30:00"
    assert merged["analyzing"] is True
    assert merged["analysis_token"] == "new-token"


def test_ocr_initialization_failure_always_clears_spinner(monkeypatch):
    job_id, _ = _job([_part("p08", datetime(2026, 7, 10, 8, 0))])
    data = get_job_parts(job_id)
    data.update({"analyzing": True, "analysis_token": "token"})
    set_job_parts(job_id, data)
    monkeypatch.setattr(plate_ocr, "get_recognizer", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    web_tasks.run_analyze_job(job_id, "token")
    assert get_job_parts(job_id)["analyzing"] is False
