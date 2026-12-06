"""The one truck on the track (no body digit) gets its own «Грузовая» group,
decided by YOLO's vehicle class voted over all of its frames."""
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

import web.app as web_app
from config import TRUCK_LABEL
from db import (
    create_web_job, ensure_tables, get_lap_report, get_laps_by_job, record_lap,
    update_job_status, utcnow,
)

client = TestClient(web_app.app)


def _job():
    ensure_tables()
    job_id = f"tr{uuid.uuid4().hex[:10]}"
    create_web_job(job_id, None, "clip.mp4")
    return job_id


@pytest.mark.slow
def test_vehicle_type_vote():
    import processor
    f = processor._vehicle_type_identity
    assert f({'cls_votes': {7: 6.0, 2: 2.0}, 'cls_frames': 8})[0] == TRUCK_LABEL
    assert f({'cls_votes': {5: 3.0, 7: 2.0, 2: 3.0}, 'cls_frames': 8})[0] == TRUCK_LABEL  # bus counts
    assert f({'cls_votes': {2: 6.0, 7: 2.0}, 'cls_frames': 8})[0] is None               # a car
    assert f({'cls_votes': {7: 3.0}, 'cls_frames': 3})[0] is None                       # too few frames
    assert f({})[0] is None


class _NoDigits:
    available = True
    engine = "fake"

    def read_car_number(self, crop, *a):
        return None, 0.0

    def read(self, crop):
        return "UNKNOWN", 0.0

    def read_raw_text(self, img):
        return ""


def _run_one_car(tmp_path, monkeypatch, class_id, number=None):
    """A single car drives down through START (y=40) and FINISH (y=80)."""
    import cv2
    import processor
    path = tmp_path / "v.avi"
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for i in range(300):                                   # 30 s of video
        img = np.full((120, 160, 3), 90, np.uint8)
        y = int(10 + (i / 10.0) * 3.5)                     # crosses 40 at ~8.6 s, 80 at ~20 s
        if y <= 115:
            img[max(0, y - 20):y, 60:100] = 255            # the car really is in the picture
        wr.write(img)
    wr.release()

    def fake_detect(frame, model, **kw):
        # "YOLO": the bright rectangle drawn into the video.
        ys, xs = np.nonzero(frame[:, :, 0] > 200)
        if len(ys) < 20:
            return []
        return [{"bbox": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                 "confidence": 0.9, "class_id": class_id, "track_id": 1}]

    rec = _NoDigits()
    if number:
        rec.read_car_number = lambda crop, *a: (number, 0.9)
    monkeypatch.setattr(processor, "detect_and_track_with_yolo", fake_detect)
    monkeypatch.setattr(processor, "get_recognizer", lambda: rec)
    monkeypatch.setattr(processor, "MIN_LAP_TIME", 5)
    monkeypatch.setattr(processor, "EVIDENCE_DIR", tmp_path)
    job_id = _job()
    processor.process_video(
        video_path=str(path), job_id=job_id,
        start_line=((0, 40), (160, 40)), start_direction=0,
        finish_line=((0, 80), (160, 80)), finish_direction=0,
        target_numbers=["1", "3"],
    )
    return job_id


@pytest.mark.slow
def test_truck_laps_go_to_truck_group(tmp_path, monkeypatch):
    job_id = _run_one_car(tmp_path, monkeypatch, class_id=7)
    laps = get_laps_by_job(job_id)
    assert len(laps) == 1 and laps[0]["plate_estimate"] == TRUCK_LABEL


@pytest.mark.slow
def test_digitless_car_stays_without_digit(tmp_path, monkeypatch):
    job_id = _run_one_car(tmp_path, monkeypatch, class_id=2)
    laps = get_laps_by_job(job_id)
    assert len(laps) == 1 and laps[0]["plate_estimate"] in (None, "UNKNOWN")


def test_report_shows_truck_group_without_weak_flag():
    job_id = _job()
    record_lap(
        job_id=job_id, track_uuid=f"{job_id}_track1", lap_number=1,
        lap_time_seconds=100, lap_time_mmss="00:01:40.000", timestamp_utc=utcnow(),
        plate_estimate=TRUCK_LABEL, plate_confidence=0.45, evidence_path=None,
        start_time_seconds=40, finish_time_seconds=100, lap_duration_seconds=60,
    )
    report = get_lap_report(job_id)
    car = report["cars"][0]
    assert car["plate"] == TRUCK_LABEL and "ident_weak" not in car["rows"][0]["flags"]
    update_job_status(job_id, "completed", total_laps=1)
    page = client.get(f"/jobs/{job_id}/status").text
    assert TRUCK_LABEL in page and "грузовая по 45% кадров" in page
