"""Target cars (body numbers 1/3 + a digit-less car identified by photo):
per-job number list, number-only OCR, best-angle photo, faster frame reading."""
import json
import os
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import web.app as web_app
from config import parse_car_numbers
from db import (
    create_web_job, ensure_tables, get_job, get_lap_report, record_lap,
    set_job_car_numbers, update_job_status, utcnow,
)

client = TestClient(web_app.app)


@pytest.fixture(autouse=True)
def _side_scan_on(monkeypatch):
    # The number-reading fakes here answer through the side text scan.
    import processor
    monkeypatch.setattr(processor, "CAR_NUMBER_SIDE_SCAN", True)


def _new_job(**kwargs):
    ensure_tables()
    job_id = f"tc{uuid.uuid4().hex[:10]}"
    create_web_job(job_id, kwargs.pop("video_path", None), "test", **kwargs)
    return job_id


# ----------------------------------------------------------- number list ----

def test_parse_car_numbers():
    assert parse_car_numbers("1, 3") == ["1", "3"]
    assert parse_car_numbers("3;1 3,12") == ["3", "1", "12"]
    assert parse_car_numbers("03, 123, abc") == ["3"]          # 3 digits = not a body number
    assert parse_car_numbers("") == []
    assert parse_car_numbers(None) == []


def test_start_stores_job_car_numbers(monkeypatch):
    monkeypatch.setattr(web_app, "_enqueue_job", lambda job_id: None)
    job_id = _new_job(video_path="/tmp/x.mp4")
    form = dict(sx1=0, sy1=0, sx2=10, sy2=0, sdir=0, fx1=0, fy1=5, fx2=10, fy2=5, fdir=0,
                car_numbers=" 3 , 1, 7 ")
    r = client.post(f"/jobs/{job_id}/start", data=form, follow_redirects=False)
    assert r.status_code == 303
    assert get_job(job_id)["car_numbers"] == "3,1,7"


def test_start_without_field_uses_default(monkeypatch):
    monkeypatch.setattr(web_app, "_enqueue_job", lambda job_id: None)
    job_id = _new_job(video_path="/tmp/x.mp4")
    form = dict(sx1=0, sy1=0, sx2=10, sy2=0, fx1=0, fy1=5, fx2=10, fy2=5)
    client.post(f"/jobs/{job_id}/start", data=form, follow_redirects=False)
    assert get_job(job_id)["car_numbers"] == ",".join(parse_car_numbers(web_app.TARGET_CAR_NUMBERS))


def test_configure_prefills_last_used_numbers(tmp_path, monkeypatch):
    prev = _new_job()
    set_job_car_numbers(prev, "1,3,5")
    job_id = _new_job(video_path="/tmp/x.mp4")
    page = client.get(f"/jobs/{job_id}/configure").text
    assert 'name="car_numbers"' in page and 'value="1, 3, 5"' in page
    # A re-run keeps the job's own list.
    set_job_car_numbers(job_id, "2")
    assert 'value="2"' in client.get(f"/jobs/{job_id}/configure").text


# ---------------------------------------------------------------- report ----

def _lap(job_id, track, n, finish, plate, photo=None):
    record_lap(
        job_id=job_id, track_uuid=f"{job_id}_track{track}", lap_number=n,
        lap_time_seconds=finish, lap_time_mmss="00:00:00.000",
        timestamp_utc=utcnow(), plate_estimate=plate, plate_confidence=0.9 if plate else 0.0,
        evidence_path=None, start_time_seconds=finish - 60,
        finish_time_seconds=finish, lap_duration_seconds=60,
        photo_path=photo,
    )


def test_report_shows_photos_and_digitless_group():
    job_id = _new_job()
    set_job_car_numbers(job_id, "1,3")
    _lap(job_id, 1, 1, 100, "№1", photo=f"/data/evidence/{job_id}_car1.jpg")
    _lap(job_id, 2, 1, 130, None, photo=f"/data/evidence/{job_id}_car2.jpg")
    report = get_lap_report(job_id)
    assert report["car_numbers"] == "1,3"
    assert [c["plate"] for c in report["cars"]] == ["№1"]
    assert report["cars"][0]["rows"][0]["photo"] == f"{job_id}_car1.jpg"
    assert [c["plate"] for c in report["other_cars"]] == ["UNKNOWN"]
    assert report["other_cars"][0]["rows"][0]["photo"] == f"{job_id}_car2.jpg"

    update_job_status(job_id, "completed", total_laps=1)
    page = client.get(f"/jobs/{job_id}/status").text
    assert "БЕЗ ЦИФРЫ" in page and "Прочие машины" in page
    assert page.index("№1") < page.index("Прочие машины") < page.index("БЕЗ ЦИФРЫ")
    assert f'src="/evidence/{job_id}_car2.jpg"' in page
    csv_text = client.get(f"/jobs/{job_id}/report.csv").text
    assert csv_text.splitlines()[0] == "car,lap,start,finish,lap_time,photo,group"
    assert f"{job_id}_car1.jpg" in csv_text
    assert csv_text.splitlines()[2].endswith(",other")


def test_other_vehicles_stay_out_of_the_totals():
    """Only the job's own cars (body number or the truck) are counted; any
    other vehicle's laps are listed apart and never win the best lap."""
    from config import TRUCK_LABEL
    job_id = _new_job()
    set_job_car_numbers(job_id, "1,3")
    _lap(job_id, 1, 1, 700, "№1")
    _lap(job_id, 2, 1, 800, TRUCK_LABEL)
    _lap(job_id, 3, 1, 900, "01A298UB")                     # other school's car
    record_lap(job_id=job_id, track_uuid=f"{job_id}_track4", lap_number=1,
               lap_time_seconds=1000, lap_time_mmss="0", timestamp_utc=utcnow(),
               plate_estimate=None, plate_confidence=0.0, evidence_path=None,
               start_time_seconds=990, finish_time_seconds=1000, lap_duration_seconds=10,
               flags='["near_end"]')                          # fastest, flagged, not ours
    report = get_lap_report(job_id)
    assert {c["plate"] for c in report["cars"]} == {"№1", TRUCK_LABEL}
    assert {c["plate"] for c in report["other_cars"]} == {"01A298UB", "UNKNOWN"}
    assert report["total_laps"] == 2 and report["other_laps"] == 2
    assert report["best_lap"]["plate"] in ("№1", TRUCK_LABEL)
    assert report["flagged_laps"] == 0


def test_without_named_cars_every_vehicle_is_counted():
    job_id = _new_job()
    _lap(job_id, 1, 1, 100, "01A298UB")
    report = get_lap_report(job_id)
    assert [c["plate"] for c in report["cars"]] == ["01A298UB"]
    assert report["other_cars"] == [] and report["total_laps"] == 1


# -------------------------------------------------- processor (needs torch) --

class _FakeRecognizer:
    available = True

    def __init__(self, numbers, plate="01A123BC"):
        self.numbers = list(numbers)
        self.plate = plate
        self.number_calls = 0
        self.plate_calls = 0

    def read_car_number(self, crop, min_rel_height, min_conf):
        self.number_calls += 1
        num = self.numbers.pop(0) if self.numbers else None
        return (num, 0.9) if num else (None, 0.0)

    def read(self, crop):
        self.plate_calls += 1
        return self.plate, 0.9


def _det(track_id=7, h=200):
    return {"track_id": track_id, "bbox": (100, 100, 300, 100 + h), "confidence": 0.9}


@pytest.mark.slow
def test_non_target_digit_is_dropped_and_plate_ocr_is_off():
    import processor
    from utils.plate_ocr import CarNumberVoter, PlateVoter
    rec = _FakeRecognizer(["7", "1"])
    voter, nv = PlateVoter(), CarNumberVoter()
    frame = np.zeros((720, 1280, 3), np.uint8)
    meta = {"plate_samples": 0}
    for i in range(2):
        processor._maybe_sample_plate(rec, voter, nv, frame, _det(), meta, i, targets={"1", "3"})
    assert nv.consensus(7)[0] == "1" and nv.votes_total(7) == 1   # "7" was a misread
    assert rec.plate_calls == 0 and not voter.has_votes(7)          # PLATE_OCR_ENABLED=false


@pytest.mark.slow
def test_number_reading_stops_once_confirmed():
    import processor
    from utils.plate_ocr import CarNumberVoter, PlateVoter
    rec = _FakeRecognizer(["3"] * 20)
    nv = CarNumberVoter()
    frame = np.zeros((720, 1280, 3), np.uint8)
    meta = {"plate_samples": 0}
    for i in range(20):
        processor._maybe_sample_plate(rec, PlateVoter(), nv, frame, _det(), meta, i, targets={"1", "3"})
    assert rec.number_calls == processor.CAR_NUMBER_CONFIRM_VOTES
    assert processor._number_confirmed(nv, 7)


def _textured(h, w, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


@pytest.mark.slow
def test_best_photo_prefers_big_sharp_view_and_flushes(monkeypatch, tmp_path):
    import processor
    monkeypatch.setattr(processor, "EVIDENCE_DIR", tmp_path)
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[100:500, 100:700] = _textured(400, 600)
    meta = {}
    processor._update_best_photo(frame, (300, 200, 400, 260), meta)    # small view
    small = meta["photo"]["score"]
    processor._update_best_photo(frame, (150, 150, 650, 450), meta)    # big view wins
    assert meta["photo"]["score"] > small
    big = meta["photo"]["jpg"]
    blurred = frame.copy()
    blurred[100:500, 100:700] = cv2.GaussianBlur(blurred[100:500, 100:700], (31, 31), 0)
    processor._update_best_photo(blurred, (150, 150, 650, 450), meta)  # same size, blurry: loses
    assert meta["photo"]["jpg"] == big

    processor._flush_photo("jobX", 5, meta, keep=True)
    saved = tmp_path / "jobX_car5.jpg"
    assert saved.exists() and saved.read_bytes() == big
    assert meta["photo"]["jpg"] is None                                 # memory freed, score kept

    other = {}
    processor._update_best_photo(frame, (150, 150, 650, 450), other)
    processor._flush_photo("jobX", 6, other, keep=False)               # car without laps
    assert "photo" not in other and not (tmp_path / "jobX_car6.jpg").exists()


@pytest.mark.slow
def test_stream_skips_frames_with_same_timestamps(tmp_path):
    import processor
    path = str(tmp_path / "v.avi")
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (64, 48))
    for i in range(40):
        img = np.full((48, 64, 3), i * 5, np.uint8)
        wr.write(img)
    wr.release()
    got = list(processor.stream_video_frames(path, target_fps=5))
    assert [f["original_frame_idx"] for f in got] == list(range(0, 40, 4))
    # Frame content and timestamps belong to the analysed frame, not a skipped one.
    for f in got:
        assert abs(int(f["frame"][0, 0, 0]) - f["original_frame_idx"] * 5) <= 3
        assert f["timestamp_sec"] == pytest.approx(f["original_frame_idx"] / 20.0, abs=0.06)


@pytest.mark.slow
def test_close_up_gets_fresh_attempts_after_budget_ran_out():
    """Mid-distance reads used up the budget; the close-up still gets read."""
    import processor
    from utils.plate_ocr import CarNumberVoter, PlateVoter
    frame = np.zeros((1440, 2560, 3), np.uint8)
    rec = _FakeRecognizer([None] * processor.CAR_NUMBER_MAX_ATTEMPTS + ["3", "3", "3"])
    nv, meta = CarNumberVoter(), {"plate_samples": 0}
    i = 0
    for _ in range(60):                                   # far-ish: digit unreadable
        processor._maybe_sample_plate(rec, PlateVoter(), nv, frame, _det(h=130), meta, i, {"1", "3"})
        i += 1
    assert rec.number_calls == processor.CAR_NUMBER_MAX_ATTEMPTS   # budget spent, then it stopped
    for _ in range(5):                                    # the car came close
        processor._maybe_sample_plate(rec, PlateVoter(), nv, frame, _det(h=260), meta, i, {"1", "3"})
        i += 1
    assert processor._number_confirmed(nv, 7) and nv.consensus(7)[0] == "3"


@pytest.mark.slow
def test_car_without_digit_costs_bounded_attempts():
    import processor
    from utils.plate_ocr import CarNumberVoter, PlateVoter
    frame = np.zeros((1440, 2560, 3), np.uint8)
    rec = _FakeRecognizer([])                             # never reads a digit
    nv, meta = CarNumberVoter(), {"plate_samples": 0}
    i = 0
    for h in range(60, 1300, 4):                          # drives from far away right up to the camera
        for _ in range(3):
            processor._maybe_sample_plate(rec, PlateVoter(), nv, frame, _det(h=h), meta, i, {"1", "3"})
            i += 1
    growth_steps = int(np.log(1300 / 60) / np.log(processor.CAR_NUMBER_REOPEN_GROWTH)) + 1
    assert rec.number_calls <= processor.CAR_NUMBER_MAX_ATTEMPTS + growth_steps * processor.CAR_NUMBER_REOPEN_ATTEMPTS
    assert rec.number_calls < 200


def test_frame_reader_thread_matches_direct_decode_and_stops_early(tmp_path):
    """The background reader yields exactly the frames of the plain decoder and
    shuts down when the consumer stops early (stop button, --seconds)."""
    import threading
    import processor
    path = str(tmp_path / "v.avi")
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (64, 48))
    for i in range(60):
        wr.write(np.full((48, 64, 3), i * 4, np.uint8))
    wr.release()
    direct = list(processor.stream_video_frames(path, target_fps=5, prefetch=0))
    threaded = list(processor.stream_video_frames(path, target_fps=5, prefetch=2))
    assert [f["original_frame_idx"] for f in threaded] == [f["original_frame_idx"] for f in direct]
    for a, b in zip(direct, threaded):
        assert np.array_equal(a["frame"], b["frame"])
        assert a["timestamp_sec"] == b["timestamp_sec"]

    gen = processor.stream_video_frames(path, target_fps=5, prefetch=2)
    next(gen)
    gen.close()
    assert not any(t.name == "frame-reader" and t.is_alive() for t in threading.enumerate())


def test_frame_reader_thread_passes_errors_on(tmp_path):
    import processor
    with pytest.raises(ValueError):
        list(processor.stream_video_frames(str(tmp_path / "missing.mp4"), target_fps=5))
