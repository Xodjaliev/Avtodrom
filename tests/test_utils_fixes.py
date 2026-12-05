"""Regression tests for bugs found in the second review pass (OCR, clock,
track stitching, downloads)."""
import asyncio
import inspect
from datetime import datetime, timedelta
from pathlib import Path

import utils.rclone_downloader as rclone_dl
from identity import TrackStitcher
from utils.plate_ocr import PlateRecognizer, plate_plausibility
from utils.timestamp_ocr import ClockEstimator, parse_datetime
from utils.video_downloader import validate_video_file


# ------------------------------------------------------------------ clock ----

def test_impossible_date_under_configured_order_falls_back():
    # Camera prints MM-DD-YYYY; with "dmy" day=5 month=29 is impossible.
    assert parse_datetime("05-29-2026 Fri 15:04:10", "dmy") == datetime(2026, 5, 29, 15, 4, 10)


def test_ambiguous_date_follows_configured_order():
    assert parse_datetime("06-05-2026 10:00:00", "dmy") == datetime(2026, 5, 6, 10, 0, 0)
    assert parse_datetime("06-05-2026 10:00:00", "mdy") == datetime(2026, 6, 5, 10, 0, 0)


def _clock():
    return ClockEstimator(recognizer=None, region_frac=(0, 0, 1, 0.1), refresh_sec=60)


T0 = datetime(2026, 5, 29, 15, 0, 0)


def test_single_misread_does_not_move_the_clock():
    c = _clock()
    c.observe(T0, 0.0)
    c.observe(T0 + timedelta(seconds=2), 2.0)                 # agrees
    c.observe(T0 + timedelta(hours=1, seconds=62), 62.0)      # OCR slip: 16:01:02
    assert c.clock_at(62.0) == T0 + timedelta(seconds=62)
    assert c.rejected_readings == 1
    c.observe(T0 + timedelta(seconds=64), 64.0)               # back to normal
    assert c.clock_at(100.0) == T0 + timedelta(seconds=100)


def test_confirmed_jump_moves_the_clock():
    c = _clock()
    c.observe(T0, 0.0)
    c.observe(T0 + timedelta(seconds=2), 2.0)
    jump = T0 + timedelta(minutes=30)                         # DVR gap
    c.observe(jump + timedelta(seconds=60), 60.0)
    c.observe(jump + timedelta(seconds=62), 62.0)             # confirms
    assert c.clock_at(70.0) == jump + timedelta(seconds=70)


def test_first_reading_is_rechecked_soon():
    c = _clock()
    c.observe(T0, 10.0)
    # next OCR attempt due ~2 s later, not after a full minute
    assert c._last_ocr_sec + c.refresh_sec <= 10.0 + c.RECHECK_SEC + 1e-9


# ------------------------------------------------------------------ plate ----

class _FakeReader:
    def __init__(self, results):
        self.results = results

    def readtext(self, img, **kwargs):
        return self.results


def _recognizer(results):
    r = PlateRecognizer(engine="easyocr")
    r._initialized = True
    r.engine = "easyocr"
    r._easyocr_reader = _FakeReader(results)
    return r


def _box(y):
    return [[0, y], [100, y], [100, y + 20], [0, y + 20]]


def test_best_scoring_token_wins_not_a_later_weaker_one():
    import numpy as np
    r = _recognizer([
        (_box(0), "01A123BC", 0.70),     # real plate format: 0.70 * 1.2 = 0.84
        (_box(100), "AB1234", 0.75),     # generic token:     0.75 * 1.0 = 0.75
    ])
    text, conf = r.read(np.zeros((60, 200, 3), dtype=np.uint8))
    assert text == "01A123BC"


def test_letters_only_token_is_never_a_plate():
    assert plate_plausibility("AVTODRO") == 0.0
    assert plate_plausibility("SHKOLA") == 0.0


# --------------------------------------------------------------- stitcher ----

def test_new_car_cannot_steal_identity_of_visible_neighbour():
    s = TrackStitcher(max_gap_sec=6, base_radius=160)
    a_bbox = [90, 50, 110, 100]
    for k in range(5):
        s.resolve_frame([(1, a_bbox)], k * 0.2)
    a_cid = s.canonical(1)
    # Car B (new raw id 2) appears right next to A; detector lists B first.
    b_bbox = [120, 50, 140, 100]
    (b_cid, b_from), (a_cid_now, _) = s.resolve_frame([(2, b_bbox), (1, a_bbox)], 1.0)
    assert a_cid_now == a_cid
    assert b_cid != a_cid and b_from is None


def test_lost_car_is_still_stitched():
    s = TrackStitcher(max_gap_sec=6, base_radius=160)
    s.resolve_frame([(1, [90, 50, 110, 100])], 0.0)
    cid = s.canonical(1)
    (new_cid, from_raw), = s.resolve_frame([(7, [100, 50, 120, 100])], 1.0)
    assert new_cid == cid and from_raw == 1


# -------------------------------------------------------------- downloads ----

def test_validate_video_file_is_a_plain_function(tmp_path):
    assert not inspect.iscoroutinefunction(validate_video_file)
    junk = tmp_path / "x.mp4"
    junk.write_bytes(b"not a video")
    ok, err, meta = validate_video_file(str(junk))
    assert ok is False and err and meta is None


class _FakeStderr:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class _FakeProc:
    stderr = _FakeStderr()

    async def wait(self):
        return 0


def test_rclone_takes_only_its_own_download(tmp_path, monkeypatch):
    other = tmp_path / "job_other_upload.mp4"       # another job's video
    other.write_bytes(b"OTHER")

    async def fake_exec(*cmd, **kwargs):
        stage = Path(cmd[3])                         # rclone copy SRC DEST ...
        f = stage / "from_drive.mp4"
        with open(f, "wb") as fh:
            fh.truncate(6 * 1024 * 1024)             # > MIN_VIDEO_SIZE, sparse
        return _FakeProc()

    monkeypatch.setattr(rclone_dl.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(rclone_dl, "validate_video_file", lambda p: (True, None, {}))
    out = tmp_path / "jobnew.mp4"
    res = asyncio.run(rclone_dl.download_with_rclone("FILEID", str(out), remote_name="gdrive"))
    assert res["success"], res
    assert other.read_bytes() == b"OTHER"            # untouched
    assert out.stat().st_size == 6 * 1024 * 1024
    assert not list(tmp_path.glob(".rclone_*"))      # staging cleaned up
