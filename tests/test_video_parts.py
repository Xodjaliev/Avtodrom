"""Multi-part assembly: time detection, ordering, chain validation, concat.
All torch-free; the concat test needs the ffmpeg binary and is skipped without it."""
import pathlib
import shutil
import subprocess
import sys
from datetime import datetime

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from utils.video_parts import (  # noqa: E402
    GAP_TOLERANCE_SEC, _parse_creation_time, compute_boundary_issues,
    compute_chain, concat_videos, parse_time_from_filename,
    set_part_time, sort_parts_by_time, validate_order,
)


# ---- filename time parsing ----

def test_filename_compact_dvr():
    assert parse_time_from_filename("ch01_20260526080000.mp4") == datetime(2026, 5, 26, 8, 0, 0)

def test_filename_dashed():
    assert parse_time_from_filename("2026-05-26_08-30-15.avi") == datetime(2026, 5, 26, 8, 30, 15)

def test_filename_no_seconds():
    assert parse_time_from_filename("cam1 2026.05.26 09-15.mkv") == datetime(2026, 5, 26, 9, 15, 0)

def test_filename_rejects_bad_time():
    # 26:70:99 is not a time; and there is no other datetime in the name
    assert parse_time_from_filename("clip_20260526_267099.mp4") is None

def test_filename_no_datetime():
    assert parse_time_from_filename("video_final_v2.mp4") is None

def test_filename_invalid_date_skipped():
    assert parse_time_from_filename("20261399_080000.mp4") is None  # month 13

def test_filename_invalid_seconds_does_not_fall_back_to_minutes():
    assert parse_time_from_filename("clip_20260526_080099.mp4") is None

def test_utc_metadata_is_normalized_to_camera_timezone():
    assert _parse_creation_time(
        "2026-05-26T04:00:00Z", "Asia/Samarkand"
    ) == datetime(2026, 5, 26, 9, 0, 0)


# ---- time source ranking ----

def test_set_part_time_ranking():
    p = {"start": None, "src": None}
    assert set_part_time(p, datetime(2026, 5, 26, 8, 0), "meta")
    assert p["src"] == "meta"
    assert set_part_time(p, datetime(2026, 5, 26, 9, 0), "filename")  # outranks meta
    assert p["src"] == "filename"
    assert not set_part_time(p, datetime(2026, 5, 26, 10, 0), "meta")  # never downgrade
    assert p["start"] == datetime(2026, 5, 26, 9, 0).isoformat()
    assert set_part_time(p, datetime(2026, 5, 26, 8, 30), "ocr")  # ocr wins
    assert p["src"] == "ocr"
    assert set_part_time(p, datetime(2026, 5, 26, 8, 45), "manual")
    assert p["src"] == "manual"
    assert not set_part_time(p, datetime(2026, 5, 26, 8, 40), "ocr")

def test_set_part_time_none():
    p = {"start": None, "src": None}
    assert not set_part_time(p, None, "ocr")
    assert p["start"] is None


# ---- ordering ----

def _p(start, dur=3600.0, name="x"):
    return {"start": start and start.isoformat(), "dur": dur, "name": name, "src": "filename"}

def test_sort_timed_parts():
    a = _p(datetime(2026, 5, 26, 9, 0), name="9am")
    b = _p(datetime(2026, 5, 26, 8, 0), name="8am")
    c = _p(datetime(2026, 5, 26, 16, 0), name="4pm")
    assert [x["name"] for x in sort_parts_by_time([a, b, c])] == ["8am", "9am", "4pm"]

def test_sort_untimed_go_last_keeping_order():
    a = _p(None, name="u1"); b = _p(datetime(2026, 5, 26, 8, 0), name="8am"); c = _p(None, name="u2")
    assert [x["name"] for x in sort_parts_by_time([a, b, c])] == ["8am", "u1", "u2"]


# ---- the time chain ----

def test_chain_contiguous_ok():
    parts = [
        _p(datetime(2026, 5, 26, 8, 0), 3600),
        _p(datetime(2026, 5, 26, 9, 0), 3600),   # exactly at 8:00 + 1h
        _p(datetime(2026, 5, 26, 10, 0, 30), 3600),  # 30s slack < tolerance
    ]
    assert [i["type"] for i in compute_chain(parts)] == ["ok", "ok"]

def test_chain_detects_gap():
    parts = [
        _p(datetime(2026, 5, 26, 8, 0), 3600),
        _p(datetime(2026, 5, 26, 12, 0), 3600),  # 9:00 -> 12:00 = 3h hole
    ]
    (issue,) = compute_chain(parts)
    assert issue["type"] == "gap"
    assert issue["seconds"] == pytest.approx(3 * 3600, abs=1)
    assert issue["from"].endswith("09:00:00")
    assert issue["to"].endswith("12:00:00")

def test_chain_detects_overlap_and_order():
    overlap = [
        _p(datetime(2026, 5, 26, 8, 0), 3600),
        _p(datetime(2026, 5, 26, 8, 50), 3600),  # starts 10 min before 9:00 end
    ]
    assert compute_chain(overlap)[0]["type"] == "overlap"
    wrong = [
        _p(datetime(2026, 5, 26, 9, 0), 3600),
        _p(datetime(2026, 5, 26, 8, 0), 3600),  # starts BEFORE the previous
    ]
    assert compute_chain(wrong)[0]["type"] == "order"

def test_chain_unknown_when_untimed():
    parts = [_p(datetime(2026, 5, 26, 8, 0), 3600), _p(None)]
    assert compute_chain(parts)[0]["type"] == "unknown"

def test_chain_tolerance_boundary():
    from datetime import timedelta
    just_over = datetime(2026, 5, 26, 9, 0) + timedelta(seconds=GAP_TOLERANCE_SEC + 30)
    parts = [
        _p(datetime(2026, 5, 26, 8, 0), 3600),
        _p(just_over, 3600),
    ]
    assert compute_chain(parts)[0]["type"] == "gap"

def test_chain_uses_separate_gap_and_overlap_tolerances():
    gap = [
        _p(datetime(2026, 5, 26, 8, 0), 3600),
        _p(datetime(2026, 5, 26, 9, 0, 11), 3600),
    ]
    assert compute_chain(gap, gap_tolerance=10, overlap_tolerance=2)[0]["type"] == "gap"
    overlap = [
        _p(datetime(2026, 5, 26, 8, 0), 3600),
        _p(datetime(2026, 5, 26, 8, 59, 57), 3600),
    ]
    assert compute_chain(overlap, gap_tolerance=10, overlap_tolerance=2)[0]["type"] == "overlap"

def test_expected_window_detects_missing_first_and_last_parts():
    parts = [
        _p(datetime(2026, 5, 26, 9, 0), 3600),
        _p(datetime(2026, 5, 26, 10, 0), 3600),
    ]
    issues = compute_boundary_issues(
        parts,
        datetime(2026, 5, 26, 8, 0).isoformat(),
        datetime(2026, 5, 26, 12, 0).isoformat(),
        gap_tolerance=10,
    )
    assert [(i["position"], i["type"], i["seconds"]) for i in issues] == [
        ("start", "gap", 3600.0),
        ("end", "gap", 3600.0),
    ]


# ---- order validation ----

def test_validate_order():
    assert validate_order([2, 0, 1], 3)
    assert not validate_order([0, 0, 1], 3)   # duplicate
    assert not validate_order([0, 1], 3)      # missing
    assert not validate_order([0, 1, 3], 3)   # out of range


# ---- concat (needs the ffmpeg binary) ----

ffmpeg_missing = shutil.which("ffmpeg") is None

@pytest.mark.skipif(ffmpeg_missing, reason="ffmpeg binary not installed")
def test_concat_stream_copy(tmp_path):
    parts = []
    for i in range(3):
        p = tmp_path / f"part{i}.mp4"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", f"testsrc=duration=2:size=320x240:rate=10",
             "-pix_fmt", "yuv420p", str(p)],
            check=True, capture_output=True,
        )
        parts.append(str(p))
    out = tmp_path / "joined.mp4"
    res = concat_videos(parts, str(out))
    assert res["success"], res.get("error")
    assert res["verified"] is True
    assert out.is_file()
    assert res["duration"] == pytest.approx(6.0, abs=0.5)
    assert not (tmp_path / "joined.mp4.concat.txt").exists()  # list file cleaned up
    assert not list(tmp_path.glob("*.partial.mp4"))

@pytest.mark.skipif(ffmpeg_missing, reason="ffmpeg binary not installed")
def test_concat_missing_part_fails(tmp_path):
    res = concat_videos([str(tmp_path / "nope.mp4")], str(tmp_path / "out.mp4"))
    assert not res["success"]
    assert "не найдена" in res["error"]

@pytest.mark.skipif(ffmpeg_missing, reason="ffmpeg binary not installed")
def test_concat_rejects_newline_in_manifest_path(tmp_path):
    bad = tmp_path / "part\nnext.mp4"
    bad.write_bytes(b"not a real video")
    res = concat_videos([str(bad)], str(tmp_path / "out.mp4"))
    assert not res["success"]
    assert "перевод строки" in res["error"]


# ---- v2 editor: clock strip + missing report ----

@pytest.mark.skipif(ffmpeg_missing, reason="ffmpeg binary not installed")
def test_extract_clock_strip(tmp_path):
    from utils.video_parts import extract_clock_strip
    p = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=duration=3:size=640x360:rate=5",
         "-pix_fmt", "yuv420p", str(p)],
        check=True, capture_output=True,
    )
    out = tmp_path / "clock.jpg"
    assert extract_clock_strip(str(p), str(out), 1.0, (0.0, 0.0, 1.0, 0.12), width=640)
    assert out.is_file() and out.stat().st_size > 500
    # degenerate region -> no strip, no crash
    assert extract_clock_strip(str(p), str(tmp_path / "x.jpg"), 1.0, (0.5, 0.5, 0.5, 0.5)) is False


def test_chain_context_missing_report():
    import web.app as web_app
    from datetime import datetime as _dt
    def part(pid, start, dur=3600):
        return {"id": pid, "name": pid, "dur": dur, "start": start.isoformat() if start else None,
                "src": "filename" if start else None, "camera": "1",
                "width": 1920, "height": 1080, "vcodec": "h264"}
    data = {
        "parts": [
            part("a", _dt(2026, 7, 10, 9, 0)),
            part("b", _dt(2026, 7, 10, 12, 0)),
            part("c", None),
        ],
        "expected_start": "2026-07-10T08:00:00",
        "expected_end": "2026-07-10T14:00:00",
    }
    ctx = web_app._chain_context(data)
    labels = [m["label"] for m in ctx["missing"]]
    # the last part has no time -> the end of the window is unknowable, not a gap
    assert labels == ["до первой части", "между частями 1 и 2"]
    assert ctx["missing"][1]["dur_h"] == "2 ч 00 мин"
    assert ctx["untimed_names"] == ["c"] and ctx["timed_count"] == 2
    assert ctx["expected_start_epoch"] and ctx["expected_end_epoch"]
    # all parts timed -> the trailing hole up to the expected end is reported
    data["parts"] = data["parts"][:2]
    labels = [m["label"] for m in web_app._chain_context(data)["missing"]]
    assert labels == ["до первой части", "между частями 1 и 2", "после последней части"]
