"""Tests for ffmpeg -progress parsing used by the assembly progress bar."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from utils.video_parts import parse_ffmpeg_progress_line  # noqa: E402


def test_out_time_us_and_ms_are_microseconds():
    # ffmpeg quirk: BOTH keys carry microseconds.
    assert parse_ffmpeg_progress_line("out_time_us=90000000") == 90.0
    assert parse_ffmpeg_progress_line("out_time_ms=90000000\n") == 90.0


def test_out_time_hms():
    assert parse_ffmpeg_progress_line("out_time=01:02:03.500000") == 3723.5
    assert parse_ffmpeg_progress_line("out_time=00:00:05") == 5.0


def test_na_and_garbage_return_none():
    assert parse_ffmpeg_progress_line("out_time_ms=N/A") is None
    assert parse_ffmpeg_progress_line("out_time=N/A") is None
    assert parse_ffmpeg_progress_line("frame=120") is None
    assert parse_ffmpeg_progress_line("speed=32.1x") is None
    assert parse_ffmpeg_progress_line("progress=continue") is None
    assert parse_ffmpeg_progress_line("") is None


def test_negative_clamped():
    # muxers occasionally emit a negative warm-up value
    assert parse_ffmpeg_progress_line("out_time_us=-26000") == 0.0
