"""Unit tests for CCTV timestamp parsing (torch-free)."""
import pathlib
import sys
from datetime import datetime

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from utils.timestamp_ocr import parse_datetime  # noqa: E402


def test_cctv_sample_mdy():
    assert parse_datetime("05-26-2026 Tue 12:39:28") == datetime(2026, 5, 26, 12, 39, 28)


def test_iso_ymd():
    assert parse_datetime("2026-05-26 12:39:28") == datetime(2026, 5, 26, 12, 39, 28)


def test_forced_dmy():
    assert parse_datetime("26/05/2026 09:05", "dmy") == datetime(2026, 5, 26, 9, 5, 0)


def test_ocr_letter_o_as_zero():
    assert parse_datetime("05-26-2O26 12:3O:00") == datetime(2026, 5, 26, 12, 30, 0)


def test_no_time_returns_none():
    assert parse_datetime("05-26-2026") is None


def test_no_date_returns_none():
    assert parse_datetime("hello 12:30:00") is None


def test_invalid_time_returns_none():
    assert parse_datetime("05-26-2026 99:99:99") is None


# Real EasyOCR readings of the camera-06 clock on a bright winter sky
# (2026-12-01): the colons come back as spaces or dots.
def test_clock_with_colons_read_as_spaces():
    assert parse_datetime("12-01-2026 Tue 10 29 16", "mdy") == datetime(2026, 12, 1, 10, 29, 16)


def test_clock_with_colons_read_as_space_and_dot():
    assert parse_datetime("12-01-2026 Tue 10 44.16", "mdy") == datetime(2026, 12, 1, 10, 44, 16)
    assert parse_datetime("12-01-2026 Tue 11 00.56", "mdy") == datetime(2026, 12, 1, 11, 0, 56)


def test_dotted_date_is_not_taken_for_a_time():
    # Without a real time the looser pattern must not invent 12:01:20 from the date.
    assert parse_datetime("12.01.2026 Tue", "mdy") is None
    assert parse_datetime("12.01.2026 Tue 10 29 16", "mdy") == datetime(2026, 12, 1, 10, 29, 16)


def test_two_loose_numbers_are_not_a_time():
    assert parse_datetime("12-01-2026 Tue 10 29", "mdy") is None
