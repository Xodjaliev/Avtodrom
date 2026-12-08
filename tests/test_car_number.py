"""Tests for school-car body numbers, livery stoplist and report seek field."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from utils.plate_ocr import (  # noqa: E402
    CarNumberVoter, PLATE_STOPLIST, pick_number_token, plate_plausibility,
)


# ---- livery stoplist ----

def test_livery_words_can_never_be_plates():
    assert "AVTODROM" in PLATE_STOPLIST
    assert plate_plausibility("AVTODROM") == 0.0
    assert plate_plausibility("SMART") == 0.0
    # a real plate is unaffected
    assert plate_plausibility("01A123BC") == 1.2


# ---- body-number token picking ----

def test_pick_number_token_prefers_big_digit():
    items = [
        ("123", 0.9, 0.05),   # plate digit group: 3 chars -> rejected
        ("7", 0.4, 0.04),     # small digit (on the plate) -> too small
        ("1", 0.8, 0.20),     # big painted digit -> the body number
    ]
    num, conf = pick_number_token(items, min_rel_height=0.10, min_conf=0.35)
    assert num == "1" and conf == 0.8


def test_pick_number_token_two_digits_and_none():
    assert pick_number_token([("12", 0.7, 0.15)])[0] == "12"
    assert pick_number_token([("123", 0.9, 0.5)])[0] is None       # 3 digits
    assert pick_number_token([("A1", 0.9, 0.5)])[0] is None        # not digits
    assert pick_number_token([("1", 0.2, 0.5)])[0] is None         # low conf
    assert pick_number_token([])[0] is None


# ---- voting ----

def test_number_voter_consensus_and_total():
    v = CarNumberVoter()
    v.add(5, "1", 0.6)
    v.add(5, "1", 0.7)
    v.add(5, "7", 0.9)        # single misread
    num, conf, votes = v.consensus(5)
    assert num == "1" and votes == 2 and conf == 0.7
    assert v.votes_total(5) == 3
    assert v.consensus(99) == (None, 0.0, 0)


def test_number_voter_rejects_garbage():
    v = CarNumberVoter()
    v.add(1, "123", 0.9)   # 3 digits
    v.add(1, "A", 0.9)     # letter
    v.add(1, "", 0.9)
    assert v.consensus(1) == (None, 0.0, 0)


def test_number_voter_transfer():
    v = CarNumberVoter()
    v.add(1, "3", 0.8)
    v.add(2, "3", 0.6)
    v.transfer(1, 2)
    num, conf, votes = v.consensus(2)
    assert num == "3" and votes == 2 and conf == 0.8
    assert v.votes_total(1) == 0


# ---- report seek field ----

def test_report_rows_have_seek(tmp_path, monkeypatch):
    # Fresh db/config modules on a throwaway DB. monkeypatch puts the original
    # modules and env back afterwards - otherwise every later test would get a
    # second `db` module bound to this temp database.
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/t.db")
    for m in ("db", "config"):
        monkeypatch.delitem(sys.modules, m, raising=False)
    from db import ensure_tables, create_web_job, record_lap, get_lap_report, utcnow
    ensure_tables()
    create_web_job("JS", "/x.mp4", "x.mp4")
    now = utcnow()
    record_lap("JS", "JS_t1", 1, 95.0, "01:35", now, "№1", 0.9, "/e/a.jpg",
               start_time_seconds=30.0, finish_time_seconds=95.0,
               lap_duration_seconds=65.0)
    record_lap("JS", "JS_t1", 2, 200.0, "03:20", now, "№1", 0.9, "/e/b.jpg",
               start_time_seconds=None, finish_time_seconds=None,
               lap_duration_seconds=None)
    rep = get_lap_report("JS")
    rows = rep["cars"][0]["rows"]
    assert rows[0]["seek"] == 28.0          # start 30s minus 2s lead
    assert rows[1]["seek"] == 198.0         # falls back to finish offset
    assert rows[0]["seek_finish"] == 90.0   # finish 95s minus 5s lead
    assert rows[1]["seek_finish"] == 195.0  # finish offset fallback
    assert rep["cars"][0]["plate"] == "№1"  # school car identity survives


# ---- when is a car "identified" by its trunk digit ----

def test_one_very_confident_read_identifies_the_car():
    import processor
    v = CarNumberVoter()
    v.add(1, "1", 1.00)          # 25.11 14:25 - the trunk seen once, read for sure
    v.add(2, "3", 0.76)          # one weak read: not enough
    v.add(3, "1", 0.60); v.add(3, "1", 0.55)   # two ordinary reads: as before
    v.add(4, "1", 0.99); v.add(4, "3", 0.40)   # digits disagree: needs a second vote
    assert processor._number_accepted(v, 1) == "1"
    assert processor._number_accepted(v, 2) is None
    assert processor._number_accepted(v, 3) == "1"
    assert processor._number_accepted(v, 4) is None
    assert processor._number_accepted(v, 99) is None


def test_single_read_rule_can_be_switched_off(monkeypatch):
    import processor
    monkeypatch.setattr(processor, "CAR_NUMBER_SINGLE_READ_CONF", 0.0)
    v = CarNumberVoter()
    v.add(1, "1", 1.00)
    assert processor._number_accepted(v, 1) is None
