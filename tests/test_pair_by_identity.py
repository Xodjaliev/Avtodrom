"""Joining START and FINISH of one car seen on different tracks.

Between the lines the car is out of the camera for minutes, so it comes back
to FINISH as a new track. Its body number (read from the trunk on both tracks)
or "the truck" ties the two crossings into one lap."""
import logging
import pathlib
import sys
import uuid

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from identity import pair_by_identity  # noqa: E402
from lap_logic import StartFinishCounter  # noqa: E402


def S(tid, t, seg=0):
    return {"track_id": tid, "start_sec": float(t), "segment": seg}


def F(tid, t, seg=0):
    return {"track_id": tid, "finish_sec": float(t), "segment": seg}


def pairs(starts, finishes, ids, laps=(), lo=120, hi=1200):
    got = pair_by_identity(list(starts), list(finishes), list(laps), ids, lo, hi)
    return [(s["track_id"], s["start_sec"], f["track_id"], f["finish_sec"]) for s, f in got]


def test_same_number_on_both_tracks_makes_a_lap():
    assert pairs([S(1, 0)], [F(2, 500)], {1: "№1", 2: "№1"}) == [(1, 0, 2, 500)]


def test_different_or_unknown_car_is_not_joined():
    assert pairs([S(1, 0)], [F(2, 500)], {1: "№1", 2: "№3"}) == []
    assert pairs([S(1, 0)], [F(2, 500)], {1: "№1"}) == []


def test_two_cars_on_the_course_at_once():
    ids = {1: "№1", 2: "№3", 3: "№1", 4: "№3"}
    assert pairs([S(1, 0), S(2, 100)], [F(3, 500), F(4, 600)], ids) == [
        (1, 0, 3, 500), (2, 100, 4, 600)]


def test_stray_finish_too_soon_keeps_the_start_open():
    ids = {1: "№1", 2: "№1", 3: "№1"}
    assert pairs([S(1, 0)], [F(2, 30), F(3, 480)], ids) == [(1, 0, 3, 480)]


def test_finish_too_late_is_not_a_lap_and_drops_the_start():
    ids = {1: "№1", 2: "№1", 3: "№1"}
    assert pairs([S(1, 0)], [F(2, 2000), F(3, 2100)], ids) == []


def test_newer_start_replaces_an_older_open_one():
    ids = {1: "№1", 2: "№1", 3: "№1"}
    assert pairs([S(1, 0), S(2, 300)], [F(3, 900)], ids) == [(2, 300, 3, 900)]


def test_lap_counted_on_one_track_closes_an_open_start():
    ids = {1: "№1", 2: "№1", 3: "№1"}
    lap = {"track_id": 2, "start_sec": 100.0, "finish_sec": 600.0, "segment": 0}
    assert pairs([S(1, 0)], [F(3, 700)], ids, laps=[lap]) == []


def test_never_joined_across_a_gap_in_the_video():
    assert pairs([S(1, 0, seg=0)], [F(2, 500, seg=1)], {1: "№1", 2: "№1"}) == []


def test_finish_at_the_same_moment_as_next_start_belongs_to_previous_lap():
    ids = {1: "№1", 2: "№1", 3: "№1"}
    assert pairs([S(1, 0), S(2, 500)], [F(2, 500), F(3, 1000)], ids) == [
        (1, 0, 2, 500), (2, 500, 3, 1000)]


# ------------------------------------------------- the counter's records ----

START = ((100, 0), (100, 400))
FINISH = ((0, 300), (400, 300))


def _counter(max_lap=1800.0):
    return StartFinishCounter(START, -1, FINISH, 1, min_track_frames=0,
                              line_debounce_seconds=0.0, max_lap_time_seconds=max_lap)


def _feed(c, tid, path):
    for px, py, ts in path:
        c.update(tid, [px - 5, py - 5, px + 5, py + 5], ts, None, 999, ts)


def test_counter_keeps_the_loose_crossings():
    c = _counter(max_lap=600)
    _feed(c, 1, [(50, 50, 0), (150, 50, 1)])           # START, then the car leaves
    _feed(c, 2, [(200, 250, 400), (200, 350, 401)])    # FINISH as a new track
    assert [f["track_id"] for f in c.loose_finishes] == [2]
    assert c.loose_starts == []                         # still open (not timed out)
    c.sweep_timeouts(700)                               # START of track 1 timed out
    assert [(s["track_id"], s["start_sec"]) for s in c.loose_starts] == [(1, pytest.approx(1, abs=1))]
    assert c.loose_track_ids == {1, 2}


def test_open_laps_at_the_end_become_loose_starts():
    c = _counter()
    _feed(c, 1, [(50, 50, 0), (150, 50, 1)])
    assert c.take_open_starts() == 1 and c.loose_starts[0]["track_id"] == 1


def test_loose_crossings_carry_the_video_piece():
    c = _counter()
    c.segment = 2
    _feed(c, 2, [(200, 250, 0), (200, 350, 1)])
    assert c.loose_finishes[0]["segment"] == 2


# --------------------------------------------- the processor joins + saves ----

@pytest.mark.slow
def test_processor_records_joined_lap_and_cleans_up(monkeypatch, tmp_path):
    import processor
    from db import ensure_tables, create_web_job, get_laps_by_job
    from utils.plate_ocr import CarNumberVoter

    monkeypatch.setattr(processor, "EVIDENCE_DIR", tmp_path)
    ensure_tables()
    job = f"pj{uuid.uuid4().hex[:8]}"
    create_web_job(job, None, "t")

    c = _counter()
    c.loose_starts = [S(1, 10), S(5, 20)]
    used, unused = tmp_path / "f2.jpg", tmp_path / "f6.jpg"
    used.write_bytes(b"x")
    unused.write_bytes(b"y")
    c.loose_finishes = [dict(F(2, 500), evidence_path=str(used), confidence=0.9),
                        dict(F(6, 600), evidence_path=str(unused), confidence=0.9)]
    c.loose_track_ids = {1, 2, 5, 6}
    for tid in (1, 2, 5, 6):                            # photos kept "just in case"
        (tmp_path / f"{job}_car{tid}.jpg").write_bytes(b"p")
    nv = CarNumberVoter()
    for _ in range(3):
        nv.add(1, "1", 0.9)
        nv.add(2, "1", 0.9)                             # car 5 / 6: digit never read

    track_laps, lap_records = {}, []
    n = processor._pair_loose_crossings(job, c, {}, nv, [], track_laps, lap_records, None,
                                        logging.getLogger("t"))
    assert n == 1 and list(track_laps) == [2]
    rows = get_laps_by_job(job)
    assert len(rows) == 1
    assert rows[0]["lap_duration_seconds"] == pytest.approx(490)
    assert rows[0]["start_time_seconds"] == pytest.approx(10)
    assert pathlib.Path(rows[0]["evidence_path"]).exists() and not used.exists()  # renamed
    assert not unused.exists()                          # loose FINISH that stayed loose
    assert (tmp_path / f"{job}_car2.jpg").exists() and (tmp_path / f"{job}_car1.jpg").exists()
    assert not (tmp_path / f"{job}_car5.jpg").exists() and not (tmp_path / f"{job}_car6.jpg").exists()


@pytest.mark.slow
def test_the_truck_is_joined_by_vehicle_type(monkeypatch, tmp_path):
    import processor
    from utils.plate_ocr import CarNumberVoter
    truck = {"cls_votes": {7: 9.0}, "cls_frames": 10}
    car = {"cls_votes": {2: 9.0}, "cls_frames": 10}
    assert processor._pairing_identity(3, {3: truck}, CarNumberVoter()) == processor.TRUCK_LABEL
    assert processor._pairing_identity(4, {4: car}, CarNumberVoter()) is None


# ---- self-check: own cars' crossings left without a pair ----

from identity import unpaired_of_known_cars  # noqa: E402


def left(starts, finishes, ids, laps=()):
    starts, finishes = list(starts), list(finishes)
    got = pair_by_identity(starts, finishes, list(laps), ids, 120, 1200)
    return unpaired_of_known_cars(starts, finishes, list(laps), got, ids)


def test_unknown_cars_never_count_as_our_unpaired():
    # Look-alike cars without a body number: none of their crossings can be
    # joined, and none of them may raise the alarm for our cars.
    ids = {1: "№1", 2: "№1"}
    starts = [S(1, 100), S(10, 130), S(11, 400)]
    finishes = [F(2, 700), F(12, 50), F(13, 800)]
    assert left(starts, finishes, ids) == (0, 0)


def test_our_lost_finish_is_counted():
    # №1: lap 100 -> 700 joined; the next START at 760 never got its FINISH
    # although the car crossed FINISH again at 1500 (too late to pair - the
    # lap in between was lost).
    ids = {1: "№1", 2: "№1", 3: "№1"}
    starts = [S(1, 100), S(2, 760)]
    finishes = [F(2, 700), F(3, 2100)]
    assert left(starts, finishes, ids) == (1, 1)


def test_recording_edges_and_tracker_splits_are_not_counted():
    ids = {1: "№3", 2: "№3", 3: "№3", 4: "№3"}
    starts = [S(1, 100), S(4, 120), S(2, 760)]       # 120: same START seen twice (split)
    finishes = [F(9, 10), F(1, 40), F(2, 700)]        # 40: first FINISH of the day
    ids[9] = "№1"                                      # another car's lone FINISH: its edge too
    # 760: START after the car's last FINISH = end of the recording
    assert left(starts, finishes, ids) == (0, 0)


# ---------------------------------------------- start without finish ----
from identity import open_starts_of_known_cars  # noqa: E402


def opens(starts, finishes, ids, laps=()):
    starts, finishes = list(starts), list(finishes)
    got = pair_by_identity(starts, finishes, list(laps), ids, 300, 1200)
    return [(o["car"], o["start_sec"]) for o in open_starts_of_known_cars(starts, list(laps), got, ids)]


def test_start_whose_finish_was_not_recognised_is_listed():
    # №1: 100 -> 700 joined. At 760 it starts again, finishes anonymously
    # (track 50, digit not seen) and drives off - that START must be listed.
    ids = {1: "№1", 2: "№1", 3: "№1"}
    starts = [S(1, 100), S(3, 760)]
    finishes = [F(2, 700), F(50, 1300)]
    assert opens(starts, finishes, ids) == [("№1", 760.0)]


def test_open_starts_skip_strangers_repeats_and_joined_laps():
    ids = {1: "№3", 2: "№3", 4: "№3"}
    starts = [S(1, 100), S(4, 150), S(10, 400)]  # 150: same START seen twice; 10: no digit
    finishes = [F(2, 700)]
    assert opens(starts, finishes, ids) == []
    # A START already inside a counted lap is not "open" either.
    lap = {"track_id": 7, "start_sec": 2000.0, "finish_sec": 2600.0}
    ids[7] = ids[8] = "№3"
    assert opens(starts + [S(8, 2030)], finishes, ids, [lap]) == []
