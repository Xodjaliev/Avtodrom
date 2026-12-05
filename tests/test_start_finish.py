"""
Unit tests for the START/FINISH lap counter (torch-free, runs anywhere).

Geometry used:
  START  = vertical line x=100, direction -1  -> counts a LEFT->RIGHT crossing
  FINISH = horizontal line y=300, direction +1 -> counts a TOP->BOTTOM crossing
The two lines are perpendicular and far apart, so a car can cross either one
independently (in any order) by routing it - which lets us test forbidden
sequences too.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from lap_logic import StartFinishCounter, CarState  # noqa: E402

START = ((100, 0), (100, 400))
SDIR = -1   # left -> right counts
FINISH = ((0, 300), (400, 300))
FDIR = 1    # top -> bottom counts


def mk(debounce=0.0, max_lap=1e9, min_lap_time=0.0):
    return StartFinishCounter(
        START, SDIR, FINISH, FDIR,
        min_lap_time=min_lap_time, min_track_frames=0,
        line_debounce_seconds=debounce, max_lap_time_seconds=max_lap,
    )


def bbox(px, py):
    return [px - 5, py - 5, px + 5, py + 5]


def feed(counter, tid, path):
    """path = [(px, py, ts), ...]; return list of lap events emitted."""
    events = []
    for px, py, ts in path:
        ev = counter.update(tid, bbox(px, py), ts, None, 999, ts)
        if ev:
            events.append(ev)
    return events


# 1. START -> FINISH = 1 lap
def test_start_then_finish_counts_one():
    c = mk()
    laps = feed(c, 1, [(50, 50, 0), (150, 50, 1), (150, 250, 2), (150, 350, 3)])
    assert len(laps) == 1
    assert c.track_states[1]["laps"] == 1
    assert laps[0]["lap_number"] == 1


# 2. FINISH -> START = 0 laps
def test_finish_then_start_counts_zero():
    c = mk()
    laps = feed(c, 1, [(200, 250, 0), (200, 350, 1), (50, 350, 2), (150, 350, 3)])
    assert len(laps) == 0
    assert c.track_states[1]["laps"] == 0


# 3. START -> START = 0 laps
def test_start_then_start_counts_zero():
    c = mk()
    laps = feed(c, 1, [(50, 50, 0), (150, 50, 1), (50, 50, 2), (150, 50, 3)])
    assert len(laps) == 0
    assert c.track_states[1]["in_lap"] is True   # still waiting for a finish


# 4. FINISH -> FINISH = 0 laps
def test_finish_then_finish_counts_zero():
    c = mk()
    laps = feed(c, 1, [(200, 250, 0), (200, 350, 1), (200, 250, 2), (200, 350, 3)])
    assert len(laps) == 0
    assert c.track_states[1]["laps"] == 0


# 5. START -> FINISH -> START -> FINISH = 2 laps
def test_two_full_laps():
    c = mk()
    laps = feed(c, 1, [
        (50, 50, 0), (150, 50, 1), (150, 350, 2),   # lap 1
        (50, 350, 3), (150, 350, 4),                # start lap 2
        (150, 250, 5), (150, 350, 6),               # finish lap 2
    ])
    assert len(laps) == 2
    assert c.track_states[1]["laps"] == 2
    assert [e["lap_number"] for e in laps] == [1, 2]


# 6. Double crossing within debounce window = 1 event
def test_debounce_collapses_double_cross():
    # Same path as the 2-lap test, but the 2nd START happens within the debounce
    # window of the 1st START -> it is ignored, so only 1 lap is counted.
    path = [
        (50, 50, 0), (150, 50, 1), (150, 350, 2),
        (50, 350, 3), (150, 350, 4),   # 2nd START at t=4, only 3s after t=1
        (150, 250, 5), (150, 350, 6),
    ]
    assert len(feed(mk(debounce=0), 1, path)) == 2      # no debounce -> 2 laps
    assert len(feed(mk(debounce=5), 1, path)) == 1      # debounce -> 1 lap


# 7. Exceeding MAX_LAP_TIME resets the car's state
def test_max_lap_time_resets_state():
    c = mk(max_lap=10)
    feed(c, 1, [(50, 50, 0), (150, 50, 2)])             # START at ts=2
    assert c.track_states[1]["in_lap"] is True
    reset = c.sweep_timeouts(13)                        # 13 - 2 = 11 > 10
    assert reset == [1]
    assert c.track_states[1]["in_lap"] is False
    assert c.track_states[1]["laps"] == 0
    # recovers: a fresh START->FINISH counts again
    feed(c, 1, [(50, 50, 20), (150, 50, 21), (150, 350, 22)])
    assert c.track_states[1]["laps"] == 1


# 8. At least 5 cars tracked independently at the same time
def test_five_tracks_independent():
    c = mk()
    frames = [(50, 50), (150, 50), (150, 250), (150, 350)]
    total = 0
    for fi, (px, py) in enumerate(frames):
        for tid in range(1, 6):
            ev = c.update(tid, bbox(px, py), fi, None, 999, fi)
            if ev:
                total += 1
    assert total == 5
    assert len(c.track_states) == 5
    assert all(c.track_states[t]["laps"] == 1 for t in range(1, 6))


def test_state_enum_strings():
    c = mk()
    feed(c, 1, [(50, 50, 0), (150, 50, 1)])
    assert c.track_states[1]["state"] == CarState.WAITING_FINISH


# ---- self-check: crossings that never became a lap ----

def test_self_check_counts_nothing_for_a_clean_lap():
    c = mk()
    # left->right across START (x=100), then top->bottom across FINISH (y=300)
    assert len(feed(c, 1, [(50, 200, 0), (150, 200, 1), (150, 350, 2)])) == 1
    assert (c.unpaired_start, c.unpaired_finish, c.open_laps()) == (0, 0, 0)


def test_self_check_counts_finish_without_start():
    c = mk()
    assert feed(c, 1, [(150, 200, 0), (150, 350, 1)]) == []
    assert c.unpaired_finish == 1 and c.unpaired_start == 0


def test_self_check_counts_open_lap_and_timeout():
    c = mk(max_lap=10)
    feed(c, 1, [(50, 200, 0), (150, 200, 1)])          # START, then nothing
    assert c.open_laps() == 1 and c.unpaired_start == 0
    c.sweep_timeouts(20)                                # lap abandoned
    assert c.open_laps() == 0 and c.unpaired_start == 1


def test_self_check_counts_second_start_before_finish():
    c = mk()
    # START, back across START (wrong way, ignored), START again: FINISH missed
    feed(c, 1, [(50, 200, 0), (150, 200, 1), (50, 200, 2), (150, 200, 3)])
    assert c.unpaired_start == 1 and c.open_laps() == 1
