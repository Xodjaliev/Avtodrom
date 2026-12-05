"""Crossing geometry accuracy: bounded segments, auto direction, teleport guard,
confidence gating. All torch-free."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from lap_logic import StartFinishCounter, crossing_param, line_crossed  # noqa: E402

LINE = ((100, 0), (100, 400))  # vertical segment x=100, y in [0, 400]


def bbox(px, py, half=5):
    return [px - half, py - half, px + half, py + half]


# ---- crossing_param ----

def test_param_position_along_segment():
    t = crossing_param((50, 100), (150, 100), LINE, direction=0)
    assert t is not None and abs(t - 0.25) < 1e-9          # y=100 of 400


def test_infinite_line_counts_beyond_endpoints_legacy():
    # y=900 is far past the segment's end: legacy (margin None) still crosses
    assert line_crossed((50, 900), (150, 900), LINE, direction=-1) is True
    assert crossing_param((50, 900), (150, 900), LINE, 0) > 1.0


def test_bounded_segment_rejects_beyond_endpoints():
    assert line_crossed((50, 900), (150, 900), LINE, direction=0, segment_margin=0.25) is False
    # within 25% slack past the end (y=480 -> t=1.2) still counts
    assert line_crossed((50, 480), (150, 480), LINE, direction=0, segment_margin=0.25) is True
    # but not at 30% (t=1.3)
    assert line_crossed((50, 520), (150, 520), LINE, direction=0, segment_margin=0.25) is False


def test_direction_zero_accepts_both_senses():
    assert line_crossed((50, 100), (150, 100), LINE, direction=0) is True
    assert line_crossed((150, 100), (50, 100), LINE, direction=0) is True
    # strict directions still reject the other sense
    assert line_crossed((50, 100), (150, 100), LINE, direction=1) is False
    assert line_crossed((50, 100), (150, 100), LINE, direction=-1) is True


def test_no_crossing_same_side():
    assert crossing_param((50, 100), (80, 100), LINE, 0) is None
    assert crossing_param(None, (80, 100), LINE, 0) is None


# ---- StartFinishCounter integration ----

START = ((300, 100), (300, 500))
FINISH = ((900, 100), (900, 500))


def counter(**kw):
    base = dict(min_lap_time=0.0, min_track_frames=0, line_debounce_seconds=0.0,
                max_lap_time_seconds=0.0, anchor="center")
    base.update(kw)
    return StartFinishCounter(START, 0, FINISH, 0, **base)


def drive(c, tid, xs, y, t0=0.0, dt=0.2, eligible=True):
    ev = None
    for i, x in enumerate(xs):
        e = c.update(tid, bbox(x, y), t0 + i * dt, None, 99, i, eligible=eligible)
        if e:
            ev = e
    return ev


def test_lap_counted_with_auto_direction_both_ways():
    c = counter()
    assert drive(c, 1, [200, 400, 800, 1000], 300)["lap_number"] == 1   # left -> right
    c2 = counter()
    # right -> left: crosses FINISH line first (ignored), then START; then back
    # through FINISH: lap 1. Auto direction must not reject any of it.
    drive(c2, 2, [1000, 800, 400, 200], 300)
    assert c2.track_states[2]["in_lap"] is True
    assert drive(c2, 2, [400, 800, 1000], 300, t0=10)["lap_number"] == 1


def test_phantom_crossing_on_extension_rejected_by_margin():
    # Car passes at y=900 - far below both drawn segments (y in [100, 500]).
    legacy = counter(segment_margin=None)
    assert drive(legacy, 1, [200, 400, 800, 1000], 900) is not None  # the old bug
    bounded = counter(segment_margin=0.25)
    assert drive(bounded, 1, [200, 400, 800, 1000], 900) is None


def test_teleport_guard_ignores_id_swap_jump():
    c = counter(max_anchor_speed=1000)
    # car crosses START normally
    drive(c, 1, [200, 400], 300)
    assert c.track_states[1]["in_lap"] is True
    # then "jumps" 1000 px in 0.2 s (5000 px/s) across FINISH - an id swap
    assert c.update(1, bbox(1400, 300), 0.4, None, 99, 5) is None
    # ...and the swap resolves: the box snaps back just as fast (also ignored)
    assert c.update(1, bbox(400, 300), 0.6, None, 99, 6) is None
    assert c.track_states[1]["in_lap"] is True             # lap state untouched
    # a plausible drive afterwards finishes the lap normally
    assert c.update(1, bbox(800, 300), 2.0, None, 99, 7) is None
    ev = c.update(1, bbox(1000, 300), 2.2, None, 99, 8)
    assert ev and ev["lap_number"] == 1


def test_ineligible_track_records_position_but_never_counts():
    c = counter()
    drive(c, 1, [200, 400], 300, eligible=False)          # crosses START while ineligible
    assert c.track_states[1]["in_lap"] is False
    # becomes eligible: its prev position (400) is already past START, so no
    # START event fires from the stored segment; drive back and through.
    drive(c, 1, [200, 400, 800, 1000], 300, t0=5)
    assert c.track_states[1]["laps"] == 1


def test_near_end_flag():
    c = counter(segment_margin=0.25, near_end_frac=0.1)
    ev = drive(c, 1, [200, 400, 800, 1000], 120)   # y=120 -> t=0.05 of 400: near endpoint
    assert ev and ev["near_end"] is True
    c2 = counter(segment_margin=0.25, near_end_frac=0.1)
    ev2 = drive(c2, 1, [200, 400, 800, 1000], 300)
    assert ev2 and ev2["near_end"] is False


def test_point_exactly_on_line_does_not_lose_crossing():
    """Sampled positions can land exactly on the line (integer speeds at 5 fps);
    the crossing must still be detected on the next move."""
    c = counter()
    drive(c, 1, [200, 400], 300)                           # START
    ev = c.update(1, bbox(900, 300), 1.0, None, 99, 5)     # exactly ON the finish line
    assert ev is None
    ev = c.update(1, bbox(980, 300), 1.2, None, 99, 6)     # next move: crossing decided
    assert ev and ev["lap_number"] == 1


# ---- one movement crossing BOTH lines (long stitched gap / lines close together) ----

def test_both_lines_in_one_move_are_processed_in_path_order():
    """Lines 100 px apart (START just after FINISH along the forward path).
    Every move crosses both; they must be handled in the order they lie along
    the movement, with interpolated instants - never 'START first, return'."""
    c = StartFinishCounter(((1000, 100), (1000, 500)), 0, ((900, 100), (900, 500)), 0,
                           min_lap_time=0.0, min_track_frames=0, line_debounce_seconds=0.0,
                           max_lap_time_seconds=0.0, anchor="center", interpolate_times=True)
    st = lambda: c.track_states[1]
    c.update(1, bbox(950, 300), 0.0, None, 99, 0)
    assert c.update(1, bbox(1050, 300), 0.2, None, 99, 1) is None   # START only -> armed
    assert st()["in_lap"] and abs(st()["start_sec"] - 0.1) < 1e-9
    # Backward over both: START (u=.25, re-cross ignored) THEN FINISH (u=.75) -> lap 1
    ev = c.update(1, bbox(850, 300), 5.0, None, 99, 2)
    assert ev and ev["lap_number"] == 1 and abs(ev["finish_sec"] - 3.8) < 1e-9
    assert st()["in_lap"] is False
    # Forward over both: FINISH (u=.25, no lap armed -> ignored) THEN START (u=.75) -> re-armed
    assert c.update(1, bbox(1050, 300), 6.0, None, 99, 3) is None
    assert st()["in_lap"] and abs(st()["start_sec"] - 5.75) < 1e-9
    # Backward again -> lap 2 with sub-frame timing
    ev = c.update(1, bbox(850, 300), 10.0, None, 99, 4)
    assert ev and ev["lap_number"] == 2
    assert abs(ev["finish_sec"] - 9.0) < 1e-9 and abs(ev["duration_sec"] - 3.25) < 1e-9


def test_start_then_finish_in_one_move_counts_with_subframe_duration():
    c = StartFinishCounter(((900, 100), (900, 500)), 0, ((1000, 100), (1000, 500)), 0,
                           min_lap_time=0.0, min_track_frames=0, line_debounce_seconds=0.0,
                           max_lap_time_seconds=0.0, anchor="center", interpolate_times=True)
    c.update(1, bbox(850, 300), 0.0, None, 99, 0)
    ev = c.update(1, bbox(1050, 300), 1.0, None, 99, 1)      # START at u=.25, FINISH at u=.75
    assert ev and ev["lap_number"] == 1
    assert abs(ev["duration_sec"] - 0.5) < 1e-9
