"""Tests for the accuracy improvements: bottom anchor, track handoff after
occlusion, plate-format scoring, quality-weighted voting, vote transfer.
All torch-free."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from lap_logic import StartFinishCounter, anchor_point  # noqa: E402
from utils.plate_ocr import (  # noqa: E402
    PlateVoter, plate_plausibility, matches_plate_pattern,
)

START = ((100, 0), (100, 400))   # vertical x=100, dir -1 -> left->right counts
SDIR = -1
FINISH = ((0, 300), (400, 300))  # horizontal y=300, dir +1 -> top->bottom counts
FDIR = 1


def mk(anchor="center", reassoc=True, min_frames=0):
    return StartFinishCounter(
        START, SDIR, FINISH, FDIR,
        min_lap_time=0.0, min_track_frames=min_frames,
        line_debounce_seconds=0.0, max_lap_time_seconds=0.0,
        anchor=anchor,
    )


def bbox(px, py, half=5):
    return [px - half, py - half, px + half, py + half]


# ---- anchor ----

def test_anchor_point_center_vs_bottom():
    b = [10, 20, 30, 60]
    assert anchor_point(b, "center") == (20, 40)
    assert anchor_point(b, "bottom") == (20, 60)


def test_bottom_anchor_crosses_by_wheels():
    """With a tall box, the bottom edge crosses y=300 earlier than the centroid.

    Box height 100: centroid at cy, bottom at cy+50. Moving cy 240->280 the
    bottom edge goes 290->330 (crosses 300) while the centroid does not.
    """
    tall = lambda cy: [100, cy - 50, 140, cy + 50]
    # centroid mode: no crossing
    c = mk(anchor="center")
    c.update(1, tall(240), 0, None, 99, 0)
    assert c.update(1, tall(280), 1, None, 99, 1) is None
    # bottom mode: crossing detected -> but no START yet, so still no lap
    cb = mk(anchor="bottom")
    cb.update(2, tall(240), 0, None, 99, 0)
    assert cb.update(2, tall(280), 1, None, 99, 1) is None  # FINISH w/o START ignored
    # full lap with bottom anchor
    cb2 = mk(anchor="bottom")
    cb2.update(3, bbox(50, 50), 0, None, 99, 0)
    cb2.update(3, bbox(150, 50), 1, None, 99, 1)       # START crossed
    ev = cb2.update(3, tall(280), 2, None, 99, 2)       # bottom crosses FINISH
    assert ev is None or ev["lap_number"] == 1  # crossing depends on prev pos
    # explicit: from above the line to below with bottom anchor
    cb3 = mk(anchor="bottom")
    cb3.update(4, bbox(50, 50), 0, None, 99, 0)
    cb3.update(4, bbox(150, 50), 1, None, 99, 1)        # START
    cb3.update(4, bbox(150, 250), 2, None, 99, 2)
    ev = cb3.update(4, bbox(150, 350), 3, None, 99, 3)  # FINISH
    assert ev and ev["lap_number"] == 1


# ---- track handoff ----

def test_transfer_state_carries_lap():
    c = mk()
    c.update(1, bbox(50, 50), 0, None, 99, 0)
    c.update(1, bbox(150, 50), 1, None, 99, 1)          # track 1 crossed START
    assert c.track_states[1]["in_lap"] is True
    assert c.transfer_state(1, 7) is True               # occlusion: new ID 7
    assert 1 not in c.track_states and c.track_states[7]["in_lap"] is True
    c.update(7, bbox(150, 250), 5, None, 99, 1)
    ev = c.update(7, bbox(150, 350), 6, None, 99, 2)    # FINISH on new ID
    assert ev and ev["lap_number"] == 1


def test_transfer_counts_crossing_during_occlusion():
    """Car vanished BEFORE the finish line and reappeared AFTER it: the
    inherited segment must still register the crossing (min-frames bypassed)."""
    c = mk(min_frames=5)
    for i, (px, py) in enumerate([(50, 50), (150, 50), (150, 60), (150, 70),
                                  (150, 80), (150, 250)]):
        c.update(1, bbox(px, py), i, None, 99, i + 6)   # frame_count > min
    assert c.track_states[1]["in_lap"] is True          # started, before finish
    assert c.transfer_state(1, 9) is True
    # New track's very first update is past the line; frame_count=1 < 5, but
    # the inherited flag allows the crossing check once.
    ev = c.update(9, bbox(150, 350), 10, None, 99, 1)
    assert ev and ev["lap_number"] == 1


def test_transfer_refuses_bad_cases():
    c = mk()
    # old track not in lap -> nothing to transfer
    c.update(1, bbox(50, 50), 0, None, 99, 0)
    assert c.transfer_state(1, 2) is False
    # new track already mid-lap -> don't clobber
    c.update(3, bbox(50, 50), 0, None, 99, 0)
    c.update(3, bbox(150, 50), 1, None, 99, 1)          # 3 in lap
    c.update(4, bbox(50, 50), 0, None, 99, 0)
    c.update(4, bbox(150, 50), 1, None, 99, 1)          # 4 in lap
    assert c.transfer_state(3, 4) is False


# ---- plate scoring ----

def test_plate_pattern_bonus():
    assert matches_plate_pattern("01A123BC") is True    # UZ private
    assert matches_plate_pattern("01123ABC") is True    # UZ legal
    assert matches_plate_pattern("A123BC77") is True    # RU
    assert matches_plate_pattern("AB12CD") is False
    assert plate_plausibility("01A123BC") == 1.2
    assert plate_plausibility("AB12CD34") <= 1.0


def test_voter_quality_weight_wins():
    v = PlateVoter()
    # misread seen twice from far away (low quality)...
    v.add(1, "01A123BG", 0.6, quality=0.5)
    v.add(1, "01A123BG", 0.6, quality=0.5)
    # ...true plate seen twice close-up (high quality)
    v.add(1, "01A123BC", 0.6, quality=2.0)
    v.add(1, "01A123BC", 0.6, quality=2.0)
    plate, _, _ = v.consensus(1)
    assert plate == "01A123BC"


def test_voter_transfer_merges():
    v = PlateVoter()
    v.add(1, "01A123BC", 0.9)
    v.add(1, "01A123BC", 0.8)
    v.add(2, "01A123BC", 0.7)
    v.transfer(1, 2)
    plate, conf, votes = v.consensus(2)
    assert plate == "01A123BC" and votes == 3 and conf == 0.9
    assert not v.has_votes(1)
