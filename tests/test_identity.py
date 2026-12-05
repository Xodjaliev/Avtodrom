"""Track stitching + identity merging (torch-free)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from identity import (  # noqa: E402
    TrackStitcher, merge_identities, plates_similar, duration_outliers,
)


def box(x, y, w=80, h=50):
    return [x - w / 2, y - h, x + w / 2, y]  # bottom-center anchor at (x, y)


# ---- stitcher ----

def test_same_raw_id_keeps_cid():
    s = TrackStitcher()
    c1, _ = s.resolve(5, box(100, 100), 0.0)
    c2, _ = s.resolve(5, box(120, 100), 0.2)
    assert c1 == c2


def test_new_id_after_gap_inherits_cid():
    s = TrackStitcher(max_gap_sec=6)
    cid, _ = s.resolve(1, box(100, 300), 0.0)
    s.resolve(1, box(150, 300), 0.5)          # moving right at 100 px/s
    # occluded for 2 s, reappears roughly where it was heading
    new_cid, from_raw = s.resolve(9, box(360, 300), 2.5)
    assert new_cid == cid and from_raw == 1


def test_new_id_far_away_is_new_car():
    s = TrackStitcher(max_gap_sec=6, base_radius=100, radius_per_sec=20, size_factor=1.0)
    cid, _ = s.resolve(1, box(100, 300, w=40, h=30), 0.0)
    s.resolve(1, box(105, 300, w=40, h=30), 0.2)
    new_cid, from_raw = s.resolve(9, box(1500, 900, w=40, h=30), 1.0)
    assert new_cid != cid and from_raw is None


def test_alive_track_is_exclusive():
    """A canonical track seen in this very frame can't be claimed by a duplicate box."""
    s = TrackStitcher()
    cid, _ = s.resolve(1, box(100, 300), 0.0)
    s.resolve(1, box(110, 300), 1.0)
    dup_cid, from_raw = s.resolve(2, box(112, 301), 1.0)   # same frame, same spot
    assert dup_cid != cid and from_raw is None


def test_gap_too_long_is_new_car():
    s = TrackStitcher(max_gap_sec=3)
    cid, _ = s.resolve(1, box(100, 300), 0.0)
    new_cid, _ = s.resolve(2, box(110, 300), 10.0)
    assert new_cid != cid


def test_old_raw_id_reappearing_after_handoff_gets_fresh_cid():
    s = TrackStitcher()
    cid, _ = s.resolve(1, box(100, 300), 0.0)
    s.resolve(1, box(120, 300), 0.4)
    stitched, from_raw = s.resolve(7, box(200, 300), 2.0)  # 7 inherits cid
    assert stitched == cid and from_raw == 1
    s.resolve(7, box(220, 300), 2.2)
    back_cid, _ = s.resolve(1, box(900, 900), 2.2)          # old id is alive elsewhere
    assert back_cid != cid


def test_stitch_log():
    s = TrackStitcher()
    s.resolve(1, box(100, 300), 0.0)
    s.resolve(1, box(140, 300), 0.4)
    s.resolve(3, box(260, 300), 1.6)
    assert len(s.stitches) == 1
    raw, cid, from_raw, gap, dist = s.stitches[0]
    assert raw == 3 and from_raw == 1 and gap > 1.0


# ---- plate similarity ----

def test_plates_similar():
    assert plates_similar("01A123BC", "01A123BG")      # one slip
    assert plates_similar("01A123BC", "0IA123BC")      # 1<->I confusion (1 diff)
    assert plates_similar("01A123BC", "OIA123BC")      # two classic confusions (0/O, 1/I), long plate
    assert not plates_similar("01A123BC", "01A123CG")  # two arbitrary diffs
    assert not plates_similar("01A123BC", "01A123B")   # length differs
    assert not plates_similar("AB12CD", "AB12DC")      # short: only 1 slip allowed


# ---- identity merging ----

def T(cid, plate=None, conf=0.9, votes=10, number=None, first=0.0, last=10.0):
    return {"cid": cid, "plate": plate, "conf": conf, "votes": votes,
            "number": number, "first_ts": first, "last_ts": last}


def test_merge_similar_plates_sequential():
    out = merge_identities([
        T(1, "01A123BC", votes=20, first=0, last=60),
        T(2, "01A123BG", votes=2, conf=0.3, first=100, last=160),   # weak misread later
    ])
    assert out[1]["identity"] == out[2]["identity"] == "01A123BC"
    assert sorted(out[1]["members"]) == [1, 2]


def test_no_merge_when_on_camera_simultaneously():
    out = merge_identities([
        T(1, "01A123BC", votes=20, first=0, last=60),
        T(2, "01A123BG", votes=2, conf=0.3, first=30, last=90),     # overlaps 30..60
    ])
    assert out[1]["members"] == [1] and out[2]["members"] == [2]


def test_two_strong_distinct_plates_stay_separate():
    out = merge_identities([
        T(1, "01A123BC", votes=30, conf=0.9, first=0, last=60),
        T(2, "01A123BG", votes=30, conf=0.9, first=100, last=160),
    ])
    assert out[1]["identity"] == "01A123BC" and out[2]["identity"] == "01A123BG"


def test_body_number_wins_and_separates():
    out = merge_identities([
        T(1, "XX111YY", number="3", first=0, last=60),
        T(2, "XX111YY", number="3", first=100, last=160),
        T(3, "XX111YY", number="4", first=200, last=260),
    ])
    assert out[1]["identity"] == "№3" and out[2]["identity"] == "№3"
    assert out[3]["identity"] == "№4"
    assert sorted(out[1]["members"]) == [1, 2]


def test_exact_same_plate_merges_even_when_strong():
    out = merge_identities([
        T(1, "01A123BC", votes=30, first=0, last=60),
        T(2, "01A123BC", votes=30, first=100, last=160),
        T(3, "01A123BC", votes=30, first=200, last=260),
    ])
    assert sorted(out[1]["members"]) == [1, 2, 3]


def test_transitive_merge_respects_overlap():
    """A~B and B~C but A overlaps C -> A and C can't end up in one group."""
    out = merge_identities([
        T(1, "01A123BC", votes=20, first=0, last=100),
        T(2, "01A123BG", votes=2, conf=0.3, first=150, last=200),
        T(3, "01A123BG", votes=2, conf=0.3, first=50, last=120),   # overlaps 1
    ])
    assert 3 not in out[1]["members"]


def test_unknown_tracks_untouched():
    out = merge_identities([T(1, None, votes=0, conf=0.0), T(2, "01A123BC")])
    assert 1 not in out and out[2]["identity"] == "01A123BC"


# ---- outliers ----

def test_duration_outliers():
    flags = duration_outliers([60, 62, 61, 10, 200, None])
    assert flags == [False, False, False, True, True, False]
    assert duration_outliers([60, 5]) == [False, False]   # too few laps to judge
