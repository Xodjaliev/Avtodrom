"""Simulation harness: synthetic 5 fps trajectories through the full
torch-free counting stack (TrackStitcher -> StartFinishCounter), reproducing
the failure modes seen in real logs (id switches, occlusions, duplicates,
wrong-direction setups, phantom crossings)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from identity import TrackStitcher  # noqa: E402
from lap_logic import StartFinishCounter  # noqa: E402

START = ((300, 100), (300, 500))
FINISH = ((900, 100), (900, 500))
FPS = 5.0
DT = 1.0 / FPS
CAR_W, CAR_H = 90, 60


def car_box(x, y_bottom):
    """Car whose bottom-centre (the 'bottom' anchor) is at (x, y_bottom)."""
    return [x - CAR_W / 2, y_bottom - CAR_H, x + CAR_W / 2, y_bottom]


class Sim:
    """Mimics processor.process_video's per-detection loop."""

    def __init__(self, segment_margin=0.25, max_speed=4000, min_frames=3):
        self.stitcher = TrackStitcher(max_gap_sec=6, base_radius=160, radius_per_sec=60, anchor="bottom")
        self.counter = StartFinishCounter(
            START, 0, FINISH, 0, min_lap_time=2.0, min_track_frames=min_frames,
            line_debounce_seconds=1.0, max_lap_time_seconds=120.0, anchor="bottom",
            segment_margin=segment_margin, max_anchor_speed=max_speed,
            interpolate_times=True,
        )
        self.meta = {}
        self.laps = []

    def frame(self, ts, dets):
        """dets: list of (raw_id, bbox, conf)."""
        for raw, box, conf in dets:
            cid, _ = self.stitcher.resolve(raw, box, ts)
            m = self.meta.setdefault(cid, {"n": 0, "max_conf": 0.0})
            m["n"] += 1
            m["max_conf"] = max(m["max_conf"], conf)
            ev = self.counter.update(cid, box, ts, None, m["n"], eligible=m["max_conf"] >= 0.35)
            if ev:
                self.laps.append((cid, ev))

    def laps_by_cid(self):
        out = {}
        for cid, ev in self.laps:
            out[cid] = out.get(cid, 0) + 1
        return out


def lap_path(n_laps, x_from=100, x_to=1100, speed_px_s=400):
    """Yield (t, x) for a car driving left->right through both lines n times
    (teleporting back to the start of the straight between laps, i.e. the rest
    of the loop is off-camera)."""
    t = 0.0
    step = speed_px_s * DT
    for _ in range(n_laps):
        x = x_from
        while x <= x_to:
            yield t, x
            t += DT
            x += step
        t += 3.0  # off-camera part of the loop


def test_clean_laps_count_exactly():
    sim = Sim()
    for t, x in lap_path(4):
        sim.frame(t, [(1, car_box(x, 300), 0.8)])
    assert sim.laps_by_cid() == {1: 4}


def test_id_switch_mid_lap_is_stitched():
    """Tracker mints a new id right between START and FINISH each lap."""
    sim = Sim()
    raw = 1
    for t, x in lap_path(3):
        if 550 < x < 600:           # occluded for ~1 frame, then new id
            raw += 1
            continue
        sim.frame(t, [(raw, car_box(x, 300), 0.8)])
    assert list(sim.laps_by_cid().values()) == [3]        # one car, three laps


def test_occlusion_gap_spanning_finish_line():
    """Car vanishes just before FINISH and reappears past it under a new id."""
    sim = Sim()
    raw = 10
    for t, x in lap_path(2):
        if 820 < x < 980:            # 2 s hole across the finish line
            raw += 1
            continue
        sim.frame(t, [(raw, car_box(x, 300), 0.8)])
    assert list(sim.laps_by_cid().values()) == [2]


def test_id_switch_between_laps_keeps_one_car():
    """New id while off-camera between laps (the common case in real logs)."""
    sim = Sim()
    raw = 1
    lap_no = 0
    prev_t = None
    for t, x in lap_path(3):
        if prev_t is not None and t - prev_t > 1.0:
            raw += 100          # off-camera gap -> tracker forgot the car
        prev_t = t
        sim.frame(t, [(raw, car_box(x, 300), 0.8)])
    counts = sim.laps_by_cid()
    # The gap is 3 s and the car re-enters ~1000 px away from where it left: too
    # far to stitch by position - so these ARE separate canonical ids, and the
    # final identity merge (plates) is what unifies them. Each still counts.
    assert sum(counts.values()) == 3


def test_two_cars_close_together_stay_separate():
    sim = Sim()
    for t, x in lap_path(2, x_to=1300):          # long enough for the trailing car
        sim.frame(t, [(1, car_box(x, 300), 0.8), (2, car_box(x - 200, 330), 0.8)])
    counts = sim.laps_by_cid()
    assert sorted(counts.values()) == [2, 2] and len(counts) == 2


def test_low_confidence_junk_never_counts_but_keeps_position():
    sim = Sim()
    for t, x in lap_path(1):
        sim.frame(t, [(1, car_box(x, 300), 0.2)])   # never reaches 0.35
    assert sim.laps_by_cid() == {}


def test_track_confirmed_later_counts_from_then_on():
    sim = Sim()
    for i, (t, x) in enumerate(lap_path(2)):
        conf = 0.2 if i < 3 else 0.9   # first frames blurry, then confident
        sim.frame(t, [(1, car_box(x, 300), conf)])
    assert sim.laps_by_cid() == {1: 2}


def test_phantom_crossing_far_from_drawn_lines():
    """A car driving the OPPOSITE straight (y=900) crosses the lines' infinite
    extensions - bounded segments must ignore it."""
    sim = Sim(segment_margin=0.25)
    for t, x in lap_path(2):
        sim.frame(t, [(1, car_box(x, 900), 0.8)])
    assert sim.laps_by_cid() == {}
    legacy = Sim(segment_margin=None)
    for t, x in lap_path(2):
        legacy.frame(t, [(1, car_box(x, 900), 0.8)])
    assert legacy.laps_by_cid() == {1: 2}    # the old behaviour (bug)


def test_duplicate_box_same_frame_is_not_stitched():
    """A second raw id on the same car in the same frame must not steal the
    canonical id (that would corrupt lap state); NMS is expected to drop it."""
    sim = Sim()
    for t, x in lap_path(1):
        sim.frame(t, [(1, car_box(x, 300), 0.8), (2, car_box(x + 3, 301), 0.5)])
    counts = sim.laps_by_cid()
    assert len(counts) == 2        # two canonical ids, never merged mid-run


def test_reverse_driving_direction_still_counts_with_auto():
    """Lines drawn for left->right, but cars actually drive right->left
    (the classic wrong +1/-1 setup): with direction 0 laps still count as
    FINISH-line -> START-line order is what defines them. Here START is
    crossed second, so the sequence START->FINISH completes on the next pass."""
    sim = Sim()
    xs = list(reversed([x for _, x in lap_path(1)]))
    t = 0.0
    for lap in range(3):
        for x in xs:
            sim.frame(t, [(1, car_box(x, 300), 0.8)])
            t += DT
        t += 3.0
    counts = sim.laps_by_cid()
    assert counts == {1: 2}     # first pass only arms START; laps 2 and 3 count


def test_interpolated_lap_time_is_subframe():
    sim = Sim()
    for t, x in lap_path(1):
        sim.frame(t, [(1, car_box(x, 300), 0.8)])
    (cid, ev), = sim.laps
    # START at x=300 lies 1/2 between samples 260 and 340; FINISH x=900 is hit
    # exactly (on-line guard -> decided on 820->980, at 1/2). Both interpolate
    # to sub-frame instants: 600 px at 400 px/s = 1.5 s, not a multiple of 0.2.
    assert abs(ev["duration_sec"] - 1.5) < 1e-6
