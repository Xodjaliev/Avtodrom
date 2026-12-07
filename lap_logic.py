"""
Lap-counting logic, deliberately free of heavy deps (no cv2 / numpy / torch).

Keeping this here means the geometry and the START/FINISH state machine can be
unit-tested fast on any machine (the previous home, processor.py, imports
ultralytics/torch which is too heavy to import in CI / on small machines).

processor.py re-exports these names, so existing imports keep working.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ============ Geometry ============

def centroid(bbox: List[float]) -> Tuple[float, float]:
    """Centroid of a bounding box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def anchor_point(bbox: List[float], anchor: str = "center") -> Tuple[float, float]:
    """
    Reference point of a box used for line crossing.

    "bottom" = bottom-center (where the wheels touch the road). Control lines
    are drawn on the asphalt, so for angled CCTV views the bottom edge crosses
    the painted line where the car actually does - noticeably more accurate
    than the box centroid, which "crosses" too early/late depending on height.
    """
    if anchor == "bottom":
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, y2)
    return centroid(bbox)


def iou(box1: List[float], box2: List[float]) -> float:
    """Intersection over Union of two [x1,y1,x2,y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def line_side(point: Tuple[float, float], a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """Signed side of line a->b for a point (>0 one side, <0 other, 0 on line)."""
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def line_crossed(
    prev_centroid: Optional[Tuple[float, float]],
    cur_centroid: Tuple[float, float],
    line: Tuple[Tuple[int, int], Tuple[int, int]],
    direction: int = 1,
    segment_margin: Optional[float] = None,
) -> bool:
    """
    True if moving prev->cur crosses the line in the requested direction
    (sign change of the line equation; catches single-frame jumps).

    direction: +1 / -1 = only that side-to-side sense counts; 0 = either way.
    segment_margin: None = the INFINITE line (legacy). A number = only the
      drawn SEGMENT counts, extended by that fraction of its length past each
      endpoint (0.25 = 25% slack for an imprecisely drawn line). On a closed
      loop the extension of a line drawn across one straight also cuts the
      opposite straight, so bounding it prevents phantom crossings there.
    """
    return crossing_param(prev_centroid, cur_centroid, line, direction, segment_margin) is not None


def crossing_params(
    prev_centroid: Optional[Tuple[float, float]],
    cur_centroid: Tuple[float, float],
    line: Tuple[Tuple[int, int], Tuple[int, int]],
    direction: int = 1,
    segment_margin: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """
    (u, t) for the crossing of the movement prev->cur with the line, or None.
      u: where ALONG THE MOVEMENT the line was crossed (0 = prev, 1 = cur) -
         orders several crossings on one segment and interpolates their time;
      t: where along the line (0 = endpoint a, 1 = endpoint b; outside [0, 1]
         = on the line's extension).
    None if there is no crossing in the requested direction, or - when
    segment_margin is given - the crossing lies beyond the allowed segment.
    """
    if prev_centroid is None:
        return None
    a, b = line
    sp = line_side(prev_centroid, a, b)
    sc = line_side(cur_centroid, a, b)
    if sp * sc >= 0:
        return None
    if direction > 0 and not (sp < 0 and sc > 0):
        return None
    if direction < 0 and not (sp > 0 and sc < 0):
        return None
    # sp/(sp-sc) is where the sign flips along prev->cur.
    u = sp / (sp - sc)
    ix = prev_centroid[0] + u * (cur_centroid[0] - prev_centroid[0])
    iy = prev_centroid[1] + u * (cur_centroid[1] - prev_centroid[1])
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    t = ((ix - a[0]) * dx + (iy - a[1]) * dy) / length_sq if length_sq > 0 else 0.0
    if segment_margin is not None and not (-segment_margin <= t <= 1.0 + segment_margin):
        return None
    return u, t


def crossing_param(
    prev_centroid: Optional[Tuple[float, float]],
    cur_centroid: Tuple[float, float],
    line: Tuple[Tuple[int, int], Tuple[int, int]],
    direction: int = 1,
    segment_margin: Optional[float] = None,
) -> Optional[float]:
    """Position along the line (t) of the crossing, or None. See crossing_params."""
    r = crossing_params(prev_centroid, cur_centroid, line, direction, segment_margin)
    return None if r is None else r[1]


# ============ Time formatting ============

def format_timestamp_hms(seconds: float) -> str:
    """Seconds -> HH:MM:SS.mmm (video offset)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def format_clock(dt: Optional[datetime]) -> Optional[str]:
    """datetime -> HH:MM:SS, or None."""
    return dt.strftime("%H:%M:%S") if dt else None


def format_duration(seconds: Optional[float]) -> str:
    """Lap duration seconds -> M:SS.mmm (or '—')."""
    if seconds is None or seconds < 0:
        return "—"
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m}:{s:06.3f}"


def _label(clock_dt: Optional[datetime], ts_sec: float) -> str:
    """Real clock if known, else the video offset - for log lines."""
    return format_clock(clock_dt) or format_timestamp_hms(ts_sec)


# ============ Single-line counter (legacy / fallback) ============

class LapCounter:
    """Counts one lap per crossing of a single control line (geometric)."""

    def __init__(self, line, direction, min_lap_time, min_track_frames=5, anchor="center"):
        self.line = line
        self.direction = direction
        self.min_lap_time = min_lap_time
        self.min_track_frames = min_track_frames
        self.anchor = anchor
        self.track_states: Dict[int, Dict[str, Any]] = {}

    def update(self, track_id, bbox, timestamp_sec, frame_count) -> Optional[Dict[str, Any]]:
        c = anchor_point(bbox, self.anchor)
        st = self.track_states.get(track_id)
        if st is None:
            self.track_states[track_id] = {'prev_centroid': c, 'last_lap_time': None, 'laps': 0}
            return None
        if line_side(c, *self.line) == 0:
            return None  # exactly on the line: undecidable, keep prev (see StartFinishCounter)
        prev = st['prev_centroid']
        st['prev_centroid'] = c
        if frame_count < self.min_track_frames:
            return None
        if not line_crossed(prev, c, self.line, self.direction):
            return None
        last = st['last_lap_time']
        if last is not None and (timestamp_sec - last) < self.min_lap_time:
            return None
        st['laps'] += 1
        st['last_lap_time'] = timestamp_sec
        return {'track_id': track_id, 'lap_number': st['laps'], 'timestamp_sec': timestamp_sec}


# ============ Two-line START/FINISH counter ============

class CarState(IntEnum):
    WAITING_START = 0
    WAITING_FINISH = 1


class StartFinishCounter:
    """
    Strict START -> FINISH lap counter, with independent per-car state.

    A lap is counted ONLY for START then FINISH. FINISH->START, START->START and
    FINISH->FINISH never produce a lap. Protections:
      - per-line debounce (ignore re-crossing the same line within N seconds),
      - min gap between laps,
      - max-lap-time timeout (reset a car stuck WAITING_FINISH; logged),
      - sweep_timeouts() to reset cars that vanished mid-lap.
    """

    def __init__(
        self,
        start_line,
        start_direction,
        finish_line,
        finish_direction,
        min_lap_time: float = 0.0,
        min_track_frames: int = 5,
        line_debounce_seconds: float = 3.0,
        max_lap_time_seconds: float = 1800.0,
        logger: Optional[logging.Logger] = None,
        anchor: str = "center",
        segment_margin: Optional[float] = None,
        max_anchor_speed: Optional[float] = None,
        near_end_frac: float = 0.1,
        interpolate_times: bool = False,
    ):
        """
        segment_margin: None = crossings anywhere on the infinite line (legacy);
          a fraction = only the drawn segment (+ that slack past each end).
        max_anchor_speed: px/s; a movement faster than this between two
          updates is a tracker id swap (the "previous" point belonged to another
          car), so it is ignored instead of producing a phantom crossing. None
          disables the guard.
        near_end_frac: crossings within this fraction of either endpoint are
          reported with near_end=True (a hint the line may be drawn too short).
        interpolate_times: time-stamp a crossing where it happened BETWEEN the
          two sampled frames (linear along the movement) instead of at the
          current frame - sub-frame lap timing at 4-5 fps sampling.
        Directions: +1 / -1 as before, 0 = either way ("auto").
        """
        self.start_line = start_line
        self.start_direction = start_direction
        self.finish_line = finish_line
        self.finish_direction = finish_direction
        self.min_lap_time = min_lap_time
        self.min_track_frames = min_track_frames
        self.line_debounce = line_debounce_seconds
        self.max_lap_time = max_lap_time_seconds
        self.log = logger or logging.getLogger(__name__)
        self.anchor = anchor
        self.segment_margin = segment_margin
        self.max_anchor_speed = max_anchor_speed
        self.near_end_frac = near_end_frac
        self.interpolate_times = interpolate_times
        self.track_states: Dict[int, Dict[str, Any]] = {}
        # Self-check without ground truth: crossings that never became part of
        # a lap. Many of them mean laps are being lost (track breaks between
        # the lines, a line hidden behind an obstacle...).
        #   unpaired_start:  START whose FINISH never came (timeout, a second
        #                    START first); open laps at the end: see open_laps()
        #   unpaired_finish: FINISH (in the lap direction) with no START before
        self.unpaired_start = 0
        self.unpaired_finish = 0
        # The crossings themselves, for joining them after the run by car
        # identity (identity.pair_by_identity): a car leaves the camera between
        # START and FINISH, so the two often land on different tracks.
        #   loose_starts:   a START whose lap was reset (timeout) - its FINISH
        #                   never came on the same track; open laps at the end
        #                   are added by take_open_starts()
        #   loose_finishes: a FINISH with no START on the same track
        # `segment` (set by the caller) stamps each one with the piece of the
        # assembled video it is in: crossings are never joined across a gap.
        self.loose_starts: List[Dict[str, Any]] = []
        self.loose_finishes: List[Dict[str, Any]] = []
        self.loose_track_ids: set = set()
        self.segment = 0

    def _loose_start(self, st: Dict[str, Any]) -> None:
        if st.get('start_sec') is None:
            return
        self.loose_starts.append({
            'track_id': st['track_id'], 'start_sec': st['start_sec'],
            'start_clock': st.get('start_clock'), 'start_frame': st.get('start_frame'),
            'near_end': bool(st.get('start_near_end')), 'segment': self.segment,
        })
        self.loose_track_ids.add(st['track_id'])

    def take_open_starts(self) -> int:
        """Move laps still open (START, no FINISH yet) to loose_starts; return how many."""
        n = 0
        for st in self.track_states.values():
            if st.get('in_lap'):
                self._loose_start(st)
                n += 1
        return n

    def open_laps(self) -> int:
        """Cars currently WAITING_FINISH (crossed START, no FINISH yet)."""
        return sum(1 for st in self.track_states.values() if st.get('in_lap'))

    def transfer_state(self, old_id: int, new_id: int) -> bool:
        """
        Hand a lost track's lap state over to its re-detected successor.

        ByteTrack re-mints IDs after occlusions (trees, glare, another car in
        front). Without a handoff, a car that crossed START and then briefly
        vanished loses its lap. The caller (processor) decides WHICH new track
        matches which lost one (by distance/time); this method just moves the
        state. The previous position is kept, so if the car crossed a line
        while untracked, the next update's segment still detects it. Returns
        False when there is nothing worth transferring.
        """
        st = self.track_states.get(old_id)
        if not st or not st.get('in_lap'):
            return False
        cur = self.track_states.get(new_id)
        if cur and cur.get('in_lap'):
            return False  # successor is already mid-lap; don't clobber it
        st = dict(st)
        st['track_id'] = new_id
        st['inherited'] = True  # one-shot bypass of the min-frames gate
        self.track_states[new_id] = st
        self.track_states.pop(old_id, None)
        return True

    def _new_state(self, track_id: int, c) -> Dict[str, Any]:
        return {
            'track_id': track_id,
            'plate': None,
            'state': CarState.WAITING_START,
            'in_lap': False,
            'prev': c,
            'prev_ts': None,
            'start_sec': None,
            'start_clock': None,
            'start_frame': None,
            'start_near_end': False,
            'laps': 0,
            'last_finish_sec': None,
            'last_start_cross': None,
            'last_finish_cross': None,
        }

    def _reset_lap(self, st: Dict[str, Any]) -> None:
        st['in_lap'] = False
        st['state'] = CarState.WAITING_START
        st['start_sec'] = None
        st['start_clock'] = None
        st['start_frame'] = None
        st['start_near_end'] = False

    def _near_end(self, t: Optional[float]) -> bool:
        return t is not None and not (self.near_end_frac <= t <= 1.0 - self.near_end_frac)

    def sweep_timeouts(self, current_ts: float) -> List[int]:
        """Reset cars that crossed START but never FINISH within max_lap_time.

        Call periodically so vanished/lost tracks don't stay stuck. Returns the
        list of track_ids that were reset.
        """
        reset = []
        if not self.max_lap_time or self.max_lap_time <= 0:
            return reset  # timeout disabled
        for tid, st in self.track_states.items():
            if st['in_lap'] and st['start_sec'] is not None \
                    and (current_ts - st['start_sec']) > self.max_lap_time:
                self.log.warning(
                    "Track %s lap RESET by timeout (>%.0fs WAITING_FINISH, no FINISH)",
                    tid, self.max_lap_time,
                )
                self._loose_start(st)
                self._reset_lap(st)
                self.unpaired_start += 1
                reset.append(tid)
        return reset

    def update(
        self,
        track_id: int,
        bbox: List[float],
        timestamp_sec: float,
        clock_dt: Optional[datetime] = None,
        frame_count: int = 999,
        frame_idx: Optional[int] = None,
        eligible: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Process one detection; return a lap event dict on a completed lap.

        eligible=False records the position (continuity) but never counts a
        crossing - used for tracks that have not yet been detected confidently.
        """
        c = anchor_point(bbox, self.anchor)
        st = self.track_states.get(track_id)
        if st is None:
            self.track_states[track_id] = self._new_state(track_id, c)
            self.track_states[track_id]['prev_ts'] = timestamp_sec
            return None

        # A point EXACTLY on a line has no side: the sign test can decide
        # nothing now and, had we advanced `prev` onto the line, nothing next
        # frame either (the crossing would be lost). Keep the last off-line
        # point and decide on the next move.
        if line_side(c, *self.start_line) == 0 or line_side(c, *self.finish_line) == 0:
            return None

        prev = st['prev']
        prev_ts = st.get('prev_ts')
        st['prev'] = c
        st['prev_ts'] = timestamp_sec
        # An inherited state gets one crossing check immediately: the segment
        # from where the old track vanished to here may span a line.
        inherited = st.pop('inherited', False)
        if not eligible:
            return None
        if frame_count < self.min_track_frames and not inherited:
            return None

        # Teleport guard: an impossibly fast move means the tracker swapped ids
        # and `prev` belonged to another car. Skip the crossing test this once.
        if self.max_anchor_speed and prev is not None and prev_ts is not None:
            dt = timestamp_sec - prev_ts
            if dt > 0:
                speed = ((c[0] - prev[0]) ** 2 + (c[1] - prev[1]) ** 2) ** 0.5 / dt
                if speed > self.max_anchor_speed:
                    self.log.debug(
                        "Track %s moved %.0f px/s (> %.0f) - id swap suspected, crossing ignored",
                        track_id, speed, self.max_anchor_speed,
                    )
                    return None

        # Timeout: started but not finished in time -> reset before this frame.
        if self.max_lap_time and self.max_lap_time > 0 \
                and st['in_lap'] and st['start_sec'] is not None \
                and (timestamp_sec - st['start_sec']) > self.max_lap_time:
            self.log.warning(
                "Track %s lap RESET by timeout (>%.0fs after START, no FINISH)",
                track_id, self.max_lap_time,
            )
            self._loose_start(st)
            self._reset_lap(st)
            self.unpaired_start += 1

        events = []
        r = crossing_params(prev, c, self.start_line, self.start_direction, self.segment_margin)
        if r is not None:
            events.append((r[0], 'start', r[1]))
        r = crossing_params(prev, c, self.finish_line, self.finish_direction, self.segment_margin)
        if r is not None:
            events.append((r[0], 'finish', r[1]))
        if not events:
            return None
        # One movement can cross BOTH lines (a long stitched gap, or lines that
        # sit close together): handle them in the order they were crossed.
        events.sort(key=lambda e: e[0])

        def _when(u: float):
            """Crossing time (and clock) - interpolated between frames if enabled."""
            if self.interpolate_times and prev_ts is not None and timestamp_sec > prev_ts:
                ts = prev_ts + u * (timestamp_sec - prev_ts)
                ck = clock_dt - timedelta(seconds=timestamp_sec - ts) if clock_dt else clock_dt
                return ts, ck
            return timestamp_sec, clock_dt

        result = None
        for u, kind, t in events:
            ts_x, clock_x = _when(u)
            if kind == 'start':
                if st['last_start_cross'] is not None \
                        and (ts_x - st['last_start_cross']) < self.line_debounce:
                    continue
                st['last_start_cross'] = ts_x
                if not st['in_lap']:
                    st['in_lap'] = True
                    st['state'] = CarState.WAITING_FINISH
                    st['start_sec'] = ts_x
                    st['start_clock'] = clock_x
                    st['start_frame'] = frame_idx
                    st['start_near_end'] = self._near_end(t)
                    self.log.info("Track %s crossed START at %s", track_id, _label(clock_x, ts_x))
                else:
                    # START again (past the debounce) before any FINISH: the
                    # FINISH of the previous pass was most likely missed.
                    self.unpaired_start += 1
                    self.log.debug("Track %s re-crossed START while WAITING_FINISH - ignored", track_id)
                continue

            # FINISH
            if st['last_finish_cross'] is not None \
                    and (ts_x - st['last_finish_cross']) < self.line_debounce:
                continue
            st['last_finish_cross'] = ts_x
            if not st['in_lap']:
                self.unpaired_finish += 1
                self.log.info("Track %s crossed FINISH without START - not counted", track_id)
                self.loose_finishes.append({
                    'track_id': track_id, 'finish_sec': ts_x, 'finish_clock': clock_x,
                    'finish_frame': frame_idx, 'near_end': self._near_end(t),
                    'segment': self.segment,
                })
                self.loose_track_ids.add(track_id)
                continue
            last = st['last_finish_sec']
            if last is not None and (ts_x - last) < self.min_lap_time:
                self.log.debug("Track %s FINISH too soon after previous lap - ignored", track_id)
                continue
            st['laps'] += 1
            st['last_finish_sec'] = ts_x
            start_sec = st['start_sec']
            start_clock = st['start_clock']
            start_frame = st['start_frame']
            near_end = st.get('start_near_end', False) or self._near_end(t)
            duration = (ts_x - start_sec) if start_sec is not None else None
            self.log.info("Track %s crossed FINISH at %s", track_id, _label(clock_x, ts_x))
            self.log.info("Lap counted: %s  Duration: %s", st['laps'], format_duration(duration))
            self._reset_lap(st)
            result = {
                'track_id': track_id,
                'lap_number': st['laps'],
                'start_sec': start_sec,
                'finish_sec': ts_x,
                'start_clock': start_clock,
                'finish_clock': clock_x,
                'start_frame': start_frame,
                'finish_frame': frame_idx,
                'duration_sec': duration,
                'near_end': near_end,
            }
        return result
