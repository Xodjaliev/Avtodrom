"""
Car identity across tracker ID switches - torch-free, unit-testable.

Two problems this solves (both observed in real runs: 425 raw tracker ids in a
12-minute clip, 8 laps attributed to 8 different "cars"):

1. TrackStitcher - the tracker mints a NEW id after an occlusion, a missed
   detection or a class flip. Laps of one physical car end up spread over many
   ids, and a lap that spans the switch is lost. The stitcher maps raw ids to
   CANONICAL ids: a brand-new raw id that appears close to where a recently
   lost canonical track was heading inherits that canonical id. Everything
   downstream (lap state machine, plate votes, DB rows) is keyed by the
   canonical id, so continuity is automatic - no state transfer needed.

2. merge_identities - after the run, tracks that could still not be stitched
   are merged by IDENTITY (plate / body number) with a hard guard: two tracks
   that were on camera AT THE SAME TIME are two cars, never one.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from lap_logic import anchor_point

# OCR confusions that should not split one plate into two "cars".
_CONFUSABLE = {
    frozenset("0O"), frozenset("0D"), frozenset("1I"), frozenset("1L"), frozenset("8B"),
    frozenset("5S"), frozenset("2Z"), frozenset("6G"), frozenset("4A"), frozenset("7T"),
}


# --------------------------------------------------------------------------- #
# Track stitching (canonical ids)
# --------------------------------------------------------------------------- #

class TrackStitcher:
    """Map raw tracker ids to canonical car ids across id switches.

    resolve(raw_id, bbox, ts) is called for every detection, in frame order.
    A raw id seen before keeps its canonical id. A NEW raw id is matched against
    canonical tracks that went silent within `max_gap_sec`: the new position
    must lie within an allowed radius of the old track's motion-extrapolated
    position. The radius grows with the gap and with the car's on-screen size,
    so a big nearby car may jump further than a tiny distant one.

    Guards:
      - temporal exclusivity: a canonical track observed in the current frame
        (gap == 0) is alive and can never be claimed by another raw id;
      - one raw id per canonical id at a time: if the OLD raw id re-appears
        after its canonical id was handed to a new raw id, the old raw id gets
        a fresh canonical id instead of creating a two-headed car.
    """

    def __init__(
        self,
        max_gap_sec: float = 6.0,
        base_radius: float = 160.0,
        radius_per_sec: float = 60.0,
        size_factor: float = 1.5,
        anchor: str = "bottom",
        velocity_window_sec: float = 1.5,
    ):
        self.max_gap = max_gap_sec
        self.base_radius = base_radius
        self.radius_per_sec = radius_per_sec
        self.size_factor = size_factor
        self.anchor = anchor
        self.vel_window = velocity_window_sec
        self._raw_to_cid: Dict[int, int] = {}
        # cid -> {pos, ts, bbox, vel, raw, prev_pos, prev_ts}
        self._tracks: Dict[int, Dict[str, Any]] = {}
        self._next_cid = 1
        self.stitches: List[Tuple[int, int, int, float, float]] = []  # (raw, cid, from_raw, gap, dist)

    # -- public API --------------------------------------------------------- #

    def resolve(self, raw_id: int, bbox: List[float], ts: float) -> Tuple[int, Optional[int]]:
        """Return (canonical_id, stitched_from_raw_id | None) and record the observation."""
        pos = anchor_point(bbox, self.anchor)
        cid = self._raw_to_cid.get(raw_id)
        stitched_from = None

        if cid is not None:
            tr = self._tracks[cid]
            if tr["raw"] != raw_id and tr["ts"] >= ts:
                # Our canonical id was handed to a newer raw id that is alive
                # right now: this old raw id is a different car after all.
                cid = self._new_cid(raw_id)
        else:
            cand = self._find_candidate(pos, bbox, ts)
            if cand is not None:
                cid, gap, dist = cand
                stitched_from = self._tracks[cid]["raw"]
                self.stitches.append((raw_id, cid, stitched_from, gap, dist))
                self._raw_to_cid[raw_id] = cid
            else:
                cid = self._new_cid(raw_id)

        self._observe(cid, raw_id, pos, bbox, ts)
        return cid, stitched_from

    def resolve_frame(
        self, items: List[Tuple[int, List[float]]], ts: float,
    ) -> List[Tuple[int, Optional[int]]]:
        """resolve() for ALL detections of one frame; results in input order.

        Raw ids the stitcher already knows go first, so every car that is
        visible in this frame is marked alive before any NEW raw id looks for
        a lost track to inherit. Resolving in detector order (sorted by
        confidence) let a car that just appeared steal the identity and lap
        state of a neighbour whose detection merely came later in the list.
        """
        def rank(i: int) -> Tuple[int, int]:
            raw_id = items[i][0]
            cid = self._raw_to_cid.get(raw_id)
            if cid is None:
                return (2, i)            # new raw id: may inherit, so last
            tr = self._tracks.get(cid)
            if tr is not None and tr["raw"] == raw_id:
                return (0, i)            # current holder of its canonical id
            return (1, i)                # lost its id to a successor earlier

        order = sorted(range(len(items)), key=rank)
        out: List[Optional[Tuple[int, Optional[int]]]] = [None] * len(items)
        for i in order:
            raw_id, bbox = items[i]
            out[i] = self.resolve(raw_id, bbox, ts)
        return out  # type: ignore[return-value]

    def canonical(self, raw_id: int) -> Optional[int]:
        return self._raw_to_cid.get(raw_id)

    def forget_all(self) -> None:
        """Drop every known track (video discontinuity: nothing may be stitched
        across missing footage). Canonical ids keep increasing, so ids issued
        before the cut are never reused."""
        self._raw_to_cid.clear()
        self._tracks.clear()

    def last_seen(self, cid: int) -> Optional[float]:
        tr = self._tracks.get(cid)
        return tr["ts"] if tr else None

    def is_alive(self, cid: int, ts: float, within_sec: float = 0.0) -> bool:
        tr = self._tracks.get(cid)
        return bool(tr) and (ts - tr["ts"]) <= within_sec

    # -- internals ---------------------------------------------------------- #

    def _new_cid(self, raw_id: int) -> int:
        cid = self._next_cid
        self._next_cid += 1
        self._raw_to_cid[raw_id] = cid
        return cid

    def _observe(self, cid: int, raw_id: int, pos, bbox, ts: float) -> None:
        tr = self._tracks.get(cid)
        if tr is None:
            self._tracks[cid] = {
                "pos": pos, "ts": ts, "bbox": list(bbox), "vel": (0.0, 0.0),
                "raw": raw_id, "prev_pos": pos, "prev_ts": ts,
            }
            return
        dt = ts - tr["ts"]
        if 0 < dt <= self.vel_window:
            tr["vel"] = ((pos[0] - tr["pos"][0]) / dt, (pos[1] - tr["pos"][1]) / dt)
        elif dt > self.vel_window:
            tr["vel"] = (0.0, 0.0)  # too old to extrapolate from
        tr["prev_pos"], tr["prev_ts"] = tr["pos"], tr["ts"]
        tr["pos"], tr["ts"], tr["bbox"], tr["raw"] = pos, ts, list(bbox), raw_id

    def _allowed_radius(self, bbox, gap: float) -> float:
        w = abs(bbox[2] - bbox[0]); h = abs(bbox[3] - bbox[1])
        size = self.size_factor * math.hypot(w, h)
        return max(self.base_radius, size) + self.radius_per_sec * gap

    def _find_candidate(self, pos, bbox, ts: float) -> Optional[Tuple[int, float, float]]:
        best = None
        for cid, tr in self._tracks.items():
            gap = ts - tr["ts"]
            if not (0 < gap <= self.max_gap):
                continue  # gap == 0 -> alive in this very frame: exclusive
            # Motion-extrapolated position; cap the extrapolation so a noisy
            # last velocity cannot fling the prediction across the frame.
            vx, vy = tr["vel"]
            reach = min(gap, self.vel_window)
            px, py = tr["pos"][0] + vx * reach, tr["pos"][1] + vy * reach
            d_pred = math.hypot(pos[0] - px, pos[1] - py)
            d_last = math.hypot(pos[0] - tr["pos"][0], pos[1] - tr["pos"][1])
            d = min(d_pred, d_last)
            allowed = self._allowed_radius(tr["bbox"], gap)
            if d <= allowed:
                score = d / allowed
                if best is None or score < best[0]:
                    best = (score, cid, gap, d)
        if best is None:
            return None
        return best[1], best[2], best[3]


# --------------------------------------------------------------------------- #
# Identity merging after the run
# --------------------------------------------------------------------------- #

def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return len(a or b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def plates_similar(a: str, b: str) -> bool:
    """One OCR slip apart, or two slips that are both classic confusions."""
    if not a or not b or a == b:
        return a == b
    if len(a) != len(b):
        return False
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    if len(diffs) == 1:
        return True
    if len(diffs) == 2 and len(a) >= 7:
        return all(frozenset((x, y)) in _CONFUSABLE for x, y in diffs)
    return _levenshtein(a, b) <= 1


def _overlap(a: Dict[str, Any], b: Dict[str, Any], tol: float) -> bool:
    """True if the two tracks were on camera at the same time (beyond `tol`)."""
    return (min(a["last_ts"], b["last_ts"]) - max(a["first_ts"], b["first_ts"])) > tol


def merge_identities(
    tracks: List[Dict[str, Any]],
    strong_votes: int = 8,
    strong_conf: float = 0.7,
    overlap_tolerance_sec: float = 1.0,
) -> Dict[Any, Dict[str, Any]]:
    """Group tracks that are one physical car; return cid -> canonical identity.

    tracks: [{cid, plate|None, conf, votes, number|None, first_ts, last_ts}]
      - number: body number of a school car ("3"); wins over the plate.
    Rules:
      - school cars merge by equal body number only;
      - plate cars merge when plates are OCR-similar AND at least one side is
        weak (few votes / low conf) - two STRONG distinct plates stay separate;
      - never merge tracks that overlap in time (two cars on camera at once);
      - tracks without identity are left alone (nothing to merge on).
    Returns {cid: {"identity": str, "source": "number"|"plate", "conf": float,
                   "votes": int, "members": [cids]}} for identified tracks.
    """
    items = [dict(t) for t in tracks]
    parent = {t["cid"]: t["cid"] for t in items}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_cid = {t["cid"]: t for t in items}
    groups: Dict[Any, List[Any]] = {t["cid"]: [t["cid"]] for t in items}

    def compatible(a, b) -> bool:
        if a.get("number") or b.get("number"):
            return bool(a.get("number")) and a.get("number") == b.get("number")
        pa, pb = a.get("plate"), b.get("plate")
        if not pa or not pb:
            return False
        if pa == pb:
            return True
        if not plates_similar(pa, pb):
            return False
        weak_a = a["votes"] < strong_votes or a["conf"] < strong_conf
        weak_b = b["votes"] < strong_votes or b["conf"] < strong_conf
        return weak_a or weak_b

    def group_overlaps(ga: List[Any], gb: List[Any]) -> bool:
        return any(_overlap(by_cid[x], by_cid[y], overlap_tolerance_sec) for x in ga for y in gb)

    # Strongest tracks first so weak reads fold into confident ones.
    order = sorted(items, key=lambda t: (t["votes"] * t["conf"]), reverse=True)
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            ra, rb = find(a["cid"]), find(b["cid"])
            if ra == rb or not compatible(a, b):
                continue
            if group_overlaps(groups[ra], groups[rb]):
                continue
            parent[rb] = ra
            groups[ra].extend(groups.pop(rb))

    result: Dict[Any, Dict[str, Any]] = {}
    for root, members in groups.items():
        ms = [by_cid[m] for m in members]
        numbered = [m for m in ms if m.get("number")]
        if numbered:
            ident, source = f"№{numbered[0]['number']}", "number"
            conf = max(m["conf"] for m in numbered)
            votes = sum(m["votes"] for m in numbered)
        else:
            plated = [m for m in ms if m.get("plate")]
            if not plated:
                continue
            # Canonical plate = the candidate carrying the most vote weight.
            weight: Dict[str, float] = {}
            for m in plated:
                weight[m["plate"]] = weight.get(m["plate"], 0.0) + m["votes"] * max(m["conf"], 0.05)
            ident = max(weight.items(), key=lambda kv: kv[1])[0]
            source = "plate"
            conf = max(m["conf"] for m in plated)
            votes = sum(m["votes"] for m in plated)
        for m in members:
            result[m] = {"identity": ident, "source": source, "conf": conf,
                         "votes": votes, "members": list(members)}
    return result


# --------------------------------------------------------------------------- #
# Joining START and FINISH of one car seen on different tracks
# --------------------------------------------------------------------------- #

def pair_by_identity(
    starts: List[Dict[str, Any]],
    finishes: List[Dict[str, Any]],
    laps: List[Dict[str, Any]],
    identity_of: Dict[Any, str],
    min_sec: float,
    max_sec: float,
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Join a loose START and a later loose FINISH of the same car.

    Between the lines the car is out of the camera for minutes, so it comes
    back to FINISH as a new track; the START and the FINISH are only known to
    be one car by its identity (body number read on both tracks, or "the
    truck"). For each identity, in time order:
      - a loose START opens a lap (a newer START replaces an older open one -
        the older one's FINISH was missed);
      - a lap already counted for that car closes whatever is open;
      - a loose FINISH closes the open START when min_sec <= gap <= max_sec
        and both are in the same piece of the video (`segment`). A FINISH too
        soon after START leaves it open (a stray crossing); a too-late one
        drops it (stale).
    starts:   [{track_id, start_sec, segment, ...}]
    finishes: [{track_id, finish_sec, segment, ...}]
    laps:     [{track_id, start_sec, finish_sec, segment}] counted normally
    identity_of: track_id -> identity key; tracks without one are skipped.
    Returns [(start, finish)] in time order.
    """
    events: Dict[str, List[Tuple[float, int, str, Dict[str, Any]]]] = {}

    def add(tid, t, order, kind, item):
        key = identity_of.get(tid)
        if key is None or t is None:
            return
        events.setdefault(key, []).append((float(t), order, kind, item))

    # At the same moment a FINISH belongs to the lap before the START.
    for s in starts:
        add(s["track_id"], s.get("start_sec"), 1, "S", s)
    for f in finishes:
        add(f["track_id"], f.get("finish_sec"), 0, "F", f)
    for lap in laps:
        if lap.get("start_sec") is not None:
            add(lap["track_id"], lap["start_sec"], 1, "L", lap)
        add(lap["track_id"], lap.get("finish_sec"), 0, "L", lap)

    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for key in sorted(events):
        open_start = None
        for t, _order, kind, item in sorted(events[key], key=lambda e: (e[0], e[1])):
            if kind == "S":
                open_start = item
            elif kind == "L":
                open_start = None
            elif open_start is not None:
                if open_start.get("segment", 0) != item.get("segment", 0):
                    open_start = None
                    continue
                gap = t - float(open_start["start_sec"])
                if gap < min_sec:
                    continue
                if gap <= max_sec:
                    pairs.append((open_start, item))
                open_start = None
    pairs.sort(key=lambda p: p[1]["finish_sec"])
    return pairs


def open_starts_of_known_cars(
    starts: List[Dict[str, Any]],
    laps: List[Dict[str, Any]],
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    identity_of: Dict[Any, str],
    dup_sec: float = 120.0,
) -> List[Dict[str, Any]]:
    """STARTs of our recognised cars that no FINISH was found for.

    A car that finishes and drives straight off to the parking lot never
    shows its trunk digit on that pass, so the FINISH stays anonymous and the
    lap cannot be joined. Rather than guess which car it was, the report lists
    such a START ("start without finish") for the operator to check on video.
    A repeat within dup_sec of a START that is part of a lap (or of an already
    listed one) of the same car is the same crossing seen twice - skipped.
    Returns [{car, start_sec, start_clock}] in time order.
    """
    used = {id(x) for p in pairs for x in p}
    taken: Dict[str, List[float]] = {}
    for s, f in pairs:
        key = identity_of.get(f["track_id"])
        if key is not None and s.get("start_sec") is not None:
            taken.setdefault(key, []).append(float(s["start_sec"]))
    for lap in laps:
        key = identity_of.get(lap["track_id"])
        if key is not None and lap.get("start_sec") is not None:
            taken.setdefault(key, []).append(float(lap["start_sec"]))
    out: List[Dict[str, Any]] = []
    for s in sorted(starts, key=lambda x: x.get("start_sec") or 0.0):
        key, t = identity_of.get(s["track_id"]), s.get("start_sec")
        if id(s) in used or key is None or t is None:
            continue
        t = float(t)
        if any(abs(t - x) <= dup_sec for x in taken.get(key, ())):
            continue
        taken.setdefault(key, []).append(t)
        out.append({"car": key, "start_sec": t, "start_clock": s.get("start_clock")})
    return out


def unpaired_of_known_cars(
    starts: List[Dict[str, Any]],
    finishes: List[Dict[str, Any]],
    laps: List[Dict[str, Any]],
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    identity_of: Dict[Any, str],
    dup_sec: float = 120.0,
) -> Tuple[int, int]:
    """Loose crossings of the job's OWN cars that stayed without a pair.

    The plain counter totals mix in every other vehicle on the track (cars
    without a body number cannot be joined, so nearly all their crossings
    stay loose); only an identified car's leftover crossing hints at one of
    our laps being lost. Not counted as such:
      - a repeat on the same line within dup_sec of a crossing of the same car
        that IS part of a lap (the tracker split the car into two tracks);
      - a FINISH before the car's first START and a START after its last
        FINISH: the very start / end of the recording.
    Returns (starts, finishes) left unpaired.
    """
    used = {id(x) for p in pairs for x in p}
    lap_s: Dict[str, List[float]] = {}
    lap_f: Dict[str, List[float]] = {}
    all_s: Dict[str, List[float]] = {}
    all_f: Dict[str, List[float]] = {}

    def put(d, key, t):
        if key is not None and t is not None:
            d.setdefault(key, []).append(float(t))

    for s, f in pairs:
        key = identity_of.get(f["track_id"])
        put(lap_s, key, s.get("start_sec"))
        put(lap_f, key, f.get("finish_sec"))
    for lap in laps:
        key = identity_of.get(lap["track_id"])
        put(lap_s, key, lap.get("start_sec"))
        put(lap_f, key, lap.get("finish_sec"))
    for s in starts:
        put(all_s, identity_of.get(s["track_id"]), s.get("start_sec"))
    for f in finishes:
        put(all_f, identity_of.get(f["track_id"]), f.get("finish_sec"))
    for key, ts in lap_s.items():
        all_s.setdefault(key, []).extend(ts)
    for key, ts in lap_f.items():
        all_f.setdefault(key, []).extend(ts)

    n_start = 0
    for s in starts:
        key, t = identity_of.get(s["track_id"]), s.get("start_sec")
        if id(s) in used or key is None or t is None:
            continue
        t = float(t)
        if any(abs(t - x) <= dup_sec for x in lap_s.get(key, ())):
            continue
        if not all_f.get(key) or t > max(all_f[key]):
            continue
        n_start += 1
    n_finish = 0
    for f in finishes:
        key, t = identity_of.get(f["track_id"]), f.get("finish_sec")
        if id(f) in used or key is None or t is None:
            continue
        t = float(t)
        if any(abs(t - x) <= dup_sec for x in lap_f.get(key, ())):
            continue
        if not all_s.get(key) or t < min(all_s[key]):
            continue
        n_finish += 1
    return n_start, n_finish


# --------------------------------------------------------------------------- #
# Per-lap quality flags
# --------------------------------------------------------------------------- #

FLAG_TEXT = {
    "stitched": "трек пересобран во время круга (машина пропадала из кадра)",
    "near_end": "пересечение у самого края линии — проверьте линию",
    "low_conf": "машина распознана неуверенно на финише",
    "outlier": "время круга сильно отличается от остальных кругов этой машины",
    "ident_weak": "номер машины распознан ненадёжно",
    "any_direction": "направление проезда не проверялось",
}


def duration_outliers(durations: List[Optional[float]], low: float = 0.5, high: float = 2.0) -> List[bool]:
    """Flag laps whose duration is < low*median or > high*median (needs >= 3 laps)."""
    vals = sorted(d for d in durations if d is not None and d > 0)
    if len(vals) < 3:
        return [False] * len(durations)
    mid = len(vals) // 2
    median = vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
    return [
        (d is not None and d > 0 and (d < low * median or d > high * median))
        for d in durations
    ]
