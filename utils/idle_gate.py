"""Skip the expensive YOLO pass while the track is empty (no torch here).

A CCTV day has long quiet stretches: before lessons, breaks, lunch. Comparing
two tiny grey frames costs a fraction of a millisecond; a YOLO pass on a 2K
frame costs tens of milliseconds. The gate lets YOLO run on every analysed
frame while anything moves, and only goes quiet when it is safe to:

* nothing moved for ``after_sec`` seconds, AND
* no car is in the middle of a lap (the caller passes ``busy``).

While quiet, every analysed frame is still compared with the previous one and
with the frame where the quiet period began, so any motion wakes the pipeline
on that very frame. Every ``probe_sec`` seconds YOLO runs anyway; a car it
finds that was not standing there when the quiet period began also wakes it
(parked cars do not). The camera clock area is masked out, otherwise every
tick of the seconds counter would count as motion.

Every doubt resolves to "keep processing": wind, rain or night noise simply
mean no speed-up, never a skipped car.
"""
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


class IdleGate:
    def __init__(
        self,
        after_sec: float = 5.0,
        probe_sec: float = 2.0,
        mask_region: Optional[Tuple[float, float, float, float]] = None,
        pixel_delta: int = 25,
        min_pixels: int = 12,
        width: int = 320,
        ref_refresh_sec: float = 60.0,
        static_iou: float = 0.8,
    ):
        self.after_sec = after_sec
        self.probe_sec = probe_sec
        self.mask_region = mask_region
        self.pixel_delta = pixel_delta
        self.min_pixels = min_pixels
        self.width = width
        self.ref_refresh_sec = ref_refresh_sec
        self.static_iou = static_iou

        self.idle = False
        self._prev: Optional[np.ndarray] = None
        self._ref: Optional[np.ndarray] = None
        self._ref_ts = 0.0
        self._last_motion_ts: Optional[float] = None
        self._last_probe_ts = 0.0
        self._last_boxes: List[Sequence[float]] = []
        self._static_boxes: List[Sequence[float]] = []

        # Stats for the log / report.
        self.frames_seen = 0
        self.frames_skipped = 0
        self.quiet_periods = 0

    # -- image helpers ---------------------------------------------------------

    def _small(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        sh = max(8, int(round(h * self.width / float(w))))
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (self.width, sh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        if self.mask_region:
            x1, y1, x2, y2 = self.mask_region
            small[int(y1 * sh):int(y2 * sh), int(x1 * self.width):int(x2 * self.width)] = 0
        return small

    def _moved(self, a: np.ndarray, b: np.ndarray) -> bool:
        if a.shape != b.shape:
            return True
        diff = cv2.absdiff(a, b)
        return int(np.count_nonzero(diff > self.pixel_delta)) >= self.min_pixels

    # -- decisions -------------------------------------------------------------

    def _wake(self, ts: float) -> None:
        self.idle = False
        self._ref = None
        self._last_motion_ts = ts

    def should_detect(self, frame: np.ndarray, ts: float, busy: bool = False) -> bool:
        """True = run YOLO on this frame; False = it is safe to skip it."""
        self.frames_seen += 1
        small = self._small(frame)
        motion = self._prev is not None and self._moved(small, self._prev)
        if not motion and self.idle and self._ref is not None:
            motion = self._moved(small, self._ref)
        self._prev = small
        if self._last_motion_ts is None:
            self._last_motion_ts = ts

        if motion or busy:
            self._last_motion_ts = ts
            if self.idle:
                self._wake(ts)
            return True

        if not self.idle:
            if ts - self._last_motion_ts < self.after_sec:
                return True
            # Quiet long enough: go idle, remember what stands still right now.
            self.idle = True
            self.quiet_periods += 1
            self._ref, self._ref_ts = small, ts
            self._static_boxes = list(self._last_boxes)
            self._last_probe_ts = ts

        # Idle. Slowly changing light must not keep the reference stale forever.
        if ts - self._ref_ts >= self.ref_refresh_sec:
            self._ref, self._ref_ts = small, ts
        if ts - self._last_probe_ts >= self.probe_sec:
            self._last_probe_ts = ts
            return True  # periodic YOLO check; caller reports boxes via observe()
        self.frames_skipped += 1
        return False

    def observe(self, boxes: Sequence[Sequence[float]], ts: float) -> None:
        """Boxes YOLO found on a frame it ran on. A new (not parked) car wakes us."""
        self._last_boxes = [list(b) for b in boxes]
        if self.idle:
            for b in boxes:
                if all(_iou(b, s) < self.static_iou for s in self._static_boxes):
                    self._wake(ts)
                    break
