"""
Read the wall-clock time burned into CCTV video (e.g. "05-26-2026 12:39:28").

Strategy: OCR a small corner region to parse a real datetime, then "anchor" it to
the current video offset. Real time at any later frame = anchor + (offset - anchor_offset),
so we OCR only occasionally (cheap) yet report true clock times. Re-OCR every
TIMESTAMP_REFRESH_SEC to correct drift / recording gaps.

Everything is best-effort: if the clock can't be read, clock_at() returns None and
callers fall back to video-relative time.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?")
# EasyOCR often drops the colons of the overlay clock on a bright background
# ("10:29:16" -> "10 29 16" / "10 44.16"). Accept other separators, but only
# for a full HH?MM?SS so a stray pair of numbers is not taken for a time.
_TIME_LOOSE_RE = re.compile(r"(?<!\d)(\d{1,2})[\s:.,;]+(\d{2})[\s:.,;]+(\d{2})(?!\d)")
_DATE_RE = re.compile(r"(\d{1,4})[-/.](\d{1,2})[-/.](\d{1,4})")


def _build_date(a: int, b: int, c: int, order: str) -> Optional[Tuple[int, int, int]]:
    """Return (year, month, day) for a given component order, or None if invalid."""
    if order == "ymd":
        y, m, d = a, b, c
    elif order == "dmy":
        d, m, y = a, b, c
    else:  # mdy
        m, d, y = a, b, c
    if y < 100:
        y += 2000
    if not (1 <= m <= 12 and 1 <= d <= 31 and 1900 <= y <= 2200):
        return None
    return y, m, d


def parse_datetime(text: str, date_order: str = "auto") -> Optional[datetime]:
    """Parse a datetime out of noisy OCR text. Returns None if nothing valid."""
    if not text:
        return None
    text = text.replace("O", "0").replace("o", "0")  # common OCR slip in digits

    dm = _DATE_RE.search(text)
    if not dm:
        return None
    a, b, c = int(dm.group(1)), int(dm.group(2)), int(dm.group(3))

    # Look for the time only outside the date, so "12.01.2026" can never be
    # read as the time 12:01:20 by the looser pattern.
    rest = text[:dm.start()] + " " + text[dm.end():]
    tm = _TIME_RE.search(rest) or _TIME_LOOSE_RE.search(rest)
    if not tm:
        return None
    hh, mm = int(tm.group(1)), int(tm.group(2))
    ss = int(tm.group(3)) if tm.group(3) else 0
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return None

    # The configured order wins when the date is ambiguous (05-06 = May 6 or
    # June 5). When it gives an IMPOSSIBLE date (05-29 read as day 5, month 29)
    # the other orders are tried instead of discarding the clock: the old
    # behaviour silently lost all real times on an MM-DD-YYYY camera with the
    # default "dmy".
    preferred = [date_order] if date_order in ("mdy", "dmy", "ymd") else []
    orders = preferred + [o for o in ("mdy", "dmy", "ymd") if o not in preferred]
    # If the first group looks like a 4-digit year, prefer ymd.
    if a > 31:
        orders = ["ymd"] + [o for o in orders if o != "ymd"]
    for order in orders:
        ymd = _build_date(a, b, c, order)
        if ymd:
            try:
                return datetime(ymd[0], ymd[1], ymd[2], hh, mm, ss)
            except ValueError:
                continue
    return None


class ClockEstimator:
    """Maps video offsets to real datetimes by OCR-ing the burned-in clock."""

    # A reading within this many seconds of the predicted clock confirms the
    # anchor (the overlay has 1 s resolution, plus OCR / frame-time slack).
    AGREE_SEC = 3.0
    # After a disagreeing reading, look again this soon instead of waiting a
    # full refresh period: two agreeing readings are needed to move the clock.
    RECHECK_SEC = 2.0

    def __init__(self, recognizer, region_frac, date_order="auto",
                 refresh_sec: float = 60.0, enabled: bool = True):
        self.recognizer = recognizer
        self.region = region_frac
        self.date_order = date_order
        self.refresh_sec = refresh_sec
        self.enabled = enabled
        self._anchor: Optional[Tuple[datetime, float]] = None  # (datetime, video_sec)
        self._last_ocr_sec: float = -1e9
        # A reading that disagreed with the anchor, waiting for confirmation.
        self._pending: Optional[Tuple[datetime, float]] = None
        self.rejected_readings = 0

    @property
    def has_anchor(self) -> bool:
        return self._anchor is not None

    def reset(self) -> None:
        """Forget the clock anchor after a discontinuity between source clips."""
        self._anchor = None
        self._pending = None
        self._last_ocr_sec = -1e9

    def _crop(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        x1 = max(0, int(self.region[0] * w)); y1 = max(0, int(self.region[1] * h))
        x2 = min(w, int(self.region[2] * w)); y2 = min(h, int(self.region[3] * h))
        if x2 <= x1 or y2 <= y1:
            return frame
        return frame[y1:y2, x1:x2]

    def _ocr(self, frame: np.ndarray) -> Optional[datetime]:
        if not self.enabled or self.recognizer is None or not self.recognizer.available:
            return None
        raw = self.recognizer.read_raw_text(self._crop(frame))
        dt = parse_datetime(raw, self.date_order)
        if dt:
            logger.debug("Clock OCR: %r -> %s", raw, dt)
        return dt

    def maybe_refresh(self, frame: np.ndarray, ts_sec: float) -> None:
        """OCR the clock if we have no anchor yet, or it's time to re-anchor."""
        if not self.enabled:
            return
        need = (self._anchor is None) or (ts_sec - self._last_ocr_sec >= self.refresh_sec)
        if not need:
            return
        # Throttle attempts before the first anchor (avoid OCR every frame).
        if self._anchor is None and (ts_sec - self._last_ocr_sec) < 1.0:
            return
        self._last_ocr_sec = ts_sec
        dt = self._ocr(frame)
        if dt:
            self.observe(dt, ts_sec)

    @staticmethod
    def _agree(a: Tuple[datetime, float], dt: datetime, ts_sec: float, tol: float) -> bool:
        """Does reading (dt at ts_sec) match the clock implied by anchor a?"""
        predicted = a[0] + timedelta(seconds=ts_sec - a[1])
        return abs((dt - predicted).total_seconds()) <= tol

    def observe(self, dt: datetime, ts_sec: float) -> None:
        """Feed one parsed clock reading.

        One OCR slip ("15:04:10" read as "16:04:10") must not shift every
        later lap time, so a reading that disagrees with the current anchor
        only replaces it once a SECOND reading confirms the new clock (a real
        jump: DVR gap, clock adjustment). Agreeing readings re-anchor (drift).
        """
        if self._anchor is None:
            self._anchor = (dt, ts_sec)
            # A single first reading may itself be an OCR slip: double-check
            # it a couple of seconds later rather than trusting it for a minute.
            self._last_ocr_sec = ts_sec - self.refresh_sec + self.RECHECK_SEC
            return
        if self._agree(self._anchor, dt, ts_sec, self.AGREE_SEC):
            self._anchor = (dt, ts_sec)
            self._pending = None
            return
        if self._pending is not None and self._agree(self._pending, dt, ts_sec, self.AGREE_SEC):
            logger.info("Clock re-anchored after a confirmed jump: %s at %.1fs", dt, ts_sec)
            self._anchor = (dt, ts_sec)
            self._pending = None
            return
        self.rejected_readings += 1
        logger.debug("Clock reading %s at %.1fs disagrees with anchor - awaiting confirmation", dt, ts_sec)
        self._pending = (dt, ts_sec)
        # Re-read soon (not after a full refresh period) to settle it quickly.
        self._last_ocr_sec = ts_sec - self.refresh_sec + self.RECHECK_SEC

    def clock_at(self, ts_sec: float) -> Optional[datetime]:
        """Real datetime at a given video offset, or None if never anchored."""
        if self._anchor is None:
            return None
        dt0, sec0 = self._anchor
        return dt0 + timedelta(seconds=(ts_sec - sec0))
