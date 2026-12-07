"""Body numbers read in a background thread must give the same votes as the
old serial reads - none skipped, all counted before a lap is decided."""
import threading
import time

import numpy as np
import pytest

import processor
from utils.plate_ocr import CarNumberVoter


@pytest.fixture(autouse=True)
def _side_scan_on(monkeypatch):
    # These fakes answer through the side text scan (read_car_number).
    monkeypatch.setattr(processor, "CAR_NUMBER_SIDE_SCAN", True)


class _SlowRecognizer:
    available = True

    def __init__(self, answers):
        self.answers = answers
        self.calls = 0
        self.threads = set()

    def read_car_number(self, crop, min_rel_h, min_conf):
        time.sleep(0.01)
        self.threads.add(threading.current_thread().name)
        self.calls += 1
        return self.answers[int(crop[0, 0, 0])]


def test_every_read_is_applied_and_runs_off_the_main_thread():
    rec = _SlowRecognizer({0: ("1", 0.9), 1: ("3", 0.9), 2: (None, 0.0), 3: ("7", 0.9)})
    voter = CarNumberVoter()
    reader = processor.AsyncNumberReader(rec, voter, targets={"1", "3"}, max_in_flight=2)
    for i in range(12):  # more than max_in_flight: the loop waits, never skips
        crop = np.full((4, 4, 3), i % 4, np.uint8)
        reader.submit(track_id=10 + i % 2, crop=crop, quality=1.0)
    reader.close()
    assert rec.calls == 12
    assert all(name.startswith("number-ocr") for name in rec.threads)
    # track 10 got crops 0 and 2 -> "1" x3; track 11 got 1 and 3 ("7" is not a target).
    assert voter.consensus(10)[0] == "1" and voter.votes_total(10) == 3
    assert voter.consensus(11)[0] == "3" and voter.votes_total(11) == 3


def test_drain_wait_applies_reads_still_running():
    rec = _SlowRecognizer({0: ("1", 0.9)})
    voter = CarNumberVoter()
    reader = processor.AsyncNumberReader(rec, voter, targets=None)
    reader.submit(5, np.zeros((4, 4, 3), np.uint8), 1.0)
    reader.drain(wait=True)
    assert voter.votes_total(5) == 1
    reader.close()


def test_crop_is_copied_before_the_frame_changes():
    seen = []

    class _Rec(_SlowRecognizer):
        def read_car_number(self, crop, a, b):
            time.sleep(0.02)
            seen.append(int(crop[0, 0, 0]))
            return None, 0.0

    reader = processor.AsyncNumberReader(_Rec({}), CarNumberVoter(), targets=None)
    frame = np.zeros((8, 8, 3), np.uint8)
    reader.submit(1, frame[0:4, 0:4], 1.0)
    frame[:] = 99  # e.g. the debug overlay drawing on the frame
    reader.close()
    assert seen == [0]
