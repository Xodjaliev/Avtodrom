"""Lone body digit on the trunk ("1" / "3" next to the left tail light).

EasyOCR's text detector misses a lone narrow "1", so digit-shaped black marks
are found first (find_digit_blobs) and only those are recognised."""
import cv2
import numpy as np
import pytest

from utils.plate_ocr import CarNumberVoter, PlateRecognizer, PlateVoter, find_digit_blobs


def _car(text="1", ink=20, at=(150, 60), scale=0.55, body=215, size=(110, 240)):
    """A light car box with one digit painted on it (a car near START is ~110 px tall)."""
    img = np.full((size[0], size[1], 3), body, np.uint8)
    if text:
        cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (ink, ink, ink), 2, cv2.LINE_AA)
    return img


@pytest.mark.parametrize("digit", ["1", "3"])
def test_black_digit_on_light_body_is_found(digit):
    assert len(find_digit_blobs(_car(digit))) == 1


def test_plain_body_has_no_marks():
    assert find_digit_blobs(_car(None)) == []


def test_grey_mark_is_not_a_digit():
    """Door pillars, hinges, window trims are grey, the painted digit is black."""
    assert find_digit_blobs(_car("1", ink=120)) == []


def test_too_small_or_too_big_marks_are_ignored():
    assert find_digit_blobs(_car("1", scale=0.25)) == []          # plate-sized text
    big = _car(None)
    cv2.rectangle(big, (100, 20), (130, 80), (10, 10, 10), -1)     # dark window, 55 % of the box
    assert find_digit_blobs(big) == []


def test_mark_cut_by_the_box_edge_is_ignored():
    assert find_digit_blobs(_car("1", at=(-2, 60))) == []


def test_license_plate_band_is_ignored():
    assert find_digit_blobs(_car("1", at=(150, 105))) == []


def test_empty_crop():
    assert find_digit_blobs(np.zeros((0, 0, 3), np.uint8)) == []
    assert find_digit_blobs(None) == []


class _FakeEasyOCR:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def recognize(self, img, **kwargs):
        self.calls += 1
        return [([[0, 0], [1, 0], [1, 1], [0, 1]], *self.answers.pop(0))] if self.answers else []


def _recognizer(answers):
    rec = PlateRecognizer()
    rec._initialized, rec.engine = True, "easyocr"
    rec._easyocr_reader = _FakeEasyOCR(answers)
    return rec


def test_read_digit_mark_reads_only_found_marks():
    rec = _recognizer([("1", 0.99)])
    assert rec.read_digit_mark(_car("1"), {"1", "3"}) == ("1", 0.99)
    rec = _recognizer([("1", 0.99)])
    assert rec.read_digit_mark(_car(None), {"1", "3"}) == (None, 0.0)
    assert rec._easyocr_reader.calls == 0        # nothing digit-shaped: no OCR at all


def test_read_digit_mark_drops_other_digits_and_weak_reads():
    assert _recognizer([("7", 0.99)]).read_digit_mark(_car("1"), {"1", "3"}) == (None, 0.0)
    assert _recognizer([("1", 0.5)]).read_digit_mark(_car("1"), {"1", "3"}) == (None, 0.0)
    assert _recognizer([("7", 0.99)]).read_digit_mark(_car("1"), None) == ("7", 0.99)


# ------------------------------------------------------------- sampling ----

class _CountingRecognizer:
    """Side text never readable; the trunk digit is read when asked."""
    available = True

    def __init__(self, rear="1"):
        self.rear = rear
        self.full_scans = 0
        self.rear_reads = 0

    def read_car_number(self, crop, min_rel_height, min_conf):
        self.full_scans += 1
        return None, 0.0

    def read_digit_mark(self, crop, targets, min_rel, max_rel, min_conf):
        self.rear_reads += 1
        return (self.rear, 0.95) if self.rear and (not targets or self.rear in targets) else (None, 0.0)

    def read(self, crop):
        return "UNKNOWN", 0.0


def _det(h=130):
    return {"track_id": 5, "bbox": (100, 100, 300, 100 + h), "confidence": 0.9}


@pytest.mark.slow
def test_trunk_digit_is_still_read_after_the_attempts_ran_out():
    """Attempts are spent while the car stands side-on near the office; its
    back shows only as it drives away (smaller) - the cheap rear look must
    still happen then, and identify the car."""
    import processor
    frame = np.zeros((1440, 2560, 3), np.uint8)
    rec = _CountingRecognizer(rear=None)
    nv, meta = CarNumberVoter(), {"plate_samples": 0}
    i = 0
    for _ in range(200):                                   # side-on, no digit visible
        processor._maybe_sample_plate(rec, PlateVoter(), nv, frame, _det(), meta, i, {"1", "3"})
        i += 1
    assert rec.full_scans == processor.CAR_NUMBER_MAX_ATTEMPTS  # the full scan is bounded
    rec.rear = "1"                                         # drives away: trunk digit visible
    for _ in range(20):
        processor._maybe_sample_plate(rec, PlateVoter(), nv, frame, _det(h=110), meta, i, {"1", "3"})
        i += 1
    assert rec.full_scans == processor.CAR_NUMBER_MAX_ATTEMPTS  # rear looks are cheap only
    assert processor._number_confirmed(nv, 5) and nv.consensus(5)[0] == "1"


@pytest.mark.slow
def test_rear_look_stops_once_identified():
    import processor
    frame = np.zeros((1440, 2560, 3), np.uint8)
    rec = _CountingRecognizer(rear="3")
    nv, meta = CarNumberVoter(), {"plate_samples": 0}
    for i in range(100):
        processor._maybe_sample_plate(rec, PlateVoter(), nv, frame, _det(), meta, i, {"1", "3"})
    assert rec.rear_reads == processor.CAR_NUMBER_CONFIRM_VOTES
    assert rec.full_scans == 0                              # the trunk digit answered first
