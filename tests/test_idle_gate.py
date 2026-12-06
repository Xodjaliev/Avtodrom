"""Skipping YOLO on empty stretches must never cost a lap."""
import cv2
import numpy as np
import pytest

from utils.idle_gate import IdleGate

FPS = 5.0
W, H = 640, 360


def _bg(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 110, np.uint8)
    img += rng.integers(0, 20, (H, W, 1), dtype=np.uint8)     # some texture
    return img


def _run(gate, frames, busy=lambda i: False, boxes=lambda i: []):
    """Feed frames at 5 fps; return per-frame decisions (True = YOLO ran)."""
    out = []
    for i, f in enumerate(frames):
        ts = i / FPS
        ran = gate.should_detect(f, ts, busy=busy(i))
        if ran:
            gate.observe(boxes(i), ts)
        out.append(ran)
    return out


def test_empty_track_goes_quiet_but_still_probes():
    bg = _bg()
    ran = _run(IdleGate(), [bg.copy() for _ in range(int(60 * FPS))])
    assert all(ran[:int(5 * FPS)])                      # first 5 s: full processing
    quiet = ran[int(6 * FPS):]
    assert sum(quiet) <= len(quiet) / (2 * FPS) + 2      # only the probes, one per 2 s
    assert sum(quiet) >= 20                              # ...but they do happen


def test_motion_wakes_on_the_same_frame():
    bg = _bg()
    frames = [bg.copy() for _ in range(int(20 * FPS))]
    k = int(12 * FPS)                                    # a car appears at 12 s (gate is quiet)
    for i in range(k, len(frames)):
        x = 50 + (i - k) * 6
        cv2.rectangle(frames[i], (x, 200), (x + 60, 240), (240, 240, 240), -1)
    ran = _run(IdleGate(), frames)
    assert not all(ran[int(6 * FPS):k])                  # it was quiet before
    assert all(ran[k:])                                  # and processed every frame from the car on


def test_small_far_car_is_noticed_against_the_quiet_reference():
    """A 2560-px camera: a far car 40x30 px creeping in slowly still wakes the gate."""
    bg = np.full((1440, 2560, 3), 120, np.uint8)
    frames = [bg.copy() for _ in range(int(20 * FPS))]
    k = int(10 * FPS)
    for i in range(k, len(frames)):
        x = 1800 + (i - k)                               # 1 px per frame: almost no frame-to-frame change
        cv2.rectangle(frames[i], (x, 300), (x + 40, 330), (200, 200, 200), -1)
    ran = _run(IdleGate(), frames)
    assert ran[k]


def test_no_quiet_while_a_car_is_mid_lap():
    bg = _bg()
    ran = _run(IdleGate(), [bg.copy() for _ in range(int(30 * FPS))], busy=lambda i: True)
    assert all(ran)


def test_clock_ticking_is_not_motion():
    frames = []
    for i in range(int(30 * FPS)):
        f = _bg()
        cv2.putText(f, f"15:04:{i // 5:02d}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        frames.append(f)
    gate = IdleGate(mask_region=(0.0, 0.0, 1.0, 0.12))
    ran = _run(gate, frames)
    assert sum(ran[int(10 * FPS):]) < int(20 * FPS) / 2  # went quiet despite the clock
    noisy = IdleGate(mask_region=None)
    assert all(_run(noisy, frames))                      # without the mask: never quiet (safe side)


def test_parked_car_does_not_keep_it_awake_but_a_new_one_wakes_it():
    bg = _bg()
    frames = [bg.copy() for _ in range(int(40 * FPS))]
    parked = [100, 100, 200, 160]
    new_at = int(25 * FPS)

    def boxes(i):
        b = [parked]
        if i >= new_at:
            b.append([400, 200, 480, 250])               # a car YOLO sees but motion missed
        return b

    gate = IdleGate()
    ran = _run(gate, frames, boxes=boxes)
    assert sum(ran[int(8 * FPS):new_at]) < (new_at - int(8 * FPS)) / 2   # quiet with the parked car
    first_probe = next(i for i in range(new_at, len(ran)) if ran[i])
    assert first_probe - new_at <= int(IdleGate().probe_sec * FPS) + 1
    # Awake from that probe on (if the new car then stands still, it is parked: quiet again later).
    assert all(ran[first_probe:first_probe + int(IdleGate().after_sec * FPS)])


def test_noise_is_not_motion_but_a_car_in_noise_is():
    rng = np.random.default_rng(1)
    bg = _bg().astype(np.int16)
    noisy = [np.clip(bg + rng.normal(0, 25, bg.shape), 0, 255).astype(np.uint8) for _ in range(int(30 * FPS))]
    ran = _run(IdleGate(), noisy)
    assert sum(ran[int(10 * FPS):]) < int(20 * FPS) / 2          # grainy night picture: still goes quiet
    k = int(20 * FPS)
    for i in range(k, len(noisy)):                               # a car drives in through the noise
        x = 60 + (i - k) * 6
        cv2.rectangle(noisy[i], (x, 150), (x + 50, 185), (230, 230, 230), -1)
    assert all(_run(IdleGate(), noisy)[k:])


# --------------------------------------------- end to end (needs torch) ----

@pytest.mark.slow
def test_lap_after_empty_stretch_is_counted_and_empty_frames_skipped(tmp_path, monkeypatch):
    import processor
    from db import create_web_job, ensure_tables, get_laps_by_job
    import uuid

    path = tmp_path / "v.avi"
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for i in range(500):                                  # 50 s: empty for 15 s, then a car
        img = np.full((120, 160, 3), 90, np.uint8)
        t = i / 10.0
        if t >= 15:
            y = int(10 + (t - 15) * 3.5)                  # START y=40 at ~23.6 s, FINISH y=80 at ~35 s
            if y <= 115:
                img[max(0, y - 20):y, 60:100] = 255
        wr.write(img)
    wr.release()

    calls = []

    def fake_detect(frame, model, **kw):
        calls.append(1)
        ys, xs = np.nonzero(frame[:, :, 0] > 200)
        if len(ys) < 20:
            return []
        return [{"bbox": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                 "confidence": 0.9, "class_id": 2, "track_id": 1}]

    class Rec:
        available, engine = True, "fake"
        def read_car_number(self, *a): return None, 0.0
        def read(self, *a): return "UNKNOWN", 0.0
        def read_raw_text(self, *a): return ""

    monkeypatch.setattr(processor, "detect_and_track_with_yolo", fake_detect)
    monkeypatch.setattr(processor, "get_recognizer", lambda: Rec())
    monkeypatch.setattr(processor, "MIN_LAP_TIME", 5)
    monkeypatch.setattr(processor, "EVIDENCE_DIR", tmp_path)
    ensure_tables()
    job_id = f"ig{uuid.uuid4().hex[:10]}"
    create_web_job(job_id, None, "clip.mp4")
    processor.process_video(
        video_path=str(path), job_id=job_id,
        start_line=((0, 40), (160, 40)), start_direction=0,
        finish_line=((0, 80), (160, 80)), finish_direction=0,
    )
    assert len(get_laps_by_job(job_id)) == 1             # the lap is there
    analysed = 50 * processor.FPS_FOR_PROCESSING
    assert len(calls) < analysed * 0.85                  # and empty stretches were skipped
