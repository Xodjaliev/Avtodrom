# AvtoDrom Smart: lap counter for a driving-school track

**Talk to the user in Russian.** They are the project owner. They are not a professional
programmer, so explain plainly and avoid jargon.

## What it does
The app counts laps of cars on a driving-school track from CCTV recordings.
- **Lap rule:** a lap starts when a car crosses the START line and ends when it crosses the
  FINISH line. The user draws both lines per job in the web UI.
- **Real time:** real wall-clock times are read by OCR from the burned-in camera clock. The
  clock format is `MM-DD-YYYY`, e.g. `05-29-2026 Fri 15:04:10`.
- **Inputs:** a single file, a multi-part DVR recording (assembled with ffmpeg), a server
  path or a URL.

## Architecture
- `web/app.py`: FastAPI web UI (Jinja2 templates in `web/templates`, plain JS in `web/static`).
  It enqueues jobs to Redis via RQ.
- `web/tasks.py`: the RQ worker entry point (`run_processing_job`, multi-part assembly).
- `processor.py`: the streaming pipeline. YOLOv8 + ByteTrack (`model.track(persist=True)`),
  then `TrackStitcher` (tracker-id switches), then `StartFinishCounter`, then OCR voters
  (body number) and a best-angle photo per car, then final identity reconciliation.
- `lap_logic.py`: lap geometry and counters. It has no torch, so it is unit-tested fast.
- `identity.py`: track stitching, merging tracks of one car, lap flags and outliers.
- `utils/plate_ocr.py`: EasyOCR/Tesseract readers plus `PlateVoter` and `CarNumberVoter`.
- `utils/timestamp_ocr.py`: camera clock (`ClockEstimator`).
- `db.py`: SQLAlchemy Core, Postgres in production (SQLite in tests). Missing columns are
  added automatically by `ensure_tables()`.
- `config.py`: every setting is an env var (`.env`, see `.env.example`).

## Machines
- **Production: a Windows laptop (Acer Predator, NVIDIA GPU).** Real recordings are processed
  there. Settings come from `.env.predator.example` (`DEVICE=cuda`, FP16, OCR on GPU). torch
  must be the CUDA build installed FIRST (see README, Windows section). `requirements.lock.txt`
  was frozen on macOS and its torch is CPU-only on Windows. Redis on Windows is Memurai. The
  worker must use `rq.SimpleWorker` (`run_worker.bat`).
- **Development: a Mac (Apple M3, 8 GB RAM).** It is used for coding and quick tests only.
  It is about 10x+ slower: about 0.6 analysed frames/s, i.e. about 7 h per hour of 2560x1440
  video before the target-car changes. Do NOT judge production speed or tune settings from
  Mac numbers. Use `tools/bench.py` on the Predator.

## Which cars are counted (decided 2026-12-05)
- **School cars:** only two of them matter, with big painted digits **1** and **3** on the
  back. They are identified by body-number OCR. The list is per job (field «Цифры на
  машинах» on the line page, default `TARGET_CAR_NUMBERS=1,3`) and more cars may be added
  later.
- **Misreads:** OCR sees all digits. A digit outside the list is dropped as a misread. Never
  restrict the OCR alphabet to the target digits: that would turn a 7 into a 1.
- **Car without a digit:** there is one such car. Plate OCR is OFF (`PLATE_OCR_ENABLED=false`).
  The user identifies it from the best-angle photo attached to every lap (`laps.photo_path`).
- **OCR budget:** reading a car's number stops after `CAR_NUMBER_CONFIRM_VOTES` matching reads.
- **Lap counting does not depend on OCR.** OCR only labels whose lap it is.
- **Speed vs accuracy:** never trade detection or tracking quality (model, FPS, lines) for
  speed. Cut OCR work instead.

## Run and test
```
# macOS
./run_worker.sh        # needs Redis; Postgres per DATABASE_URL in .env
./run_web.sh           # http://localhost:8000
venv/bin/python -m pytest -q                 # whole suite, ~10 s (163 tests)
venv/bin/python -m pytest -q -m "not slow"   # without the tests that import torch
venv/bin/python tools/bench.py VIDEO --seconds 60 [--imgsz 640,960,1280]

# Windows
run_worker.bat & run_web.bat
venv\Scripts\python tools\bench.py VIDEO --imgsz 640,960,1280
```
`tests/conftest.py` gives the tests a temporary SQLite DB and data dir, so they never touch
the real DB.

## Rules
- **Secrets:** never print or commit `.env` values (`AUTH_PASSWORD`, `DATABASE_URL` password).
  `.env`, `data/`, `venv/` and `*.pt` are gitignored.
- **Login:** on the Mac, login is off (`AUTH_ENABLED=false`). If the Predator serves the site
  on a network, login must be on with a strong password.
- **Git:** commit to `main` in small steps. Push only when the user asks. The remote is a
  private GitHub repo.

## Known weak spots and status
- **Camera 06:** the FINISH line is partly hidden by a tree. One June run left 4 crossings
  unpaired against 8 laps. The report shows a self-check «Без пары» (unpaired crossings) and
  warns at 10% or more.
- **Not verified yet:**
  - the target-car logic (digits 1/3, best photo) on a real recording;
  - the speed gain of the target-car changes;
  - any run on the Predator.
- **How to prove accuracy:** count laps by hand on 5-10 minutes of video and compare.
- **Ideas offered but not done:**
  - pair orphaned START/FINISH crossings of the same identity into laps;
  - an evaluation tool against a manual ground truth;
  - `setup_windows.ps1` to automate the Windows install.
