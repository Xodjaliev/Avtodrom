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
- **The truck:** besides №1 and №3 there is exactly ONE more vehicle, a truck without a digit
  (decided 2026-12-06).
  - YOLO's class (truck/bus vs car) is voted over all frames of a track. A track without a
    digit that is mostly truck/bus is labelled `TRUCK_LABEL` («Грузовая») and gets its own
    report group.
  - Other digit-less cars go to «БЕЗ ЦИФРЫ».
  - Plate OCR is OFF (`PLATE_OCR_ENABLED=false`).
  - Every lap carries the best-angle photo (`laps.photo_path`), so the user can check it.
  - Risk: a small truck or van may be classed as a car on many frames, and then it lands in
    «БЕЗ ЦИФРЫ». Check this on the first real test.
- **OCR budget:** reading a car's number stops after `CAR_NUMBER_CONFIRM_VOTES` matching reads.
  A car gets `CAR_NUMBER_MAX_ATTEMPTS` reads, plus `CAR_NUMBER_REOPEN_ATTEMPTS` more each time it
  is seen 1.25x bigger than at its largest read, so its close-up is never skipped.
- **Lap counting does not depend on OCR.** OCR only labels whose lap it is.
- **Speed vs accuracy:** never trade detection or tracking quality (model, FPS, lines) for
  speed. Cut OCR work instead.
- **Idle skip** (`utils/idle_gate.py`, `IDLE_SKIP_ENABLED`):
  - YOLO is skipped only after 5 s with no pixel motion AND with no car mid-lap;
  - any motion wakes it on the same frame, and a YOLO probe runs every 2 s while idle;
  - the clock area is masked out of the motion check;
  - the log line «Idle skip: ...» shows how much was skipped;
  - on the first Predator test, process one clip with and without it: the laps must match.

## Web UI features
- **Jobs:** each job has an optional name (`jobs.title`), set on upload or on the job page.
- **Pause / stop:** done via `jobs.control` (`pause` / `cancel`). The worker polls it about
  once a second (`process_video(control_check=...)`). Pause holds state in memory. Stop
  discards the partial laps.
- **Delete:** removes the job, its laps and photos, and the uploaded video copy. A video given
  by server path is never deleted.
- **Report:** №1, №3 and «БЕЗ ЦИФРЫ», with a photo thumbnail per lap, self-check «Без пары»,
  flags «⚠ проверить» and a CSV export.

## Installing on the Predator (Windows): what Claude should do there
1. **Prerequisites the user installs:** Python 3.13 (64-bit), Git, the NVIDIA driver,
   PostgreSQL (with a password for the `postgres` user), Memurai Developer (Redis) and ffmpeg.
   `winget` works for Python, Git and ffmpeg. Check them with `py -3.13 --version`,
   `nvidia-smi`, `ffmpeg -version`, and ports 5432 / 6379.
2. **Run `setup_windows.bat`** (it runs `setup_windows.ps1`). The script:
   - creates the venv;
   - installs CUDA torch 2.9.1 from the cu128 index, then `requirements.lock.txt` (and falls
     back to `requirements.txt` if that fails);
   - writes `.env` from the Predator preset;
   - creates the `avtodrom` DB;
   - downloads the models and checks CUDA.

   It is re-runnable.
3. **The script is interactive.** It asks for the PostgreSQL password and for the website
   login. These are the user's passwords: let the USER type them in a terminal (e.g. run the
   script in the user's terminal tab). Never type, read back or echo their passwords. If the
   script cannot run interactively, do the steps by hand and let the user put the passwords
   into `.env` themselves.
4. **Verify:**
   - `venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"` prints True;
   - the test suite passes (`venv\Scripts\python -m pytest -q`);
   - `run_worker.bat` + `run_web.bat` start, and http://localhost:8000 opens.
5. **Then the real test:**
   - first, `tools/bench.py` on a real recording with `--imgsz 640,960,1280`, and also
     compare `YOLO_MODEL=yolov8m.pt` against `yolo11m.pt` by running bench twice with a
     different `.env` value;
   - then process a 10-15 min clip whose laps the user counted by hand;
   - compare the counts per car, the «Без пары» number and the photos.

   Report the results plainly.

**Windows parts never executed yet:** `setup_windows.ps1`, the `.bat` launchers that parse
`.env`, the CUDA install, Memurai, and whether the pinned `lapx` wheel installs on Windows.
Expect small first-run fixes there, then fix them in the repo.

## Run and test
```
# macOS
./run_worker.sh        # needs Redis; Postgres per DATABASE_URL in .env
./run_web.sh           # http://localhost:8000
venv/bin/python -m pytest -q                 # whole suite, ~10 s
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
  - a `--models` option for `tools/bench.py`;
  - fine-tuning YOLO on frames of the user's own cars, in case the digits are often not
    visible (decide after the first real test).
