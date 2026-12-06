@echo off
REM Avtodrom Smart - processing worker (Windows). SimpleWorker: no fork() on Windows.
REM REDIS_URL / RQ_QUEUE_NAME come from .env (defaults: local Memurai, queue avtodrom).
cd /d %~dp0
set "REDIS=redis://localhost:6379/0"
set "QUEUE=avtodrom"
if exist .env (
  for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do (
    if /i "%%A"=="REDIS_URL" for /f "tokens=1 delims=# " %%V in ("%%B") do set "REDIS=%%V"
    if /i "%%A"=="RQ_QUEUE_NAME" for /f "tokens=1 delims=# " %%V in ("%%B") do set "QUEUE=%%V"
  )
)
echo Starting worker on queue '%QUEUE%' (redis: %REDIS%) ...
venv\Scripts\rq.exe worker --worker-class rq.SimpleWorker --url %REDIS% %QUEUE%
pause
