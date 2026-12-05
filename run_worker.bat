@echo off
REM Avtodrom Smart - processing worker (Windows). SimpleWorker: no fork() on Windows.
cd /d %~dp0
echo Starting worker on queue 'avtodrom' ...
venv\Scripts\rq.exe worker --worker-class rq.SimpleWorker --url redis://localhost:6379/0 avtodrom
