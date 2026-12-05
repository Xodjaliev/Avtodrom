@echo off
REM Avtodrom Smart - web server (Windows)
cd /d %~dp0
echo Starting Avtodrom Smart web on 0.0.0.0:8000 ...
venv\Scripts\python.exe -m uvicorn web.app:app --host 0.0.0.0 --port 8000
