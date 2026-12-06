@echo off
REM Avtodrom Smart - web server (Windows). WEB_HOST / WEB_PORT come from .env:
REM 127.0.0.1 = this laptop only, 0.0.0.0 = whole local network (turn login on!).
cd /d %~dp0
set "HOST=127.0.0.1"
set "PORT=8000"
if exist .env (
  for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do (
    if /i "%%A"=="WEB_HOST" for /f "tokens=1 delims=# " %%V in ("%%B") do set "HOST=%%V"
    if /i "%%A"=="WEB_PORT" for /f "tokens=1 delims=# " %%V in ("%%B") do set "PORT=%%V"
  )
)
echo Starting Avtodrom Smart web on http://%HOST%:%PORT% ...
venv\Scripts\python.exe -m uvicorn web.app:app --host %HOST% --port %PORT%
pause
