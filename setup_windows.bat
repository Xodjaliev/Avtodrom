@echo off
REM Double-click to install / repair Avtodrom Smart on Windows (runs setup_windows.ps1).
cd /d %~dp0
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1"
echo.
pause
