@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -X utf8 -B offline_check.py
if errorlevel 1 goto fail
echo Offline setup complete. See README.md for vision modules.
pause
exit /b 0
:fail
echo Setup failed. Check Python 3.11 x64 and the Windows Python launcher.
pause
exit /b 1
