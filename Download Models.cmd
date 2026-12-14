@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -B download_models.py %*
if errorlevel 1 (
    pause
    exit /b 1
)
pause
