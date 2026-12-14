@echo off
setlocal
set "ROOT=%~dp0..\"
if not defined FR5_VISION_PYTHON set "FR5_VISION_PYTHON=%ROOT%.venv\Scripts\python.exe"
if not exist "%FR5_VISION_PYTHON%" (
    echo Please run setup.cmd first or set FR5_VISION_PYTHON.
    pause
    exit /b 1
)
"%FR5_VISION_PYTHON%" -X utf8 -B "%ROOT%camera_calibration\fr5_camera_calibration.py" %*
if errorlevel 1 (
    pause
    exit /b 1
)
