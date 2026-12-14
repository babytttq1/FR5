@echo off
setlocal
set "ROOT=%~dp0"
if not defined FR5_POINT_PYTHON set "FR5_POINT_PYTHON=%ROOT%.venv\Scripts\python.exe"
if not exist "%FR5_POINT_PYTHON%" (
    echo Please run setup.cmd first or set FR5_POINT_PYTHON.
    pause
    exit /b 1
)
"%FR5_POINT_PYTHON%" -X utf8 -B "%ROOT%fr5_points.py" menu
if errorlevel 1 (
    pause
    exit /b 1
)
