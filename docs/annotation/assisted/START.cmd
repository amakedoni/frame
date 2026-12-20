@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if defined FRAME_REVIEW_PYTHON goto configured
if exist ".review-venv\Scripts\python.exe" (
  set "FRAME_REVIEW_PYTHON=%CD%\.review-venv\Scripts\python.exe"
  goto configured
)
if exist "..\..\..\..\.annotation-venv\Scripts\python.exe" (
  set "FRAME_REVIEW_PYTHON=%CD%\..\..\..\..\.annotation-venv\Scripts\python.exe"
  goto configured
)
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 (
  py -3.12 start_review.py
  goto end
)
py -3.11 -c "import sys" >nul 2>&1
if not errorlevel 1 (
  py -3.11 start_review.py
  goto end
)
python -c "import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))" >nul 2>&1
if not errorlevel 1 (
  set "FRAME_REVIEW_PYTHON=python"
  goto configured
)
echo Install Python 3.12 from python.org and run START.cmd again.
pause
exit /b 1
:configured
"%FRAME_REVIEW_PYTHON%" start_review.py
:end
if errorlevel 1 pause
endlocal
