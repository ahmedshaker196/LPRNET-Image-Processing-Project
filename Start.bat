@echo off
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
"%PY%" -c "from PySide6.QtWidgets import QApplication; import cv2, numpy, torch, scipy" 2>nul
if errorlevel 1 (
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 goto fail
)
"%PY%" -c "import onnxruntime" 2>nul
if errorlevel 1 (
  "%PY%" -m pip install "onnxruntime>=1.18"
  if errorlevel 1 echo Installation failed. LPRNet is still available.
)
"%PY%" app.py
if not errorlevel 1 exit /b
:fail
pause
