@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.cmd first to install the project dependencies.
  exit /b 1
)
".venv\Scripts\python.exe" -u -B helpers\play_pursuit.py %*
if errorlevel 1 pause
