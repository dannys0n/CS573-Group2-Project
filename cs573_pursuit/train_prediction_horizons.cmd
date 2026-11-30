@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.cmd first to install the project dependencies.
  exit /b 1
)
set "run=%~1"
if not defined run (
  echo Usage: train_prediction_horizons.cmd runs\new-run-name
  exit /b 2
)
".venv\Scripts\python.exe" -u -B helpers\train_final_ppo.py run "%run%" --horizon-sweep
exit /b %errorlevel%
