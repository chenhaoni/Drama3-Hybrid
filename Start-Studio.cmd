@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "NUMBA_NUM_THREADS=1"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv\Scripts\python.exe. Run bootstrap.ps1 first.
  pause
  exit /b 1
)
echo Starting Drama 3 Hybrid Local Studio on http://127.0.0.1:7860 ...
".venv\Scripts\python.exe" -E -s -B -X utf8 -u -m studio_web --host 127.0.0.1 --port 7860 --open
pause
