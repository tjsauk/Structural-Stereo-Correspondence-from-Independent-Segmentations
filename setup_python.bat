@echo off
rem Called from launch scripts; use installed Python directly (no venv or sandbox).
set "PYTHON_CMD="
py -3 -c "import sys; assert sys.version_info >= (3,10)" >nul 2>nul
if not errorlevel 1 set "PYTHON_CMD=py -3"
if not defined PYTHON_CMD (
    python -c "import sys; assert sys.version_info >= (3,10)" >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=python"
)
if not defined PYTHON_CMD (
    echo ERROR: Install Python 3.10 or newer from python.org and enable Add Python to PATH.
    exit /b 1
)
%PYTHON_CMD% -c "import numpy, scipy, matplotlib, ezdxf, networkx" >nul 2>nul
if errorlevel 1 (
    echo Installing required Python packages into the installed Python environment...
    %PYTHON_CMD% -m pip install -r requirements.txt
    if errorlevel 1 exit /b 1
)
set "PYTHONHASHSEED=0"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
exit /b 0
