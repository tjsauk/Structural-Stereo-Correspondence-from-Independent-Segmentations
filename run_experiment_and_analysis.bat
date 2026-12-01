@echo off
setlocal
cd /d "%~dp0"
call setup_python.bat
if errorlevel 1 goto failed
%PYTHON_CMD% run_all.py
if errorlevel 1 goto failed
echo Experiment and analysis complete.
pause
exit /b 0
:failed
echo Failed or incomplete. Inspect the console and result folders.
pause
exit /b 1
