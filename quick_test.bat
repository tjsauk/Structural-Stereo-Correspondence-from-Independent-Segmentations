@echo off
setlocal
cd /d "%~dp0"
call setup_python.bat
if errorlevel 1 goto failed
%PYTHON_CMD% experiment.py --runs 1 --seconds 10 --chunk 100
if errorlevel 1 goto failed
echo Short data recording test complete.
pause
exit /b 0
:failed
echo Test failed. See error above.
pause
exit /b 1
