@echo off
setlocal
cd /d "%~dp0"
call setup_python.bat
if errorlevel 1 goto failed
%PYTHON_CMD% viewer.py %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo Simulation could not start. See error above.
pause
exit /b 1
