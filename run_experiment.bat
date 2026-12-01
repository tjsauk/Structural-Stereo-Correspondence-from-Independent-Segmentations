@echo off
setlocal
cd /d "%~dp0"
call setup_python.bat
if errorlevel 1 goto failed
%PYTHON_CMD% experiment.py %*
if errorlevel 1 goto failed
echo Experiment finished. See results folder.
pause
exit /b 0
:failed
echo Experiment reported an error. Preserve the results folder and error messages.
pause
exit /b 1
