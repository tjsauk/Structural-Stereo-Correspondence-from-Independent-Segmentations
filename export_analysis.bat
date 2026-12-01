@echo off
setlocal
cd /d "%~dp0"
call setup_python.bat
if errorlevel 1 goto failed
%PYTHON_CMD% export_analysis.py %*
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Export failed. Preserve your original result folder.
pause
exit /b 1
