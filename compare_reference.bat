@echo off
setlocal
cd /d "%~dp0"
call setup_python.bat
if errorlevel 1 goto failed
if "%~1"=="" (
  echo Drag an analyzed experiment folder onto compare_reference.bat.
  pause
  exit /b 1
)
%PYTHON_CMD% compare_reference.py %*
if errorlevel 1 goto failed
pause
exit /b 0
:failed
pause
exit /b 1
