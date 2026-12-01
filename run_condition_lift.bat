@echo off
setlocal
cd /d "%~dp0"
call setup_python.bat
if errorlevel 1 goto failed
%PYTHON_CMD% analysis\analyze_condition_lift.py %*
if errorlevel 1 goto failed
echo Condition-set lift analysis finished. See the output path above.
pause
exit /b 0
:failed
echo Analysis failed. See the error above.
pause
exit /b 1
