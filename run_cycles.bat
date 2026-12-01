@echo off
setlocal
cd /d "%~dp0"
call setup_python.bat
if errorlevel 1 goto failed
%PYTHON_CMD% analyze_paper.py --cycles-only %*
if errorlevel 1 goto failed
echo Analysis finished. See paper_analysis/index.html in the experiment directory.
pause
exit /b 0
:failed
echo Analysis failed. See the error above. No existing results were overwritten.
pause
exit /b 1
