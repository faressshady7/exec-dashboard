@echo off
REM Read-only export of the thesis Chapter 5 numbers to documents\results_<date>\
cd /d "%~dp0.."
if not exist logs mkdir logs
.venv\Scripts\python.exe scripts\export_thesis_results.py > logs\export_results.log 2>&1
type logs\export_results.log
echo.
echo Finished. Type "done" in the Claude chat.
pause
