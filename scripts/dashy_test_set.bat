@echo off
REM Runs the fixed Dashy test set (36 chat calls, about 15-25 minutes). Read-only chat account.
cd /d "%~dp0.."
set PYTHONPATH=%~dp0..\src
if not exist logs mkdir logs
.venv\Scripts\python.exe scripts\dashy_test_set.py > logs\dashy_test.log 2>&1
type logs\dashy_test.log
echo.
echo Finished.
pause
