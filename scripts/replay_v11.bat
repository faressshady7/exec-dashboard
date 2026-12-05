@echo off
REM Final evaluation: replays the 75 v9 days with the final system (brief, pages, options, news). Read only.
REM Resumable: run it again after the model quota resets to finish. Output: documents\results_replay_<date>_<version>_final\
cd /d "%~dp0.."
set PYTHONPATH=%~dp0..\src
if not exist logs mkdir logs
.venv\Scripts\python.exe scripts\replay_v11.py > logs\replay_v11.log 2>&1
type logs\replay_v11.log
echo.
echo Finished. Type "done" in the Claude chat.
pause
