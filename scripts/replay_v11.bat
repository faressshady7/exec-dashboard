@echo off
REM Replays the 75 evaluated v9 briefs with today's prompt and checks (read only, about 60-90 minutes).
REM Resumable: run it again to continue where it stopped. Output: documents\results_replay_<date>_<version>_<tag>\
cd /d "%~dp0.."
set PYTHONPATH=%~dp0..\src
if not exist logs mkdir logs
.venv\Scripts\python.exe scripts\replay_v11.py > logs\replay_v11.log 2>&1
type logs\replay_v11.log
echo.
echo Finished. Type "done" in the Claude chat.
pause
