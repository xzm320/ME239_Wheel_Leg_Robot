@echo off
setlocal
REM Full mission segment B on both stair sizes (A4 fast schedule on normal rises, top-landing hold).
REM Log: Integration\results\mission2_log.txt
cd /d "%~dp0.."
set "PY=%USERPROFILE%\venvs\me239\Scripts\python.exe"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "LOG=%~dp0results\mission2_log.txt"
echo [%date% %time%] start> "%LOG%"
"%PY%" Integration\mission.py --segment B --terrain 150_300 --video --stairs-schedule fast_sequential>> "%LOG%" 2>&1
"%PY%" Integration\mission.py --segment B --terrain 170_280 --video --stairs-schedule fast_sequential>> "%LOG%" 2>&1
echo [%date% %time%] done>> "%LOG%"
echo Finished. Log: %LOG%
