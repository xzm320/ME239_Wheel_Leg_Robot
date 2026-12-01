@echo off
setlocal
REM A2 road tests: heading hold, rollover, top speed, suspension comparison. Log: Integration\results\a2_road_log.txt
cd /d "%~dp0.."
set "PY=%USERPROFILE%\venvs\me239\Scripts\python.exe"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "LOG=%~dp0results\a2_road_log.txt"
echo [%date% %time%] start> "%LOG%"
pushd A2_Balance_and_Suspension\code
"%PY%" -m unittest test_controller>> "%LOG%" 2>&1
popd
for %%P in (heading rollover compare topspeed) do (
  "%PY%" A2_Balance_and_Suspension\code\road_tests.py %%P>> "%LOG%" 2>&1
)
echo [%date% %time%] done>> "%LOG%"
echo Finished. Log: %LOG%
