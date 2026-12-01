@echo off
setlocal
REM Integration checks: unit tests, re-runs of A2/A3/A4, full mission, landing reproducer.
REM Uses the me239 environment (needs osqp for A4). Log: Integration\results\run_all_log.txt
REM Takes about 25 minutes. Results go to Integration\results only.
cd /d "%~dp0.."
set "PY=%USERPROFILE%\venvs\me239\Scripts\python.exe"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "LOG=%~dp0results\run_all_log.txt"
if not exist "%~dp0results" mkdir "%~dp0results"
echo [%date% %time%] start> "%LOG%"
"%PY%" Integration\check_env.py>> "%LOG%" 2>&1
echo == unit tests A2 / A3 / A4>> "%LOG%"
pushd A2_Balance_and_Suspension\code
"%PY%" -m unittest test_controller>> "%LOG%" 2>&1
popd
"%PY%" -m unittest discover -s A3_Mode_Switching\code>> "%LOG%" 2>&1
pushd A4_Stair_Climbing\code
"%PY%" -m unittest test_contact_sequence>> "%LOG%" 2>&1
popd
echo == re-run committed cases>> "%LOG%"
"%PY%" Integration\reproduce.py a2>> "%LOG%" 2>&1
"%PY%" Integration\reproduce.py a3>> "%LOG%" 2>&1
"%PY%" Integration\reproduce.py a4 --terrain 170_280>> "%LOG%" 2>&1
echo == mission>> "%LOG%"
"%PY%" Integration\mission.py --segment A>> "%LOG%" 2>&1
"%PY%" Integration\mission.py --segment B --terrain 170_280 --video>> "%LOG%" 2>&1
"%PY%" Integration\mission.py --segment B --terrain 150_300 --video>> "%LOG%" 2>&1
echo == last rise onto the landing>> "%LOG%"
"%PY%" Integration\stair_trial.py --terrain 170_280 --start landing --top-landing>> "%LOG%" 2>&1
"%PY%" Integration\stair_trial.py --terrain 150_300 --start landing --top-landing>> "%LOG%" 2>&1
echo [%date% %time%] done>> "%LOG%"
echo Finished. Log: %LOG%
