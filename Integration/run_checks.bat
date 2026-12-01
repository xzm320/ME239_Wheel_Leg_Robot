@echo off
setlocal
REM Quick checks after the A2/A4 changes. Log: Integration\results\checks_log.txt
cd /d "%~dp0.."
set "PY=%USERPROFILE%\venvs\me239\Scripts\python.exe"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "LOG=%~dp0results\checks_log.txt"
echo [%date% %time%] start> "%LOG%"
pushd A2_Balance_and_Suspension\code
"%PY%" -m unittest test_controller>> "%LOG%" 2>&1
popd
"%PY%" -m unittest discover -s A3_Mode_Switching\code>> "%LOG%" 2>&1
pushd A4_Stair_Climbing\code
"%PY%" -m unittest test_contact_sequence>> "%LOG%" 2>&1
popd
"%PY%" -c "import sys; sys.path.insert(0, r'A4_Stair_Climbing\code'); import planner, stair_sequence, inspect; print(inspect.signature(stair_sequence.StairSequence.__init__))">> "%LOG%" 2>&1
"%PY%" -c "import ast; [ast.parse(open(f, encoding='utf-8').read()) for f in (r'Integration\mission.py', r'Integration\stair_trial.py')]; print('integration scripts parse')">> "%LOG%" 2>&1
echo [%date% %time%] done>> "%LOG%"
