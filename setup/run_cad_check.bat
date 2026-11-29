@echo off
setlocal EnableExtensions
REM Re-run the CAD build + interference check for the three poses, using the me239 environment.
REM Log: cad_check_log.txt next to this file. Results: 00_Shared\CAD\generated
set "VENV=%USERPROFILE%\venvs\me239"
set "LOG=%~dp0cad_check_log.txt"
set "CAD=%~dp0..\00_Shared\CAD"
echo [%date% %time%] start> "%LOG%"
"%VENV%\Scripts\python.exe" -c "import cadquery; print('CadQuery', cadquery.__version__)" >> "%LOG%" 2>&1
pushd "%CAD%"
for %%p in (stand compact hang) do (
  echo Building pose %%p ...
  echo ---- build_robot_v2.py --pose %%p>> "%LOG%"
  "%VENV%\Scripts\python.exe" build_robot_v2.py --out generated --pose %%p >> "%LOG%" 2>&1
)
popd
echo [%date% %time%] done>> "%LOG%"
echo.
echo Done. Results: 00_Shared\CAD\generated   Log: setup\cad_check_log.txt
pause
