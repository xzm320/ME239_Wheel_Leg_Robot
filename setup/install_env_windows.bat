@echo off
setlocal EnableExtensions
REM ===================================================================
REM  ME239 V2 project: Python environment for Windows
REM  Python 3.12 venv + CadQuery + NumPy / SciPy / Matplotlib
REM  The venv lives in %USERPROFILE%\venvs\me239 (outside the project
REM  folder, so hundreds of MB of packages are not synced to teammates).
REM  After installing, it runs build_robot_v2.py for the three poses.
REM  Log: install_log.txt next to this file.
REM ===================================================================
set "VENV=%USERPROFILE%\venvs\me239"
set "LOG=%~dp0install_log.txt"
set "CAD=%~dp0..\00_Shared\CAD"
echo [%date% %time%] start> "%LOG%"

echo [1/4] Looking for Python 3.12 ...
set "PYEXE="
for /f "delims=" %%i in ('py -3.12 -c "import sys;print(sys.executable)" 2^>nul') do set "PYEXE=%%i"
if not defined PYEXE if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PYEXE if exist "C:\Program Files\Python312\python.exe" set "PYEXE=C:\Program Files\Python312\python.exe"
if not defined PYEXE (
  echo Python 3.12 not found.>> "%LOG%"
  echo Python 3.12 not found. CadQuery's pip package needs Python 3.9-3.12.
  pause
  exit /b 1
)
echo Using %PYEXE%>> "%LOG%"
echo       %PYEXE%

echo [2/4] Creating the environment in %VENV% ...
if not exist "%VENV%\Scripts\python.exe" "%PYEXE%" -m venv "%VENV%" >> "%LOG%" 2>&1
if not exist "%VENV%\Scripts\python.exe" (
  echo Could not create the environment. See install_log.txt
  pause
  exit /b 1
)

echo [3/4] Downloading and installing CadQuery, NumPy, SciPy, Matplotlib from PyPI.
echo       This can take several minutes; the window stays quiet while pip works.
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip >> "%LOG%" 2>&1
"%VENV%\Scripts\python.exe" -m pip install cadquery numpy scipy matplotlib >> "%LOG%" 2>&1
"%VENV%\Scripts\python.exe" -c "import cadquery, numpy, scipy, matplotlib; print('CadQuery', cadquery.__version__, '| NumPy', numpy.__version__)" >> "%LOG%" 2>&1
if errorlevel 1 (
  echo Install failed. See install_log.txt
  pause
  exit /b 1
)
echo       OK

echo [4/4] Building the CAD model for the three poses (stand / compact / hang) ...
pushd "%CAD%"
for %%p in (stand compact hang) do (
  echo       pose %%p
  echo ---- build_robot_v2.py --pose %%p>> "%LOG%"
  "%VENV%\Scripts\python.exe" build_robot_v2.py --out generated --pose %%p >> "%LOG%" 2>&1
)
popd
echo [%date% %time%] done>> "%LOG%"
echo.
echo Done. Results: 00_Shared\CAD\generated   Log: setup\install_log.txt
echo To use this environment later:  %VENV%\Scripts\activate
pause
