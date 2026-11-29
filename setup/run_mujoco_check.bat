@echo off
setlocal EnableExtensions
REM ===================================================================
REM  Build the MuJoCo model (00_Shared\model) and check it against the
REM  analytic values (A1 acceptance). Uses the me239 environment and
REM  installs mujoco + imageio there if they are missing.
REM  Log: setup\mujoco_check_log.txt   Results: 00_Shared\model\verify\
REM ===================================================================
set "VENV=%USERPROFILE%\venvs\me239"
set "PY=%VENV%\Scripts\python.exe"
set "LOG=%~dp0mujoco_check_log.txt"
set "MDL=%~dp0..\00_Shared\model"
set "PYTHONIOENCODING=utf-8"
echo [%date% %time%] start> "%LOG%"
if not exist "%PY%" (
  echo The me239 environment was not found. Run setup\install_env_windows.bat first.
  echo me239 venv not found>> "%LOG%"
  pause
  exit /b 1
)
echo [1/3] Checking MuJoCo in the me239 environment ...
"%PY%" -c "import mujoco, imageio, imageio_ffmpeg" >nul 2>&1
if errorlevel 1 (
  echo       Installing mujoco, imageio, imageio-ffmpeg from PyPI. This takes a minute or two.
  "%PY%" -m pip install mujoco imageio imageio-ffmpeg >> "%LOG%" 2>&1
)
"%PY%" -c "import mujoco, numpy; print('MuJoCo', mujoco.__version__, '| NumPy', numpy.__version__)" >> "%LOG%" 2>&1
if errorlevel 1 (
  echo MuJoCo could not be installed. See setup\mujoco_check_log.txt
  pause
  exit /b 1
)
echo [2/3] Building the model ...
"%PY%" "%MDL%\build_mjcf.py" >> "%LOG%" 2>&1
echo [3/3] Checking the model against the analytic values (about a minute) ...
"%PY%" "%MDL%\verify_model.py" >> "%LOG%" 2>&1
echo [%date% %time%] done>> "%LOG%"
echo.
echo Done. Results: 00_Shared\model\verify\   Log: setup\mujoco_check_log.txt
echo To look at the model:  "%PY%" 00_Shared\v2sim.py --terrain stairs_170_280 --pose hang
pause
