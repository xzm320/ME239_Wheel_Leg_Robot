@echo off
setlocal
cd /d "%~dp0.."
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Python environment missing. Create .venv and install A4_Stair_Climbing\requirements.txt.
  exit /b 1
)
"%PY%" A4_Stair_Climbing\code\test_contact_sequence.py
if errorlevel 1 exit /b 1
for %%T in (150_300 170_280) do (
  "%PY%" A4_Stair_Climbing\code\validate_stairs.py --terrain %%T
  if errorlevel 1 exit /b 1
  "%PY%" A4_Stair_Climbing\code\certify_contacts.py --terrain %%T
  if errorlevel 1 exit /b 1
  "%PY%" A4_Stair_Climbing\code\render_recording.py --terrain %%T
  if errorlevel 1 exit /b 1
)
"%PY%" A4_Stair_Climbing\code\plot_validation.py
if errorlevel 1 exit /b 1
"%PY%" A4_Stair_Climbing\code\audit_recording.py
if errorlevel 1 exit /b 1
"%PY%" A4_Stair_Climbing\code\check_k3_margin.py
if errorlevel 1 exit /b 1
"%PY%" A4_Stair_Climbing\code\compare_posture.py
if errorlevel 1 exit /b 1
"%PY%" A4_Stair_Climbing\code\build_report.py
if errorlevel 1 exit /b 1
"%PY%" A4_Stair_Climbing\code\export_keyframes.py
if errorlevel 1 exit /b 1
"%PY%" A4_Stair_Climbing\code\package_delivery.py
if errorlevel 1 exit /b 1
echo Results are in A4_Stair_Climbing\results. Read the acceptance report for pass/fail details.
