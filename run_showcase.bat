@echo off
setlocal

cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

set "VENV_DIR=%~dp0.venv"
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"
set "PY312_CMD="

where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
  py -3.12 -c "import sys" >nul 2>nul
  if %ERRORLEVEL% EQU 0 set "PY312_CMD=py -3.12"
)

if not defined PY312_CMD (
  where python >nul 2>nul
  if %ERRORLEVEL% EQU 0 (
    python -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>nul
    if %ERRORLEVEL% EQU 0 set "PY312_CMD=python"
  )
)

if not defined PY312_CMD (
  echo Python 3.12 could not be found. Please install Python 3.12 and run this file again.
  pause
  exit /b 1
)

if not exist "%PYTHON_EXE%" (
  echo [1/5] Creating isolated local virtual environment...
  %PY312_CMD% -m venv "%VENV_DIR%"
)

if not exist "%PYTHON_EXE%" (
  echo Failed to create the local virtual environment.
  pause
  exit /b 1
)

"%PYTHON_EXE%" -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>nul
if errorlevel 1 (
  echo The local virtual environment is not using Python 3.12.
  echo Run repair_showcase_env.bat to rebuild the environment cleanly.
  pause
  exit /b 1
)

echo [2/5] Checking app dependencies...
"%PYTHON_EXE%" -c "import importlib.util, sys; required=['streamlit','plotly','numpy','pandas','PIL']; missing=[m for m in required if importlib.util.find_spec(m) is None]; sys.exit(1 if missing else 0)"
if errorlevel 1 (
  echo [3/5] Installing pinned app dependencies inside the local environment...
  "%PYTHON_EXE%" -m pip install --upgrade pip setuptools wheel
  "%PYTHON_EXE%" -m pip install --upgrade --upgrade-strategy only-if-needed --prefer-binary --only-binary=:all: -r "%~dp0requirements_showcase.txt"
)

echo [4/5] Verifying local runtime isolation...
"%PYTHON_EXE%" -c "import sys, site; print('Python:', sys.version.split()[0]); print('Executable:', sys.executable); print('User site enabled:', site.ENABLE_USER_SITE)"

echo [5/5] Launching Wafer Defect Explorer...
"%PYTHON_EXE%" -m streamlit run "%~dp0showcase_app_v2.py" --server.headless false --browser.gatherUsageStats false

endlocal
