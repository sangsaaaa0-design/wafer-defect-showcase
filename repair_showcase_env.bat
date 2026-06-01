@echo off
setlocal

cd /d "%~dp0"

echo This will delete the local .venv folder and rebuild the app environment from scratch.
echo Use this only if the first-run setup failed or package compatibility looks broken.
choice /C YN /M "Continue"
if errorlevel 2 (
  echo Cancelled.
  exit /b 0
)

if exist "%~dp0.venv" (
  echo Removing the old local environment...
  rmdir /s /q "%~dp0.venv"
)

echo Rebuilding the local environment...
call "%~dp0run_showcase.bat"

endlocal
