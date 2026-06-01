@echo off
setlocal

cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"

where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
  py -3.12 -c "import PyInstaller" >nul 2>nul
  if %ERRORLEVEL% EQU 0 goto build
)

where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
  python -c "import PyInstaller, sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>nul
  if %ERRORLEVEL% EQU 0 goto build_python
)

echo PyInstaller for Python 3.12 was not found.
echo Install it with:
echo   py -3.12 -m pip install pyinstaller
pause
exit /b 1

:build
py -3.12 -m PyInstaller --noconfirm --clean "%~dp0wafer_defect_launcher.spec"
goto end

:build_python
python -m PyInstaller --noconfirm --clean "%~dp0wafer_defect_launcher.spec"

:end
echo Build finished. Check the dist\WaferDefectExplorerLauncher folder.
endlocal
