@echo off
setlocal
cd /d "%~dp0"
where.exe pythonw.exe >nul 2>&1
if errorlevel 1 (
  echo Python 3.10+ is required. Please install Python and enable pythonw.exe on PATH.
  pause
  exit /b 1
)
start "" pythonw.exe -I -X utf8 "%~dp0scripts\v11_connect.py"
exit /b 0
