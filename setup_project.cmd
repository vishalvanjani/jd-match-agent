@echo off
setlocal
cd /d "%~dp0"
set "VPY=%~dp0.venv\Scripts\python.exe"

where py > nul 2>&1 && (set "PY=py") || (set "PY=python")

echo Setting up virtual environment and dependencies...
if not exist "%VPY%" "%PY%" -m venv .venv
"%VPY%" -m pip install --upgrade pip -q
"%VPY%" -m pip install -r requirements-dev.txt -q

echo Running test suite...
"%VPY%" -m pytest -q

echo Setup complete. Run run_app.cmd to start the server.
pause
