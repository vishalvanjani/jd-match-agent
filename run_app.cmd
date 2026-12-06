@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup_project.cmd first.
  pause
  exit /b 1
)
echo Starting JD Match Agent. Your browser opens in about 6 seconds.
echo Keep this window open. Close it to stop the app.
echo.
rem Open the browser only after the server has had time to start.
start "" /min cmd /c "timeout /t 6 > nul & start http://localhost:8000"
".venv\Scripts\python.exe" -m uvicorn app.main:app --port 8000
echo.
echo Server stopped.
pause
