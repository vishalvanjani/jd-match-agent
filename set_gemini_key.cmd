@echo off
setlocal
cd /d "%~dp0"
echo.
echo Paste your Gemini API key (Ctrl+V or right-click), then press Enter:
set /p "KEY="
if "%KEY%"=="" (
  echo No key entered. Nothing was changed.
  pause
  exit /b 1
)
if not exist ".env" copy /y ".env.example" ".env" > nul
powershell -NoProfile -Command "$k=$env:KEY.Trim(); $c=Get-Content '.env'; $c=$c -replace '^GEMINI_API_KEY=.*$', ('GEMINI_API_KEY='+$k); Set-Content -Path '.env' -Value $c -Encoding ascii"
set "KEY="
echo Saved GEMINI_API_KEY to .env.
pause
