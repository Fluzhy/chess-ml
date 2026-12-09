@echo off
REM ===== Optional: try the app on this PC before publishing =====
cd /d "%~dp0.."
echo Opening the app at http://localhost:8000  (close this window to stop it)
start http://localhost:8000
.venv\Scripts\python.exe -m http.server 8000 --directory web
