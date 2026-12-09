@echo off
REM ===== Step 2: download chess games and prepare them (run once, ~15-30 minutes) =====
cd /d "%~dp0.."
if not exist .venv\Scripts\python.exe (echo Run 1-setup.bat first. & pause & exit /b 1)
set VPY=.venv\Scripts\python.exe
echo Downloading about 2 GB of games from Lichess (you can leave this running)...
%VPY% -m data.download --month 2026-11 --max-mb 2000 || (echo Download failed - check your internet and run this file again, it continues where it stopped. & pause & exit /b 1)
echo.
echo Preparing the games for training...
%VPY% -m data.process data\raw\lichess_2026-11.first2000MB.pgn.zst --max-games 0 || (echo Processing failed. & pause & exit /b 1)
echo.
echo Done! Next: double-click 3-train.bat
pause
