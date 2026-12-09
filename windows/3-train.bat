@echo off
REM ===== Step 3: train the engine on the graphics card =====
REM Takes hours. You can close this window any time: double-click this file again
REM and it continues where it stopped. "eta" in the output = minutes left.
cd /d "%~dp0.."
if not exist data\processed\train (echo Run 2-get-data.bat first. & pause & exit /b 1)
.venv\Scripts\python.exe -m training.train --data data\processed --out runs\big --blocks 10 --filters 128 --batch 2048 --steps 60000 --warmup 1000
echo.
echo Training stopped or finished. When it says "done", double-click 4-publish-model.bat
pause
