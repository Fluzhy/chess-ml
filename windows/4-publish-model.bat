@echo off
REM ===== Step 4: put your trained engine into the app =====
cd /d "%~dp0.."
if not exist runs\big\last.pt (echo No trained model found yet - run 3-train.bat first. & pause & exit /b 1)
.venv\Scripts\python.exe -m training.export_onnx runs\big\last.pt web\model\model.onnx || (echo Export failed. & pause & exit /b 1)
echo.
echo ================================================================
echo  Your engine is now in the app folder. To put it online:
echo   1. Open GitHub Desktop.
echo   2. You will see "web/model/model.onnx" as changed.
echo   3. Type a summary like "My GPU model", click "Commit to main".
echo   4. Click "Push origin" at the top.
echo  A few minutes later the website (and your iPhone app) has it.
echo ================================================================
pause
