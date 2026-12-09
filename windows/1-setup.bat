@echo off
REM ===== Step 1: install everything (run once) =====
cd /d "%~dp0.."
echo.
echo === chess-ml setup ===
echo.

REM --- find Python (AMD's graphics-card version of PyTorch needs Python 3.12) ---
set PY=
py -3.12 --version >nul 2>&1 && set PY=py -3.12
if "%PY%"=="" (
  echo Python 3.12 was not found on this PC.
  echo.
  echo I will open the Python download page now. Download "Python 3.12" for Windows,
  echo run the installer, and TICK THE BOX "Add python.exe to PATH" before clicking Install.
  echo Then double-click this file again.
  start https://www.python.org/downloads/release/python-31210/
  pause
  exit /b 1
)

REM --- create a private Python environment in the .venv folder ---
if not exist .venv\Scripts\python.exe (
  echo Creating the Python environment...
  %PY% -m venv .venv || (echo Could not create the environment. & pause & exit /b 1)
)
set VPY=.venv\Scripts\python.exe
%VPY% -m pip install --upgrade pip >nul
echo Installing the chess and data tools...
%VPY% -m pip install chess zstandard numpy onnx onnxruntime pytest || (echo Install failed. & pause & exit /b 1)

REM --- PyTorch for the AMD graphics card ---
%VPY% -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if errorlevel 1 (
  echo.
  echo ================================================================
  echo  ONE MANUAL STEP: install PyTorch for your AMD graphics card
  echo ================================================================
  echo  1. Make sure your AMD graphics driver is up to date
  echo     ^(AMD Software: Adrenalin Edition - "Check for updates"^).
  echo  2. I am opening AMD's PyTorch page in your browser now.
  echo     Find the "pip install" commands on that page.
  echo  3. In the NEW black window that opens, paste those commands
  echo     ^(right-click pastes^) and press Enter. Wait until it finishes.
  echo  4. Close that window and double-click 1-setup.bat again.
  echo ================================================================
  start https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html
  start "Paste the AMD pip install commands here" cmd /k ".venv\Scripts\activate.bat && echo Paste AMD's pip install commands here, press Enter, then close this window."
  pause
  exit /b 1
)

echo.
echo Checking the graphics card...
%VPY% -m training.device
echo.
echo ================================================================
echo  Setup finished! If the line above mentions your Radeon card,
echo  you're ready. Next: double-click 2-get-data.bat
echo ================================================================
pause
