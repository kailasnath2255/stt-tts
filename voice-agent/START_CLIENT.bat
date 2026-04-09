@echo off
REM 🖥️ Windows Voice Agent Client Launcher
REM Run this to start the client on your Windows laptop

setlocal enabledelayedexpansion

echo.
echo ========================================
echo ^🎤 VOICE AGENT CLIENT - WINDOWS LAUNCHER
echo ========================================
echo.

REM Check if venv exists
if not exist ".\venv" (
    echo ⚠️  Virtual environment not found!
    echo Creating venv...
    python -m venv venv
)

REM Activate venv
echo 📦 Activating virtual environment...
call .\venv\Scripts\activate.bat

REM Install dependencies
echo.
echo 📥 Installing client dependencies...
    pip install -q requests sounddevice soundfile rich pyttsx3 librosa scipy numpy 2>nul
if %errorlevel% neq 0 (
    echo ⚠️  Some dependencies had issues, continuing anyway...
)

REM Check mic
echo.
echo 🎤 Checking microphone...
python -c "import sounddevice; print('✅ Microphone detected!')" 2>nul || (
    echo ⚠️  Unable to verify microphone
)

REM Start client
echo.
echo ========================================
echo ^✅ Starting Voice Agent Client...
echo ========================================
echo.

python client_app.py

if %errorlevel% neq 0 (
    echo.
    echo ⚠️  Client error. Press any key to see more details...
    pause
)

pause
