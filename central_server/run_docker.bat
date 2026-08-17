@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo   JW FYP - Central Server Docker Launcher
echo ==========================================
echo.

where docker >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker is not installed or is not in PATH.
    echo Install/start Docker Desktop, then run this file again.
    pause
    exit /b 1
)

docker info >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker Desktop is not running.
    echo Start Docker Desktop, then run this file again.
    pause
    exit /b 1
)

if not exist "model" mkdir "model"
if not exist "runtime" mkdir "runtime"

dir /b "model\*.pth" "model\*.pt" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] No .pth or .pt checkpoints were found in the model folder.
    echo The dashboard can start, but pretrained-model functions will not work until models are added and the image is rebuilt.
    echo.
)

echo Building and starting the central server...
echo Dashboard: http://localhost:8501
echo Flower port: 8080
echo Heartbeat API port: 5000
echo.

docker compose up --build

if errorlevel 1 (
    echo.
    echo [ERROR] Docker Compose exited with an error.
    pause
    exit /b 1
)
