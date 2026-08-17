@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

echo ==========================================
echo   JW FYP - Clinic 1 Docker Launcher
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

if not exist "data" (
    echo [ERROR] data folder is missing: %~dp0data
    pause
    exit /b 1
)

if not exist "metadata.csv" (
    echo [ERROR] metadata.csv is missing: %~dp0metadata.csv
    pause
    exit /b 1
)

dir /b /s "data\*" 2>nul | findstr . >nul
if errorlevel 1 (
    echo [ERROR] The data folder is empty. Add this clinic's image files before starting.
    pause
    exit /b 1
)

if not exist "model" mkdir "model"

if not exist "model\clinic_1_model.pth" (
    echo [ERROR] Missing model\clinic_1_model.pth
    echo Put the Clinic 1 local checkpoint in the model folder before building.
    pause
    exit /b 1
)

if not exist "model\federated_models.pth" (
    echo [ERROR] Missing model\federated_models.pth
    echo Put the federated checkpoint in the model folder before building.
    pause
    exit /b 1
)

if not exist ".env" (
    echo This clinic needs the CENTRAL SERVER PC address.
    echo Example: 192.168.1.100
    echo.
    set /p CENTRAL_IP=Enter central server IP or hostname: 
    if not defined CENTRAL_IP (
        echo [ERROR] Central server address cannot be empty.
        pause
        exit /b 1
    )
    > ".env" echo CENTRAL_SERVER_HOST=!CENTRAL_IP!
    echo Created .env for Clinic 1.
    echo.
)

echo Building and starting Clinic 1...
echo Dashboard: http://localhost:8501
echo.

docker compose up --build

if errorlevel 1 (
    echo.
    echo [ERROR] Docker Compose exited with an error.
    pause
    exit /b 1
)
