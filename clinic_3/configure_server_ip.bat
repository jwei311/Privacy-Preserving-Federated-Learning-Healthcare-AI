@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
echo Configure the CENTRAL SERVER address used by Clinic 3.
echo Example: 192.168.1.100
echo.
set /p CENTRAL_IP=Central server IP or hostname: 
if not defined CENTRAL_IP (
    echo [ERROR] Address cannot be empty.
    pause
    exit /b 1
)
> ".env" echo CENTRAL_SERVER_HOST=!CENTRAL_IP!
echo.
echo Saved: CENTRAL_SERVER_HOST=!CENTRAL_IP!
echo Run run_docker.bat to start Clinic 3.
pause
