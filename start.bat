@echo off
echo Starting SymptomSense Zero-Config Setup...

:: Check if Docker is running
docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo Docker is not running! Please start Docker Desktop and try again.
    pause
    exit /b
)

echo Docker is running. Starting services...
docker-compose up --build

pause
