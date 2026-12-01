@echo off
setlocal
title FitForge Local Development Launcher

echo ========================================================
echo   FitForge — Starting Backend (FastAPI) ^& Frontend (Vite)
echo ========================================================

cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .\venv\Scripts\python.exe
    pause
    exit /b 1
)

if not exist "backend\.env" (
    if exist "backend\.env.example" (
        echo [INFO] Creating backend\.env from backend\.env.example ...
        copy /Y "backend\.env.example" "backend\.env" >nul
    )
)

echo [1/2] Launching FastAPI Backend on http://localhost:8000 ...
start "FitForge Backend (FastAPI)" cmd /k "cd /d "%~dp0backend" && "%~dp0venv\Scripts\python.exe" -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"

echo [2/2] Launching React Vite Frontend on http://localhost:5173 ...
start "FitForge Frontend (Vite)" cmd /k "cd /d "%~dp0frontend" && (if not exist node_modules npm install) && npm run dev"

echo.
echo Both servers are launching in separate terminal windows:
echo   - Backend API ^& Docs: http://localhost:8000/docs
echo   - Frontend App:       http://localhost:5173
echo.
pause
