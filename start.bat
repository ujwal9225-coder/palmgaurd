@echo off
title PalmGuard
color 0A

echo ========================================
echo         PalmGuard - Starting Up
echo ========================================
echo.

:: Kill any existing instances first
echo Cleaning up old processes...
taskkill /F /IM python.exe >nul 2>&1
taskkill /F /IM node.exe >nul 2>&1
timeout /t 2 /nobreak >nul

:: Start Backend
echo [1/2] Starting Backend...
start "PalmGuard Backend" cmd /k "cd /d %~dp0 && venv\Scripts\activate.bat && python api.py"
timeout /t 4 /nobreak >nul

:: Start Frontend
echo [2/2] Starting Frontend...
start "PalmGuard Frontend" cmd /k "cd /d %~dp0\frontend && npm run dev"
timeout /t 5 /nobreak >nul

:: Open Browser
echo Opening browser...
start http://localhost:5173

echo.
echo ========================================
echo   PalmGuard is running!
echo   http://localhost:5173
echo ========================================
pause