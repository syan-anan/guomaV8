@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

REM === syandaV8 Windows Launcher (self-contained runtime) ===
cd /d "%~dp0"

if not exist "runtime\python\python.exe" (
    echo [ERROR] runtime\python\python.exe missing.
    pause >nul
    exit /b 1
)

rem Rejoin split large runtime files when starting from a GitHub clone.
"runtime\python\python.exe" -X utf8 runtime\join.py
if errorlevel 1 (
    echo [ERROR] runtime join failed.
    pause >nul
    exit /b 1
)

REM Load .env vars
if exist ".env" (
    for /F "tokens=1,2 delims==" %%a in (.env) do (
        set "key=%%a"
        set "val=%%b"
        set !key!=!val!
    )
)

if not defined PORT set PORT=15666
if not defined HOST set HOST=0.0.0.0

set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%~dp0runtime\site-packages"

echo syandaV8 D21 on !HOST!:!PORT!
echo Checking solver registry...

"runtime\python\python.exe" -X utf8 -s run.py

echo.
echo Service stopped.
pause >nul