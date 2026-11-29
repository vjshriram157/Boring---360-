@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

title Boring360 Studio Launcher

echo.
echo ============================================================
echo   BORING360 360 STUDIO - LOCAL SERVER + PUBLIC TUNNEL
echo ============================================================
echo.

if not exist "%~dp0venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at:
    echo         %~dp0venv\Scripts\python.exe
    echo Please create the venv first before starting Boring360 Studio.
    pause
    exit /b 1
)

set "PORT=8000"
set "PYTHONIOENCODING=utf-8"
set "CLOUDFLARED_BIN="

where cloudflared >nul 2>&1
if %ERRORLEVEL%==0 (
    set "CLOUDFLARED_BIN=cloudflared"
) else if exist "%~dp0bin\cloudflared.exe" (
    set "CLOUDFLARED_BIN=%~dp0bin\cloudflared.exe"
) else if exist "%~dp0cloudflared.exe" (
    set "CLOUDFLARED_BIN=%~dp0cloudflared.exe"
) else (
    echo [INFO] cloudflared not found. Downloading cloudflared-windows-amd64.exe locally...
    if not exist "%~dp0bin" mkdir "%~dp0bin"
    powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe' -OutFile '%~dp0bin\cloudflared.exe'"
    if errorlevel 1 (
        echo [ERROR] Failed to download cloudflared-windows-amd64.exe.
        echo         Check your internet connection or install cloudflared manually.
        pause
        exit /b 1
    )
    set "CLOUDFLARED_BIN=%~dp0bin\cloudflared.exe"
    echo [OK] Downloaded cloudflared to %~dp0bin\cloudflared.exe
)

echo [1/3] Starting Boring360 stitching server on http://127.0.0.1:%PORT% ...
start "Boring360 Studio Server (Port %PORT%)" /min "%~dp0venv\Scripts\python.exe" "%~dp0app.py"

echo [2/3] Waiting for local studio server to become ready...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ready=$false; for($i=0;$i -lt 30;$i++){ try { $r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2; if($r.StatusCode -eq 200){ $ready=$true; break } } catch {}; Start-Sleep -Milliseconds 700 }; if(-not $ready){ Write-Host '[WARN] Server took longer than expected to respond on :8000; continuing tunnel startup...' }"

echo [3/3] Opening public HTTPS Cloudflare Tunnel to http://127.0.0.1:%PORT% ...
echo       Keep this window open while capturing panoramas. Press Ctrl+C to stop.
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command "$printed=$false; & '%CLOUDFLARED_BIN%' tunnel --url http://127.0.0.1:%PORT% --no-autoupdate 2>&1 | ForEach-Object { $line = $_.ToString(); Write-Host $line; if (-not $printed -and $line -match '(https://[a-z0-9-]+\.trycloudflare\.com)') { $url = $Matches[1]; $printed = $true; Write-Host ''; Write-Host '============================================================' -ForegroundColor Yellow; Write-Host '  BORING360 LIVE HTTPS STUDIO URL:' -ForegroundColor Yellow; Write-Host ('  ' + $url) -ForegroundColor Green; Write-Host '  Paste this URL in the app menu -> Studio Server URL' -ForegroundColor Yellow; Write-Host '============================================================' -ForegroundColor Yellow; Write-Host '' } }"

echo.
echo [INFO] Tunnel stopped. Close the "Boring360 Studio Server (Port %PORT%)" window to stop the backend.
pause
