# Captcha Solver — Windows launcher
# Usage: powershell -ExecutionPolicy Bypass -File .\start.ps1
#        .\start.ps1 -NoInstall    (reuse existing .venv)
param(
    [switch]$NoInstall
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "[start] creating virtualenv ..."
    $sys = (Get-Command python -ErrorAction SilentlyContinue)
    if (-not $sys) { throw "python not found in PATH" }
    & python -m venv .venv
    if (-not (Test-Path $py)) { throw "venv creation failed" }
    $NoInstall = $false
}

if (-not $NoInstall) {
    Write-Host "[start] installing runtime dependencies ..."
    & $py -m pip install --upgrade pip -q
    & $py -m pip install -r requirements-runtime.txt -q
}

Write-Host "[start] launching service ..."
& $py run.py
