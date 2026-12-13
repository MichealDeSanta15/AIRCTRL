# Quick-start for a fresh clone.
#
# Idempotent: safe to re-run. Creates the venv, installs deps in the order that
# actually resolves (MediaPipe first, then Qt --" see docs/INSTALL.md for why), fetches
# models, and runs the self-check.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root

try {
    $py = Join-Path $root ".venv\Scripts\python.exe"

    if (-not (Test-Path $py)) {
        Write-Host "Creating virtual environment..." -ForegroundColor Cyan
        python -m venv .venv
    }

    Write-Host "Upgrading pip..." -ForegroundColor Cyan
    & $py -m pip install --progress-bar off --upgrade pip setuptools wheel 2>&1 | Out-Null

    Write-Host "Installing MediaPipe (large download, be patient)..." -ForegroundColor Cyan
    & $py -m pip install --progress-bar off --retries 20 --timeout 180 mediapipe
    if ($LASTEXITCODE -ne 0) { throw "mediapipe install failed" }

    Write-Host "Installing Qt, config and pad libraries..." -ForegroundColor Cyan
    & $py -m pip install --progress-bar off --retries 20 --timeout 180 PySide6 PyYAML vgamepad pydantic pytest
    if ($LASTEXITCODE -ne 0) { throw "dependency install failed" }

    Write-Host "Fetching models..." -ForegroundColor Cyan
    & $py "scripts\fetch_models.py"

    Write-Host "Running tests..." -ForegroundColor Cyan
    & $py -m pytest tests -q

    Write-Host ""
    Write-Host "Checking for the ViGEmBus driver..." -ForegroundColor Cyan
    $vigem = Get-Service -Name "ViGEmBus" -ErrorAction SilentlyContinue
    if ($vigem) {
        Write-Host "ViGEmBus is installed ($($vigem.Status))." -ForegroundColor Green
    } else {
        Write-Host "ViGEmBus is NOT installed. Without it AIRCTRL still runs, but falls" -ForegroundColor Yellow
        Write-Host "back to keyboard injection and you lose analog sticks and triggers." -ForegroundColor Yellow
        Write-Host "Install it with (needs admin, then reboot):" -ForegroundColor Yellow
        Write-Host "    powershell -ExecutionPolicy Bypass -File scripts\install_vigem.ps1"
    }

    Write-Host ""
    Write-Host "Setup complete. Verify with:" -ForegroundColor Green
    Write-Host "    .venv\Scripts\python.exe -m airctrl --check"
    Write-Host "Then run:"
    Write-Host "    .venv\Scripts\python.exe -m airctrl"
} finally {
    Pop-Location
}
