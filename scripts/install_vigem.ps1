# Install ViGEmBus --" the virtual Xbox 360 controller driver.
#
# ViGEmBus is what lets AIRCTRL present itself to Windows as a real controller, which
# is the only way to get analog sticks and triggers into an unmodified game.

$ErrorActionPreference = "Stop"

$isAdmin = ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(`
    [Security.Principal.WindowsBuiltInRole]::Administrator)

if (-not $isAdmin) {
    Write-Host "Requesting administrator rights..." -ForegroundColor Yellow
    Start-Process powershell -Verb RunAs -ArgumentList "-ExecutionPolicy Bypass -File `"$PSCommandPath`""
    exit
}

$url = "https://github.com/nefarius/ViGEmBus/releases/download/v1.22.0/ViGEmBus_1.22.0_x64_x86_arm64.exe"
$tmp = Join-Path $env:TEMP "ViGEmBus_setup.exe"

Write-Host "Checking whether ViGEmBus is already installed..." -ForegroundColor Cyan
$existing = Get-PnpDevice -Class System -ErrorAction SilentlyContinue |
    Where-Object { $_.FriendlyName -like "*ViGEm*" }

if ($existing) {
    Write-Host "ViGEmBus appears to be installed:" -ForegroundColor Green
    $existing | Format-Table Status, FriendlyName -AutoSize
    $answer = Read-Host "Reinstall anyway? (y/N)"
    if ($answer -ne "y") { exit 0 }
}

Write-Host "Downloading ViGEmBus installer..." -ForegroundColor Cyan
try {
    Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing
} catch {
    Write-Host "Download failed: $_" -ForegroundColor Red
    Write-Host "Get it manually from https://github.com/nefarius/ViGEmBus/releases" -ForegroundColor Yellow
    exit 1
}

Write-Host "Running installer (silent)..." -ForegroundColor Cyan
$proc = Start-Process -FilePath $tmp -ArgumentList "/quiet /norestart" -Wait -PassThru
Write-Host "Installer exit code: $($proc.ExitCode)"

Remove-Item $tmp -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "Done. REBOOT before using AIRCTRL." -ForegroundColor Green
Write-Host "After rebooting, verify with:" -ForegroundColor Cyan
Write-Host "    .venv\Scripts\python.exe -m airctrl --check"
