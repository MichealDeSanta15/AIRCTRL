# Verify a built AIRCTRL executable actually works.
#
# Nuitka produces an exe that builds cleanly and then fails at runtime when a ctypes
# native library or a mediapipe data file is missing. Every packaging bug found during
# development had that shape, so the build log is not evidence - running the exe is.
#
# Usage:
#     powershell -ExecutionPolicy Bypass -File scripts\verify_build.ps1
#     powershell -ExecutionPolicy Bypass -File scripts\verify_build.ps1 -Exe build\main.dist\AIRCTRL.exe

param(
    [string]$Exe = "build\AIRCTRL.exe",
    [int]$GuiSeconds = 15
)

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root

$failures = 0

try {
    if (-not (Test-Path $Exe)) {
        # Fall back to the standalone build if the one-file build is not present.
        $alt = "build\main.dist\AIRCTRL.exe"
        if (Test-Path $alt) {
            Write-Host "Note: $Exe not found, using $alt" -ForegroundColor Yellow
            $Exe = $alt
        } else {
            Write-Host "FAIL: no executable found at $Exe or $alt" -ForegroundColor Red
            exit 1
        }
    }

    $item = Get-Item $Exe
    Write-Host ""
    Write-Host "Verifying $($item.FullName)" -ForegroundColor Cyan
    Write-Host ("Size: {0:N1} MB" -f ($item.Length / 1MB))
    Write-Host ""

    # ---- 1. self-check (models, tracker, backends, camera, profiles)
    Write-Host "[1/2] --check" -ForegroundColor Cyan
    $out = Join-Path $env:TEMP "airctrl_verify_out.txt"
    $err = Join-Path $env:TEMP "airctrl_verify_err.txt"
    Remove-Item $out, $err -ErrorAction SilentlyContinue

    $proc = Start-Process -FilePath $item.FullName -ArgumentList "--check" -PassThru `
        -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err
    $proc.WaitForExit(600000) | Out-Null
    $text = Get-Content $out -ErrorAction SilentlyContinue

    $text | ForEach-Object { Write-Host "    $_" }

    $bad = $text | Where-Object { $_ -like "*[fail]*" }
    if ($bad) {
        Write-Host "FAIL: self-check reported failures" -ForegroundColor Red
        $failures++
    } elseif ($text -notmatch "All checks passed") {
        Write-Host "FAIL: self-check did not report success (exit $($proc.ExitCode))" -ForegroundColor Red
        $failures++
    } else {
        Write-Host "PASS: self-check" -ForegroundColor Green
    }

    # Native libraries that must be present; their absence causes silent runtime failure.
    $distDir = Split-Path -Parent $item.FullName
    if ($Exe -like "*main.dist*") {
        $required = @(
            "mediapipe\tasks\c\libmediapipe.dll",
            "mediapipe\tasks\c\dxcompiler.dll",
            "vgamepad\win\vigem\client\x64\ViGEmClient.dll"
        )
        foreach ($rel in $required) {
            if (Test-Path (Join-Path $distDir $rel)) {
                Write-Host "PASS: bundled $rel" -ForegroundColor Green
            } else {
                Write-Host "FAIL: missing $rel" -ForegroundColor Red
                $failures++
            }
        }
    }

    # ---- 2. GUI launch: does it stay up, or crash immediately?
    Write-Host ""
    Write-Host "[2/2] GUI launch for $GuiSeconds s" -ForegroundColor Cyan
    Remove-Item $out, $err -ErrorAction SilentlyContinue
    $gui = Start-Process -FilePath $item.FullName `
        -ArgumentList "--backend", "null", "--wizard" -PassThru -NoNewWindow `
        -RedirectStandardOutput $out -RedirectStandardError $err
    Start-Sleep -Seconds $GuiSeconds

    if ($gui.HasExited) {
        Write-Host "FAIL: exited after $GuiSeconds s (exit code $($gui.ExitCode))" -ForegroundColor Red
        Get-Content $err -ErrorAction SilentlyContinue | Select-Object -First 20
        $failures++
    } else {
        Write-Host "PASS: still running after $GuiSeconds s" -ForegroundColor Green
        $gui.Kill()
    }

    # vgamepad's VBus.__del__ raises during interpreter shutdown; harmless.
    $realErrors = Get-Content $err -ErrorAction SilentlyContinue |
        Where-Object { $_ -notmatch "Exception ignored|Traceback|vigem_disconnect|virtual_gamepad|AttributeError|^\s+File|^\s+\^" }
    if ($realErrors) {
        Write-Host "Unexpected stderr:" -ForegroundColor Yellow
        $realErrors | Select-Object -First 10
        $failures++
    }

    Write-Host ""
    if ($failures -eq 0) {
        Write-Host "BUILD VERIFIED" -ForegroundColor Green
        exit 0
    }
    Write-Host "$failures check(s) FAILED" -ForegroundColor Red
    exit 1
} finally {
    Pop-Location
}