# Build AIRCTRL.exe -- a single self-contained Windows executable.
#
# Nuitka is used rather than PyInstaller because it compiles to real machine code and
# handles the MediaPipe native libraries far more reliably. The tradeoff is a slower
# build (~5 minutes at time of writing).
#
# This file is deliberately ASCII-only: Windows PowerShell 5.1 reads .ps1 as ANSI when
# there is no BOM, so any smart quote or en-dash becomes mojibake.
#
# Usage:
#     powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1
#     powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1 -OneFile

param(
    [switch]$OneFile,
    [switch]$Console
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

Push-Location $root
try {
    $py = Join-Path $root ".venv\Scripts\python.exe"
    if (-not (Test-Path $py)) {
        Write-Host "No venv found. Run the install steps in docs\INSTALL.md first." -ForegroundColor Red
        exit 1
    }

    Write-Host "Ensuring build dependencies..." -ForegroundColor Cyan
    & $py -m pip install --progress-bar off nuitka ordered-set zstandard 2>&1 | Out-Null

    if (-not (Test-Path "assets\models\pose_landmarker_lite.task")) {
        Write-Host "Models missing. Running fetch_models.py..." -ForegroundColor Yellow
        & $py "scripts\fetch_models.py"
    }

    # vgamepad loads ViGEmClient.dll through ctypes at runtime, so nothing links against
    # it and Nuitka's DLL scan never sees it. Without this the exe builds cleanly and
    # then has no virtual pad. Resolve the path from the venv rather than hardcoding it.
    $vgClient = (& $py -c "import os, vgamepad; print(os.path.join(os.path.dirname(vgamepad.__file__), 'win', 'vigem', 'client'))" 2>$null | Select-Object -Last 1)
    if ($vgClient) { $vgClient = $vgClient.Trim() }
    if (-not $vgClient -or -not (Test-Path $vgClient)) {
        Write-Host "Could not locate vgamepad client DLL directory; the virtual pad will be unavailable." -ForegroundColor Yellow
        $vgClient = $null
    } else {
        Write-Host "Bundling ViGEmClient DLLs from $vgClient" -ForegroundColor Cyan
    }

    $args = @(
        "-m", "nuitka",
        "--standalone",
        "--assume-yes-for-downloads",
        "--enable-plugin=pyside6",
        "--windows-company-name=AIRCTRL",
        "--windows-product-name=AIRCTRL",
        "--windows-file-description=Your body is the controller",
        "--windows-product-version=0.1.0.0",
        "--windows-file-version=0.1.0.0",
        "--windows-icon-from-ico=assets\icons\airctrl.ico",
        "--include-data-dir=assets=assets",
        "--include-data-dir=profiles=profiles",
        "--include-package=airctrl",
        "--include-package=mediapipe",
        "--include-package-data=mediapipe",
        # vgamepad ships ViGEmClient.dll as package data; without this the exe builds
        # fine and then fails at runtime with "could not find module ViGEmClient.dll".
        "--include-package=vgamepad",
        "--include-package-data=vgamepad",
        # matplotlib must NOT be excluded: mediapipe.tasks.python.vision.drawing_utils
        # imports it at module level, so excluding it breaks mediapipe entirely.
        "--nofollow-import-to=tkinter",
        "--nofollow-import-to=pytest",
        "--output-dir=build",
        "--output-filename=AIRCTRL.exe"
    )

    if ($OneFile) {
        $args += "--onefile"
        Write-Host "Building ONE-FILE executable (slow startup, single .exe)" -ForegroundColor Cyan
    } else {
        Write-Host "Building standalone folder (fast startup)" -ForegroundColor Cyan
    }
    if ($vgClient) {
        $args += "--include-data-dir=$vgClient=vgamepad/win/vigem/client"
    }
    if (-not $Console) {
        $args += "--windows-disable-console"
    }
    # Build the root launcher, never airctrl\__main__.py: pointing Nuitka at a file
    # inside the package flattens it and types.py then shadows the stdlib "types"
    # module, crashing at startup.
    $args += "main.py"

    Write-Host "Running Nuitka. This takes several minutes..." -ForegroundColor Cyan
    & $py @args

    if ($LASTEXITCODE -ne 0) {
        Write-Host "Build failed." -ForegroundColor Red
        exit $LASTEXITCODE
    }

    Write-Host ""
    Write-Host "Build complete." -ForegroundColor Green
    Get-ChildItem "build" -Recurse -Filter "AIRCTRL.exe" -ErrorAction SilentlyContinue |
        Select-Object FullName, @{N = "MB"; E = { [math]::Round($_.Length / 1MB, 1) } } |
        Format-Table -AutoSize
} finally {
    Pop-Location
}
