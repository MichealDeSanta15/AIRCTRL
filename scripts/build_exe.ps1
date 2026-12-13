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

    # Native libraries loaded via ctypes at runtime are invisible to Nuitka twice over:
    # its DLL scan never sees them (nothing links against them) and --include-data-dir
    # deliberately skips .dll files ("WARNING: No data files in directory"). They have
    # to be listed explicitly with --include-data-files.
    #
    # Getting this wrong produces an exe that builds, launches, and then fails at the
    # point of use: no virtual pad, or mediapipe refusing to initialise.
    $vgRoot = (& $py -c "import os, vgamepad; print(os.path.dirname(vgamepad.__file__))" 2>$null | Select-Object -Last 1)
    if ($vgRoot) { $vgRoot = $vgRoot.Trim() }
    $vgDllArgs = @()
    foreach ($arch in @("x64", "x86")) {
        $dll = Join-Path $vgRoot "win\vigem\client\$arch\ViGEmClient.dll"
        if ($vgRoot -and (Test-Path $dll)) {
            $vgDllArgs += "--include-data-files=$dll=vgamepad/win/vigem/client/$arch/ViGEmClient.dll"
        } else {
            Write-Host "Missing ViGEmClient.dll for $arch; the virtual pad will be unavailable." -ForegroundColor Yellow
        }
    }

    $mpRoot = (& $py -c "import os, mediapipe; print(os.path.dirname(mediapipe.__file__))" 2>$null | Select-Object -Last 1)
    if ($mpRoot) { $mpRoot = $mpRoot.Trim() }
    $mpDllArgs = @()
    foreach ($rel in @("tasks\c\libmediapipe.dll", "tasks\c\dxcompiler.dll")) {
        $dll = Join-Path $mpRoot $rel
        $dest = "mediapipe/" + ($rel -replace '\\', '/')
        if ($mpRoot -and (Test-Path $dll)) {
            $mpDllArgs += "--include-data-files=$dll=$dest"
        } else {
            Write-Host "Missing mediapipe native library $rel; tracking will not work." -ForegroundColor Yellow
        }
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
    $args += $vgDllArgs
    $args += $mpDllArgs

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
        # Current flag; the old --windows-disable-console still works but warns.
        $args += "--windows-console-mode=disable"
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
