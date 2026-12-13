# AIRCTRL on Windows — setup

## What you need

- Windows 10 or 11, 64-bit
- A webcam. 720p/30 works; 1080p/60 is noticeably better for punches.
- Python 3.11 or 3.12 (3.13 is not supported by MediaPipe yet)
- ~2 GB free disk

## 1. Create the environment

The easy path — does everything below and runs the tests:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Or manually. Note the **two separate installs**: a single `pip install` of everything at
once does not resolve (PySide6's pinned `shiboken6` conflicts with the resolver), so
install MediaPipe first and Qt second.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip

.venv\Scripts\python.exe -m pip install mediapipe
.venv\Scripts\python.exe -m pip install PySide6 PyYAML vgamepad pydantic
.venv\Scripts\python.exe -m pip install pytest
```

## 2. Download the models

```powershell
.venv\Scripts\python.exe scripts\fetch_models.py
```

Three `.task` files land in `assets/models/`. They are git-ignored on purpose — they
are binaries and should not bloat the repo.

## 3. Install ViGEmBus (for the analog virtual pad)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_vigem.ps1
```

Reboot after it installs. Without this, AIRCTRL still runs, but falls back to keyboard
injection and you lose analog sticks and triggers.

## 4. Verify everything

```powershell
.venv\Scripts\python.exe -m airctrl --check
```

Expected:

```
[ok]   model pose_landmarker_lite.task
[ok]   model hand_landmarker.task
[ok]   mediapipe 1.4.0
[ok]   vigem: virtual Xbox 360 pad ready
[ok]   xinput readback: pad visible
[ok]   cameras: 0 (1920x1080)
```

## 5. Run it

```powershell
.venv\Scripts\python.exe -m airctrl
```

The engine starts automatically. Stand 1.5–3 m back so your hips and ankles are in
frame.

## 6. First session checklist

1. **Live tab** — check the skeleton tracks you. `pose` should read above 0.6.
2. **Profiles tab** — pick `default`, press *Apply profile*.
3. Move — the pad on the right should respond, and *OS sees* should match it. That
   means the closed loop works.
4. **Calibration tab** — move around for a minute, then press *Apply suggestions*.
   This tunes thresholds to your body instead of the defaults.
5. Pick your game's profile, apply, and launch the game.

## Controls

| Key | Action |
|---|---|
| `F10` | Panic — neutralises all output immediately |
| `F9` | Start / stop the engine |

## Troubleshooting

**"no pad connected" under OS sees**
ViGEmBus isn't installed or the pad hasn't enumerated. Run `--check`, reboot, retry.

**Skeleton is jumpy or keeps losing you**
Too close to the camera, or backlit. Move back, face a light source, avoid a window
behind you.

**Every movement triggers everything**
Your lighting is causing landmark jitter. Run calibration, then raise the `deadzone`
values in your profile's YAML.

**Inference above 60 ms**
Switch `--pose lite` (default) or lower `--width`. Close other apps using the camera.

**Game doesn't see the pad**
Install HidHide and hide your physical controller, or the game may have grabbed the
wrong device.

## Where your data lives

| Build | Location |
|---|---|
| Run from source | `data/` in the repo |
| Packaged `.exe` | `%LOCALAPPDATA%\AIRCTRL` |

The packaged build deliberately does **not** store state next to the executable: a
one-file build extracts to a fresh temp directory on every launch, so anything written
there would disappear. Set `AIRCTRL_DATA` to override either case.

## Building a single .exe

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1
```

Produces `build\__main__.dist\AIRCTRL.exe` (~38 MB, plus its support folder). Add
`-OneFile` for a single self-contained file with a slower first launch.

Two packaging details that will bite anyone modifying this:

1. **The build entry point is `main.py` at the repo root, never `airctrl/__main__.py`.**
   Pointing Nuitka at a file inside the package makes it treat that file's directory as
   the import root, which flattens the package. `airctrl/types.py` then becomes
   top-level `types`, shadows the standard library module, and the `.exe` dies at
   startup with a circular-import error.
2. **Resource paths go through `airctrl/paths.py`, not `__file__`.** In a frozen build
   `__file__` points into a temporary extraction directory, so `profiles/` and
   `assets/` are located by searching next to the executable first.
3. **`vgamepad`'s `ViGEmClient.dll` must be added with `--include-data-files`, not
   `--include-data-dir`.** Nuitka silently skips `.dll` files inside data *directories*
   ("WARNING: No data files in directory"), and it never finds them by scanning either,
   because `ctypes` loads them at runtime so nothing links against them. Get this wrong
   and the app runs perfectly with no controller attached.
4. **Do not exclude matplotlib.** `mediapipe.tasks.python.vision.drawing_utils` imports
   it at module level, so excluding it breaks all of mediapipe.

After building, always run the exe rather than trusting the build log:

```powershell
build\AIRCTRL.exe --check
```

Or use the verifier, which also proves the GUI stays up and that every lazily-loaded
DLL is actually present:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\verify_build.ps1
```
