# AIRCTRL

**Your body is the controller.**

AIRCTRL turns a single webcam into a full-body, analog game controller for ordinary
Windows games. No markers, no wearables, no mods, no training.

```powershell
git clone https://github.com/MichealDeSanta15/AIRCTRL.git
cd AIRCTRL
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.venv\Scripts\python.exe -m airctrl
```

Stand about two metres back. Lean to move, run in place to sprint, jump to jump,
make a finger-gun to aim, drop your thumb to fire.

**Sitting at a desk?** Read [`docs/QUICKSTART.md`](docs/QUICKSTART.md) and start with
the `desk` profile — the webcam cannot see your legs, so footstep-driven movement
cannot work, and the desk profile uses torso lean and hand position instead.

---

## Why this exists

Most camera-control projects are a lookup table:

```python
if pose == "fist":
    press("E")
```

That can never express *"steer 37% left"*, *"sprint at 72%"*, or *"lean just past the
threshold"*. It is a pose detector wearing a controller's clothes, and it falls apart
the moment a game needs a value rather than an on/off.

AIRCTRL is built the other way round. Everything your body does becomes a number:

```
camera ──► landmarks ──► physical features ──► continuous signals ──► mapping ──► virtual pad
                                                     │
                                                     └── threshold ──► button
```

A button press is just a signal that crossed a threshold. One pipeline, every genre.
Control schemes are YAML files, not code.

## What it does

| You do this | It becomes |
|---|---|
| Lean left / right | Analog stick, proportional to how far you lean |
| Lean forward / back | Forward/back movement, scaled by lean angle |
| Run in place | **Sprint speed from your step rate** — a slow jog is a walk |
| Jump | Jump, triggered on hip velocity, not a pose |
| Crouch | Crouch / slide, from knee bend depth |
| Finger-gun + thumb down | Aim mode with a firing trigger |
| Rotate an imaginary wheel | **Momentum-based steering** with spring return |
| Swing an arm | Melee — measured from wrist speed and arc |
| Pinch | Interact / grab |
| Grip both hands | Guard / hold |
| Your own invention | Record it 3 times and name it |

## What makes it different

**1. Signals, not poses.** 51 named signals, all continuous and confidence-scored.
See the full catalogue in [`docs/PLAN.md`](docs/PLAN.md).

**2. Latency compensation.** A One-Euro filter adapts its smoothing to your speed, so a
still hand is rock-steady and a fast hand is not dragged behind. Measured
motion-to-pad: **20 ms median, 57 ms p95**.

**3. Physics props.** The virtual steering wheel is a rigid body with stiffness,
damping, a grip-engage threshold and a spring return. `atan2(right - left)` — what
everyone else does — flips when your hands cross and snaps to zero when you let go.

**4. Few-shot custom gestures.** Perform a movement three times; DTW matches your
trajectory directly. No training step, no GPU, no dataset. Works immediately.

**5. Calibration that learns from you.** Play for a minute and AIRCTRL tells you *"you
jump at 1.9 m/s, shall we set the threshold to 1.3?"* — instead of asking you to guess
a number on a slider.

**6. Closed-loop proof.** The Input Lab reads the virtual pad back from Windows via
XInput and shows what the OS actually sees. If the app says "37% left", Windows agrees.

## Honest limitations

Read this before you get excited.

- **Sitting at a desk, your legs are invisible.** No webcam on a monitor can see them.
  Footstep-driven movement therefore cannot work, and AIRCTRL falls back to torso bob.
  The `desk` profile is built for exactly this and needs no legs.
- **Depth is the weakest thing the camera measures.** MediaPipe's z estimate carries a
  bias large enough to pin a stick on its own. It is never mapped raw to an axis here;
  everything pose-related is measured relative to your own neutral pose first.
- **Kernel anti-cheat will detect this.** CoD, Valorant, Fortnite and anything with
  EAC, BattlEye or Ricochet will flag both the virtual pad and injected keyboard input.
  **Do not take it online in those games.** Silent Hill 2, Tekken 8 offline, and any
  single-player game work fine. Details in [`docs/INPUT_NOTES.md`](docs/INPUT_NOTES.md).
- **Kicks need distance.** At 1 m the camera cannot see your legs. Stand 2–3 m back
  with the camera at hip height for full-body moves.
- **The HUD overlay needs borderless windowed mode.** Exclusive fullscreen owns the
  display, as it does for every overlay ever written.
- **Lighting matters more than hardware.** Backlit rooms cause landmark jitter, and
  jitter is what causes false activations.

## Requirements

- Windows 10/11, Python 3.11 or 3.12
- A webcam — 720p/30 works, 1080p/60 is noticeably better
- [ViGEmBus](https://github.com/nefarius/ViGEmBus/releases) for the analog virtual pad
  (`scripts/install_vigem.ps1` installs it). Without it AIRCTRL falls back to keyboard
  injection and you lose analog axes.

Full setup, including troubleshooting: [`docs/INSTALL.md`](docs/INSTALL.md).

## Controls

| Key | Action |
|---|---|
| `F10` | **Panic** — instant output neutralisation |
| `F9` | Start / stop the engine |
| `F8` | Toggle the click-through HUD |
| `F7` | Recenter — relearn your neutral pose |

## When it doesn't work

Run the diagnostic first. It measures every signal live and names the failure mode,
instead of leaving you to guess:

```powershell
.venv\Scripts\python.exe -m airctrl --diagnose
```

It runs for 15 seconds and tells you to stand still, lean, raise a hand, make fists.
Then it reports, per signal, which of these is wrong:

| Verdict | Meaning | What it causes |
|---|---|---|
| **stuck** | Biased and barely moving | An axis pinned on — e.g. a camera that rotates by itself |
| **dead** | Never changes | A button that can never fire, an axis that does nothing |
| **noisy** | Moves, but no stable rest value | Usable on a centred axis, never as a trigger |

It also tells you **what the camera can see**, which is usually the answer.

### "It moves, but it feels wrong"

Open the **Tuning** tab. Every axis shows both ends of its own pipeline:

```
body.lean.x  →  input +0.02  →  output +0.00     deadzone 0.18  curve 1.20  [invert] [centre]
```

- `input` far from zero while you stand still → a **centring** problem. Press Recenter.
- `input` moves but `output` stays near zero → the **deadzone** is eating it. Lower it.
- Moves the wrong way → tick **invert**.
- Too twitchy → raise **Smoothing**; too sluggish → raise **Sensitivity**.

Changes apply instantly and *Save to profile* writes them to the YAML.

### "The camera rotates on its own"

An axis was fed a signal with a constant bias. Fixed by auto-centering, but if it still
drifts, press **Recenter** (or `F7`) while standing in your neutral pose. Centering
subtracts *your* rest value; a bad rest value means a bad capture.

### "Walking does nothing"

Check `legs in frame` in the diagnostic. If it is 0%, footsteps are impossible and
`body.speed` falls back to torso bob — which needs you to actually rock or bounce.

**Sitting at a desk, use the `desk` profile.** It moves from torso lean and hand
position, needs no legs at all, and is centred on your sitting posture:

```powershell
.venv\Scripts\python.exe -m airctrl --profile desk
```

### "Nothing responds at all"

Look at `body detected` in the diagnostic. Below ~60% the tracker is not seeing you:
stand back so your whole body is in frame and put a light source in front of you, not
behind. The wizard (first launch) checks this.

### "Everything triggers at once"

Landmark jitter from poor lighting. Raise `deadzone` in the profile, run
Calibration → *Apply suggestions*, and check the diagnostic for `noisy` signals.

## Writing your own profile

Profiles live in `profiles/` as YAML. Save one, press *Reload* in the app, apply. No
restart, no code:

```yaml
name: my game
backend: vigem

axes:
  - target: pad.left_x          # pad.left_x|left_y|right_x|right_y|lt|rt
    from: body.lean.x           # any signal
    deadzone: 0.12
    curve: 1.4                  # >1 = finer control near centre
    response_ms: 45

buttons:
  - target: pad.a
    from: body.jump
    when: "> 0.62"              # or a full expression
    hold_ms: 80
    cooldown_ms: 400

modes:
  - name: aim                   # context state machine
    enter: "hand.R.is_gun > 0.5"
    exit: "hand.R.is_gun < 0.5"
    axes:
      - target: pad.right_x
        from: hand.R.aim.yaw
```

Expressions are parsed with `ast` against a strict whitelist — no arbitrary code, so
profiles are safe to share.

## Ships with profiles for

`desk` (seated, no legs needed) · `default` (sandbox) · `cod` · `silenthill2` · `tekken8`

## Project layout

```
airctrl/
├── capture.py         camera, newest-frame-only ring
├── tracker.py         MediaPipe pose + hands with an upper-body hand ROI
├── features.py        landmarks → physical features
├── signals.py         features → named continuous signals
├── props.py           steering wheel / sword / gun physics
├── mapping.py         the YAML DSL and its runtime
├── input_backend.py   ViGEm · SendInput · XInput readback
├── gestures.py        DTW + kNN few-shot custom gestures
├── calibration.py     thresholds that learn from you
├── paths.py           resource lookup for source and frozen builds
├── engine.py          threads and the frame→input pipeline
└── ui/                Qt dashboard, Input Lab, profile editor, wizard, HUD
```

## Development

```powershell
.venv\Scripts\python.exe -m pytest tests -q      # 137 unit tests, no hardware needed
.venv\Scripts\python.exe tests\test_live.py      # end-to-end, needs camera + driver
.venv\Scripts\python.exe -m airctrl --check      # verify models, driver, camera, profiles
powershell -File scripts\build_exe.ps1           # build\main.dist\AIRCTRL.exe (fast start)
powershell -File scripts\build_exe.ps1 -OneFile  # build\AIRCTRL.exe, one file (~130 MB)
```

The packaging has four non-obvious traps documented in
[`docs/INSTALL.md`](docs/INSTALL.md#building-a-single-exe) — every one of them produces
an exe that builds successfully and then fails at runtime, so always run
`AIRCTRL.exe --check` after building rather than trusting the build log.

## Status

**Working and tested on real hardware:**

- capture (1080p60, MJPG negotiation, newest-frame ring)
- tracking: pose + hands with upper-body ROI and full-frame fallback
- 51 continuous signals with per-signal filter tuning
- **auto-centering** — every pose-driven axis is measured against your neutral pose
- **locomotion without legs** — torso-bob cadence when the feet are out of frame
- physics props (wheel / sword / gun)
- YAML mapping DSL with ast-whitelisted expressions and context modes
- ViGEm virtual Xbox pad with SendInput fallback
- XInput readback (closed-loop Input Lab)
- live calibration with suggestions learned from your movement
- **live tuning** — per-axis input→output readout, adjustable without touching YAML
- **`--diagnose`** — names the failure mode of every signal on your machine
- custom gestures via DTW + kNN
- profile editor GUI, first-run wizard, click-through always-on-top HUD
- profiles for desk / default / cod / silenthill2 / tekken8
- **137 unit tests**, plus a live hardware test

**Measured on the development machine** (1080p webcam, 6-core CPU):

| Metric | Value |
|---|---|
| Capture | 68–79 fps |
| Inference (pose lite + hands) | 48 ms median, 58 ms p95 |
| Motion → virtual pad | 20 ms median, 57 ms p95 |
| Pose detection | 100 % of frames |

Inference is decoupled from output: the mapping thread ticks at 60 Hz on the newest
available frame, so a slow inference frame reduces tracking resolution rather than
input responsiveness.

**Not built yet:** head/eye tracking, multi-camera, automatic game detection, neural
per-user training, voice control. These are deliberately out of scope until the core is
solid.

---

*Don't learn the controller. Be the controller.*
