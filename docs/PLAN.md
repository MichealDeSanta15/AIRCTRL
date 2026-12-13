# AIRCTRL — Build Plan v2

> **One line:** AIRCTRL turns your body into a continuous, analog game controller — no training, no markers, no hardware, single `.exe` on Windows.

Status: **built — all P0–P7 phases delivered**. `README.md` is the product face; this
document is the engineering spec and build log.

## 0b. Build log — what shipped vs. what the plan predicted

| Phase | Planned | Delivered |
|---|---|---|
| P0 skeleton | camera + skeleton in Qt | ✅ 1080p60 negotiation, skeleton, live stats |
| P1 signals | filters, features, bus, telemetry | ✅ 40+ signals, One-Euro, auto-calibration |
| P2 input | ViGEm + SendInput + Input Lab | ✅ all three + XInput closed-loop readback |
| P3 MVP five | run/jump/gun/trigger/wheel | ✅ all five, plus punch/swing/pinch/grip |
| P4 DSL | compiler, editor, hot reload | ✅ ast-whitelisted DSL + GUI editor |
| P5 overlay | click-through HUD, panic, auto-cal | ✅ all three (panic on F10) |
| P6 gestures | DTW + kNN recorder | ✅ 3-shot recording, no training step |
| P7 ship | .exe, wizard, game profiles | ✅ Nuitka build, 5-step wizard, 4 profiles |

**Deviations from the plan, and why:**

1. **Inference is ~48 ms, not ≤35 ms.** Pose lite plus two hands on a 6-core CPU. Still
   inside the latency target because the mapping thread runs at 60 Hz independently of
   inference, so a slow frame degrades tracking resolution, never input responsiveness.
   Capture itself reaches 68–79 fps once MJPG is negotiated before the resolution.
2. **Hand detection runs on a pose-derived ROI with a rate-limited full-frame fallback.**
   The plan assumed the ROI would always work; it does not, because a slightly wrong
   pose crops the hands out of frame.
3. **Trigger values must not use `abs()`.** Discovered the hard way: a negative trigger
   value became a *fully depressed* trigger. Now clamped to zero at the last function
   before the driver.
4. **Body translation is measured in image space, not world space.** MediaPipe world
   landmarks are hip-centred, so the body's translation through space is invisible in
   them. Jump and crouch use normalised image coordinates divided by shoulder width.
5. **Finger flexion is the joint angle, not its complement.** Getting this backwards
   silently swaps "open hand" and "closed fist" everywhere, which is why the tests now
   assert both directions.

**Verified on real hardware:** ViGEm virtual pad enumerated and visible via XInput,
SendInput keys confirmed down/up through `GetAsyncKeyState`, pose detected in 100 % of
frames at 68–79 fps capture, and the packaged `.exe` passes its full self-check.

---

## 0. Decisions locked (from kickoff)

| Question | Decision |
|---|---|
| Language/runtime | Python 3.12 + MediaPipe Tasks (TFLite, metric world landmarks) |
| UI | PySide6 (Qt Widgets, dark theme) + a separate frameless **click-through HUD overlay** |
| Input backend | `ViGEmBus` virtual Xbox 360 pad (analog sticks + triggers) with `SendInput` keyboard fallback |
| Packaging | Nuitka one-file `.exe` (`scripts/build_exe.ps1`) |
| Camera | 1080p / 60 fps webcam, full-body, 1.5–3 m distance |
| Test games | Silent Hill 2 Remake (3rd person), CoD MW (FPS), Tekken 8 (fighting) |
| Everything in-tree | venv, models, drivers, config all under this folder |

**Why Python + MediaPipe (and not C#/ONNX):** MediaPipe's `.task` models expose *metric* world landmarks (metres, hip-relative). Depth + speed in real units is what makes punch/kick/lean classification robust; converting to ONNX loses that metadata and the ROI plumbing. A single `.exe` is still achievable with Nuitka — the runtime is an implementation detail, not a product one.

---

## 1. The one idea worth building

Every motion-control project does this:

```python
if pose == "fist": press("E")
```

That is a lookup table pretending to be an input device. It cannot express "steer 37% left", "sprint at 72%", "lean threshold 0.11".

AIRCTRL does this instead:

```
body motion ──► continuous signal (value 0..1, confidence) ──► mapping ──► virtual pad axis
                              │
                              └──► threshold ──► virtual pad button
```

**Discrete actions are just signals that crossed a threshold.** One pipeline. Any game. Any genre. Profiles are data, not code.

### Differentiators actually shipped in v1

1. **Signal-first architecture** — 20+ named signals, mapped declaratively.
2. **Latency compensation** — One-Euro filter + velocity extrapolation so a 55 ms pipeline *feels* like 25 ms.
3. **Few-shot custom gestures** — DTW + kNN on landmark trajectories; perform a move 3× (no model training, no GPU).
4. **Physics props** — virtual steering wheel / sword / gun as rigid bodies with momentum, grip constraint and spring return, not `x2 - x1`.
5. **Auto-calibration from play** — rolling buffer learns *your* jump speed, lean range and stance width, then proposes thresholds.
6. **Closed-loop Input Lab** — the app reads its own virtual pad back from the OS via XInput and proves the loop end-to-end.
7. **Click-through HUD overlay** — skeleton + live input bars over any borderless game.
8. **Accessibility modes** — seated, one-hand, head-only, tremor filter, effort scaling.

Explicitly **deferred** (kept out of v1 to protect quality): voice control, facial/eye tracking, multi-camera, depth cameras, per-user neural training, auto game detection.

---

## 2. Architecture

```
┌ Camera (MSMF, 1080p60, latest-frame-only ring) ──────────────────┐
│                                                                  │
│ Inference thread: PoseLandmarker(lite, 30 Hz)                    │
│                   HandLandmarker(2 hands, upper-body ROI, 30 Hz) │
└───────────────┬──────────────────────────────────────────────────┘
                ▼
        FrameState  (pose norm + world, per-hand landmarks, ts, fps)
                ▼
        FeatureBuilder      joint angles · velocities · cadence · grip · lean · bounce
                ▼
        SignalLayer         ContinuousSignal{value, conf}  ← One-Euro + extrapolation
                │
   ┌────────────┼─────────────┬──────────────┐
   ▼            ▼             ▼              ▼
 BodySignals  HandSignals  MotionSignals   PropEngine (wheel/sword/gun physics)
   └────────────┴─────────────┴──────────────┘
                ▼
        MappingRuntime      YAML → axes (deadzone/curve/smoothing) + buttons
                            (threshold/hysteresis/hold/cooldown) + modes
                ▼
        InputBackend        ViGEm360 | SendInput | (Interception, stretch)
                ▼
              GAME  ◄──── XInput readback ──── Input Lab (closed loop)
                ▲
        Overlay HUD (always-on-top, click-through)  +  Dashboard (Qt)
```

### Threading model

| Thread | Job | Rate |
|---|---|---|
| Capture | `cap.read()` loop, keeps only newest frame | camera rate (≤60) |
| Inference | MediaPipe pose + hands on newest frame | 30 fps (decoupled) |
| Mapper | signals → pad state → backend `update()` | 60 Hz |
| Qt main | UI repaint, panels | 30 Hz |
| Hotkey | `RegisterHotKey` message pump (panic stop, overlay toggle) | event |

Inference is decoupled from mapping so a slow frame degrades tracking, never input. The mapper always runs on the newest `FrameState` and can extrapolate during a tracking hiccup.

---

## 3. Signal catalogue (v1)

| Signal | Range | Source |
|---|---|---|
| `body.lean.x` / `.y` | −1..1 | shoulder centre vs hip centre, normalised by shoulder width |
| `body.crouch` | 0..1 | hip height / calibrated standing height |
| `body.jump` | 0..1 | hip world-Y velocity, normalised by calibrated jump speed |
| `body.cadence` | Hz | alternating ankle-lift events, FFT-cleaned |
| `body.speed` | 0..1 | cadence mapped to calibrated walk→sprint band |
| `body.stance` | −1..1 | ankle span vs shoulder span (sidestep / wide stance) |
| `body.bounce` | 0..1 | hip vertical oscillation amplitude |
| `body.L/R.arm_ext` | 0..1 | elbow extension per side (guard vs swing) |
| `body.L/R.wrist_speed` | 0..2 | normalised wrist speed per side |
| `hand.X.grip` | 0..1 | mean finger flexion (4 fingers) |
| `hand.L.pinch` / `hand.R.pinch` | 0..1 | thumb-tip↔index-tip distance, calibrated |
| `hand.X.pose` | enum | open / fist / point / gun / pinch |
| `hand.X.trigger` | 0..1 | thumb-tip depression relative to gun pose baseline |
| `hand.X.aim.yaw/pitch` | −1..1 | index-finger direction vector (world) |
| `hand.X.roll` | −1..1 | palm normal roll |
| `motion.punch.L/R` | 0..1 | wrist world-velocity spike + arm extension + fist |
| `motion.swing.L/R` | 0..1 | arc curvature of wrist trajectory |
| `prop.wheel.angle` | −1..1 | two-hand grip rotation, physics-integrated |
| `prop.sword.angle`, `prop.sword.speed` | | one-hand grip, rigid-body orientation |
| `motion.custom.<name>` | 0..1 | DTW distance → similarity |

All signals are filtered with **One-Euro** (adaptive cutoff: low jitter when slow, low lag when fast) and published in a `SignalBus` dict that the mapping layer and the UI share.

---

## 4. Mapping DSL

```yaml
name: fps
backend: vigem
axes:
  - target: pad.left_x      # pad.left_x|left_y|right_x|right_y|lt|rt
    from: body.lean.x
    deadzone: 0.06
    curve: 1.4              # exp curve, >1 = precision near centre
    invert: false
    response_ms: 35
    clamp: [0, 1]           # optional
buttons:
  - target: pad.a
    from: body.jump
    when: "> 0.55"
    hold_ms: 90
    cooldown_ms: 250
  - target: pad.rb
    from: motion.punch.R
    when: "> 0.6"
    hold_ms: 70
    cooldown_ms: 220
modes:
  - name: aim
    enter: "hand.R.pose == 'gun'"
    exit: "hand.R.pose != 'gun'"
    axes:
      - target: pad.right_x
        from: hand.R.aim.yaw
        response_ms: 60
    buttons:
      - target: pad.rt
        from: hand.R.trigger
        when: "> 0.5"
        cooldown_ms: 120
```

Expression evaluation is AST-whitelisted (no `eval` of arbitrary code).

---

## 5. Build order (demo-gated)

| Phase | Deliverable | Gate |
|---|---|---|
| **P0** | repo, venv, model fetch, camera, pose+hands, live skeleton in Qt, FPS/latency | skeleton on screen ≥28 fps |
| **P1** | filters, features, signal bus, telemetry + replay | smooth live signal plots |
| **P2** | ViGEm + SendInput backends, XInput readback Input Lab | move wrist → OS-reported axis moves |
| **P3** | MVP five: run-in-place→RT, jump→A, gun→aim mode, thumb→fire, wheel→left X | all five simultaneously, <100 ms |
| **P4** | DSL compiler, profile editor, hot reload, import/export | author a profile with no code |
| **P5** | overlay HUD, panic hotkey, auto-calibration | HUD over a windowed game |
| **P6** | DTW+kNN recorder, custom gesture tab | teach "sword slash" in 3 takes |
| **P7** | Nuitka exe, first-run wizard, profiles for the three test games | stranger installs and plays |

---

## 6. Risks

| Risk | Mitigation |
|---|---|
| Full-body pose at 1080p60 costs CPU | pose **lite** @ 30 Hz, hands on a cropped ROI, decode at 960×540 |
| ViGEmBus unmaintained | backend interface + SendInput fallback; HidHide to hide the physical pad |
| Kernel anti-cheat blocks virtual pads (CoD) | document it; CoD gets the keyboard/mouse profile, ViGEm for SH2/Tekken |
| Punches misread in 2D | world-landmark velocity + DTW sequence, confidence gate, cooldown, never fire <0.6 |
| Frame drops → jitter | latest-frame ring + extrapolation + One-Euro |
| Overlay invisible in exclusive fullscreen | require borderless; documented |

## 7. Measured targets

| Metric | Target |
|---|---|
| Inference | ≤ 35 ms/frame (pose lite + 2 hands, 6-core) |
| Motion→pad latency | ≤ 60 ms typical, ≤ 100 ms worst |
| Mapping tick | 60 Hz |
| Idle CPU | < 25 % |
| False activations | < 1 per 10 min of standing still |
