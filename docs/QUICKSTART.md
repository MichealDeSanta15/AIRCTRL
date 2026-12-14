# First 5 minutes

The exact sequence that gets you from "installed" to "controlling a game", including
the checks that catch the two things that go wrong most often.

---

## 1. Find out what your camera can see

Before touching any game, run this. It takes 15 seconds and it is the difference between
debugging a real problem and guessing.

```powershell
.venv\Scripts\python.exe -m airctrl --diagnose
```

It will ask you to stand still, then lean, then raise a hand, then clench your fists.

**Read the `WHAT THE CAMERA SEES` block first.** Everything else depends on it.

```
body detected           92% of frames   (confidence 0.71)
hands detected          64% of frames
legs in frame            0% of frames   <-- walking-in-place CANNOT work from footsteps
```

| What you see | What it means |
|---|---|
| `body detected` below ~60% | The tracker is not seeing you. Stand back, and put a light in front of you rather than behind. |
| `legs in frame` 0% | You are at a desk. Footsteps will never work. Use the `desk` profile. |
| `hands detected` low | Your hands are out of frame. Move them into view, or use pose-driven signals (`hand.R.pos.x`) instead of finger poses. |

---

## 2. Let the wizard configure it

On first run the app walks you through camera, driver, framing and thresholds — and it
**applies the profile that suits your distance**. If it saw no legs, it loads `desk`.

You can re-run it any time:

```powershell
.venv\Scripts\python.exe -m airctrl --wizard
```

---

## 3. Set your neutral pose

Every stick axis is measured relative to *your* resting pose, so that standing still
means zero. The app captures that over the first 1.5 seconds of a session.

If movement feels offset — an axis drifting, or a stick not centred when you are —
stand normally and press **F7**, or the **Recenter** button.

> A centred axis outputs nothing until it has captured. So the first ~1.5 seconds are
> deliberately dead. That is much better than a camera that spins while it warms up.

---

## 4. Tune it (optional, but this is what makes it feel right)

Open the **Tuning** tab. Each axis shows its own pipeline:

```
body.lean.x   →   input +0.02   →   output +0.00      deadzone 0.18   curve 1.20   [invert] [centre]
```

Stand normally and watch `input`:

| Symptom | Cause | Fix |
|---|---|---|
| `input` is far from 0 while you rest | centring is wrong for you | press **Recenter** |
| `input` moves, `output` stays 0 | deadzone is eating your range | lower that axis's **deadzone** |
| Moves the wrong way | sign | tick **invert** |
| Everything too twitchy | sensitivity | raise **Smoothing** |
| Have to move far before anything happens | sensitivity | raise **Sensitivity** |

Changes apply instantly. **Save to profile** writes them into the YAML.

---

## 5. Start with the desk profile if you are sitting

```powershell
.venv\Scripts\python.exe -m airctrl --profile desk
```

It needs no legs: strafe by leaning, walk by leaning in and out, look around by moving
your right hand relative to your torso, and fire by making a finger-gun and dropping
your thumb.

Nothing here is a raw measurement. Every axis is a deviation from how you are already
sitting — which is why it does not drift.

---

## 6. Then, and only then, a game

| Game | Profile | Notes |
|---|---|---|
| Silent Hill 2 (Remake) | `silenthill2` or `desk` | Best first target. Single-player, no anti-cheat. |
| Tekken 8 | `tekken8` | Practice mode first. |
| Call of Duty | `cod` | **Offline only.** Ricochet will flag input injection online. |

Pick the profile in the **Profiles** tab, press *Apply*, then start the game.

Run the game **borderless windowed** if you want the HUD overlay (`F8`) on top of it.

---

## If it still is not right

Run `--diagnose` again and read the `VERDICT` section. It names the failure mode:

- **`stuck`** — a signal pinned away from zero. That is what makes a camera rotate on
  its own. Auto-centering should cancel it; if not, Recenter.
- **`dead`** — never changes. Mapped to a button it can never fire. Usually the body
  part is not visible.
- **`noisy`** — usable on a centred axis, never as a trigger.

Then open **Tuning** and fix the specific axis it named. That loop — diagnose, tune,
check — is the intended workflow, and it converges in a couple of passes.
