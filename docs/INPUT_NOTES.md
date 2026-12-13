# Input backends and what each game will accept

This is the least glamorous part of AIRCTRL and the part most motion-control projects
lie about. Read it before blaming the app for "not working in CoD".

## The three backends

| Backend | How it works | Analog? | Anti-cheat | Driver needed |
|---|---|---|---|---|
| `vigem` | Creates a real virtual Xbox 360 pad through ViGEmBus | Yes — sticks, triggers | Flagged by kernel AC | ViGEmBus |
| `sendinput` | `SendInput` keyboard/mouse injection | No — digital only | Flagged by kernel AC | None |
| `null` | Records state, sends nothing | n/a | n/a | None |

`create_backend()` tries ViGEm, falls back to SendInput, then null. The app never
refuses to start.

## Per-game expectations

### Silent Hill 2 (Remake)
- **Works:** `vigem`. Single-player, no kernel anti-cheat. This is the best demo.
- **Notes:** Unreal Engine 5 reads XInput normally. Run borderless windowed if you want
  the HUD overlay on top.

### Tekken 8
- **Works:** `vigem`. Single-player and most online is fine.
- **Notes:** 60 fps lock means input latency matters; keep inference under 40 ms.
  Some players report virtual pads being ignored in ranked — test in practice mode first.

### Call of Duty (MW series)
- **Reality check:** Ricochet is a kernel-level anti-cheat. It will detect both ViGEm
  and SendInput. Expect a ban in **online** modes.
- **Use it for:** campaign, offline, or private lobbies only.
- **Recommended:** `sendinput` backend with WASD/mouse mapping if you insist, but the
  honest answer is: don't take this online.

## Driver install

ViGEmBus must be installed once. `scripts/install_vigem.ps1` downloads the official
signed installer and runs it. If it fails, get it from
`https://github.com/nefarius/ViGEmBus/releases` and install manually, then reboot.

Verify with:

```powershell
.venv\Scripts\python.exe -m airctrl --check
```

You want to see:

```
[ok]   vigem: virtual Xbox 360 pad ready
[ok]   xinput readback: pad visible
```

## Why a virtual pad and not just keyboard

Because the entire premise of the project is **analog**. "Steer 37% left" and "sprint
at 72%" are not expressible as key presses. A virtual pad also means the game receives
exactly the input a real controller would, so nothing needs patching.

## Hiding your real controller

If a game sees two pads and picks the wrong one, install **HidHide** and hide the
physical device from the game process. This is a known, boring problem with a known,
boring solution.

## Exclusive fullscreen

The HUD overlay only appears over **borderless windowed** games. Exclusive fullscreen
owns the display and no overlay can render over it. This is true of every overlay ever
written, including Steam's.
