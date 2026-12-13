"""Generate the app icon programmatically.

Drawing it with code rather than shipping a binary means the icon is reviewable in a
diff, regenerates at every size cleanly, and can never be a stray 500 KB PNG that
nobody knows the source of.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "icons"

BG_TOP = (18, 26, 36)
BG_BOT = (9, 12, 16)
ACCENT = (79, 147, 196)
ACCENT_HI = (126, 200, 245)
GLOW = (43, 111, 158)


def _gradient(size: int) -> Image.Image:
    img = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(img)
    for y in range(size):
        t = y / max(1, size - 1)
        c = tuple(int(BG_TOP[i] + (BG_BOT[i] - BG_TOP[i]) * t) for i in range(3))
        d.line([(0, y), (size, y)], fill=c)
    return img


def draw_icon(size: int = 512) -> Image.Image:
    ss = 4  # supersample for clean curves
    s = size * ss
    img = _gradient(s).convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")

    # Rounded-square background
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, s - 1, s - 1], radius=int(s * 0.22), fill=255)
    img.putalpha(mask)

    cx = cy = s / 2

    # Radial glow behind the mark
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for i in range(26, 0, -1):
        r = s * 0.42 * i / 26
        a = int(9 * (26 - i) / 26)
        gd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*GLOW, a))
    img.alpha_composite(glow)

    # Motion arc: two sweeping chevrons suggesting captured movement
    arc_r = s * 0.31
    w = int(s * 0.035)
    for _k, (start, end, col) in enumerate(
        [(-155, -20, (*ACCENT, 210)), (-10, 125, (*ACCENT_HI, 235))]
    ):
        box = [cx - arc_r, cy - arc_r, cx + arc_r, cy + arc_r]
        d.arc(box, start=start, end=end, fill=col, width=w)

    # Skeleton figure: head + shoulders + arms, the actual product in one glyph
    head_r = s * 0.072
    head_y = cy - s * 0.175
    d.ellipse(
        [cx - head_r, head_y - head_r, cx + head_r, head_y + head_r],
        fill=(232, 238, 247, 255),
    )

    # Torso
    torso_top = head_y + head_r + s * 0.018
    torso_bot = cy + s * 0.145
    d.rounded_rectangle(
        [cx - s * 0.052, torso_top, cx + s * 0.052, torso_bot],
        radius=int(s * 0.028),
        fill=(232, 238, 247, 240),
    )

    # Arms: left raised, right extended — reads as "gesturing", not "standing"
    lw = int(s * 0.036)
    lw2 = int(s * 0.028)
    sh_y = torso_top + s * 0.022
    # left arm up
    d.line([(cx - s * 0.045, sh_y), (cx - s * 0.155, sh_y - s * 0.085)], fill=(*ACCENT_HI, 255), width=lw)
    d.line([(cx - s * 0.155, sh_y - s * 0.085), (cx - s * 0.205, sh_y - s * 0.185)], fill=(*ACCENT_HI, 255), width=lw2)
    # right arm out
    d.line([(cx + s * 0.045, sh_y), (cx + s * 0.165, sh_y - s * 0.015)], fill=(*ACCENT, 255), width=lw)
    d.line([(cx + s * 0.165, sh_y - s * 0.015), (cx + s * 0.235, sh_y + s * 0.055)], fill=(*ACCENT, 255), width=lw2)

    # Hands as dots — the tracked landmarks
    for hx, hy, col in (
        (cx - s * 0.205, sh_y - s * 0.185, ACCENT_HI),
        (cx + s * 0.235, sh_y + s * 0.055, ACCENT),
    ):
        r = s * 0.026
        d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=(*col, 255))

    # Legs
    hip_y = torso_bot - s * 0.01
    d.line([(cx - s * 0.03, hip_y), (cx - s * 0.075, cy + s * 0.30)], fill=(232, 238, 247, 220), width=lw2)
    d.line([(cx + s * 0.03, hip_y), (cx + s * 0.075, cy + s * 0.30)], fill=(232, 238, 247, 220), width=lw2)

    return img.resize((size, size), Image.LANCZOS)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    master = draw_icon(512)
    master.save(OUT / "airctrl.png")

    sizes = [16, 24, 32, 48, 64, 128, 256]
    master.save(OUT / "airctrl.ico", sizes=[(s, s) for s in sizes])
    print(f"wrote {OUT / 'airctrl.ico'}")
    print(f"wrote {OUT / 'airctrl.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
