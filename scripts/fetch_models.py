"""Download the MediaPipe .task models into assets/models.

Kept as a script rather than git-tracked binaries: the repo stays small and the
models can be re-fetched or upgraded independently.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "assets" / "models"

BASE = "https://storage.googleapis.com/mediapipe-models"

MODELS = {
    "pose_landmarker_lite.task": f"{BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "pose_landmarker_full.task": f"{BASE}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "hand_landmarker.task": f"{BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
}


def fetch(force: bool = False) -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    rc = 0
    for name, url in MODELS.items():
        out = DEST / name
        if out.exists() and out.stat().st_size > 100_000 and not force:
            print(f"[ok]   {name} ({out.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"[get]  {name} ...", flush=True)
        try:
            tmp = out.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                while chunk := r.read(1 << 16):
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        pct = done * 100 // total
                        sys.stdout.write(f"\r       {pct:3d}%  {done / 1e6:6.1f} MB")
                        sys.stdout.flush()
            tmp.replace(out)
            print(f"\n[ok]   {name} ({out.stat().st_size / 1e6:.1f} MB)")
        except Exception as exc:  # noqa: BLE001
            print(f"\n[fail] {name}: {exc}")
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(fetch("--force" in sys.argv))
