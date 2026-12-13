"""Live hardware test: real camera → real tracker → real virtual pad.

Not part of the unit suite (it needs a webcam and the ViGEmBus driver). Run it
deliberately when you want proof the whole chain works on this machine:

    .venv\\Scripts\\python.exe tests\\test_live.py

It prints a latency report and fails if the pipeline is too slow to be usable.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from airctrl.engine import Engine, EngineConfig  # noqa: E402
from airctrl.input_backend import XInputReader  # noqa: E402
from airctrl.mapping import Profile  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    engine = Engine(
        EngineConfig(data_dir=ROOT / "data", backend="vigem"),
        Profile.load(ROOT / "profiles" / "default.yaml"),
    )
    print("starting engine...")
    engine.start()
    engine.resume()
    time.sleep(3.0)  # let models warm up and the pad enumerate

    reader = XInputReader()
    print(f"OS gamepad visible: {reader.read() is not None}")

    infer: list[float] = []
    latency: list[float] = []
    fps: list[float] = []
    poses = 0
    hands_seen = 0

    print("\nsampling for 6 seconds — move around in front of the camera...\n")
    for i in range(60):
        snap = engine.snapshot()
        if snap.state is not None and snap.state.infer_ms > 0:
            infer.append(snap.state.infer_ms)
            if snap.state.has_pose():
                poses += 1
            if snap.state.hands:
                hands_seen += 1
        if snap.latency_ms > 0:
            latency.append(snap.latency_ms)
        if snap.capture_fps > 0:
            fps.append(snap.capture_fps)
        time.sleep(0.1)

    def report(name: str, values: list[float], unit: str = "ms") -> float:
        if not values:
            print(f"{name:<22} no data")
            return 0.0
        values = sorted(values)
        p50 = values[len(values) // 2]
        p95 = values[min(len(values) - 1, int(len(values) * 0.95))]
        print(f"{name:<22} p50 {p50:6.1f}{unit}   p95 {p95:6.1f}{unit}   max {values[-1]:6.1f}{unit}")
        return p95

    print("=" * 62)
    report("capture fps", fps, " fps")
    infer_p95 = report("inference", infer)
    lat_p95 = report("motion-to-pad", latency)
    print("=" * 62)
    print(f"pose frames detected   {poses}/60  ({poses * 100 // 60}%)")
    print(f"hands detected         {hands_seen}/60")
    print(f"backend                {snap.backend} — {snap.backend_status}")
    print(f"error                  {engine.error or 'none'}")
    print("=" * 62)

    engine.stop()

    failures = []
    if not infer:
        failures.append("no inference data — camera or tracker failed")
    elif infer_p95 > 120:
        failures.append(f"inference p95 {infer_p95:.0f} ms is too slow (want < 60)")
    if lat_p95 > 160:
        failures.append(f"motion-to-pad p95 {lat_p95:.0f} ms is too slow (want < 100)")
    if poses < 20:
        failures.append(f"pose detected in only {poses}/60 frames — check lighting/distance")

    if failures:
        print("\nPROBLEMS:")
        for f in failures:
            print(f"  · {f}")
        return 1

    print("\nAll live checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
