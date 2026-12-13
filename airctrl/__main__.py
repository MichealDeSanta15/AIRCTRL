"""Entry point: python -m airctrl"""
from __future__ import annotations

import argparse
import sys
import time
import traceback

from .paths import data_dir, find_root, models_dir, profiles_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="airctrl", description="Your body is the controller.")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--profile", type=str, default="default", help="profile name in profiles/")
    parser.add_argument("--backend", choices=["vigem", "sendinput", "null"], default="vigem")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--pose", choices=["lite", "full"], default="lite")
    parser.add_argument("--no-gui", action="store_true", help="headless: print signals to stdout")
    parser.add_argument("--overlay", action="store_true", help="show the click-through HUD over games")
    parser.add_argument("--wizard", action="store_true", help="force the first-run checks")
    parser.add_argument(
        "--overlay-pos",
        choices=["bottom-left", "bottom-right", "top-left", "top-right"],
        default="bottom-left",
    )
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--check", action="store_true", help="verify models, driver, camera and exit")
    parser.add_argument(
        "--diagnose",
        nargs="?",
        type=float,
        const=15.0,
        metavar="SECONDS",
        help="measure live signals and explain what is not working",
    )
    args = parser.parse_args(argv)

    if args.list_cameras:
        from .capture import list_cameras

        for cam in list_cameras():
            print(f"[{cam.index}] {cam.name}  {cam.width}x{cam.height} @ {cam.fps:.0f}")
        return 0

    if args.check:
        return _check()

    if args.diagnose is not None:
        from .diagnose import run as diagnose

        return diagnose(args.diagnose, args.profile, args.camera)

    from .engine import Engine, EngineConfig
    from .mapping import Profile

    profile_path = profiles_dir() / f"{args.profile}.yaml"
    try:
        profile = Profile.load(profile_path)
    except FileNotFoundError:
        print(f"profile not found: {profile_path}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"profile invalid: {exc}", file=sys.stderr)
        return 2

    cfg = EngineConfig(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        backend=args.backend,
        pose_model="pose_landmarker_full.task" if args.pose == "full" else "pose_landmarker_lite.task",
        data_dir=data_dir(),
    )
    engine = Engine(cfg, profile)

    if args.no_gui:
        return _headless(engine)

    from PySide6.QtWidgets import QApplication

    from .hotkeys import register
    from .ui.hud import OverlayController
    from .ui.main_window import MainWindow
    from .ui.theme import QSS

    app = QApplication(sys.argv[:1])
    app.setApplicationName("AIRCTRL")
    app.setStyleSheet(QSS)

    win = MainWindow(engine)
    win.show()

    overlay = OverlayController(args.overlay, args.overlay_pos)
    overlay.attach(engine)
    win.set_overlay(overlay)
    win.btn_overlay.setChecked(args.overlay)

    hotkeys = register(
        {"panic": "f10", "toggle": "f9", "overlay": "f8", "recenter": "f7"},
        {
            "panic": win.panic,
            "toggle": win.toggle_run,
            "overlay": lambda: overlay.overlay and overlay.toggle(),
            "recenter": win.recenter,
        },
    )

    try:
        engine.start()
        engine.resume()
        win.btn_start.setText("Stop")
    except Exception as exc:
        print(f"engine failed to start: {exc}", file=sys.stderr)

    # First run (or --wizard): walk the four checks that catch almost every
    # "it doesn't work" report, before the user has to file one.
    first_run_marker = data_dir() / ".setup_complete"
    if args.wizard or not first_run_marker.exists():
        from .ui.wizard import Wizard

        engine.stop()  # the wizard drives its own capture so it can verify things

        def _after_wizard() -> None:
            first_run_marker.parent.mkdir(parents=True, exist_ok=True)
            first_run_marker.write_text("ok", encoding="utf-8")
            try:
                engine.start()
                engine.resume()
                win.btn_start.setText("Stop")
                win.flash("ready — pick a profile for your game")
            except Exception as exc:
                print(f"engine failed to start: {exc}", file=sys.stderr)

        wiz = Wizard(engine, on_finish=_after_wizard)
        wiz.show()

    code = app.exec()
    hotkeys.stop()
    overlay.stop()
    engine.stop()
    return code


def _check() -> int:
    """Verify the whole chain, not just that files exist.

    A packaging mistake once produced an .exe that passed a naive file check and then
    crashed on launch, because matplotlib had been excluded and mediapipe imports it.
    So this now actually constructs each component instead of assuming.
    """
    ok = True
    root = find_root()
    print(f"[info] root: {root}")

    models = models_dir()
    for name in ("pose_landmarker_lite.task", "hand_landmarker.task"):
        p = models / name
        if p.exists():
            print(f"[ok]   model {name} ({p.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"[fail] model {name} missing — run scripts/fetch_models.py")
            ok = False

    try:
        import mediapipe

        print(f"[ok]   mediapipe {mediapipe.__version__}")
    except Exception as exc:
        print(f"[fail] mediapipe import failed: {exc}")
        ok = False

    # Importing mediapipe is not enough: the failure was inside its own submodules.
    try:
        from .tracker import Tracker

        Tracker(models).close()
        print("[ok]   pose + hand landmarkers constructed")
    except Exception as exc:
        print(f"[fail] tracker failed to initialise: {exc}")
        traceback.print_exc()
        ok = False

    try:
        from .input_backend import SendInputBackend, ViGEmBackend, XInputReader

        b = ViGEmBackend()
        if b.open():
            print(f"[ok]   vigem: {b.status}")
            time.sleep(1.0)
            r = XInputReader()
            if r.available:
                state = r.read()
                print(
                    f"[{'ok' if state else 'warn'}]   xinput readback: "
                    f"{'pad visible' if state else 'no pad'}"
                )
            b.close()
        else:
            print(f"[warn] vigem: {b.status} — will fall back to SendInput")
        s = SendInputBackend()
        s.open()
        s.neutral()
        s.close()
        print("[ok]   sendinput fallback available")
    except Exception as exc:
        print(f"[fail] input backend check failed: {exc}")
        ok = False

    try:
        from .capture import list_cameras

        cams = list_cameras(3)
        if cams:
            print(f"[ok]   cameras: {', '.join(f'{c.index} ({c.width}x{c.height})' for c in cams)}")
        else:
            print("[fail] no camera found")
            ok = False
    except Exception as exc:
        print(f"[fail] camera check failed: {exc}")
        ok = False

    try:
        from .mapping import Profile
        from .ui.profile_editor import KNOWN_SIGNALS

        for path in sorted(profiles_dir().glob("*.yaml")):
            problems = Profile.load(path).validate(set(KNOWN_SIGNALS))
            if problems:
                print(f"[fail] profile {path.name}: {problems}")
                ok = False
            else:
                print(f"[ok]   profile {path.name}")
    except Exception as exc:
        print(f"[fail] profile check failed: {exc}")
        ok = False

    print()
    print("All checks passed." if ok else "Some checks FAILED — see above.")
    return 0 if ok else 1


def _headless(engine) -> int:
    import time

    engine.start()
    engine.resume()
    print("running headless — ctrl+c to stop", file=sys.stderr)
    try:
        while True:
            snap = engine.snapshot()
            pad = snap.pad
            print(
                f"\rfps {snap.capture_fps:4.0f} infer {snap.infer_ms:5.1f}ms "
                f"LX {pad.left_x:+.2f} LY {pad.left_y:+.2f} RT {pad.rt:.2f} "
                f"btn {','.join(sorted(pad.buttons)) or '-'}    ",
                end="",
                flush=True,
            )
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
