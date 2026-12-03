"""PyInstaller entrypoint for standalone Windows 11 executable."""

from __future__ import annotations

from multiprocessing import freeze_support
import sys
import traceback


def _should_pause_on_error() -> bool:
    if sys.platform != "win32":
        return False
    if "--no-pause" in sys.argv:
        return False
    if "--pause" in sys.argv:
        return True
    return getattr(sys, "frozen", False) and len(sys.argv) <= 1


def _wait_before_exit() -> None:
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        if sys.stdin is not None:
            input("\nPress Enter to close...")
    except (EOFError, OSError):
        pass


if __name__ == "__main__":
    freeze_support()
    exit_code = 0
    try:
        from surgipdf.cli import main

        main()
    except SystemExit as exc:
        code = exc.code
        exit_code = code if isinstance(code, int) else (1 if code else 0)
        already_paused = "--batch" in sys.argv and "--pause" in sys.argv and exit_code == 1
        if exit_code != 0 and not already_paused and _should_pause_on_error():
            _wait_before_exit()
    except Exception:
        traceback.print_exc()
        exit_code = 1
        if _should_pause_on_error():
            _wait_before_exit()
    if exit_code != 0:
        sys.exit(exit_code)
