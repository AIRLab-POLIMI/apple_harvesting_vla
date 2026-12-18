"""Launch autonomous Piper apple collection in Isaac Lab.

The episode machine lives in ``collector_episode``. The cuRobo planner runs in
a separate subprocess: Isaac's loaded Warp must never share its process.

Run from the repository root (the script itself also works from another cwd)::

    /path/to/isaac-env/bin/python -u scripts/collect/auto_collect_curobo.py \
        --output_dir ./outputs/collect/run_123 --num_episodes 1 --headless
"""

from __future__ import annotations

import faulthandler
import os
import signal
import sys


# The collector's Isaac-free sibling modules and the piper_harvest_lab package of this checkout
# resolve independent of cwd, and ahead of the package installed in the environment.
_SELF_DIR = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(_SELF_DIR)), "source", "piper_harvest_lab")
for _path in (_PACKAGE_DIR, _SELF_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


class ShutdownState:
    """Preserve recorded episodes across the first stop signal.

    A second signal forces finalization when the episode machine is wedged.
    AppLauncher replaces signal handlers during boot, so runtime installs this
    handler again after creating the environment.
    """

    def __init__(self) -> None:
        self.asked = False
        self.recorder = None

    def handle(self, _signum, _frame) -> None:
        if not self.asked:
            self.asked = True
            print("\n[SHUTDOWN] stop requested -- finishing this episode, then finalizing. "
                  "Send it again to finalize immediately (use that if it looks wedged).",
                  flush=True)
            return
        print("\n[SHUTDOWN] forcing finalize from the signal handler", flush=True)
        try:
            if self.recorder is not None:
                self.recorder.finalize()
                print("[SHUTDOWN] dataset finalized", flush=True)
        except Exception as exc:
            print(f"[SHUTDOWN] finalize failed: {exc}", flush=True)
        os._exit(3)

    def install(self) -> None:
        for name in ("SIGTERM", "SIGINT"):
            try:
                signal.signal(getattr(signal, name), self.handle)
            except Exception:
                pass


def main() -> int:
    shutdown = ShutdownState()
    try:
        faulthandler.register(signal.SIGUSR1, all_threads=True, chain=True)
    except Exception:
        pass
    shutdown.install()

    from collector_cli import prepare

    launch = prepare()  # --help, --tune list, and invalid inputs exit before boot.
    from isaaclab.app import AppLauncher
    from piper_harvest_lab import app_exit

    simulation_app = AppLauncher(launch.args).app
    app_exit.install()   # from here on an exception ends the collector with its code, not 0 (app_exit.py)

    # Imported only after SimulationApp starts, as Isaac runtime modules require.
    from collector_runtime import run

    return run(launch, simulation_app, shutdown)


if __name__ == "__main__":
    sys.exit(main())
