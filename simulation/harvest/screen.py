"""Script output and exit codes.

Isaac and LeRobot print hundreds of lines. A script redirects all of them to a log file and keeps the screen for its
own few lines. Once the Isaac app is running, the process exits with code 0 whatever happens: `run` exits with 1 after
an error in the script's main, and `guard` after an error between app start and main (such as a failed import), so
that whoever launched the script does not mistake a failed run for a completed one.

Ctrl+C, or the SIGTERM sent by `timeout`, only requests a stop (`run`): the rollout loop (`harvest.rollout`), or a
script's own step loop (`step`), raises a KeyboardInterrupt at its next step, in this package's code, so that whatever
main opened gets closed (a collection recorder finalizes its dataset). Raised at an arbitrary point in main, the
interrupt could land in an Isaac physics callback, which swallows it, or halfway through a message to a worker. A
second signal ends the process immediately.
"""
import os
import signal
import sys
import traceback

stop_asked = False      # set by Ctrl+C or SIGTERM: step loops stop at their next step (`step`, `harvest.rollout`)


def quiet(log):
    """Redirect all further output of this process and its children to the file `log`.
    Returns `say(line)`, which writes a line to the screen and to the log."""
    sys.stdout.flush()
    sys.stderr.flush()
    screen = os.fdopen(os.dup(1), "w")
    file = open(log, "a")
    os.dup2(file.fileno(), 1)       # the file descriptors, not sys.stdout: Isaac writes from C++
    os.dup2(file.fileno(), 2)

    def say(line: str):
        print(line, file=screen, flush=True)
        print(line, flush=True)
    return say


def run(main, app, say=print, log=None):
    """Run `main()` and close the Isaac `app`; after an error, report where it is and exit with code 1.
    A script that redirects its output (`quiet`) passes its `say` and `log`."""
    # errors in main end the process here: restore the Isaac hook, since `guard` covers only what comes before main
    sys.excepthook = getattr(sys.excepthook, "replaced", sys.excepthook)
    for stop in (signal.SIGINT, signal.SIGTERM):   # Isaac handlers exit at once, skipping main's finally, or not at all
        signal.signal(stop, ask_to_stop)
    try:
        main()
    except BaseException:
        traceback.print_exc()
        failed(say, log)
    sys.stdout.flush()              # app.close() ends the process at once and would lose buffered output
    app.close()


def ask_to_stop(signum, frame):
    """Ctrl+C or SIGTERM: stop the run at its next step; the same signal again ends the process immediately."""
    global stop_asked
    stop_asked = True
    signal.signal(signum, signal.SIG_DFL)


def step(env, action):
    """`env.step(action)` for a script that steps the environment itself; after a stop request, raise a
    KeyboardInterrupt instead, as `harvest.rollout` does at its steps."""
    if stop_asked:
        raise KeyboardInterrupt("asked to stop")
    return env.step(action)


def guard(say=print, log=None):
    """Until `run` starts the script's main, make an uncaught error (such as a failed import) exit with code 1, as an
    error in main does. A script calls it right after the Isaac app starts, with the `say` and `log` it passes to
    `run`."""
    shown = sys.excepthook          # the Isaac hook, which prints the error

    def caught(*error):
        shown(*error)
        failed(say, log)
    caught.replaced = shown         # restored by `run`
    sys.excepthook = caught


def failed(say, log):
    """Report where the error is and exit with code 1."""
    say(f"failed: the error is at the end of {log}" if log else "failed: the error is above")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)                     # app.close() would exit with code 0
