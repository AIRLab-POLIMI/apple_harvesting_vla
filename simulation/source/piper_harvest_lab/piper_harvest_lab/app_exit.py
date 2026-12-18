"""How a script that runs Isaac ends: with the code of what happened, before the app's shutdown.

Once the app is up the process no longer ends with Python's exit code: the Kit shutdown
(simulation_app.close(), which the app also runs at interpreter exit) ends it with 0 and does
not return to Python. An exception that reaches the top level, a SystemExit, or an exception on
its way out of a ``finally`` that closes the app would leave the process with 0, and whoever
launched it would take a failed run for a finished one; in the ``finally`` case the traceback is
not even printed. Isaac-free, standard library only.

- ``install()``, right after the app is created: from then on an exception that reaches the top
  level is printed and ends the process with its code.
- ``end(code)``: flush and end now, in place of a SystemExit after the boot.
- ``end_if_failing()``, in a ``finally`` just before ``simulation_app.close()``: the exception on
  its way out, if any, printed and turned into the exit code; with none it does nothing.
- ``report(exc)`` and ``exit_code(exc)``: how an exception is printed and the code it ends the
  process with, for an exit of one's own (the collector's, collector_runtime._exit_on_failure).

Codes: SystemExit its own (a message: 1), KeyboardInterrupt 130, any other exception 1.
"""
import os
import sys
import traceback


def end(code):
    """Flush the output and end the process now, with `code`."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(code))


def exit_code(exc):
    """The process exit code an exception stands for."""
    if isinstance(exc, SystemExit):
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else 1
    if isinstance(exc, KeyboardInterrupt):
        return 130
    return 1


def report(exc):
    """Print exc as Python prints what reaches the top level: a SystemExit only its message,
    any other exception its traceback."""
    if isinstance(exc, SystemExit):
        if exc.code is not None and not isinstance(exc.code, int):
            print(exc.code, file=sys.stderr)          # as Python does for SystemExit('message')
    else:
        traceback.print_exception(type(exc), exc, exc.__traceback__)


def _uncaught(exc_type, exc, tb):
    report(exc)
    end(exit_code(exc))


def install():
    """From here on an exception that reaches the top level ends the process with its code."""
    sys.excepthook = _uncaught


def end_if_failing():
    """In a ``finally`` before simulation_app.close(): end with the code of the exception on its
    way out, printed first; return when there is none (or it asks for code 0)."""
    exc = sys.exc_info()[1]
    if exc is None or exit_code(exc) == 0:
        return
    report(exc)
    end(exit_code(exc))
