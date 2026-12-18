"""Integrate ``AppLauncher`` while preserving standard ``--help`` behavior.

Isaac Lab performs an internal parse while help is temporarily disabled. When help
is requested, this wrapper relaxes required arguments for that internal parse and
restores them immediately afterwards. Normal parsing and required-argument errors
are unchanged.
"""

from __future__ import annotations

import argparse
import sys

__all__ = ["add_app_launcher_args"]


def add_app_launcher_args(parser: argparse.ArgumentParser) -> None:
    """Drop-in replacement for ``AppLauncher.add_app_launcher_args``."""
    # Imported here, not at module scope, so this module stays cheap and
    # side-effect-free for callers that only want the symbol.
    from isaaclab.app import AppLauncher

    relaxed: list = []
    if "-h" in sys.argv or "--help" in sys.argv:
        for action in parser._actions:
            if getattr(action, "required", False):
                action.required = False
                relaxed.append(action)
        # A required mutually-exclusive group carries its own `required` flag, which
        # argparse checks separately from the per-action one (render_scene.py has one).
        for group in getattr(parser, "_mutually_exclusive_groups", []):
            if getattr(group, "required", False):
                group.required = False
                relaxed.append(group)
    try:
        AppLauncher.add_app_launcher_args(parser)
    finally:
        for item in relaxed:
            item.required = True
