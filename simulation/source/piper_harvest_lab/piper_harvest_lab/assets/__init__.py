"""Asset package for the Piper apple-picking sim.

This package exists so the USD/texture tree next to it can be located from
code as ``os.path.dirname(assets.__file__)`` (see
``tasks/manager_based/apple_picking/apple_picking_env_cfg.py``). It
deliberately exports no Python symbols.

The robot articulation actually used by the environments is ``PIPER_SCOUT_CFG``,
defined inline in ``apple_picking_env_cfg.py``.
"""
