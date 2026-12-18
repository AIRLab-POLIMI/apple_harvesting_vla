"""
Apple picking task registration.

Registered tasks:
- Lerobot-Piper-Apple-Picking-HedgeV2: static-hedge variant (V2, production)
- Lerobot-Piper-Apple-Picking-HedgeV1: simple static-hedge variant

hedge_v1 (ApplePickingV1EnvCfg) vs hedge/V2 (ApplePickingV2EnvCfg), the two
hedge scenes:
- hedge_v1: fixed apple_1..apple_5 pool, environment/plane pose set once at spawn
  (no per-reset motion), plain random per-apple spawn poses plus 40%-weighted
  special layouts, solid randomized ground-plane color, no foliage-texture or
  plane-patch randomization, a single lighting profile, authored apple and leaf
  materials (no matte override on the apples).
- hedge/V2: fixed hedge pose re-applied at
  every reset with the backdrop plane also moved (see move_plane_forward at
  startup), apple_1..apple_6 in the scene with at most apple_1..apple_5 active,
  40%-weighted special
  apple layouts (clusters/lines/arcs/etc.) on top of plain random spawn,
  per-episode foliage-texture + plane-patch domain randomization on top of the
  ground-color randomization hedge_v1 already has, and a branch above every
  apple that has room for one -- a USD cylinder hung 3-5 cm above the stem
  socket, pointing into the hedge, which is a real obstacle (kinematic collider
  plus a box published to the cuRobo planner) and disappears the moment its own
  apple detaches. Switch: V2_HEDGE_BRANCH=0, or --tune hedge_branch=false on the
  collector; geometry and the room-above criterion live in
  :mod:`piper_harvest_lab.branch_layout`. hedge_v1 hangs no branch.
"""

import gymnasium as gym

# Register environments (versionless)
gym.register(
    id="Lerobot-Piper-Apple-Picking-HedgeV2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.apple_picking_v2_env_cfg:ApplePickingV2EnvCfg",
    },
)

gym.register(
    id="Lerobot-Piper-Apple-Picking-HedgeV1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.apple_picking_v1_env_cfg:ApplePickingV1EnvCfg",
    },
)

