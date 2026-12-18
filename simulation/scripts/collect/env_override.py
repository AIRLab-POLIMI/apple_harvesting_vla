"""
Runtime override of the in-repo Apple-Picking env config, switching it to the
DynamicVLA control stack:

  * 6-DOF arm: JointPositionAction on joint[1-6]; upstream planning/IK
    targets body `link6` with a TCP offset along +Z.
  * Gripper: BinaryJointPositionAction on joint7/joint8 (open <-> close).
  * With match_eval_dynamics=True (the collector default), preserve the
    environment's gravity and actuators. False selects the DynamicVLA
    HIGH_PD profile (stiffness=400, damping=120, disable_gravity=True).
    Explicit runtime damping is handled and audited by arm_dynamics.py.
  * `ee_frame` FrameTransformer that the loop reads to know where the
    TCP actually is.

The cfg is mutated in place. The function returns the cfg so the call
site can also keep using it directly. Nothing in the `source/` tree
is modified: this only changes the cfg object handed to `gym.make`.
"""

from __future__ import annotations

from isaaclab.envs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    JointPositionActionCfg,
)
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass


# Geometry: mirror DynamicVLA's PiperActionCfg
TCP_OFFSET_M = 0.13503          # +Z of link6 to the centre of the fingers
HIGH_PD_STIFFNESS = 400.0
HIGH_PD_DAMPING = 120.0
# Gripper PD is left untouched: DynamicVLA only raises the arm in HIGH_PD,
# and the in-repo env's gripper (k=10000, d=500) is already tuned for the 30 N
# stem break_force. Overriding it risks weakening detach.


@configclass
class _ControlActionsCfg:
    """Replicates `PiperActionCfg` from DynamicVLA `simulations/configs/robot_cfg.py`."""

    # Joint-position action: the episode machine plans joint targets upstream
    # (cuRobo legs, Pinocchio IK on straight lines) and writes them here step
    # by step. Matches piper_ros-noetic's
    # "IK upstream, joint-space downstream" architecture: no streaming
    # Cartesian IK inside Isaac Lab. Joints listed explicitly so the
    # action order matches the ARM_SIGNS conversion (joint1..joint6).
    arm_action = JointPositionActionCfg(
        asset_name="robot",
        joint_names=["joint1", "joint2", "joint3",
                     "joint4", "joint5", "joint6"],
        scale=1.0,
        preserve_order=True,
        use_default_offset=False,
    )
    gripper_action = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["joint7", "joint8"],
        open_command_expr={"joint7": 0.035, "joint8": -0.035},
        close_command_expr={"joint7": 0.0, "joint8": 0.0},
    )


def _make_ee_frame_cfg() -> FrameTransformerCfg:
    """`ee_frame` sensor: the loop reads `scene["ee_frame"].data` like DynamicVLA.

    `Final_PiperAndScout_v2.usd` does not expose `base_link` as
    a discrete prim; `base_link` exists only as an articulation body_name. The source
    frame is `link1` (the first revolute body, known to exist as a prim under
    `piper_camera/`). `target_pos_w` is world-frame
    regardless of source choice, and the loop already converts world->robot
    manually.
    """
    marker_cfg = FRAME_MARKER_CFG.copy()
    marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    marker_cfg.prim_path = "/Visuals/EEFrameTransformer"
    return FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/piper_camera/link1",
        debug_vis=False,
        visualizer_cfg=marker_cfg,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/piper_camera/link6",
                name="end_effector",
                offset=OffsetCfg(pos=[0.0, 0.0, TCP_OFFSET_M]),
            ),
        ],
    )


def _apply_high_pd_to_robot(robot_cfg) -> None:
    """In-place: disable gravity + raise PD on the arm to DynamicVLA HIGH_PD."""
    if robot_cfg.spawn is not None and robot_cfg.spawn.rigid_props is not None:
        robot_cfg.spawn.rigid_props.disable_gravity = True

    actuators = getattr(robot_cfg, "actuators", None) or {}
    for _key, act in actuators.items():
        names = list(getattr(act, "joint_names_expr", None) or [])
        is_arm = any(
            n in {"joint1", "joint2", "joint3", "joint4", "joint5", "joint6"}
            or n.startswith("joint[1")
            for n in names
        )
        is_gripper = any(n in {"joint7", "joint8"} for n in names)
        if is_arm and not is_gripper:
            act.stiffness = HIGH_PD_STIFFNESS
            act.damping = HIGH_PD_DAMPING
        # Gripper actuator: intentionally left as the env configures it.


def apply_control_overrides(
    env_cfg,
    gripper_position: bool = False,
    match_eval_dynamics: bool = False,
) -> object:
    """Mutate `env_cfg` so the env behaves like DynamicVLA.

    - Replaces `env_cfg.actions` with JointPosition arm + gripper (Binary by default).
    - gripper_position=True -> JointPositionActionCfg on joint7/joint8 (continuous), like the
      teleop default env, so the collector can ramp the close to a target contact tau instead of
      a binary full-close. The recorded dataset action stays 7D (recorder maps sim8->leader7).
    - Adds `ee_frame` FrameTransformer to `env_cfg.scene`.
    - By default, disables gravity and raises arm PD for DynamicVLA compatibility
      behavior. match_eval_dynamics=True preserves the task's standard gravity
      and actuator tuning.
    """
    actions = _ControlActionsCfg()
    if gripper_position:
        actions.gripper_action = JointPositionActionCfg(
            asset_name="robot",
            joint_names=["joint7", "joint8"],
            scale=1.0,
            preserve_order=True,
            use_default_offset=False,
        )
    env_cfg.actions = actions

    scene_cfg = env_cfg.scene
    setattr(scene_cfg, "ee_frame", _make_ee_frame_cfg())

    robot_cfg = getattr(scene_cfg, "robot", None)
    if robot_cfg is not None and not match_eval_dynamics:
        _apply_high_pd_to_robot(robot_cfg)

    return env_cfg
