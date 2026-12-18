"""Helpers for the SO-101 leader arm used during teleop / DAgger.

The functions here are deliberately Isaac-agnostic: they only know about
``torch.Tensor``, the lerobot leader drivers, and the stateless mapping in
``joint_mapping``. This keeps teleoperation and DAgger on the same leader I/O
code without dragging Isaac dependencies into either path.

Two leader profiles are selectable via ``--leader_type`` (see
:data:`LEADER_PROFILES`); both present the same canonical 7-slot leader vector
``[j1..j6, gripper]`` to callers, so the downstream mapping, recorder, and
alignment code are profile-agnostic:

* ``7dof`` (default): the custom ``so101_leader_7dof`` driver, 6 arm joints +
  gripper, one motor per slot.
* ``6dof``: a stock SO-ARM/SO-101 leader (upstream ``so101_leader`` /
  ``SO101Leader``), 5 arm joints + gripper. Piper joint 4 (forearm roll) has no
  motor and is pinned (``joint_mapping.PIN_J4_SIM_RAD``); reads are expanded to
  7 slots via ``joint_mapping.stock6_to_leader7`` and writes/alignment drop the
  pinned slot (:data:`LeaderProfile.native_slots`).

Lifecycle (mirrors the dagger_collect.py pattern):
    robot, cfg, profile = make_leader(port="/dev/ttyACM0", leader_type="7dof")
    disable_torque(robot)                       # idle
    ...                                         # episode boundary
    enable_torque(robot)                        # leader follows sim
    while in_policy_mode:
        send_position(robot, policy_action_7, profile)
    disable_torque(robot)                       # let the human takeover
    while in_manual_mode:
        action_7 = read_leader_7(robot, device, profile, qmin_8, qmax_8)
    ...
    disable_torque(robot); robot.disconnect()   # cleanup
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .joint_mapping import STOCK6_TO_LEADER7_SLOT, stock6_to_leader7

# Joint name order expected by the custom 7-DOF SO-101 leader bus. Keep in sync
# with ``scripts/dagger_collect.py``; if the driver ever renames a joint we want
# a single place to update.
SO101_JOINT_ORDER = [
    "joint_1.pos", "joint_2.pos", "joint_3.pos",
    "joint_4.pos", "joint_5.pos", "joint_6.pos",
    "gripper.pos",
]

# ``get_action()`` keys for a stock SO-ARM/SO-101 leader (upstream
# ``lerobot.teleoperators.so101_leader``), in the order they map onto Piper
# slots (see ``joint_mapping.STOCK6_TO_LEADER7_SLOT``). 5 arm joints + gripper;
# no forearm-roll motor.
STOCK_SO101_JOINT_ORDER = [
    "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
    "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
]


@dataclass(frozen=True)
class LeaderProfile:
    """Describes one physical leader variant and how it maps to the 7-slot vector.

    Attributes:
        name: profile key ("7dof" / "6dof").
        module: lerobot teleoperator submodule holding the driver + config.
        config_cls / leader_cls: class names inside ``module``.
        joint_order: ``get_action()`` keys, in the order they fill ``native_slots``.
        native_slots: index in the canonical 7-slot leader vector that each
            entry of ``joint_order`` corresponds to. This is exactly the set of
            operator-controlled slots; any slot not listed (e.g. the pinned j4
            in 6dof) is filled from the mapping pin and excluded from writes and
            alignment comparisons.
        pinned_joint: human-readable name of the pinned Piper joint, or None.
    """

    name: str
    module: str
    config_cls: str
    leader_cls: str
    joint_order: list[str]
    native_slots: list[int]
    pinned_joint: str | None


LEADER_PROFILES: dict[str, LeaderProfile] = {
    "7dof": LeaderProfile(
        name="7dof",
        module="lerobot.teleoperators.so101_leader_7dof",
        config_cls="SO101Leader7dofConfig",
        leader_cls="SO101Leader7dof",
        joint_order=SO101_JOINT_ORDER,
        native_slots=[0, 1, 2, 3, 4, 5, 6],
        pinned_joint=None,
    ),
    "6dof": LeaderProfile(
        name="6dof",
        module="lerobot.teleoperators.so101_leader",
        config_cls="SO101LeaderConfig",
        leader_cls="SO101Leader",
        joint_order=STOCK_SO101_JOINT_ORDER,
        native_slots=list(STOCK6_TO_LEADER7_SLOT),
        pinned_joint="j4 (forearm roll)",
    ),
}


def resolve_leader_profile(leader_type: str) -> LeaderProfile:
    """Look up a :class:`LeaderProfile` by ``--leader_type`` key."""
    profile = LEADER_PROFILES.get(leader_type)
    if profile is None:
        raise ValueError(
            f"Unknown leader_type {leader_type!r}; expected one of "
            f"{sorted(LEADER_PROFILES)}"
        )
    return profile


def _torque_op_with_retry(leader_robot, op_name: str, attempts: int = 3, delay_s: float = 0.05) -> bool:
    """Run ``op_name`` ('enable_torque' or 'disable_torque') on the leader with retries.

    The Feetech motor bus can emit a transient TX/RX timeout on the first write
    after a serial reconnect. A 50 ms wait and retry usually recovers. Try up to ``attempts``
    tries; if all fail we log and return False so the caller knows the leader
    is in an indeterminate torque state and can decide whether to abort the
    episode (in dagger mode the caller continues anyway: torque-off-after-fail
    just means the visual mirror is missing, the read path still works).
    """
    import time as _time
    last_err = None
    for attempt in range(1, attempts + 1):
        try:
            if hasattr(leader_robot, op_name):
                getattr(leader_robot, op_name)()
            else:
                getattr(leader_robot.bus, op_name)()
            if attempt > 1:
                print(f"[LEADER] {op_name} succeeded on attempt {attempt}/{attempts}", flush=True)
            return True
        except Exception as e:
            last_err = e
            if attempt < attempts:
                _time.sleep(delay_s)
    print(f"[LEADER] WARN: {op_name} failed after {attempts} attempts: {last_err}", flush=True)
    return False


def enable_torque(leader_robot) -> bool:
    """Best-effort torque-on with retries on transient bus errors.

    Returns True on success, False if all retries failed (caller decides
    whether to abort or continue with degraded mirror).
    """
    return _torque_op_with_retry(leader_robot, "enable_torque")


def disable_torque(leader_robot) -> bool:
    """Best-effort torque-off with retries on transient bus errors.

    Returns True on success, False if all retries failed (caller decides
    whether to abort; it is usually safe to continue: the leader is mechanically
    free regardless of whether torque-disable succeeded electrically).
    """
    return _torque_op_with_retry(leader_robot, "disable_torque")


def send_position(
    leader_robot,
    leader_action_7: torch.Tensor,
    profile: LeaderProfile | None = None,
) -> None:
    """Mirror a canonical 7-slot leader-space target onto the physical leader.

    Used during the DAgger alignment state before manual takeover.
    Best-effort: write failures are logged, not raised, so a momentary serial
    hiccup does not abort an episode.

    ``profile`` (default: 7dof) selects which slots of ``leader_action_7`` are
    written and under which motor names. For the 6dof stock leader the pinned
    j4 slot is dropped and the 5 arm joints + gripper are written to the stock
    motor names, so the physical leader never receives a command for a joint it
    does not have.
    """
    if profile is None:
        profile = LEADER_PROFILES["7dof"]
    vals = leader_action_7.detach().cpu().tolist()
    # The driver method expects dataset-style `.pos` keys, while the raw bus
    # fallback expects bare motor names. Slots absent from ``native_slots``
    # (the pinned j4 in 6dof) are intentionally omitted.
    feature_pos_dict = {
        name: float(vals[slot])
        for name, slot in zip(profile.joint_order, profile.native_slots, strict=True)
    }
    try:
        if hasattr(leader_robot, "write_goal_positions"):
            leader_robot.write_goal_positions(feature_pos_dict)
        else:
            bus_pos_dict = {
                name.removesuffix(".pos"): value
                for name, value in feature_pos_dict.items()
            }
            leader_robot.bus.sync_write("Goal_Position", bus_pos_dict)
    except Exception as e:
        print(f"[LEADER] WARN: could not write goal position: {e}")


def sanitize_leader_action_7(action_7: torch.Tensor, device) -> torch.Tensor:
    """Defensive clamp of leader 7-DOF action to safe ranges.

    The leader bus reports raw degrees / unit positions; out-of-range
    values can come from a stuck encoder or a serial glitch. We clamp
    to the joint envelope (±100 for arm joints, [0, 100] for the
    gripper) so an outlier read never propagates downstream into
    ``map_leader_to_sim_logical`` (which would extrapolate the robot
    pose and the policy normalizer in unpredictable ways).
    """
    action_7 = torch.as_tensor(action_7, dtype=torch.float32, device=device).clone().view(-1)
    if action_7.shape[0] != 7:
        raise ValueError(f"Expected 7-dim leader action, got {tuple(action_7.shape)}")
    action_7[:6] = action_7[:6].clamp(-100.0, 100.0)
    action_7[6] = action_7[6].clamp(0.0, 100.0)
    return action_7


def read_leader_raw_7(
    leader_robot,
    device,
    profile: LeaderProfile | None = None,
    qmin_8: torch.Tensor | None = None,
    qmax_8: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read the leader as the canonical 7-slot vector, without sanitizing.

    ``profile`` (default: 7dof) selects how the raw ``get_action()`` dict is
    turned into ``[j1..j6, gripper]``:

    * 7dof: one motor per slot, read straight through.
    * 6dof: the 5 stock arm joints + gripper are expanded to 7 slots via
      ``joint_mapping.stock6_to_leader7`` with j4 pinned; ``qmin_8``/``qmax_8``
      (from ``read_sim_joint_limits_logical``) are required to place the pin.

    Sanitizing is left to the caller so the teleop-record path can keep its
    exact raw-leader recording behaviour; see :func:`read_leader_7` for the
    sanitized variant used by DAgger.
    """
    if profile is None:
        profile = LEADER_PROFILES["7dof"]
    leader_dict = leader_robot.get_action()
    native = torch.tensor(
        [leader_dict[j] for j in profile.joint_order],
        dtype=torch.float32,
        device=device,
    )
    if profile.pinned_joint is None:
        return native
    if qmin_8 is None or qmax_8 is None:
        raise ValueError(
            f"read_leader_raw_7 with the {profile.name!r} profile requires "
            "qmin_8/qmax_8 to place the pinned joint."
        )
    return stock6_to_leader7(native, qmin_8, qmax_8, device)


def read_leader_7(
    leader_robot,
    device,
    profile: LeaderProfile | None = None,
    qmin_8: torch.Tensor | None = None,
    qmax_8: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read the current leader pose as a sanitized 7-slot tensor on ``device``.

    Thin wrapper over :func:`read_leader_raw_7` + :func:`sanitize_leader_action_7`.
    """
    leader_raw_7 = read_leader_raw_7(leader_robot, device, profile, qmin_8, qmax_8)
    return sanitize_leader_action_7(leader_raw_7, device)


def leader_alignment_error(
    leader_now_7: torch.Tensor,
    target_7: torch.Tensor,
    profile: LeaderProfile | None = None,
) -> float:
    """Max abs leader-space error over the operator-controlled slots.

    For the 7dof profile this is the max over all 7 slots. For the 6dof profile
    the pinned j4 slot is excluded, so alignment only requires the joints the
    stock leader can actually move.
    """
    if profile is None:
        profile = LEADER_PROFILES["7dof"]
    idx = torch.as_tensor(profile.native_slots, dtype=torch.long, device=leader_now_7.device)
    return float(torch.max(torch.abs(leader_now_7[idx] - target_7[idx])).item())


def _ensure_leader_teleop_importable() -> None:
    """Require the single installed LeRobot package tree named by LEROBOT_VERSION."""
    from piper_harvest_lab.lerobot_runtime import guard_lerobot_runtime

    guard_lerobot_runtime()


def make_leader(port: str = "/dev/ttyACM0", leader_type: str = "7dof"):
    """Connect to the selected leader and return ``(robot, cfg, profile)``.

    ``leader_type`` selects a :data:`LEADER_PROFILES` entry:

    * ``"7dof"`` (default): the custom ``so101_leader_7dof`` driver.
    * ``"6dof"``: a stock SO-ARM/SO-101 leader (upstream ``so101_leader`` /
      ``SO101Leader``); Piper j4 is pinned downstream (see this module's
      docstring). Both configs share the same constructor signature
      (``port``, plus inherited ``id`` / ``calibration_dir``), so calibration is
      resolved through lerobot's standard HF-cache location, no custom scheme.

    Caller is responsible for ``disable_torque(robot); robot.disconnect()``
    on shutdown, typically inside a try/finally. We return the resolved
    ``profile`` too so the caller can drive :func:`read_leader_raw_7`,
    :func:`read_leader_7`, :func:`send_position`, and
    :func:`leader_alignment_error` without a second lookup.

    We construct the leader directly via its driver class instead of going
    through ``make_robot_from_config``: that factory only knows about robot
    follower types (so100_follower, so101_follower, ...)
    and would raise on a teleoperator config, but the leader class itself
    accepts the config in its constructor, which is all we need here. The
    ``so101_leader_7dof`` driver comes from the vendored overlay
    (``vendor_patch/``), which applies to ``lerobot==0.4.0`` only; the
    installed 0.4.4 does not provide it.
    """
    import importlib

    profile = resolve_leader_profile(leader_type)
    _ensure_leader_teleop_importable()
    module = importlib.import_module(profile.module)
    from piper_harvest_lab.lerobot_runtime import guard_lerobot_runtime
    guard_lerobot_runtime()
    config_cls = getattr(module, profile.config_cls)
    leader_cls = getattr(module, profile.leader_cls)

    cfg = config_cls(port=port)
    robot = leader_cls(cfg)
    robot.connect()
    disable_torque(robot)
    return robot, cfg, profile
