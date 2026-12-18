"""
Contact force -> gripper tau mapping utilities.

Maps simulated contact sensor forces to gripper.tau values
matching the real sensor range used during teleop recording.
"""

import torch

# Contact force -> gripper.tau mapping constants
CONTACT_TAU_FORCE_SAT_N = 120.0
CONTACT_TAU_SCALE = 1.25 / CONTACT_TAU_FORCE_SAT_N
CONTACT_TAU_BIAS = 0.0
CONTACT_TAU_MIN = 0.0
CONTACT_TAU_MAX = 1.25

# Warning threshold for grip force feedback in logs
TAU_WARNING_THRESHOLD = 0.9

# Require both fingers to be in contact (N threshold)
CONTACT_BOTH_MIN_N = 0.5


def map_contact_force_to_tau_raw(force_val: float) -> float:
    """Map raw contact force magnitude to unbounded gripper.tau."""
    return float(CONTACT_TAU_BIAS + CONTACT_TAU_SCALE * force_val)


def map_contact_force_to_tau(force_val: float) -> float:
    """Map raw contact force magnitude to clipped gripper.tau."""
    force_sat = float(max(0.0, min(CONTACT_TAU_FORCE_SAT_N, force_val)))
    tau = map_contact_force_to_tau_raw(force_sat)
    return float(max(CONTACT_TAU_MIN, min(CONTACT_TAU_MAX, tau)))


def contact_force_from_sensor(sensor) -> float:
    """Return summed contact force magnitude from a ContactSensor (env 0)."""
    if sensor is None:
        return 0.0
    data = sensor.data
    forces = data.force_matrix_w
    if forces is None:
        forces = data.net_forces_w
    if forces is None:
        return 0.0
    forces = torch.nan_to_num(forces)
    if forces.ndim == 4:
        mags = torch.linalg.norm(forces, dim=-1).sum(dim=(1, 2))
    elif forces.ndim == 3:
        mags = torch.linalg.norm(forces, dim=-1).sum(dim=1)
    else:
        mags = torch.zeros((forces.shape[0],), device=forces.device)
    return float(mags[0].item())


def get_gripper_contact_forces(env) -> tuple[float, float, float]:
    """Return (left, right, total) contact force magnitudes."""
    sensors = env.unwrapped.scene.sensors
    left = sensors.get("contact_gripper_left", None)
    right = sensors.get("contact_gripper_right", None)
    left_mag = contact_force_from_sensor(left)
    right_mag = contact_force_from_sensor(right)
    return left_mag, right_mag, left_mag + right_mag


def get_wrist_palm_contact_force(env) -> float:
    """Total contact force magnitude on the wrist-palm link (link6),
    aggregated across all contacting bodies. Mirrors the
    `contact_gripper_left/right` semantics: no apple-filter, just the
    summed net force on the body. Returns 0.0 if the scene cfg has no such
    sensor. Caller applies a force threshold to decide what
    counts as a 'collision'."""
    sensor = env.unwrapped.scene.sensors.get("contact_wrist_palm", None)
    return contact_force_from_sensor(sensor)


def get_gripper_contact_tau(env) -> float:
    """Get gripper contact force and map it to gripper.tau.

    Sums the ``contact_gripper_left/right`` sensors; the scene cfg gives them no
    filter, so any contact on the fingers counts, not only apples.
    """
    total_force = 0.0
    sensors = env.unwrapped.scene.sensors
    for name in ("contact_gripper_left", "contact_gripper_right"):
        sensor = sensors.get(name, None)
        if sensor is None:
            continue
        data = sensor.data
        forces = data.force_matrix_w
        if forces is None:
            forces = data.net_forces_w
        if forces is None:
            continue
        forces = torch.nan_to_num(forces)
        if forces.ndim == 4:
            mags = torch.linalg.norm(forces, dim=-1).sum(dim=(1, 2))
        elif forces.ndim == 3:
            mags = torch.linalg.norm(forces, dim=-1).sum(dim=1)
        else:
            mags = torch.zeros((forces.shape[0],), device=forces.device)
        total_force += mags[0].item()

    return map_contact_force_to_tau(total_force)
