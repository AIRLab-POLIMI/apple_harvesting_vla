"""Collector startup audit of PhysX arm drives, without importing Isaac or cuRobo.

References come from the selected task config, before collector overrides. Never
infer an effective drive gain from the CLI or from an actuator's cached defaults.
The comparison is against default evaluation of that task, not an arbitrary eval
run with its own --tune overrides. USD-inherited values are explicitly unverified.
"""
from __future__ import annotations

import re

import numpy as np

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
DRIVE_FIELDS = ("stiffness", "damping", "effort_limit_sim", "velocity_limit_sim")


def configured_dynamics(env_cfg):
    """Detached, JSON-safe snapshot; supports scalar and per-joint gain configs."""
    result = {field: [] for field in DRIVE_FIELDS}
    for joint in ARM_JOINTS:
        actuators = [act for act in env_cfg.scene.robot.actuators.values()
                     if any(re.fullmatch(expr, joint) for expr in act.joint_names_expr)]
        if len(actuators) != 1:
            raise RuntimeError(f"Arm dynamics audit requires one actuator for {joint}")
        for field in DRIVE_FIELDS:
            value = getattr(actuators[0], field, None)
            if isinstance(value, dict):
                matches = [v for expr, v in value.items() if re.fullmatch(expr, joint)]
                if len(matches) > 1:
                    raise RuntimeError(f"Ambiguous {field} for {joint}")
                value = matches[0] if matches else None
            result[field].append(None if value is None else float(value))
    result.update(
        gravity_disabled=env_cfg.scene.robot.spawn.rigid_props.disable_gravity,
        sim_dt_s=float(env_cfg.sim.dt),
        decimation=int(env_cfg.decimation),
        control_hz=1.0 / (float(env_cfg.sim.dt) * int(env_cfg.decimation)),
        transport_delay_ticks=0,
    )
    return result


def read_dynamics(env):
    """Read actual drive properties back from PhysX, including per-link gravity."""
    env = env.unwrapped
    robot = env.scene["robot"]
    joint_ids = [robot.joint_names.index(name) for name in ARM_JOINTS]
    view = robot.root_physx_view
    result = {}
    for field, getter in zip(DRIVE_FIELDS, (
        view.get_dof_stiffnesses, view.get_dof_dampings,
        view.get_dof_max_forces, view.get_dof_max_velocities,
    )):
        values = getter()[0].cpu().tolist()
        result[field] = [float(values[i]) for i in joint_ids]
    result.update(
        gravity_disabled=[bool(v) for v in view.get_disable_gravities()[0].cpu().tolist()],
        sim_dt_s=float(env.physics_dt),
        decimation=int(env.cfg.decimation),
        control_hz=1.0 / float(env.step_dt),
        transport_delay_ticks=0,  # collector sends commands directly to env.step
    )
    return result


def _comparison(actual, reference):
    differences, unverified = [], []
    for field, wanted in reference.items():
        observed = np.asarray(actual[field]).reshape(-1)
        wanted = np.broadcast_to(np.asarray(wanted, dtype=object), observed.shape)
        known = np.array([v is not None for v in wanted])
        if not known.all():
            unverified.append(field)
        if known.any() and not np.allclose(observed[known], wanted[known].astype(float),
                                          rtol=1e-5, atol=1e-6):
            differences.append(field)
    return differences, unverified


def _display(value):
    if isinstance(value, list):
        if value and all(v == value[0] for v in value):
            return _display(value[0])
        return "[" + ", ".join(_display(v) for v in value) + "]"
    if value is None:
        return "USD inherited (not compared)"
    if isinstance(value, bool):
        return str(value).lower()
    return f"{value:g}"


def configure_and_report(env, eval_reference, *, match_eval_dynamics, damping_override):
    """Apply only an explicit override, report readback, reject unexpected settings.

    Deliberate HIGH_PD/damping/timing overrides are accepted, with a warning.
    If PhysX disagrees with the selected config, fail before starting the planner
    or recording any episode. Never silently proceed after a failed audit.
    """
    expected = configured_dynamics(env.unwrapped.cfg)
    if damping_override is not None:
        import torch

        robot = env.unwrapped.scene["robot"]
        joint_ids = [robot.joint_names.index(name) for name in ARM_JOINTS]
        robot.write_joint_damping_to_sim(
            torch.full((1, len(joint_ids)), float(damping_override), device=robot.device),
            joint_ids=torch.tensor(joint_ids, device=robot.device),
        )
        expected["damping"] = [float(damping_override)] * len(ARM_JOINTS)

    actual = read_dynamics(env)
    differences, unverified = _comparison(actual, eval_reference)
    unexpected, _ = _comparison(actual, expected)
    status = "MISMATCH" if differences else ("PARTIAL MATCH" if unverified else "MATCH")
    print(f"\n[COLLECT DYNAMICS] {status} vs default evaluation of the SAME TASK", flush=True)
    print(f"[COLLECT DYNAMICS] match_eval_dynamics={match_eval_dynamics}; "
          f"explicit arm_damping_override={damping_override}", flush=True)
    for field, value in actual.items():
        print(f"[COLLECT DYNAMICS] {field}: effective={_display(value)}; "
              f"eval={_display(eval_reference[field])}", flush=True)
    if differences:
        print("[COLLECT DYNAMICS] WARNING: COLLECTION DIFFERS FROM EVALUATION: "
              + ", ".join(differences), flush=True)
    if unverified:
        print("[COLLECT DYNAMICS] USD-inherited reference values not independently verified: "
              + ", ".join(unverified), flush=True)
    if unexpected:
        raise RuntimeError("Arm dynamics readback disagrees with requested configuration: "
                           + ", ".join(unexpected))
    return dict(joints=list(ARM_JOINTS), effective=actual, eval_reference=eval_reference,
                reference_scope="same task, default evaluation tuning",
                differences=differences, unverified=unverified,
                match_eval_dynamics=bool(match_eval_dynamics),
                arm_damping_override=damping_override)
