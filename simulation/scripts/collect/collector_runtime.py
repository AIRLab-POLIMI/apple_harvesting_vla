"""Post-boot resources and cross-episode lifecycle for the collector."""

from __future__ import annotations

import importlib
import json
import os
import sys
import threading
from contextlib import ExitStack
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg

import arm_dynamics
import collect_tuning
import collector_episode as episode
from collect_resume import resume_counters
from collector_sensors import camera_key as _camera_key, cameras as _cameras, csv_names as _csv_names
from curobo_client import CuroboClient
from env_override import apply_control_overrides
from collect_scenes import ENV_PACKAGE, make_runtime, spec as scene_spec
import piper_harvest_lab.tasks.manager_based.apple_picking  # noqa: F401  (register Gym task ids)
from piper_harvest_lab import app_exit
from piper_harvest_lab.joint_mapping import read_sim_joint_limits_logical
from piper_harvest_lab.lerobot_recorder import LeRobotRecorder
from piper_harvest_lab.recording_setup import configure_env_control_rate

# Frames the recorder's push worker may hold (LeRobotRecorder push_queue_frames): the control loop
# hands each frame over on the CPU and goes on while the worker finishes it and stores it. 8 frames of three 640x360 cameras are about 16 MB; a full
# queue makes push_frame wait.
RECORDER_PUSH_QUEUE_FRAMES = 8


def run(config, simulation_app, shutdown, scene_runtime=None) -> int:
    """Run the collection. ``scene_runtime`` (scene_runtime.SceneRuntime) replaces the one the
    scene declares (collect_scenes.make_runtime).

    A run that raises releases what it built -- planner, recorder (the saved episodes are
    flushed), environment -- and ends the process with the exception's code (app_exit) before
    simulation_app.close(), which may not return to Python and would lose that code."""
    with ExitStack() as failure:
        failure.push(_exit_on_failure)
        with ExitStack() as resources:
            return _run(config, simulation_app, shutdown, scene_runtime, resources)


def run_unit(config, simulation_app, shutdown, session) -> int:
    """One unit of a collector session: the run of run(), in a stage the
    session made, that leaves the process and the app as they are. It returns the run's code; at
    the end planner and environment are closed and the dataset goes to session.dataset_release
    (finalized in the background while the next unit runs). A failure releases what was built,
    the dataset finalized on the spot, and propagates."""
    with ExitStack() as resources:
        return _run(config, simulation_app, shutdown, None, resources, session=session)


def _exit_on_failure(exc_type, exc, tb):
    """Exit callback of run(): with an exception propagating (the resources already released),
    print it and end the process with its code, by the rule of piper_harvest_lab.app_exit:
    SystemExit its own (a message: 1), KeyboardInterrupt 130, any other exception 1."""
    if exc_type is None:
        return False
    app_exit.report(exc)
    episode._die(app_exit.exit_code(exc))
    return False


def _start_planner(scene_runtime, scene_def, curobo_python, stderr_log):
    """The planner client of the run: the class the scene runtime gives, started with the scene
    runtime's planner environment (variables of the server alone, not of this process) on the
    scene's robot configuration (collect_scenes; None leaves the planner's default)."""
    environment = {str(key): str(value) for key, value in scene_runtime.planner_environment().items()}
    for key, value in environment.items():
        print(f"[INFO] planner environment from the scene: {key}={value}")
    robot_cfg = scene_def.planner_config_path()
    if robot_cfg is not None:
        print(f"[INFO] planner configuration from the scene: {robot_cfg}")
    return scene_runtime.planner_class(CuroboClient)(curobo_python=curobo_python, stderr_log=stderr_log,
                                                     robot_cfg=robot_cfg, environment=environment)


class _EarlyPlanner:
    """A session unit's planner server started at the beginning of the run, when the scene knows
    its obstacle count before the environment exists (SceneRuntime.planner_obstacle_count): the
    server starts while the look and the environment are built. take() hands it to the run when it
    holds the slots the run computes; otherwise (or if its start failed) the run starts its own."""

    def __init__(self, start, obs_n):
        self.obs_n = int(obs_n)
        self.client = None
        self.error = None
        self.taken = False
        self.thread = threading.Thread(target=self._start, args=(start,), name="planner-start", daemon=True)
        self.thread.start()

    def _start(self, start):
        try:
            self.client = start()
        except BaseException as exc:      # reported by take()
            self.error = exc

    def take(self, obs_n):
        self.thread.join()
        if self.error is not None:
            print(f"[WARN] planner started early: {type(self.error).__name__}: {self.error}; starting it again")
            return None
        if int(obs_n) != self.obs_n:
            print(f"[WARN] planner started early with {self.obs_n} slots, the run needs {obs_n}; starting it again")
            self.client.close()
            return None
        self.taken = True
        return self.client

    def close_unused(self):
        self.thread.join()
        if self.client is not None and not self.taken:
            self.client.close()


def _run(config, simulation_app, shutdown, scene_runtime, resources, session=None) -> int:
    """The body of run() and run_unit(); resources (an ExitStack) receives the release of each
    resource as it is built, and is emptied when the run ends normally (the closing order is then
    the explicit one at the end). session: the collector session of run_unit(), None in a run of
    its own."""
    args_cli = config.args
    scene_def = scene_spec(args_cli.scene)
    _tuning_applied = config.tuning_applied
    _NUM_APPLE_WEIGHT_MAP = config.num_apple_weights
    _REMAINING_STOP_WEIGHT_MAP = config.remaining_stop_weights
    _RESUME_PROGRESS = config.resume_progress
    _RESUME_ATTEMPT = config.resume_attempt
    CUROBO_PYTHON = config.curobo_python
    # an end with a code of the run's own: the process exits (episode._die); in a session the unit
    # does (UnitHooks.die raises), and the process goes on
    die = episode._die if session is None else session.die
    episode.configure(config)
    if scene_runtime is None:
        scene_runtime = make_runtime(scene_def, config)
    early_planner = None
    _early_boxes = scene_runtime.planner_obstacle_count() if session is not None else None
    if _early_boxes is not None:
        # a session's unit: the planner server starts now, alongside the look and the environment
        os.environ["CUROBO_OBS_N"] = str((1 if args_cli.basket_obstacle else 0) + int(_early_boxes))
        os.environ["CUROBO_ORI_TOL"] = str(float(args_cli.curobo_ori_tol))
        _early_log = str(Path(args_cli.output_dir).with_suffix('.planner.log'))
        early_planner = _EarlyPlanner(lambda: _start_planner(scene_runtime, scene_def, CUROBO_PYTHON, _early_log),
                                      int(os.environ["CUROBO_OBS_N"]))
        resources.callback(early_planner.close_unused)
    _startup_seed = args_cli.seed if args_cli.startup_seed < 0 else args_cli.startup_seed
    torch.manual_seed(_startup_seed); np.random.seed(_startup_seed)
    try:    # control the startup apple scales (APPLE_RNG.choice in set_apple_scales_prestartup)
        episode._apple_base_cfg().APPLE_RNG = np.random.default_rng(_startup_seed)
    except Exception:
        pass
    _ofm = str(getattr(args_cli, "order_front_metric", "radial") or "radial")
    try:
        import pick_order as _pick_order
        if _ofm != _pick_order.PickOrderConfig().front_metric:
            _pick_order._FRONT_METRIC_OVERRIDE = _ofm
            print(f"[INFO] pick-order front metric -> {_ofm}")
    except Exception as _e:
        print(f"[WARN] could not set order_front_metric: {_e}")
    if bool(getattr(args_cli, "order_mate_thread_check", False)):
        try:
            import pick_order as _pick_order
            _pick_order._MATE_THREAD_OVERRIDE = True
            print("[INFO] pick-order cluster-mate relax gated on a real finger thread")
        except Exception as _e:
            print(f"[WARN] could not set order_mate_thread_check: {_e}")
    _ort = float(getattr(args_cli, "order_radial_tol_m", -1.0))
    if _ort >= 0.0:
        try:
            import pick_order as _pick_order
            _pick_order._RADIAL_TOL_OVERRIDE = _ort
            print(f"[INFO] pick-order radial frontier -> {_ort * 1000:.0f}mm "
                  f"(shallowest-first among DAG-legal candidates)")
        except Exception as _e:
            print(f"[WARN] could not set order_radial_tol_m: {_e}")
    if abs(float(getattr(args_cli, "plane_forward_m", 1.0)) - 1.0) > 1e-9:
        try:
            _bc = episode._apple_base_cfg()
            _bc._PLANE_FORWARD_M = float(args_cli.plane_forward_m)
            print(f"[INFO] backdrop plane pulled forward {_bc._PLANE_FORWARD_M:.2f} m "
                  f"(default 1.00) -> patches read as a more distant wall")
        except Exception as exc:
            print(f"[WARN] could not override plane_forward_m: {exc}")
    if float(getattr(args_cli, "lighting_b_prob", -1.0)) >= 0.0:
        try:
            _bc = episode._apple_base_cfg()
            _bc.RANDOM_CONFIG.lighting_profile_B_prob = float(min(1.0, args_cli.lighting_b_prob))
            # The probability alone is inert: lighting_two_profiles defaults to
            # False, which gates the B branch off (all episodes draw the moody
            # profile A). A B share needs the two-profile machinery, so enable it.
            _bc.RANDOM_CONFIG.lighting_two_profiles = True
            print(f"[INFO] lighting_profile_B_prob={_bc.RANDOM_CONFIG.lighting_profile_B_prob:.2f} "
                  f"(two-profile lighting enabled: A moody/overcast vs B sunny/warm)")
        except Exception as exc:
            print(f"[WARN] could not override lighting_profile_B_prob: {exc}")
    if float(getattr(args_cli, "lighting_a_dome_min", -1.0)) >= 0.0:
        try:
            _bc = episode._apple_base_cfg()
            _bc.RANDOM_CONFIG.dome_intensity_min = float(args_cli.lighting_a_dome_min)
            _bc.RANDOM_CONFIG.dome_intensity_max = max(
                float(_bc.RANDOM_CONFIG.dome_intensity_max),
                float(args_cli.lighting_a_dome_min) + 800.0)
            print(f"[INFO] profile-A dome floor -> {_bc.RANDOM_CONFIG.dome_intensity_min:.0f} "
                  f"(max {_bc.RANDOM_CONFIG.dome_intensity_max:.0f})")
        except Exception as exc:
            print(f"[WARN] could not override lighting_a_dome_min: {exc}")
    if float(args_cli.apple_tilt_max_deg) > 0.0:
        try:
            _bc = episode._apple_base_cfg()
            _bc.RANDOM_CONFIG.apple_tilt_max_deg = float(args_cli.apple_tilt_max_deg)
            _bc.RANDOM_CONFIG.apple_tilt_prob = float(args_cli.apple_tilt_prob)
            _bc.STEM_CONFIG.rot_stiffness = float(args_cli.apple_tilt_rot_stiffness)
            print(f"[INFO] apple stem TILT enabled: max={args_cli.apple_tilt_max_deg:.0f}deg "
                  f"prob={args_cli.apple_tilt_prob:.2f} "
                  f"rot_stiffness={args_cli.apple_tilt_rot_stiffness:.0f}")
        except Exception as exc:
            print(f"[WARN] could not enable apple tilt: {type(exc).__name__}: {exc}")
    # Minimum gap between the skins of two apples at spawn (--tune spawn_min_skin_gap_m).
    # The default is the environment's own value (2 mm): it exists to stop PhysX
    # interpenetration, not to let a finger through, and 2 mm already spawns apples nearly
    # touching. The lever for more tight clusters in the dataset is the grasp, not the
    # spawn: neighbouring apples spawn either way, and --tune cluster_gap_thread_roll=True
    # rolls a finger into the gap (see the comment on its wrist limits in collect_tuning.py).
    if args_cli.spawn_min_skin_gap_m is not None:
        try:
            _bc = episode._apple_base_cfg()
            _prev = float(_bc.RANDOM_CONFIG.spawn_min_skin_gap_m)
            _bc.RANDOM_CONFIG.spawn_min_skin_gap_m = float(args_cli.spawn_min_skin_gap_m)
            print(f"[INFO] spawn_min_skin_gap_m {_prev:.4f} -> "
                  f"{_bc.RANDOM_CONFIG.spawn_min_skin_gap_m:.4f} m")
        except Exception as exc:
            print(f"[WARN] could not override spawn_min_skin_gap_m: {type(exc).__name__}: {exc}")
    # --human_motion pacing overlay: applied at parse time by collect_tuning.apply()
    # (HUMAN_MOTION_OVERLAY; --tune and the profile beat it, see the
    # [INFO] tuning assignments line under --diag).
    if args_cli.min_apples > 0 or args_cli.max_apples > 0:
        min_apples = args_cli.min_apples if args_cli.min_apples > 0 else 1
        max_apples = args_cli.max_apples if args_cli.max_apples > 0 else len(episode.RED_APPLE_NAMES)
        try:
            base_cfg = episode._apple_base_cfg()
            base_cfg.RANDOM_CONFIG.num_apples_min = min_apples
            base_cfg.RANDOM_CONFIG.num_apples_max = max_apples
            from piper_harvest_lab.tasks.manager_based.apple_picking import apple_picking_v2_env_cfg

            weights = ["1" if min_apples <= n <= max_apples else "0"
                       for n in range(1, len(episode.RED_APPLE_NAMES) + 1)]
            os.environ["V2_NUM_RED_WEIGHTS"] = ",".join(weights)
            # Special layouts choose their own apple count, so disable them (on
            # both hedge versions -- only one runs, zeroing the other is inert)
            # only when the caller explicitly requests count bounds.
            apple_picking_v2_env_cfg.V2_SPECIAL_CONFIG_PROB = 0.0
            from piper_harvest_lab.tasks.manager_based.apple_picking import apple_picking_v1_env_cfg
            apple_picking_v1_env_cfg.V1_SPECIAL_CONFIG_PROB = 0.0
            print(f"[INFO] constrained red apples per scene to [{min_apples}, {max_apples}]")
        except Exception as exc:
            print(f"[ERROR] failed to apply apple-count bounds: {exc}")
            die(2)
    if _NUM_APPLE_WEIGHT_MAP is not None:
        os.environ["V2_NUM_RED_WEIGHTS"] = ",".join(
            str(_NUM_APPLE_WEIGHT_MAP.get(n, 0.0))
            for n in range(1, len(episode.RED_APPLE_NAMES) + 1)
        )
        # Unlike --min_apples/--max_apples this does not zero V2_SPECIAL_CONFIG_PROB:
        # the weights bias the uniform draw; the special layouts keep their own
        # count ranges (use --special_config_prob to shrink their share).
        print(f"[INFO] apple-count spawn weights: {os.environ['V2_NUM_RED_WEIGHTS']}")
    if str(getattr(args_cli, "apple_red_color", "") or ""):
        try:
            _rgb = tuple(float(x) for x in str(args_cli.apple_red_color).split(","))
            if len(_rgb) != 3 or not all(0.0 <= v <= 1.0 for v in _rgb):
                raise ValueError(f"need 3 floats in [0,1], got {args_cli.apple_red_color!r}")
        except Exception as exc:
            print(f"[ERROR] --tune apple_red_color: {exc}")
            die(2)
        episode._apple_base_cfg().RANDOM_CONFIG.apple_red_color = _rgb
        print(f"[INFO] apple_red_color -> {_rgb} (per-run, applied at prestartup bake)")
    if scene_def.branches:
        # The single branch knob. It has to be written before the env is created:
        # ApplePickingV2SceneCfg reads it in its __post_init__ to decide whether
        # the branch slots enter the scene or disappear altogether.
        os.environ["V2_HEDGE_BRANCH"] = "1" if bool(args_cli.hedge_branch) else "0"
        _v2 = episode._v2_cfg()
        if not scene_def.own_obstacles:      # a scene with obstacles of its own shows no branch
            print(f"[INFO] branch above the apple: {'on' if args_cli.hedge_branch else 'off'}"
                  + (f" (radius {_v2.V2_BRANCH_RADIUS_M * 1000:.1f} mm, "
                     f"length {_v2.V2_BRANCH_LENGTH_M * 1000:.0f} mm, "
                     f"height {_v2.V2_BRANCH_HEIGHT_MIN_M * 1000:.0f}-"
                     f"{_v2.V2_BRANCH_HEIGHT_MAX_M * 1000:.0f} mm above the stem)"
                     if args_cli.hedge_branch else ""))
    if str(getattr(args_cli, "plane_patch_bank", "") or "") and scene_def.patch_bank:
        os.environ["V2_PLANE_PATCH_BANK"] = str(args_cli.plane_patch_bank)
        print(f"[INFO] backdrop patch bank: {args_cli.plane_patch_bank}")
    if str(getattr(args_cli, "special_layout", "") or ""):
        # The env var carries a V2_ name but base.sample_special_config reads it
        # for both hedge versions.
        os.environ["V2_FORCE_SPECIAL_LABEL"] = str(args_cli.special_layout)
        print(f"[INFO] forced special layout: {args_cli.special_layout} "
              f"(fires on the special-config draw; raise --tune special_config_prob for every scene)")
    if args_cli.special_config_prob >= 0.0:
        try:
            _layout = importlib.import_module(f"{ENV_PACKAGE}.{scene_def.layout_module}")
            setattr(_layout, scene_def.special_config_prob_attr, float(args_cli.special_config_prob))
            print(f"[INFO] {scene_def.special_config_prob_attr}="
                  f"{getattr(_layout, scene_def.special_config_prob_attr):.2f}")
        except Exception as exc:
            print(f"[ERROR] failed to set special_config_prob: {exc}")
            die(2)
    if _REMAINING_STOP_WEIGHT_MAP is not None:
        args_cli._remaining_stop_w = sorted(_REMAINING_STOP_WEIGHT_MAP.items())
        print(f"[INFO] remaining_stop_weights: {args_cli._remaining_stop_w}")
    _hedge_task_id = scene_def.gym_id
    print(f"[INFO] scene: {scene_def.name} -> {_hedge_task_id}")
    # Layout options the scene does not read: warn instead of silently ignoring them.
    _given = {"num_apples_weights": _NUM_APPLE_WEIGHT_MAP is not None,
              "plane_patch_bank": bool(str(getattr(args_cli, "plane_patch_bank", "") or "")),
              "hedge_branch": "hedge_branch" in _tuning_applied}
    for _option in scene_def.inert_options():
        if _given[_option]:
            print(f"[WARN] {_option} is inert on {scene_def.name}.")
    env_cfg = parse_env_cfg(_hedge_task_id, device=args_cli.device,
                            num_envs=1, use_fabric=True)
    env_cfg = scene_runtime.configure_env(env_cfg, episode)
    eval_dynamics_reference = arm_dynamics.configured_dynamics(env_cfg)
    configured_control_hz = configure_env_control_rate(
        env_cfg,
        env_control_hz=args_cli.env_control_hz,
        env_decimation=args_cli.env_decimation,
        sim_dt=args_cli.sim_dt,
        require_integer_hz=True,
    )
    print(
        f"[INFO] timing: sim.dt={float(env_cfg.sim.dt):g}s "
        f"decimation={int(env_cfg.decimation)} -> control={configured_control_hz:g} Hz"
    )
    apply_control_overrides(
        env_cfg,
        gripper_position=not args_cli.gripper_binary,
        match_eval_dynamics=args_cli.match_eval_dynamics,
    )
    dynamics_label = (
        "environment gravity/PD base (explicit damping override takes precedence)"
        if args_cli.match_eval_dynamics
        else "HIGH_PD gravity-off"
    )
    print(f"[INFO] env_override.py applied (joint-position control, {dynamics_label})")
    gripper_bbox_cameras = _csv_names(args_cli.gripper_bbox_cameras)
    _depth_cameras = []
    if (args_cli.wrist_retarget or args_cli.start_recovery_interrupt_on_apple
            or args_cli.acquire_center or args_cli.ego_keep_gate
            or args_cli.ego_audit or args_cli.basket_visual_pitch):
        _cam = str(args_cli.wrist_retarget_camera)
        _depth_cameras.append(_cam if _cam.startswith("camera_") else f"camera_{_cam}")
    _seg_cameras = []
    if args_cli.bbox or args_cli.bbox_meta or args_cli.camera_driven_selection:
        # Front apple boxes for dataset labels and camera-driven selection come
        # from instance-id segmentation, so this camera needs the seg annotator.
        _seg_cameras.append("camera_front")
    if args_cli.gripper_bbox_meta:
        _seg_cameras.extend(_camera_key(c) for c in gripper_bbox_cameras)
    if args_cli.ego_visibility_source == "instance_id" and (
        args_cli.wrist_retarget or args_cli.start_recovery_interrupt_on_apple
        or args_cli.ego_keep_gate or args_cli.ego_audit
    ):
        _seg_cameras.append(_camera_key(args_cli.wrist_retarget_camera))
    for _cam_name in sorted(set(_depth_cameras)):
        _cf = getattr(env_cfg.scene, _cam_name, None)
        if _cf is not None and "distance_to_image_plane" not in list(getattr(_cf, "data_types", [])):
            _cf.data_types = list(_cf.data_types) + ["distance_to_image_plane"]
            print(f"[INFO] bbox: added depth to {_cam_name} for occlusion/retarget check")
        if _cf is not None and not bool(getattr(_cf, "update_latest_camera_pose", False)):
            _cf.update_latest_camera_pose = True
            print(f"[INFO] bbox: enabled latest camera pose for {_cam_name}")
    for _cam_name in sorted(set(_seg_cameras)):
        _cf = getattr(env_cfg.scene, _cam_name, None)
        if _cf is None:
            continue
        if "instance_id_segmentation_fast" not in list(getattr(_cf, "data_types", [])):
            _cf.data_types = list(_cf.data_types) + ["instance_id_segmentation_fast"]
            print(f"[INFO] bbox/seg: added instance-id segmentation to {_cam_name}")
        if hasattr(_cf, "colorize_instance_id_segmentation"):
            _cf.colorize_instance_id_segmentation = False
    env = scene_runtime.make_env(gym.make, _hedge_task_id, env_cfg)
    resources.callback(env.close)
    if session is not None:
        session.note_env(env)
    dynamics_report = arm_dynamics.configure_and_report(
        env, eval_dynamics_reference,
        match_eval_dynamics=args_cli.match_eval_dynamics,
        damping_override=args_cli.arm_damping_override,
    )
    # Isaac's AppLauncher installs its own SIGTERM/SIGINT handlers during boot,
    # silently replacing the graceful-stop ones registered before boot (a
    # kill mid-run then loses every collected episode to a footer-less parquet).
    # Re-register after the app exists so graceful shutdown actually works.
    shutdown.install()
    print("[INFO] graceful-stop handlers re-registered post-boot")
    if bool(getattr(args_cli, "v1_renderer_config", False)) and scene_def.renderer_profile:
        try:
            from piper_harvest_lab.tasks.manager_based.apple_picking.apple_picking_v2_env_cfg import (
                _configure_renderer_profile_v2,
            )
            _configure_renderer_profile_v2(env, v1_diagnostic=True)
            print("[INFO] hedge_v1: diagnostic renderer profile applied (--tune v1_renderer_config=true)")
        except Exception as _exc:
            print(f"[WARN] v1_renderer_config failed: {type(_exc).__name__}: {_exc}")
    device = env.unwrapped.device
    cameras = _cameras(env)
    qmin8, qmax8 = read_sim_joint_limits_logical(env)
    sim_fps = 1.0 / float(env.unwrapped.step_dt)
    if not np.isclose(configured_control_hz, sim_fps, rtol=0.0, atol=1e-6):
        raise RuntimeError(
            f"configured control rate {configured_control_hz:.6f} Hz does not match "
            f"env.step_dt-derived rate {sim_fps:.6f} Hz"
        )
    args_cli.record_fps = int(round(sim_fps))
    expected_joint_names = [f"joint{i}" for i in range(1, 9)]
    actual_joint_names = list(env.unwrapped.scene["robot"].data.joint_names)
    if actual_joint_names != expected_joint_names:
        raise RuntimeError(
            f"Unexpected robot joint order: {actual_joint_names}; expected {expected_joint_names}"
        )
    expected_action_dim = 7 if args_cli.gripper_binary else 8
    actual_action_dim = int(env.unwrapped.action_manager.total_action_dim)
    if actual_action_dim != expected_action_dim:
        raise RuntimeError(
            f"Unexpected action dim {actual_action_dim}; expected {expected_action_dim}"
        )
    if not (
        float(qmin8[6]) <= float(episode.GRIP_J_CLOSED[0]) <= float(qmax8[6])
        and float(qmin8[6]) <= float(episode.GRIP_J_OPEN[0]) <= float(qmax8[6])
        and float(qmin8[7]) <= float(episode.GRIP_J_OPEN[1]) <= float(qmax8[7])
        and float(qmin8[7]) <= float(episode.GRIP_J_CLOSED[1]) <= float(qmax8[7])
    ):
        raise RuntimeError(
            f"Gripper targets open={episode.GRIP_J_OPEN.tolist()} closed={episode.GRIP_J_CLOSED.tolist()} "
            f"outside limits min={qmin8[6:].tolist()} max={qmax8[6:].tolist()}"
        )
    qmin6_np = qmin8[:6].cpu().numpy(); qmax6_np = qmax8[:6].cpu().numpy()  # arm limits (rad) for start-jitter clip
    print(
        f"[INFO] act_space={env.action_space} action_dim={actual_action_dim} "
        f"control_fps={sim_fps:.1f} cameras={list(cameras.keys())}"
    )
    if args_cli.arm_matched_motion:
        print(
            f"[INFO] arm-matched cuRobo motion enabled: "
            f"vmax={args_cli.hardware_vmax_deg_s:.1f} deg/s "
            f"step_cap={episode._hardware_step_rad():.4f} rad/tick @ {args_cli.record_fps} Hz "
            f"(disable with --no-arm_matched_motion)"
        )
    else:
        print("[INFO] arm-matched cuRobo motion disabled; using unretimed waypoint timing")

    _extra = {}
    if args_cli.bbox_meta:
        _extra["apple_bbox"] = {"dtype": "float32", "shape": (len(episode.RED_APPLE_NAMES), 5), "names": ["apple", "vis_xyxy"]}
        # Per-camera apple-position labels. apple_bbox above = front cam via instance-id
        # segmentation (the boxes hug the visible pixels); apple_bbox_ego = the primary
        # wrist cam from the same source (the default --ego_visibility_source).
        # target_idx = 0-based index of the current target apple (-1 = none this frame).
        _extra["apple_bbox_ego"] = {"dtype": "float32", "shape": (len(episode.RED_APPLE_NAMES), 5), "names": ["apple", "vis_xyxy"]}
        _extra["target_idx"] = {"dtype": "float32", "shape": (1,), "names": ["target_idx"]}
    if args_cli.gripper_bbox_meta:
        _extra["gripper_bbox"] = {
            "dtype": "float32",
            "shape": (len(gripper_bbox_cameras), 5),
            "names": ["camera", "vis_xyxy"],
        }
    if args_cli.record_phase:
        _extra["phase"] = {"dtype": "float32", "shape": (1,), "names": ["phase"]}
    recorder = scene_runtime.recorder_class(LeRobotRecorder)(
        dataset_root=args_cli.output_dir, fps=args_cli.record_fps, device=device,
        cameras=cameras, task_name="Pick the red apples one by one and place them into the green basket", include_ee_pose=args_cli.include_ee_pose,
        image_writer_processes=0, image_writer_threads_per_camera=4, batch_encoding_size=1,
        encoder_threads=1,  # SVT-AV1 lp=1 avoids a multi-thread mux finalization deadlock.
        smooth_arm_actions=bool(args_cli.smooth_arm_actions), smooth_arm_passes=int(args_cli.smooth_arm_passes),
        gripper_open_travel_mm=(2000.0 * env_cfg.gripper_normalization_open_m
                                if hasattr(env_cfg, "gripper_normalization_open_m") else None),
        extra_features=_extra or None, push_queue_frames=RECORDER_PUSH_QUEUE_FRAMES)
    try:
        recorder.init_dataset(resume=args_cli.resume)
    except (FileExistsError, RuntimeError) as e:
        print(f"[ERROR] {e}"); env.close(); die(1)
    if session is None:
        resources.callback(recorder.finalize)
    else:
        # in a session the dataset is finalized in the background once the unit is over; on a
        # failure the stack finalizes it on the spot, as in a run of its own
        release_dataset = session.dataset_release(recorder)
        resources.callback(release_dataset)

    # ---- collection provenance (meta/collection_config.json) -----------------
    # Reproducibility: record how this dataset was collected, next to LeRobot's
    # own metadata, so "which flags produced this data?" is a retrieval and not
    # a reconstruction. One run record is appended per invocation, so --resume
    # runs keep every record.
    try:
        import datetime as _dt
        import hashlib as _hl
        import subprocess as _sp
        _here = os.path.dirname(os.path.abspath(__file__))
        _repo = os.path.abspath(os.path.join(_here, "..", ".."))
        try:
            _git_rev = _sp.run(["git", "-C", _repo, "rev-parse", "HEAD"],
                               capture_output=True, text=True, timeout=5).stdout.strip() or None
        except Exception:
            _git_rev = None
        _entrypoint = Path(__file__).with_name("auto_collect_curobo.py")
        with open(_entrypoint, "rb") as _fh:
            _collector_sha = _hl.sha256(_fh.read()).hexdigest()[:16]
        _module_hashes = {}
        for _name in ("collector_cli.py", "collector_runtime.py", "collector_episode.py",
                      "collect_tuning.py", "collect_profiles.py", "collect_scenes.py", "scene_services.py", "scene_runtime.py",
                      "constrained_wrist_ik.py", "natural_approach.py", "gaze_transport.py"):
            with open(Path(__file__).with_name(_name), "rb") as _fh:
                _module_hashes[_name] = _hl.sha256(_fh.read()).hexdigest()
        # git_rev alone is misleading when the working tree is dirty: it names a
        # commit the running code is not at. Record the dirty file list so a
        # dataset can never claim a provenance it does not have.
        try:
            _dirty = _sp.run(["git", "-C", _repo, "status", "--porcelain"],
                             capture_output=True, text=True, timeout=10).stdout.split("\n")
            _dirty = sorted(x[3:] for x in _dirty if x.strip() and not x.startswith("??"))
        except Exception:
            _dirty = None
        _jsonable = lambda v: list(v) if isinstance(v, tuple) else v
        from collect_profiles import describe
        from constrained_wrist_ik import MAX_ITERATIONS, MAX_EVALUATIONS, WALL_SECONDS

        _run_rec = {
            **describe(args_cli, collect_tuning.TUNING),
            "timestamp_utc": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "argv": list(sys.argv),
            "seed": int(args_cli.seed),
            "task_id": str(_hedge_task_id),
            "num_episodes": int(args_cli.num_episodes),
            "target_frames": int(args_cli.target_frames) if args_cli.target_frames else None,
            "resume": bool(args_cli.resume),
            "human_motion": bool(args_cli.human_motion),
            "tune_overrides": {k: _jsonable(v) for k, v in (_tuning_applied or {}).items()},
            "arm_dynamics": dynamics_report,
            "joint_mapping": {
                "qmin_8": qmin8.cpu().tolist(),
                "qmax_8": qmax8.cpu().tolist(),
                "gripper_open_travel_mm": float(qmax8[6] - qmin8[6]) * 2000.0,
                "gripper_convention": "0=closed,100=open; state and action share the same scale",
            },
            "git_rev": _git_rev,
            "collector_sha256_16": _collector_sha,
            "collector_modules_sha256": _module_hashes,
            "constrained_ik_limits": {
                "max_iterations": MAX_ITERATIONS, "max_evaluations": MAX_EVALUATIONS,
                "wall_seconds": WALL_SECONDS,
                "iteration_unit": "TRF Jacobian evaluation, including initial linearization",
                "orientation_acceptance_rad": 0.05, "orientation_scale_rad": 0.05,
                "anchor_crossover_sin": 0.1,
                "evaluation_unit": "residual or Jacobian callback, including cached requests",
                "wall_enforcement": "dedicated worker terminated at deadline; cleanup at most 0.1s",
            },
            "git_dirty": bool(_dirty) if _dirty is not None else None,
            "git_dirty_files": _dirty,
        }
        if session is not None:
            _run_rec["session"] = session.describe()
        _cfg_path = Path(args_cli.output_dir) / "meta" / "collection_config.json"
        _cfg_path.parent.mkdir(parents=True, exist_ok=True)
        _doc = {"runs": []}
        if _cfg_path.is_file():
            try:
                with open(_cfg_path) as _fh:
                    _doc = json.load(_fh)
                if not isinstance(_doc.get("runs"), list):
                    _doc = {"runs": []}
            except Exception:
                _doc = {"runs": []}
        _doc["runs"].append(_run_rec)
        with open(_cfg_path, "w") as _fh:
            json.dump(_doc, _fh, indent=1, default=str)
        print(f"[INFO] collection provenance -> {_cfg_path} (run #{len(_doc['runs'])})")
    except Exception as _exc:
        print(f"[WARN] could not write collection_config.json: {type(_exc).__name__}: {_exc}")

    # The planner's world holds the basket cube (--basket_obstacle) and the scene's boxes:
    # its own obstacles when it declares them, else on hedge_v2 with the branch above the
    # apple on one box per branch slot.
    # Non-target fruit is never published: cuRobo cannot physically push an apple
    # aside, so a neighbour obstacle only converts a reachable pick into a planning
    # failure. A branch is the opposite: immovable, so the arm must plan around it.
    # Collector-side ordering constraints and corridor checks provide depth safety.
    scene = scene_runtime.services(env, episode)
    _n_scene_boxes = episode._planner_obstacle_slots(scene)
    os.environ["CUROBO_OBS_N"] = str((1 if args_cli.basket_obstacle else 0) + _n_scene_boxes)
    _box_kind = "scene" if scene.planner_obstacles is not None else "branch"
    _obs_what = [w for w in (("basket cube" if args_cli.basket_obstacle else ""),
                             (f"{_n_scene_boxes} {_box_kind} boxes" if _n_scene_boxes else "")) if w]
    print("[INFO] planner obstacles: "
          f"CUROBO_OBS_N={os.environ['CUROBO_OBS_N']}"
          f" ({' + '.join(_obs_what) if _obs_what else 'none'})")
    os.environ["CUROBO_ORI_TOL"] = str(float(args_cli.curobo_ori_tol))
    # The planner's stderr goes to a log of its own next to the output directory, so
    # concurrent runs do not truncate or interleave a shared log.
    _planner_log = str(Path(args_cli.output_dir).with_suffix('.planner.log'))
    cli = early_planner.take(int(os.environ["CUROBO_OBS_N"])) if early_planner is not None else None
    if cli is None:
        cli = _start_planner(scene_runtime, scene_def, CUROBO_PYTHON, _planner_log)
    resources.callback(cli.close)
    print(f"[INFO] cuRobo server: {cli.ready}")
    world_coll = bool(cli.ready.get("world_collision"))
    print(f"[INFO] world-collision: {world_coll} obs_n={cli.ready.get('obs_n')}"
          f" ({' + '.join(_obs_what) if _obs_what else 'none'})")

    def push_obs(reset=False):
        """(Re)publish the planner's obstacle world: the basket cube, the scene's
        boxes (its own, or the hedge_v2 branches), both, or nothing. reset=True
        reloads the slots (names and dims are frozen there); otherwise only pose and
        enable change, which is how a branch is switched off the moment its apple
        detaches. A world the planner did not take raises: more boxes than the slots
        the server was started with (CUROBO_OBS_N), or any reply that is not ok -- the
        arm would otherwise be planned without the obstacles."""
        if not world_coll:
            return
        obs = episode._build_basket_obstacles(env, scene)
        slots = int(cli.ready.get("obs_n") or 0)
        if len(obs) > slots:
            raise RuntimeError(f"planner world: {len(obs)} boxes, the planner server holds {slots} slots "
                               f"(CUROBO_OBS_N)")
        r = cli.set_obstacles(obs, reset=reset)
        if args_cli.diag:
            en = sum(1 for o in obs if o["enabled"])
            print(f"[obs] {r.get('status')} enabled={en}/{len(obs)} reset={reset}")
        if not r.get("ok"):
            raise RuntimeError(f"planner world not taken (reset={reset}, {len(obs)} boxes): "
                               f"{r.get('status')} {r.get('msg', '')}".strip())

    sim_jn = list(env.unwrapped.scene["robot"].data.joint_names)
    arm_idx = [sim_jn.index(j) for j in episode.ARM]

    def read_arm():
        return env.unwrapped.scene["robot"].data.joint_pos[0, arm_idx].cpu().numpy().astype(np.float64)

    saved, _total_frames = resume_counters(bool(args_cli.resume), (0, 0))
    start_ep = 0
    if args_cli.resume:
        try:
            start_ep, _total_frames = _RESUME_PROGRESS
            loaded_episodes = int(recorder.num_recorded_episodes)
            loaded_frames = int(recorder.dataset.meta.total_frames)
            if (loaded_episodes, loaded_frames) != (start_ep, _total_frames):
                raise RuntimeError(
                    "resume metadata changed while the dataset was being loaded: "
                    f"info.json=({start_ep} episodes, {_total_frames} frames), "
                    f"recorder=({loaded_episodes} episodes, {loaded_frames} frames)"
                )
            if _RESUME_ATTEMPT is not None:
                start_ep = _RESUME_ATTEMPT
            print(
                f"[RESUME] continuing dataset at attempt ep={start_ep}: "
                f"{loaded_episodes} episodes / {_total_frames} frames already present"
            )
            saved, _total_frames = resume_counters(True, (loaded_episodes, loaded_frames))
        except RuntimeError as exc:
            print(f"[ERROR] {exc}")
            env.close()
            die(1)
    rig = episode.CollectorRig(
        env=env, device=device, recorder=recorder, cli=cli,
        cameras=cameras, gripper_bbox_cameras=gripper_bbox_cameras,
        arm_idx=arm_idx, qmin6_np=qmin6_np, qmax6_np=qmax6_np,
        qmin8=qmin8, qmax8=qmax8, sim_fps=sim_fps,
        push_obs=push_obs, read_arm=read_arm,
        scene=scene,
    )
    shutdown.recorder = recorder
    # Both budgets count the whole dataset: a resumed run that already holds them records nothing.
    if args_cli.target_saved and saved >= args_cli.target_saved:
        print(f"[STOP] target_saved={args_cli.target_saved} already reached "
              f"({saved} saved episodes in dataset)")
    if args_cli.target_frames and _total_frames >= args_cli.target_frames:
        print(f"[STOP] target_frames={args_cli.target_frames} already reached "
              f"({_total_frames} frames in dataset)")
    for ep in range(start_ep, start_ep + args_cli.num_episodes):
        if ((args_cli.target_saved and saved >= args_cli.target_saved)
                or (args_cli.target_frames and _total_frames >= args_cli.target_frames)):
            break
        if shutdown.asked:
            print(f"[SHUTDOWN] stopping before episode {ep} as requested", flush=True)
            break
        saved, _total_frames, _stop_collect = scene_runtime.run_episode(
            episode.run_episode, rig, ep, saved, _total_frames)
        if _stop_collect:
            break

    print(f"[DONE] saved={saved}")
    if bool(getattr(args_cli, "single_arc_visibility", False)):
        _fp, _fu = episode._FRAMING_TALLY["picks"], episode._FRAMING_TALLY["unsatisfiable"]
        print(f"[DONE] framing constraint: planned picks {_fp}, "
              f"unsatisfiable {_fu} ({100.0 * _fu / max(_fp, 1):.1f}%)")
    rc = 0
    if saved == 0 and _total_frames == 0:
        # An empty dataset is a failed run: exiting 0 here would make the collector look
        # successful to any caller that checks only the return code.
        _tally = {}
        for _r in episode._DISCARD_REASONS:
            _tally[_r] = _tally.get(_r, 0) + 1
        print(f"[ERROR] no episodes were saved out of {args_cli.num_episodes} attempted "
              f"-- the dataset at {args_cli.output_dir} is EMPTY.")
        for _r, _n in sorted(_tally.items(), key=lambda kv: -kv[1]):
            print(f"[ERROR]   {_n}x discarded: {_r}")
        if not _tally:
            print("[ERROR]   no episode ran to an outcome at all.")
        print("[ERROR] Re-run with --diag for the per-pick log, and see "
              "<output_dir>/failed_episodes/ for the per-episode dumps.")
        rc = 2
    if session is not None:
        # The end of a session's unit: planner, dataset (to the session's background finalize)
        # and environment, in the stack's order; the process and the app go on.
        release_dataset.defer()
        resources.close()
        return rc
    # The normal end, in this order; a finalize that raises still closes planner and
    # environment, and then ends in _exit_on_failure, never in simulation_app.close().
    resources.pop_all()
    try:
        recorder.finalize()
    finally:
        cli.close()
        env.close()
    if rc:
        episode._die(rc)
    simulation_app.close()
    return rc
