"""Isaac-free argument preparation for the autonomous collector."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from types import SimpleNamespace

from piper_harvest_lab.app_launcher_args import add_app_launcher_args
from piper_harvest_lab.collector_preflight import load_forced_scene, parse_weight_spec
from piper_harvest_lab.recording_setup import configure_env_control_rate, validate_dataset_output

from collect_profiles import PROFILES, describe, resolve_profile, validate_resume_profile
from collect_scenes import DEFAULT_SCENE, SCENES, check_planner_config
from collect_resume import next_audited_attempt


@dataclasses.dataclass(frozen=True)
class CollectorLaunch:
    args: argparse.Namespace
    tuning_applied: dict
    num_apple_weights: dict[int, float] | None
    remaining_stop_weights: dict[int, float] | None
    forced_scene: dict | None
    resume_progress: tuple[int, int]
    resume_attempt: int | None
    curobo_python: str
    lead_table: tuple


def prepare(argv=None) -> CollectorLaunch:
    """Parse and validate all cheap inputs before constructing AppLauncher; argv: the arguments
    (default sys.argv[1:]; a collector session passes each unit's)."""
    _DAG_ORDER_AVAILABLE = True
    _DAG_ORDER_IMPORT_ERROR = ""
    try:
        import pick_order  # noqa: F401  (check availability before Isaac starts)
        from pick_order import Apple, plan_pick_order  # noqa: F401
    except ImportError as exc:
        _DAG_ORDER_AVAILABLE = False
        _DAG_ORDER_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # The CLI contains run inputs, behavior switches and diagnostics. Fixed
    # collection parameters live in collect_tuning.py: override one with
    # --tune NAME=VALUE, print them all with --tune list.

    # --- run & stopping ---
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), default=None,
                        help="Collection recipe (collect_profiles.py). autocollector is the only "
                             "profile and the default: without --profile the collector runs it.")
    parser.add_argument("--print_config", action="store_true", default=False,
                        help="Validate inputs and print resolved profile/tuning as JSON, "
                             "then exit without starting Isaac or creating a dataset.")
    parser.add_argument('--natural_approach', action='store_true', default=False,
                        help='Experimental transport only; keeps the profile orientation and timing. '
                             'Its offline gate fails: inspection is allowed, recording is blocked.')
    parser.add_argument('--retarget_mate_veto', action=argparse.BooleanOptionalAction, default=None,
                        help='Refuse a wrist retarget to an apple touching the current target '
                             '(skin < retarget_min_mate_gap_m) during the WHOLE approach, not only '
                             'with the fingers closed: in a touching row the planned end-first order holds. '
                             'On in autocollector.')
    parser.add_argument('--gaze_transport', action='store_true', default=False,
                        help='Experimental transport: tip along the chord, one hand turn paced '
                             'by the arm; endpoints, GRASP line and retimer of the profile unchanged.')
    parser.add_argument('--single_arc_calibration', default=None,
                        help='Opt-in experimental shortest optical corridor: measured calibration JSON. '
                             'Uses the unmodified profile approach as a same-scene optical reference.')
    parser.add_argument("--curobo_python", default=None,
                        help="Python interpreter for the cuRobo planner subprocess. "
                             "Defaults to $PHL_CUROBO_PYTHON, then $CUROBO_PY, then THIS "
                             "interpreter when cuRobo is installed in it (the Isaac env ships "
                             "cuRobo). Set "
                             "it only to use a different env. cuRobo must NOT run "
                             "inside the Isaac process.")
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--startup_seed", type=int, default=-1,
                        help="seed for the one-off STARTUP apple-scale draw (default -1 = same as --seed). "
                             "To faithfully reproduce a run-with-base-seed-B's episode N (scale draw from B, "
                             "arrangement from B+N), use --startup_seed B --seed (B+N) --num_episodes 1.")
    parser.add_argument("--target_saved", type=int, default=0,
                        help="if >0, stop once the dataset holds this many SAVED (kept) episodes, those "
                             "already there when --resume included; --num_episodes is then just the "
                             "max-attempts cap. Lets a strict run collect exactly N clean episodes despite "
                             "discards.")
    parser.add_argument("--target_frames", type=int, default=0,
                        help="if >0, stop once the dataset reaches this many total frames (incl. pre-existing "
                             "frames when --resume). For training-size parity with another dataset.")
    parser.add_argument("--resume", action="store_true", default=False,
                        help="append to an existing dataset at --output_dir instead of creating a new one.")

    # --- scene ---
    parser.add_argument("--scene", choices=tuple(SCENES), default=None,
                        help="Hedge scene (collect_scenes.py): hedge_v1 (default) or hedge_v2, the "
                             "real-oriented scene. --min_apples/--max_apples and special-layout tuning "
                             "work on both; num_apples_weights, plane_patch_bank and hedge_branch only on hedge_v2.")
    parser.add_argument("--scene_json", default=None,
                        help="Path to a saved episode JSON: FORCE that apple layout every episode "
                             "(re-anchor each stem at the saved world pos) instead of the RNG spawn. Use "
                             "to deterministically test a specific (e.g. clustered) scene.")
    parser.add_argument("--min_apples", type=int, default=None,
                        help="Profile default: 1. "
                             "If >0, constrain the per-scene red-apple minimum; "
                             "set =max to force a fixed count, e.g. 5 for a 5-apple test).")
    parser.add_argument("--max_apples", type=int, default=None,
                        help="Profile default: 5. "
                             "If >0, constrain the per-scene red-apple maximum; "
                             "needs the apple_5 slot in the env for >4.")
    parser.add_argument("--max_apples_per_scene", type=int, default=None,
                        help="Up to this many apples per episode. 0 = all visible red apples in the scene. "
                             "Only selected apples are included in the keep criterion.")

    # --- behavior masters ---
    parser.add_argument("--human_motion", action=argparse.BooleanOptionalAction, default=True,
                        help="Real-teleop pacing overlay (enabled by default): "
                             "contact_sync_steps 26, final_approach_speed_scale 0.65, bucket_settle 6, "
                             "hardware_vmax_deg_s 78, basket_pre_release_hold 4 (HUMAN_MOTION_OVERLAY in "
                             "collect_tuning.py). An "
                             "explicit --tune of one of the five values wins over the overlay.")
    parser.add_argument("--wrist_retarget", action=argparse.BooleanOptionalAction, default=True,
                        help="During PREGRASP/GRASP, retarget to a more-visible apple using wrist-camera "
                             "visibility. Enabled by default.")
    parser.add_argument("--ego_keep_gate", action=argparse.BooleanOptionalAction, default=True,
                        help="Discard demos where the target was not sufficiently visible in the wrist "
                             "camera before CLOSE. Enabled by default.")
    parser.add_argument("--acquire_center", action=argparse.BooleanOptionalAction, default=None,
                        help="Ego-camera centering of the target apple. Off in autocollector. With "
                             "straight_line_approach=true the lateral offset measured in the wrist "
                             "camera at the pre-approach standoff FEEDS the straight final approach's "
                             "decaying perpendicular servo term, so the correction is fused into the reach "
                             "(one continuous spline, apple converges to centre) instead of being executed "
                             "as separate stop-and-square ACQUIRE segments; those segments remain only as "
                             "the backstop when the fused line cannot run (no measurement at the standoff, "
                             "or straight-IK fallback to the cuRobo arc); "
                             "acquire_center_neutral_cap_m is defined in collect_tuning.py.")
    parser.add_argument("--bbox_meta", action=argparse.BooleanOptionalAction, default=None,
                        help="Save per-frame apple 2D bboxes as a dataset feature `apple_bbox` (5,5) = "
                             "per apple [visible, x_min, y_min, x_max, y_max] normalised, from the FRONT "
                             "camera's instance-id segmentation (occlusion-exact: the box hugs the pixels "
                             "actually visible past gripper/leaves). The NORMAL dataset + this -> train "
                             "YOLO and regenerate the augmented (boxes-drawn) dataset from it. "
                             "On in autocollector.")

    # --- diagnostics ---
    parser.add_argument("--diag", action=argparse.BooleanOptionalAction, default=None,
                        help="Per-pick diagnostic log (read by summarise_run.py). On in autocollector.")
    parser.add_argument("--ego_audit", action=argparse.BooleanOptionalAction, default=None,
                        help="Write per-frame ego visibility/retarget audit JSON sidecars for kept and "
                             "discarded episodes. On in autocollector.")
    parser.add_argument("--fail_dump", action=argparse.BooleanOptionalAction, default=True,
                        help="Dump a JSON (scene + per-apple goals/results + full action sequence) for "
                             "DISCARDED episodes before cancelling, for later visual replay.")
    parser.add_argument("--keep_all_videos", action=argparse.BooleanOptionalAction, default=False,
                        help="Export the DISCARDED episodes' raw camera streams (dataset-format MP4s) "
                             "to <output_dir>/failed_episodes/, to inspect what the keep-gate drops. "
                             "Saved episodes keep their streams in the dataset itself.")

    # --- fixed tuning overrides ---
    parser.add_argument("--tune", action="append", default=[], metavar="NAME=VALUE",
                        help="Override one tuning constant from collect_tuning.py (repeatable), "
                             "e.g. --tune standoff=0.06 --tune detach_mode=rotation. "
                             "'--tune list' prints the whole table and exits. An explicit "
                             "--tune wins over the profile and --human_motion overlay.")

    add_app_launcher_args(parser)
    args_cli = parser.parse_args(argv)
    if args_cli.scene is None:
        args_cli.scene = DEFAULT_SCENE
    scene_def = SCENES[args_cli.scene]
    try:
        resolve_profile(args_cli)
    except ValueError as exc:
        parser.error(str(exc))
    if args_cli.max_apples_per_scene is None:
        args_cli.max_apples_per_scene = 0

    # Resolve tuning before Isaac starts: explicit tunes beat the profile, which beats the
    # human-motion overlay and the tuning table.
    import collect_tuning
    import arm_dynamics  # noqa: F401  (fail fast before Isaac boot)
    import collision_geom  # noqa: F401
    import arrival_gate  # noqa: F401
    import ego_optics  # noqa: F401
    show_tuning = any(t.strip().lower() in ("list", "help") for t in args_cli.tune)
    tune_pairs = [t for t in args_cli.tune if t.strip().lower() not in ("list", "help")]
    try:
        _tuning_applied = collect_tuning.apply(
            args_cli, tune_pairs, human_motion=bool(args_cli.human_motion))
    except ValueError as exc:
        print(f"[ERROR] --tune: {exc}")
        sys.exit(2)
    if args_cli.gaze_transport:
        if args_cli.approach_single_arc or args_cli.single_arc_calibration or args_cli.natural_approach:
            parser.error('--gaze_transport requires the profile approach without single-arc, corridor or natural_approach')
    if args_cli.natural_approach:
        if args_cli.approach_single_arc or args_cli.single_arc_calibration:
            parser.error('--natural_approach requires the profile approach without a single-arc/corridor override')
        if not args_cli.print_config:
            parser.error('natural approach recording blocked: offline gate failed (fallback, shape, wrist)')
    if show_tuning:
        print(f"Collection profile: {args_cli.profile}; scene: {args_cli.scene}")
        print(collect_tuning.format_table(args_cli))
        sys.exit(0)
    if not args_cli.print_config:
        print(f"[COLLECT PROFILE] {args_cli.profile}: {args_cli.scene}; "
              f"tug_below_caution={args_cli.tug_below_caution}; "
              f"grip_open_late={args_cli.grip_open_late}")
        if args_cli.diag:
            print(f"[INFO] tuning assignments (--tune/profile/scene/human_motion): {_tuning_applied}")
        print(f"[COLLECT DYNAMICS] requested match_eval_dynamics={args_cli.match_eval_dynamics}; "
              f"arm_damping_override={args_cli.arm_damping_override}; "
              "effective PhysX comparison follows environment creation", flush=True)
    if args_cli.arm_damping_override is not None and not args_cli.print_config:
        print("[COLLECT DYNAMICS] WARNING: explicit damping overrides the selected profile, "
              "including match_eval_dynamics=true", flush=True)

    if args_cli.approach_single_arc:
        # Curve geometry and camera lead are independent: transit_aim_fn supplies
        # the constant grasp orientation when camera pitch is off. The arc still
        # runs _reaim_leg (including its wrist budget and exact aim from entry).
        if not args_cli.section_motion:
            parser.error("approach_single_arc requires --tune section_motion=true")
        if float(args_cli.perturb_recover_prob) != 0.0:
            parser.error("approach_single_arc requires --tune perturb_recover_prob=0 "
                         "to preserve one uninterrupted curve")

    if args_cli.single_arc_calibration is not None:
        from optical_corridor import load_calibration
        try:
            args_cli.single_arc_calibration_data = load_calibration(args_cli.single_arc_calibration)
        except (ValueError, OSError) as exc:
            parser.error(f'invalid single arc calibration: {exc}')
        if (not args_cli.approach_single_arc
                or not args_cli.single_arc_gimbal_guard or args_cli.single_arc_fallback
                or args_cli.straight_line_approach or args_cli.approach_camera_pitch
                or args_cli.acquire_center or args_cli.acquire_hold_steps > 0):
            parser.error('calibrated corridor requires approach_single_arc=true, '
                         'single_arc_gimbal_guard=true, single_arc_fallback=false, '
                         'straight_line_approach=false, approach_camera_pitch=false, '
                         'no acquire_center and acquire_hold_steps=0')
        if (not args_cli.print_config and
                args_cli.single_arc_calibration_data.get('offline_qualification', {}).get('status') != 'pass'):
            parser.error('single arc calibration has not passed offline qualification; '
                         'recording blocked (use --print_config for inspection)')

    try:
        configure_env_control_rate(
            SimpleNamespace(
                sim=SimpleNamespace(dt=1.0 / 120.0, render_interval=4),
                decimation=4,
            ),
            env_control_hz=args_cli.env_control_hz,
            env_decimation=args_cli.env_decimation,
            sim_dt=args_cli.sim_dt,
            require_integer_hz=True,
        )
    except ValueError as exc:
        parser.error(f"invalid control-rate tuning: {exc}")

    # Every check below is independent of Isaac and therefore belongs before the
    # multi-minute app launch.
    if args_cli.num_episodes < 1:
        parser.error("--num_episodes must be >= 1")
    for _name in ("target_saved", "target_frames", "min_apples", "max_apples",
                  "max_apples_per_scene"):
        if int(getattr(args_cli, _name)) < 0:
            parser.error(f"--{_name} must be >= 0")
    if args_cli.min_apples > 0 or args_cli.max_apples > 0:
        _pre_min = args_cli.min_apples if args_cli.min_apples > 0 else 1
        _pre_max = args_cli.max_apples if args_cli.max_apples > 0 else 5
        if not (1 <= _pre_min <= _pre_max <= 5):
            parser.error(
                f"invalid apple-count bounds: min={_pre_min} max={_pre_max}; "
                "expected 1 <= min <= max <= 5"
            )
    if args_cli.num_apples_weights and (
        args_cli.min_apples > 0 or args_cli.max_apples > 0
    ):
        parser.error("--tune num_apples_weights is mutually exclusive with --min_apples/max_apples")
    try:
        _NUM_APPLE_WEIGHT_MAP = (
            parse_weight_spec(args_cli.num_apples_weights, "num_apples_weights", 1, 5)
            if args_cli.num_apples_weights else None
        )
        _REMAINING_STOP_WEIGHT_MAP = (
            parse_weight_spec(args_cli.remaining_stop_weights, "remaining_stop_weights", 0, 4)
            if args_cli.remaining_stop_weights else None
        )
        _FORCED_SCENE_JSON = (
            load_forced_scene(
                args_cli.scene_json,
                allowed_names={f"apple_{index}" for index in range(1, 6)},
            )
            if args_cli.scene_json else None
        )
    except ValueError as exc:
        parser.error(str(exc))
    try:
        validate_resume_profile(args_cli)
        _RESUME_PROGRESS = validate_dataset_output(
            args_cli.output_dir, resume=bool(args_cli.resume)
        )
        _RESUME_ATTEMPT = (next_audited_attempt(args_cli.output_dir, _RESUME_PROGRESS[0])
                           if args_cli.resume and args_cli.resume_from_audit else None)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    if args_cli.dag_pick_order and not _DAG_ORDER_AVAILABLE:
        parser.error(
            "dag_pick_order (tuning default) requires pick_order.py next to the collector, "
            f"but import failed: {_DAG_ORDER_IMPORT_ERROR}"
        )
    if args_cli.approach_camera_pitch and args_cli.acquire_center and not args_cli.print_config:
        # Not fatal -- an ablation of the lead alone is a legitimate run -- but it will look
        # inert. --acquire_center flushes the section at the pre-approach to take its ego
        # measurement and again at the pregrasp backstop, so the pick is planned as one
        # continuous motion and then executed as three rest-to-rest ones (three [section]
        # blocks per pick); every restart is a fresh acceleration, which shows as a second
        # parabola in the path. Its lateral shift also pushes the TCP off the radial to centre
        # the fruit, which is what the lead already does by rotating the wrist, so the
        # pregrasp backstop can fire with nothing left to correct.
        print("[WARN] --approach_camera_pitch with --acquire_center: the camera lead is "
              "planned across a leg that acquire_center then splits into three rest-to-rest "
              "sections. Use --no-acquire_center to see the change.", flush=True)

    from collector_geometry import parse_lead_table
    try:
        lead_table = tuple(parse_lead_table(getattr(args_cli, "approach_lead_table", "")))
    except ValueError as exc:
        parser.error(str(exc))
    if args_cli.print_config:
        print(json.dumps(describe(args_cli, collect_tuning.TUNING), indent=2))
        sys.exit(0)

    # Fail fast (before the multi-minute Isaac boot) if the cuRobo planner interpreter
    # can't be resolved -- the collector is useless without the planner subprocess.
    # curobo_client is Isaac-free, so this import is safe here.
    from curobo_client import CUROBO_PY_HELP, resolve_curobo_python
    CUROBO_PYTHON = resolve_curobo_python(args_cli.curobo_python)
    if not CUROBO_PYTHON:
        print(f"[ERROR] {CUROBO_PY_HELP}")
        sys.exit(2)
    print(f"[INFO] cuRobo planner interpreter: {CUROBO_PYTHON}")
    # The scene's planner configuration reaches the planner client; an explicit one that names
    # another file would not be the one planned with.
    try:
        check_planner_config(scene_def, os.environ.get("CUROBO_PIPER_CFG"))
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(2)
    args_cli.enable_cameras = True
    return CollectorLaunch(
        args=args_cli,
        tuning_applied=_tuning_applied,
        num_apple_weights=_NUM_APPLE_WEIGHT_MAP,
        remaining_stop_weights=_REMAINING_STOP_WEIGHT_MAP,
        forced_scene=_FORCED_SCENE_JSON,
        resume_progress=_RESUME_PROGRESS,
        resume_attempt=_RESUME_ATTEMPT,
        curobo_python=CUROBO_PYTHON,
        lead_table=lead_table,
    )
