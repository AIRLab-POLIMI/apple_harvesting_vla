"""The collection profile: the autocollector recipe, kept apart from scene assets and tuning defaults.

The profile fixes the tuning values of the recipe; every other value keeps its default in
collect_tuning.py (with the --human_motion overlay). An explicit --tune NAME=VALUE wins over the
profile. --print_config prints the resolved configuration without starting Isaac.
"""

from __future__ import annotations

import json
from pathlib import Path


AUTOCOLLECTOR_TUNING = {
    # Reach and final grasp geometry. Radial entry and gross retargeting have no
    # effect while straight_line_approach and approach_single_arc are off.
    "radial_entry": True,
    "entry_high_z": 0.32,
    "wrist_retarget_stable_frames": 2,
    "grasp_axis_tilt_deg": 0.0,
    "grasp_axis_tilt_tol_deg": 2.0,
    "grasp_reach_tilt_max_deg": 20.0,
    "grasp_reach_tilt_step_deg": 4.0,
    "retarget_min_mate_gap_m": 0.025,
    "order_mate_thread_check": True,
    "retarget_gross": True,
    "grasp_arrival_overlap_m": 0.005,
    "grasp_straight_line": True,
    # Detach and empty-hand posture.
    "tug_stride": 8,
    "tug_back_deg": 15.0,
    "tug_side_avoid_always": True,
    "tug_below_caution": False,
    "grip_open_late": False,
    # Continuous approach and Cartesian tip-speed limits.
    "perturb_recover_prob": 0.0,
    "section_motion": True,
    "pacing_jitter": 0.12,
    "single_arc_tip_cap": True,
    "single_arc_cruise_mm_s": 195.0,
    "single_arc_slow_mm_s": 85.0,
    "single_arc_slow_from_mm": 80.0,
    "single_arc_decel_mm": 170.0,
    "approach_brake_profile": False,
    "approach_brake_far_mm": 250.0,
    "approach_brake_near_mm": 100.0,
    "final_approach_speed_scale": 0.45,
    "home_wrist_pitch_deg": 5.0,
    "approach_single_arc": False,
    "straight_line_approach": False,
    "approach_camera_pitch": False,
    # Arc and re-aim settings: no effect while approach_single_arc,
    # straight_line_approach and approach_camera_pitch are off.
    "single_arc_fallback": True,
    "single_arc_aim_floor": False,
    "single_arc_entry_precheck": True,
    "single_arc_visibility": True,
    "single_arc_lift_score": "seen",
    "single_arc_growth_tol_px": 0.1,
    "single_arc_lift_min_m": 0.0,
    "single_arc_entry_m": 0.064,
    "approach_reaim_wrist_budget": True,
    "approach_reaim_rate": 1.5,
    "approach_camera_pitch_max_deg": 24.0,
    "approach_lead_grasp_deg": 0.0,
    "approach_aim_floor_deg": 0.0,
    "approach_aim_floor_rate": 3.0,
    "approach_lead_table": "220:0,400:5",
    "approach_reaim_hold_free": True,
    "approach_static_lead": True,
    # Scene mix, image post-processing and end-of-episode hold.
    "camera_realism_prob": 0.0,
    "remaining_stop_weights": "0:1.0",
    "special_config_prob": 0.2,
    "final_idle_prob": 0.75,
    # Home settling between picks, regular basket deposit and the hold before release.
    "home_intermediate_settle_steps": 10,
    "basket_regular_deposit": True,
    "basket_pre_release_hold": 8,
    # Passive record of the final fruit geometry: it does not change the motion.
    "retention_geometry_audit": True,
}

PROFILES = {"autocollector": AUTOCOLLECTOR_TUNING}
DEFAULT_PROFILE = "autocollector"

# Collection settings each profile resolves when the flag is not given on the command line.
PROFILE_SETTINGS = {
    "autocollector": {
        "min_apples": 1,
        "max_apples": 5,
        "acquire_center": False,
        "retarget_mate_veto": True,
        "ego_audit": True,
        "bbox_meta": True,
        "diag": True,
    },
}


def tuning_for(profile: str | None) -> dict[str, object]:
    """Return a fresh copy of the profile's values; None is the bare tuning table."""
    if profile is None:
        return {}
    if profile not in PROFILES:
        raise ValueError(f"unknown collection profile: {profile!r}")
    return dict(PROFILES[profile])


def resolve_profile(args) -> None:
    """Resolve the profile and the settings it owns, keeping every explicit flag."""
    if args.profile is None:
        args.profile = DEFAULT_PROFILE
    if args.profile not in PROFILES:
        raise ValueError(f"unknown collection profile: {args.profile!r}")
    for name, value in PROFILE_SETTINGS[args.profile].items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)


def validate_resume_profile(args) -> None:
    """Prevent appending a different named recipe to a labelled collection."""
    if not args.resume:
        return
    path = Path(args.output_dir) / "meta" / "collection_config.json"
    if not path.is_file():
        return  # A dataset without the file carries no profile name.
    runs = json.loads(path.read_text()).get("runs", [])
    if not runs:
        return
    previous = runs[-1].get("collection_profile")
    if previous is not None and previous != args.profile:
        raise ValueError(
            f"cannot resume profile {previous!r} with {args.profile!r}; "
            "select the original profile or a new output directory"
        )


def describe(args, tuning_names) -> dict:
    """Configuration shared by the preflight printout and run provenance."""
    result = {
        "collection_profile": args.profile,
        "scene": args.scene,
        "profile_tune": tuning_for(args.profile),
        "collection_settings": {
            name: getattr(args, name)
            for name in (
                "min_apples",
                "max_apples",
                "acquire_center",
                "human_motion",
                "wrist_retarget",
                "ego_keep_gate",
                "bbox_meta",
                "ego_audit",
            )
        },
        "explicit_tune": list(args.tune),
        "resolved_tune": {name: getattr(args, name) for name in tuning_names},
    }
    if getattr(args, 'natural_approach', False):
        result['experimental_approach'] = {
            'name': 'natural_approach', 'enabled': True, 'offline_status': 'blocked',
            'orientation': 'unchanged planner reference', 'timing': 'unchanged section retimer'}
    if getattr(args, 'retarget_mate_veto', False):
        result['retarget_mate_veto'] = {'enabled': True, 'scope': 'whole approach',
                                        'gap_m': getattr(args, 'retarget_min_mate_gap_m', None)}
    if getattr(args, 'gaze_transport', False):
        result['experimental_approach'] = {
            'name': 'gaze_transport', 'enabled': True, 'offline_status': 'passed',
            'orientation': 'tool parallel to the ground (level), paced by arm travel; path rises to the fruit height first',
            'timing': 'unchanged section retimer'}
    calibration = getattr(args, 'single_arc_calibration_data', None)
    if calibration is not None:
        result['single_arc_calibration'] = {
            key: calibration[key] for key in ('source', 'sha256', 'quantile',
                                              'optical_reserve_m', 'wrist_range_rad')}
        result['single_arc_calibration']['offline_qualification'] = calibration.get(
            'offline_qualification', {'status': 'not_run'})
    return result
