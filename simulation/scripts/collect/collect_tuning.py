"""Central tuning table for scripts/collect/auto_collect_curobo.py (Isaac-free).

The collector reads these values through its argument namespace. Parameters
that vary routinely remain CLI flags; the fixed parameters live here to keep
the command surface compact and the production defaults reproducible.

Overriding one for an experiment does not need a code edit:

    --tune NAME=VALUE            (repeatable; explicit --tune beats the profile, which
                                  beats the human-motion overlay and the table)
    --tune list                  print resolved profile values and help, then exit

The help strings document each parameter's behavior and relevant constraints.
"""
from __future__ import annotations

import dataclasses
import math

from piper_harvest_lab.tuning import TuningEngine

@dataclasses.dataclass(frozen=True)
class Tune:
    """One tuning value with its type, default and help text."""
    default: object
    kind: str                    # int | float | bool | str | int3 (csv of 3 ints)
    help: str = ""
    choices: tuple | None = None
    multi: bool = False          # str+choices only: also accept a comma-separated
                                 # set of the choices (each token validated)


TUNING: dict[str, Tune] = {
    'resume_from_audit': Tune(False, 'bool',
        help='With --resume, continue after the highest audited/failed attempt index, '
             'instead of the saved-episode count. Avoids repeating scene seeds and '
             'overwriting audits after discards. Requires matching ego_audit and '
             'failed_episodes inventories. Default OFF resumes from the saved-episode count.'),
    # --- simulation/control timing ---
    'env_control_hz': Tune(None, 'float',
        help='Exact requested environment control rate. Converted to an integer decimation from sim.dt; rejected if not exactly representable. Mutually exclusive with env_decimation.'),
    'env_decimation': Tune(None, 'int',
        help='Direct positive integer environment decimation override. Mutually exclusive with env_control_hz.'),
    'sim_dt': Tune(None, 'float',
        help='Optional positive physics timestep override. Default env sim.dt is 1/120. Use 0.01 with env_decimation=4, or 0.008 with env_decimation=5, for exact 25 Hz collection.'),
    # --- scene composition ---
    'num_apples_weights': Tune('', 'str',
        help="v2-only; INERT on hedge_v1 (the collector prints a warning and ignores it "
             "there -- use --min_apples/--max_apples instead). Per-scene apple-count spawn "
             "weights over 1..5, e.g. '1:0.05,2:0.10,3:0.20,4:0.30,5:0.35' (or plain "
             "'0.05,0.10,...'). Biases the uniform draw via V2_NUM_RED_WEIGHTS WITHOUT "
             "disabling the special layouts (those keep their own count ranges; lower "
             "--special_config_prob to shrink their share). Mutually exclusive with "
             "--min_apples/--max_apples."),
    'require_scene_apples': Tune(0, 'int',
        help='If >0, skip the episode unless exactly this many visible red apples were placed after reset/settle. Useful for targeted 5-apple smoke tests.'),
    'special_config_prob': Tune(-1.0, 'float',
        help='If >=0, override the special-layout share of scenes for the RUNNING hedge version '
             '(V1_SPECIAL_CONFIG_PROB or V2_SPECIAL_CONFIG_PROB, both 0.40 by default). The 17 '
             'special layouts (clusters, lines, stacks) are drawn by BOTH hedges; 0.0 turns them '
             'off. E.g. 0.25 for a more real-like, separated-apples mix.'),
    'special_layout': Tune('', 'str',
        help="Force the special draw onto ONE layout label, or a comma-separated SET of labels (e.g. tight_cluster,touching_line for a two-shape battery -- listed layouts then draw at EQUAL weight so the battery splits evenly). Sets V2_FORCE_SPECIAL_LABEL (the name carries a V2_ prefix but both hedge versions honour it via base.sample_special_config). Combine with --tune special_config_prob=1.0 to make EVERY scene draw from the forced set. Empty = off, the layout is drawn from the weighted table.",
        choices=('', 'horizontal_line', 'vertical_stack', 'tight_cluster', 'touching_line',
                 'opposite_corners',
                 'four_corners', 'single_extreme', 'all_same_side', 'five_spread', 'diagonal',
                 'l_shape', 'depth_gradient', 'arc', 'top_bottom_split', 'triangle', 'zigzag',
                 'center_fill'),
        multi=True),
    'plane_forward_m': Tune(1.0, 'float',
        help="How far the original backdrop Plane is pulled toward the robot at startup (metres, world -x). "
             "The Plane spawns at x~1.92, behind the hedge backdrop; moving it forward makes the randomized "
             "backdrop colour show THROUGH the foliage gaps. Larger = more invasive/closer, smaller = "
             "the patches read as a distant wall. V2's native lower wall follows this plane "
             "at a 0.75 m recess (world +x); its upper panel follows at 0.05 m and is raised 0.80 m. "
             "Explicit texture banks use the original plane. v2-only "
             "(move_plane_forward is not bound in the V1 event config)."),
    'plane_patch_bank': Tune('', 'str',
        help="V2 backdrop texture bank (sets V2_PLANE_PATCH_BANK): 'trellis' (grids), 'posters' (vivid procedural rectangles), 'posters_real' (muted paper-like posters on an off-white wall), or 'both' (trellis + vivid posters). Empty uses V2's native white/saturated-colour patchwork, regenerated per reset. Explicit banks hide both native panels and restore the original textured plane. V1 is unaffected.",
        choices=('', 'trellis', 'posters', 'posters_real', 'both')),
    'hedge_branch': Tune(True, 'bool',
        help="hedge_v2 only; INERT on hedge_v1 (the collector says so and ignores it). Whether hedge_v2 "
             "hangs every apple from a branch: a USD cylinder 9.6 mm thick and 260 mm long, "
             "extending 30 mm toward the robot past the stem socket and into the hedge, at a "
             "height drawn per apple in 3-5 cm above the socket (drawn from the scene's own "
             "APPLE_RNG, last draw of the reset, so the apple layout of a given (seed, episode) is "
             "the same with or without branches). An apple only gets one if there is room above "
             "it: the cylinder plus the spawn skin gap must clear every other apple, and its tip "
             "must land inside the hedge volume. The branch is a REAL obstacle -- a kinematic "
             "PhysX collider AND a box published to the cuRobo planner (CUROBO_OBS_N grows by 5) "
             "-- so the arm has to come at the fruit from below or from the side instead of from "
             "above; it disappears the moment ITS apple detaches. Sets V2_HEDGE_BRANCH. OFF: no "
             "branch prims and no branch obstacles."),
    'apple_red_color': Tune('', 'str',
        help="INERT on both hedge versions. Sets RANDOM_CONFIG.apple_red_color before the "
             "prestartup material bake, but neither env consumes it there: hedge_v1's EventCfgV1 "
             "(apple_picking_v1_env_cfg.py) never registers the apple_material_prestartup event at "
             "all -- it keeps the authored USD apple material -- and hedge_v2's own bake "
             "(apply_apple_material_glossy_prestartup_v2, apple_picking_v2_env_cfg.py) always "
             "calls _force_apple_matte_dielectric(solid_color=None), which keeps the authored "
             "texture and ignores whatever colour was written here. A --tune apple_red_color=... "
             "on the collector changes no pixel of the dataset it produces. Palette for reference: "
             "base 0.42,0.055,0.05 (default) | bordeaux 0.30,0.045,0.055 | scarlet 0.55,0.06,0.045 "
             "-- each >=55deg hue margin and max-channel <=0.55 from every OOD distractor colour "
             "(distractors.py OOD_COLOR_RGB, 0.78-0.95)."),
    'v1_renderer_config': Tune(False, 'bool',
        help='hedge_v1 DIAGNOSTIC: apply the hedge_v2 RTX renderer profile (Reinhard tonemap, film '
             'ISO, GI, ambient fill, front-camera DoF) once after env creation, with GI scale 6.0 '
             'and ambient intensity 2.8 in place of the hedge_v2 values. hedge_v1 binds no '
             'renderer config of its own; the other scenes ignore this (theirs is already bound).'),
    'remaining_stop_weights': Tune('', 'str',
        help="Per-episode early-stop draw: weights over how many apples to LEAVE unpicked, e.g. '0:0.40,1:0.35,2:0.25' -> 40%% full episodes, 35%% stop with 1 apple left, 25%% with 2. pick_limit = n_apples - R (min 1). Deterministic per (seed, ep). Rebalances remaining-count exposure toward the hard many-apple states."),
    'scene_json_sag_m': Tune(0.053, 'float',
        help='--scene_json replay: raise each saved apple position by this amount before re-anchoring, compensating for the D6 stem sag applied during settling. 0 = off.'),
    'settle_steps': Tune(40, 'int',
        help='Unrecorded env.steps after reset (arm held at its reset pose, gripper open) to let the apple D6 stems stabilize (~30 frames: joint@5, anchor@30) and the apples settle (~3cm DOWN) BEFORE reading their positions. 0 = off (then the grasp goal is computed on a pre-settle pose -> grasp lands too high).'),
    'lighting_a_dome_min': Tune(-1.0, 'float',
        help="INERT on both hedge versions. If >=0, sets RANDOM_CONFIG.dome_intensity_min "
             "(profile-A dome ambient floor, base class default 22000) so the moody profile "
             "reads less dark in the ego cam, and bumps dome max to at least floor+800. But "
             "the per-version reset-time randomizer that actually reads dome_intensity_min "
             "pins it to its own fixed value first: randomize_lighting_v1's "
             "V1_LIGHTING_OVERRIDES sets it to 350 and randomize_lighting_v2's "
             "V2_LIGHTING_OVERRIDES sets it to 16800 (both in the matching "
             "apple_picking_v{1,2}_env_cfg.py), each time restoring whatever value was there "
             "before the call once it returns. The value this option writes is never what "
             "gets read."),
    'lighting_b_prob': Tune(-1.0, 'float',
        help="If >=0, override RandomizationConfig.lighting_profile_B_prob (base class default "
             "0.5): the fraction of episodes lit with the SUNNY/bright profile B vs the moody A. "
             "Profile B is itself gated behind lighting_two_profiles (base default False), so "
             "setting this also flips that flag to True -- without it the probability alone would "
             "be inert, profile B never drawn. That reaches hedge_v2, but NOT hedge_v1: "
             "randomize_lighting_v1's V1_LIGHTING_OVERRIDES pins lighting_two_profiles back to "
             "False on every reset, so under --scene hedge_v1 this option is silently inert "
             "regardless of the value given. Under profile A the ego camera reads darker than the "
             "front; on hedge_v2 a value around 0.6-0.65 biases toward the brighter look of the "
             "real dataset."),
    # --- grasp geometry ---
    'standoff': Tune(0.055, 'float',
        help='Radial PREGRASP distance from the apple centre before GRASP. The default keeps the wrist just outside the fruit with a small clearance margin.'),
    'grasp_height_r': Tune(1.22, 'float',
        help='Grasp height above the apple lower rigid-body root in radius units. The USD Red-Delicious mesh shoulder is at ~1.22*radius above this root (wide ring just below the stem neck), so the default targets shoulder, not the spherical centre. It falls back to 1.0 near a non-cluster upper neighbour.'),
    'grasp_height_offset_m': Tune(None, 'float',
        help='Optional absolute offset above the root+radius nominal centre in metres. When supplied, overrides --grasp_height_r; normally leave unset to preserve scale adaptation.'),
    'grasp_forward': Tune(0.024, 'float',
        help='Radial fingertip insertion past the apple centre-line. The big-apple taper and far/low shoulder guard reduce it per apple when needed.'),
    'far_low_shoulder_guard': Tune(True, 'bool',
        help='For far, lateral and low apples, keep the shoulder-height grasp but reduce radial over-insertion so the target remains reachable. Other apples keep --grasp_forward unchanged.'),
    'far_low_shoulder_forward': Tune(0.016, 'float',
        help='Radial over-insertion (m) used by --far_low_shoulder_guard.'),
    'grasp_roll_deg': Tune(-90.0, 'float',
        help='Roll correction about the gripper approach axis (link6 +Z); -90 degrees aligns the reset EE orientation with the grasp frame.'),
    'grasp_ee_pitch_rad': Tune(1.3, 'float',
        help='Absolute robot-frame EE pitch required for the final apple approach. 1.30 rad matches the teleoperated grasp posture.'),
    'grasp_axis_tilt_deg': Tune(0.0, 'float',
        help='Vertical tilt of the link6 +Z approach axis at the apple. 0 = parallel to the '
             'ground; positive values tilt the approach downward. The autocollector profile keeps '
             '0 with a 2-degree tolerance. The tilt compensates the goal-to-FK frame offset in '
             'pitch targeting.'),
    'grasp_axis_tilt_tol_deg': Tune(2.0, 'float',
        help='Reject the pick before CLOSE if the realized link6 +Z axis differs from --grasp_axis_tilt_deg by more than this many degrees.'),
    'grasp_reach_tilt_max_deg': Tune(20.0, 'float',
        help='If the preferred level approach is unreachable, retry with progressively tilted radial poses up to this absolute offset in degrees. 0 disables fallback.'),
    'grasp_reach_tilt_step_deg': Tune(4.0, 'float',
        help='Tilt increment for the reachability fallback.'),
    # --- approach & servo ---
    'approach_single_arc': Tune(False, 'bool',
        help='Experimental home-to-grasp tip curve, independent of approach_camera_pitch. One '
             'quintic Bezier ending 14 cm before GRASP, with horizontal radial tangent and zero '
             'curvature, then a straight radial line capped at 80 mm/s (progressive deceleration '
             'over the preceding 12 cm). Replaces fixed-height entry/descent, cluster '
             'choreography, offsets and acquire/pregrasp holds, which create corners and '
             'near-stops without foliage collision protection. Requires section_motion=true and '
             'perturb_recover_prob=0. Camera pitch is independent: with '
             'approach_camera_pitch=false, _reaim_leg targets the constant grasp orientation, '
             'retaining its wrist budget and exact aim from radial entry. Tilt retries and the '
             'initial orientation remain separate controls. Tries monotone height first, then a '
             'single maximum with the least feasible control lift found on a bounded 0..20 cm '
             'search, refined to 1 mm. Unreachable curves use the staged approach when '
             'single_arc_fallback=true (default); false rejects explicitly. Post-sync '
             'flush/shortfall moves are skipped on successful arcs unless '
             'single_arc_arrival_recovery=true; arrival checks still apply. Check camera '
             'visibility on the recorded bboxes. Default OFF leaves the path and the timing '
             'unchanged.'),
    'single_arc_entry_precheck': Tune(False, 'bool',
        help='--approach_single_arc: exclude provably unreachable radial entries before '
             'the 21-rung lift/IK search. Conservative joint-box bounds include IK '
             'tolerances; uncertain cases keep the complete original ladder. Keeps '
             'reference plan calls, tilt order and accepted trajectories unchanged. '
             'Default OFF; inert when approach_single_arc=false.'),
    'single_arc_tip_cap': Tune(True, 'bool',
        help='With section_motion, apply the Cartesian tip-speed law to the approach '
             'on top of the joint ceiling. Uses single-arc legs when present; otherwise '
             'uses planner legs marked with brake_to, even when approach_single_arc=false. '
             'Requires available tip FK/Jacobian. False leaves the joint ceiling and '
             'any enabled approach_brake_profile in force. Default ON.'),
    'single_arc_slow_mm_s': Tune(80.0, 'float',
        help='With single_arc_tip_cap, approach tip-speed ceiling (mm/s) below the '
             'remaining-path threshold: 140 mm unless single_arc_slow_from_mm is '
             'positive. Applies to arc and planner approaches; unused when '
             'single_arc_arrival_joint_scale is positive.'),
    'single_arc_speed_profile': Tune('', 'str',
        help='--approach_single_arc with section_motion and single_arc_tip_cap: optional '
             'remaining tip-PATH mm:tip mm/s table, e.g. 0:25,10:35,60:77,140:195. '
             'Piecewise linear, combined by min with the existing ceiling. At least '
             'two knots, starting at 0; distances strictly increase, speeds are '
             'positive and nondecreasing. Endpoint speeds are held outside the table; '
             'end at cruise speed to avoid capping the distant approach. Empty = OFF; '
             'preserves planned geometry; applied only to the single-arc span.'),
    'single_arc_arrival_joint_scale': Tune(0.0, 'float',
        help='--approach_single_arc with single_arc_tip_cap: REPLACE the distance-threshold '
             'tip-speed law by the geometric one. The arrival cap becomes this fraction of the arm '
             'velocity ceiling (hardware_vmax_deg_s), i.e. a JOINT speed, built like the '
             'final-approach cap of the staged approach (final_approach_speed_scale), and the tip '
             'speed it permits is whatever the tip Jacobian gives at that sample; the '
             'cruise-to-arrival transition spans the arc entry line (single_arc_entry_m), so the '
             'brake onset is the geometry of the curve and not a typed distance. '
             'single_arc_slow_mm_s, single_arc_slow_from_mm and single_arc_decel_mm are then '
             'unused. Range [0, 1]; 0 = OFF = the mm-based law.'),
    'single_arc_fallback': Tune(True, 'bool',
        help='--approach_single_arc: an unsolved curve uses the complete staged approach '
             'for this pick, preserving deferred return legs and arrival corrections. '
             'Logged per attempt and in SINGLE-ARC OUTCOME / ego_audit.arc_attempts so '
             'awkward reaches are retained without hiding the mixed trajectory shapes. '
             'False rejects unsolved curves; inert when approach_single_arc=false. '
             'Does not recover a successfully planned arc that misses arrival.'),
    'single_arc_arrival_recovery': Tune(False, 'bool',
        help='--approach_single_arc: enable the existing flush and shortfall corrections '
             'also after a successfully planned arc. Each executed correction is logged '
             'and audited; it can add a stop/bend before CLOSE. Arrival gates remain active. '
             'Default OFF keeps the strict single-curve experiment.'),
    'single_arc_cruise_mm_s': Tune(300.0, 'float',
        help='With single_arc_tip_cap, approach tip-speed ceiling (mm/s) before the '
             'deceleration band. Applies to arc and planner approaches; joint limits '
             'can impose a lower speed.'),
    'single_arc_decel_mm': Tune(120.0, 'float',
        help='With single_arc_tip_cap, length (mm) of the cruise-to-slow smoothstep '
             'transition, ending at the remaining-path slow threshold. Applies to '
             'arc and planner approaches without changing geometry. Must be >=0; '
             'unused when single_arc_arrival_joint_scale is positive.'),
    'single_arc_lift_min_m': Tune(0.0, 'float',
        help='--approach_single_arc: floor (m) on the control lift searched by least_lift. '
             'At 0 the solver returns the flattest feasible curve, whose height is monotone '
             'for most picks: the tip arrives at the grasp from the side, level, so the fruit '
             'is only in the wrist camera if the wrist itself pitches up. A positive floor '
             'puts the control polygon above both endpoints, which gives the curve exactly '
             'one maximum -- the tip passes OVER the grasp and descends onto it, and a level '
             'tool then already looks down at the fruit. The control lift is not the tip rise: '
             'measure the rise from FK. Capped at the search maximum, 0.20 m.'),
    'single_arc_growth_tol_px': Tune(0.0, 'float',
        help='--tune single_arc_visibility: tolerance, in pixels of box side, on the clause '
             '"the area does not shrink". It is the tolerance a check on recorded collections '
             'needs, so the planner asks for what such a check can verify. Without it the criterion also rejects curves on which the '
             'fruit never leaves the frame, for an area shrink over a few steps. A box side is the '
             'natural unit because the area is its square: the slack is 2*tol*sqrt(area). At 0 '
             'the constraint is exact.'),
    'single_arc_lift_score': Tune('margin', 'str',
        help="--tune single_arc_visibility: which image measure chooses the lift among the "
             "candidates. `margin` (default): clause B of the growth as a constraint, and choice "
             "by `edge_margin_px`, the minimum distance of the disc from the nearest edge. That "
             "minimum occurs where the disc is already large and can be below the model error "
             "(ego_optics.DV_P90_PX), so noise decides the choice; and clause B as a constraint "
             "declares unsatisfiable picks in which the fruit never leaves. `seen`: constraint A "
             "only (never_left); the lift chosen maximises `seen_whole_frac`, the share of the "
             "stretch in which the whole apple is inside the frame eroded by DV_P90_PX, ties "
             "broken by the cleaner entry (grow_frac, soft criterion) and then by the apple "
             "farthest from the edges (margin_mean_px). It is monotone in the lift until the "
             "bottom edge cuts the disc, and in this family (ceiling 0.20 m) that point is not "
             "reached: the rule chooses the ceiling on most picks, as the optics asks for more "
             "than the family gives. Unsatisfiable = no lift with never_left.",
        choices=('margin', 'seen')),
    'single_arc_monotonic_seen_slack_pct': Tune(0.0, 'float',
        help='With single_arc_visibility and single_arc_lift_score=seen: maximum loss of '
             'seen_whole_frac in percentage points versus the best plain seen score. Within this '
             'budget choose the least upward return of the projected fruit centre, from first '
             'visibility through the grasp, then the plain seen score. No extra rejection; '
             'residual return and visibility cost are audited. 0 = OFF, exactly the plain seen '
             'ordering. Range [0,100]. Changes the chosen lift/geometry; inert in margin mode or '
             'without visibility.'),
    'single_arc_visibility': Tune(False, 'bool',
        help='--approach_single_arc: make the framing criterion a HARD CONSTRAINT on the curve '
             'instead of a preference in an ordering. The lift search keeps only a curve on which, '
             'once the fruit first touches the ego frame, it never stops touching it AND its '
             'visible area never goes backwards -- both measured by projecting the fruit centre '
             'through the ego lens (ego_optics), on the joint path already solved, i.e. at the '
             'orientation the wrist will actually hold. Nothing here is fitted: the lens is the '
             'asset\'s (74.1 mm from the tool axis, 27.67 deg off it), the intrinsics are the '
             'scene\'s (18 mm on a 20.955 mm aperture, 640x360 -> f 549.75 px, half vertical FOV '
             '18.13 deg), and the window ends where the fruit stops fitting in the picture, at '
             'depth f*2r/H = 128 mm for a 42 mm radius -- an optical boundary, not a threshold. '
             'Where NO lift in the family satisfies it -- a fruit too high to get over, or an '
             'occluding grasp geometry -- the least-violating curve is kept and the pick is '
             'MARKED: apple_records[].framing.satisfied=false, a [FRAMING unsatisfiable] line in '
             'the log and a run-level count (FRAMING OUTCOME). It is never silently dropped. Among '
             'the curves that DO satisfy it the search keeps the one single_arc_lift_score '
             'prefers, not the flattest. The flattest leaves the tip on the LOWER edge of the '
             'optical corridor -- a level tool needs the tip 34/21/11/2 mm above the centre at '
             '280/200/140/80 mm for the whole fruit to be in the picture -- which is where the '
             'fruit is lost, off the TOP edge; it also games the constraint: what has not appeared '
             'yet cannot leave. The constraint stays a constraint; the choice is only inside the '
             'feasible set. The same knob also puts the criterion on the WRIST, which a steep '
             'initial descent needs: there the wrist is held by its own time budget while j2+j3 '
             'unfolding tip the tool nose down, and no lift repairs it, because the problem is not '
             'the curve. So from the first waypoint where the fruit has appeared, a pose that '
             'would make it INVISIBLE does not get to plead the budget: the wrist takes the '
             'largest turn toward the aim the jump/twist guards allow, and the aim is the level '
             'tool. "Invisible" is not a judgement call: less than ego_instance_min_area_px (the '
             'very threshold that decides whether a target_bbox is written at all) of predicted '
             'disc, inside a frame eroded by ego_optics.DV_P90_PX, the p90 of this projection\'s '
             'own vertical error against the recorded boxes. The largest turn and not the minimum, '
             'because the executed state lags the command by enough pixels to lose a fruit that '
             'the plan keeps at the minimum. The diagnostic counts firings as vis_floor. Reactive '
             'by construction -- where the tool is already level the fruit never leaves and the '
             'floor never fires, vis_floor=0 and not a joint changes. It applies ONLY to the '
             'approach arc, never to a return home after the basket. Costs one re-aim solve per '
             'lift rung: all 21 rungs from 0.20 m down to single_arc_lift_min_m are scored. '
             'Default OFF.'),
    'single_arc_frame_within_mm': Tune(0.0, 'float',
        help='--approach_single_arc: raise the arc by exactly as much as it takes to SEE the '
             'fruit, instead of by a written height. The lift search keeps the first curve whose '
             'tool, at the orientation it actually holds, never points below the fruit centre by '
             'more than 5 deg at any sample closer than this distance (mm, tip to centre). The 5 '
             'deg is not a preference: in the recorded ego boxes the fruit is in the picture while '
             'the tool leads its centre by at least -5 deg, and mostly out of it below -10. Where '
             'no height in the family satisfies it -- the fruit hangs too high to get over -- the '
             'requirement is dropped rather than the curve: the fruit is then seen late, and the '
             'wrist does not pitch to compensate. Prefer this to single_arc_lift_min_m: a written '
             'floor is either too little on a low fruit or unreachable on a high one. 0 = off. '
             'Costs one FK per fifth curve sample per lift rung.'),
    'single_arc_entry_m': Tune(0.0, 'float',
        help='--approach_single_arc: where the quintic hands over to the straight radial line, in '
             'metres back from the grasp; 0 keeps the written 0.14. This is a CONSTANT, not a '
             'planner outcome, and it sets how long the final straight-in is. Shortening it leaves '
             'more of the reach to the curve, which is what carries the tip over the fruit; '
             'lengthening it adds frames on a straight in-and-grasp. Must be > 0 when set.'),
    'single_arc_aim_floor': Tune(False, 'bool',
        help='--approach_single_arc with approach_aim_floor_deg: let the floor raise the wrist '
             'pace (approach_aim_floor_rate) also on the arc BEFORE E, where the arrival bound '
             '(owed turn / budget left) already sets the pace. Default OFF keeps the floor inert '
             'there: with it on, the wrist chases the local aim while the arm is still folded and '
             'undoes the turn at E as a forced ramp that can stall the tip. Inert on the '
             'unbudgeted schedule and after E, where the aim is exact anyway.'),
    'single_arc_slow_from_mm': Tune(0.0, 'float',
        help='With single_arc_tip_cap, remaining tip-path distance (mm) below which '
             'the speed ceiling is slow. 0 selects 140 mm. Applies to arc and planner '
             'approaches; changes timing only. E.g. 80 with single_arc_decel_mm=60 '
             'holds cruise until 140 mm, then slows over 140..80 mm. Unused when '
             'single_arc_arrival_joint_scale is positive.'),
    'linear_approach_distance': Tune(0.0, 'float',
        help='Optional distance from the apple centre of a separate radial alignment waypoint. 0 goes directly to PREGRASP; a positive value enables the additional alignment phase.'),
    'approach_line_waypoints': Tune(1, 'int',
        help='Number of Cartesian goals before the radial alignment pose. Default 1 plans directly to alignment; extra near-home waypoints can force an unnecessary folded-elbow IK branch. Alignment->pregrasp->grasp remains split.'),
    'linear_approach_step_rad': Tune(0.035, 'float',
        help='Maximum joint command step for the fixed-pitch radial approach corridor.'),
    'straight_line_approach': Tune(True, 'bool',
        help='Make the CLOSE-IN approach (pre-approach->standoff, or the cluster descent) a '
             'STRAIGHT Cartesian LINE via local pinocchio IK per waypoint, not a cuRobo free-space '
             'ARC. Fruit and foliage are never published to the planner, so the arc does not avoid '
             'them either, and a straight line is LEARNABLE: the wrist is oriented at the apple '
             '(apple small+off-centre early, growing/converging straight in) instead of '
             'leaves-until-late then a memorised curved rush. The GROSS motion (folded home -> '
             'pre-approach, or -> cluster FRONT_UPPER) stays a cuRobo arc so it can cross the '
             'near-full-extension singularity the straight line cannot. Falls back to the cuRobo '
             'plan per pick if the straight IK fails ([APPROACH straight] vs [APPROACH '
             'curobo-fallback]; the reason is logged as [IK] straight fail: ...).'),
    'approach_camera_pitch': Tune(False, 'bool',
        help='Camera-led approach. (1) Every TRANSIT goal (PRE_APPROACH / ENTRY / APPROACH_LINE) '
             'is pitched UP by the lead that puts the target on the ego OPTICAL axis -- the lens '
             'sits 74.1 mm from the tool axis and looks 27.67 degrees off it, composed from '
             'camera_link_joint in the robot USD with EGO_CAM_POS/QUAT and the 90-degree Z '
             'rotation between USD link6 and URDF joint6; derived from the asset, not fitted. (2) '
             'The cuRobo gross leg is RE-AIMED per waypoint -- positions kept, orientation '
             're-solved by local IK (_reaim_leg) -- so the fruit is in frame from the first '
             'reachable waypoint, not only near the end of the leg. (3) The straight servo and the '
             'GRASP line carry the lead per waypoint, decaying to exactly zero at the GRASP goal, '
             'which sits grasp_forward PAST the centre: 9.6 deg at the 25 cm pre-approach, 2.3 at '
             'the 55 mm standoff, 0 at the grasp. Needs --no-acquire_center: the acquire '
             'measurement stops the arm at the standoff and its pregrasp backstop stops it again '
             '(three rest-to-rest sections per pick), and its lateral shift fights a lead that '
             'centres the fruit by rotation. Default OFF.'),
    'approach_camera_pitch_max_deg': Tune(16.0, 'float',
        help='Cap on the --approach_camera_pitch lead, in degrees. The uncapped lead is 9.6 deg at '
             'a 25 cm pre-approach, 12.7 at 45 cm and 14.3 at 65 cm, against a ceiling of 19.8 '
             '(the optical axis is 27.67 deg off the tool axis and the fruit is still 7.9 deg off '
             'it at the grasp). 16 covers the whole reach; a lower cap clips exactly the far '
             'waypoints that need the lead, where the fruit sits high in the frame and leaves it '
             'off the TOP.'),
    'approach_reaim_blend': Tune(0.35, 'float',
        help="--approach_camera_pitch: fraction of a gross leg's arclength over which the "
             "wrist is blended from the cuRobo orientation onto the aim, starting at the "
             "first waypoint where the aim is reachable. Stretched automatically so the "
             "wrist never turns faster than the arm's leading joint, so the section retimer "
             "never has to slow the arm for it."),
    'approach_reaim_rate': Tune(1.0, 'float',
        help="--approach_camera_pitch: how much faster than the arm's leading joint the wrist may "
             "turn while swinging onto the aim. 1.0 keeps the turn inside the arm's own motion so "
             "the section retimer never slows the leg for it, but on a long reach out of the "
             "folded home pose that spreads the rotation over most of the leg and the fruit only "
             "enters the frame once most of it is done. Above 1 the turn finishes sooner and the "
             "retimer may stretch the leg -- which costs nothing by the criterion, since a longer "
             "leg with the fruit in view is more usable frames, not fewer."),
    'approach_reaim_wrist_budget': Tune(False, 'bool',
        help="--approach_camera_pitch: bound the WRIST on the WHOLE re-aimed gross leg, not only "
             "on its opening ramp. The unbudgeted schedule (_reaim_leg) sizes the ramp from "
             "approach_reaim_rate, but once it reaches f=1 the exact aim is HELD at every waypoint "
             "whatever wrist speed that takes; the section retimer is L-infinity, so wherever "
             "j4/j5/j6 out-move the arm's leading joint the whole arm is slowed for the wrist. "
             "With this on, every waypoint takes the exact aim only if max|dj4,dj5,dj6| <= "
             "approach_reaim_rate * max|dj1,dj2,dj3| (cuRobo's own arm step is the floor of that "
             "budget, so the re-aimed segment never costs more than rate times the un-aimed one); "
             "otherwise each wrist joint moves toward the aim's value by at most that budget FROM "
             "WHERE IT IS and the arm is re-solved for the same TCP position with that wrist "
             "(_ik_arm_only). The anchor is the wrist's own joint values, i.e. the "
             "zero-wrist-motion orientation, not the previous world orientation: holding the tool "
             "fixed while j2 and j3 unfold already costs j5 their sum. So the wrist turns as fast "
             "as the arm allows and never faster, and a waypoint that could not turn is not caught "
             "up in one step at the next; where the aim lags at the end of the leg the next leg's "
             "blend finishes it. TCP positions stay cuRobo's. With rate=1.0 the level-keeping "
             "alone can use the whole budget on some picks and the lead only arrives on the "
             "straight line; 1.3-1.5 buys the lead inside the gross leg at a bounded 1.3-1.5x on "
             "the wrist-led segments. Diagnostics: [reaim TAG] reports aimed_from / alpha_end / "
             "wrist_led / ratio_max / slow_max, and [wrist/arm TAG] per queued leg under --diag "
             "replaces [junction]. Default OFF: the budget is spent on the aim alone."),
    'approach_reaim_hold_free': Tune(False, 'bool',
        help='--approach_reaim_wrist_budget: stop charging the budget for keeping the tool where '
             'it ALREADY points in the WORLD. Unfolding out of home turns the tool by the SUM of '
             'j2 and j3, up to twice the leading joint, so a ceiling of approach_reaim_rate x '
             'leading joint cannot even pay for standing still: the tool tips over with the arm '
             'and then has to turn back, and that return trip is excess rotation on the way to the '
             'same arrival. With this on the budget is floored at what holding costs (one extra IK '
             'per waypoint), so approach_reaim_rate bounds only the EXTRA turn the aim asks for. '
             'hold_floor=N in the [reaim] line counts the waypoints where the floor was the '
             'binding one. Default OFF: holding still is charged like any other turn.'),
    'approach_static_lead': Tune(False, 'bool',
        help="Keep the approach_lead_table lead with --approach_camera_pitch OFF. The tool then "
             "holds an up-pitch that depends only on the DISTANCE to the fruit and decays to "
             "approach_lead_grasp_deg at the grasp, instead of tracking the fruit's ELEVATION from "
             "the moving tip (_arm_plane_aim_quat). Same schedule, no servo: the aim is monotone "
             "in distance, so on a monotone approach the wrist turns one way and stops. The fruit "
             "stays in the ego picture while the tool leads its centre by at least about -5 deg, "
             "so a lead of a few degrees held flat frames most of the approach; above about +20 "
             "deg the fruit leaves the picture off the TOP, so more lead is not better. Set "
             "approach_lead_table to a single zero point (400:0) for NO lead at all: the tool is "
             "then parallel to the ground for the whole approach, with the arm-plane yaw this knob "
             "brings. That only frames the fruit if the tip passes OVER it, so pair it with "
             "single_arc_lift_min_m. Inert when approach_camera_pitch is on. Default OFF."),
    'approach_brake_profile': Tune(False, 'bool',
        help='Slow the approach by DISTANCE TO THE GRASP instead of by leg. The per-leg '
             'final_approach_speed_scale is a flat per-leg cap, and a flat cap cannot give a speed '
             'PROFILE that falls gradually toward the grasp. With this on, every point of a '
             'retimed section that ends in a grasp gets its own velocity ceiling from the '
             'Cartesian distance of the tool tip to the grasp position: 1.0 beyond '
             'approach_brake_far_mm, linear down to final_approach_speed_scale at '
             'approach_brake_near_mm, held from there to the grasp. Independent of how the '
             'approach is split into legs (the retimer already takes a per-point cap), so the '
             'brake also reaches the tail of a gross leg that ends inside the far band. On the '
             'legs that carried the flat cap the profile REPLACES it (its floor is the same '
             'value); legs with their own lower scale (cluster descent) keep the minimum. Default '
             'OFF = per-leg caps.'),
    'approach_brake_far_mm': Tune(250.0, 'float',
        help="--approach_brake_profile: distance from the grasp (mm, tool tip) beyond which "
             "the section runs at the full ceiling."),
    'approach_brake_near_mm': Tune(100.0, 'float',
        help='--approach_brake_profile: distance from the grasp (mm) at which the ceiling reaches '
             'final_approach_speed_scale and stays there to the grasp. The tip speed that scale '
             'gives depends on the arm ceiling (hardware_vmax_deg_s).'),
    'approach_lead_table': Tune('', 'str',
        help="--approach_camera_pitch: replace the analytic camera model with a distance->lead "
             "TABLE calibrated on the recorded ego boxes, as 'mm:deg,mm:deg,...' "
             "(tip-to-fruit-centre distance in mm, extra UP-pitch in degrees), e.g. "
             "'80:12,139:15,167:17,234:22'. The lead that centres the fruit in the recorded boxes "
             "is larger than the analytic model's; the table gives it directly. The table is "
             "piecewise linear between its points, anchored at (grasp distance, "
             "approach_lead_grasp_deg), held flat beyond its last point and clipped by "
             "approach_camera_pitch_max_deg (raise that to >= the table's top, 16 clips it). Empty "
             "= the analytic model."),
    'approach_lead_grasp_deg': Tune(0.0, 'float',
        help='--approach_lead_table: residual lead AT the grasp goal, degrees. 0 ends the GRASP '
             'leg on the ordinary grasp orientation; a positive value keeps the tool pitched up by '
             'that much at the grasp. Non-zero values shift the level axis-tilt gate by the same '
             'amount so the pick is not rejected for doing what it was told.'),
    'approach_lean_whole_line': Tune(False, 'bool',
        help="--approach_camera_pitch on a LEANING apple: engage the grasp-frame lean "
             "(apple_tilt_align_grip) along the WHOLE straight approach line by position, instead "
             "of over its first approach_reaim_blend (35%%). ENTRY / PRE_APPROACH are planned "
             "LEVEL (with_tilt=False) while the line's per-waypoint aim is the tilted grasp family "
             "from waypoint 1, so the lean shows up as a start mismatch, blended in over the first "
             "third of the line; the aim supersedes the slerp across the whole line that the "
             "non-aimed path uses (start_quat_wxyz). Default OFF: the lean is blended in over the "
             "first third of the line."),
    'approach_aim_floor_deg': Tune(-90.0, 'float',
        help="--approach_camera_pitch: a FLOOR on the tool's elevation above the fruit centre "
             "during a re-aimed leg (gross cuRobo leg or single arc). The fruit is in the ego "
             "picture whenever the tool points at or above its centre, and out of it below about "
             "-5 deg at long range -- which is where every pick STARTS, the level tool under a "
             "fruit hanging above it. While the kept orientation is below this floor the turn "
             "advances at approach_aim_floor_rate times the arm's step instead of the schedule's "
             "pace, so the blind start ends within the first centimetres. -90 (default) = off."),
    'approach_aim_floor_rate': Tune(3.0, 'float',
        help="--approach_aim_floor_deg: wrist pace, in multiples of the arm's leading joint "
             "step, while the tool is below the floor. The section starts from rest, so the "
             "acceleration ramp hides most of what the wrist-led samples cost."),
    'approach_aim_backtrack_max_mm': Tune(15.0, 'float',
        help="--approach_camera_pitch guard: if pitching a transit goal up makes cuRobo's path "
             "LOOP -- the tip moving backward along its own start-to-end direction by more than "
             "this many millimetres -- the leg is re-planned once at the un-led goal orientation "
             "and the straighter path wins. The per-waypoint re-aim then runs on the winner and "
             "keeps its positions, so the fruit is still framed either way. In an open-loop "
             "imitation dataset a loop is a demonstration teaching the arm to undo its own motion. "
             "0 disables the guard."),
    'grasp_straight_line': Tune(False, 'bool',
        help='Plan the final GRASP leg (standoff -> grasp, ~8 cm) as a STRAIGHT radial line via '
             'local IK, continuing APPROACH_STRAIGHT, instead of a cuRobo arc that restarts from '
             'rest at the standoff and can bulge into a second vertical parabola. Falls back to '
             'the cuRobo ladder on any IK failure (far apples near full reach). With '
             '--approach_camera_pitch the lead decays to zero along it.'),
    'approach_servo_offset_m': Tune(0.04, 'float',
        help='Visual-servo: perpendicular (off-radial) offset applied to the straight approach, DECAYING to 0 at the standoff -> the apple starts a bit off-centre and CONVERGES over many small per-waypoint corrections (a clean servo the policy can imitate). Random direction per pick. 0 = dead-straight (apple centred throughout). NOTE: on a strict on-radial NEUTRAL pick the offset is dropped for the straight IK line (a 6-DOF arm hitting an off-radial point at fixed orientation MUST twist the wrist near extension -> the line would hard-reject and fall back to a curved cuRobo arc); clear-side / gap-thread picks keep it. With --acquire_center the ego-camera correction REPLACES this synthetic offset on the final approach (on-radial neutral picks apply it capped by --acquire_center_neutral_cap_m).'),
    'straight_ik_twist_max': Tune(0.9, 'float',
        help='Hard-reject threshold (rad) on |j4|+|j6| for the on-radial NEUTRAL straight IK '
             'approach line: a waypoint whose wrist twist exceeds this bails to the cuRobo '
             'fallback. Relaxed above the internal 0.6 default (values below 0.6 act as 0.6) so '
             'the offset-free neutral line is used for the straight inter-pick transition instead '
             'of the curved arc; the per-step branch-jump guard still blocks a real mid-line wrist '
             'swing.'),
    'approach_servo_corrections': Tune(16, 'int',
        help='Waypoints (IK poses) along the straight approach line: many small corrections -> smooth straight line + a gradual servo. Retimed to 30 Hz by the section spline.'),
    'final_approach_speed_scale': Tune(0.5, 'float',
        help="Velocity cap MULTIPLIER for the final servo-to-grasp legs (APPROACH_STRAIGHT / APPROACH_LINE / PREGRASP / GRASP) relative to --hardware_vmax_deg_s: 0.5 halves the close-in speed for a gentler final ~10cm approach while the gross transit + return stay at the ceiling (per-leg cap in the section spline; no whole-episode slowdown). 1.0 = no slowdown. The cluster descent's own lower scale is respected (min wins)."),
    'pre_approach_distance': Tune(0.25, 'float',
        help='For a SINGLE (non-cluster) apple: cuRobo first does the GROSS motion from the folded home to a PRE-APPROACH pose this many metres back along the grasp axis (further than --standoff), ORIENTED at the apple (constant grasp_quat). The long straight IK servo then runs pre-approach->standoff: a short SAME-BRANCH move that does NOT cross the near-full-extension singularity the home->standoff line does, so IK succeeds AND the apple is in the wrist FOV from the pre-approach onward. 0 disables the pre-approach (straight servo runs straight from home; high fallback).'),
    'clear_side_approach': Tune(True, 'bool',
        help='Translate the approach AND grasp toward the clear side when a neighbour blocks the radial corridor. The target must fit inside the measured open finger aperture; the grasp keeps the same translation as the pregrasp. Radial when clear.'),
    'clear_side_margin_m': Tune(0.006, 'float',
        help='Desired corridor clearance (m); below this, lateral grasp translations within the open aperture are tested.'),
    'skip_lead_eps': Tune(0.03, 'float',
        help="Drop leading PREGRASP waypoints within this many rad of the current pose. The cuRobo plan ramps from rest, so these are ~scene-independent (a fixed 'pre-lift') and teach a camera-blind opening; dropping them makes frame-0 already apple-dependent. 0 = keep them."),
    'grasp_arrival_gate': Tune(True, 'bool',
        help='Before CLOSE, reject a realized TCP that is below the planned grasp by more than '
             '--grasp_arrival_max_drop_m. A GRASP_SYNC error above contact_sync_tol also applies '
             'grasp_arrival_max_drop_sync_m; sync error alone does not reject the pick. The '
             'lateral criterion is configured by grasp_arrival_overlap_m. Rejected picks retain '
             'their fail_dump JSON.'),
    'pregrasp_dwell_frames': Tune(0, 'int',
        help='Hold N frames (+-4 jitter) at the pregrasp standoff before the final approach while opening the gripper. This adds stable target-centred frames and delay margin. 0 = off.'),
    'grasp_flush_servo_m': Tune(0.025, 'float',
        help='After GRASP_SYNC, re-measure the fruit and apply one capped correction for fruit drift and missing radial depth. Corrections below 6 mm are ignored. 0 = off.'),
    'truncate_high_prob': Tune(0.0, 'float',
        help='Probability that an episode with 4+ apples STOPS EARLY: a four-apple scene after 2 '
             'picks, a five-apple one after 2 or 3. Every episode otherwise walks its count down '
             'to zero, so the few-apple states repeat in all of them and dominate the frames; the '
             'last pick is also the longest (it carries the return home), so raising the starting '
             'count alone does not rebalance them. Truncated episodes leave fruit hanging, so they '
             'never draw the final hold. 0 = off.'),
    'gimbal_anchor_twist_rad': Tune(0.12, 'float',
        help="On a straight IK line, regularize the absolute j4/j6 deviation from the seed when "
             "the seed's |j5| is below this threshold in radians. Near j5=0, j4 and j6 turn about "
             "nearly the same axis, so an unregularized solve can exchange their rotations without "
             "changing the task residual and jump branches. The regularizer keeps both joints free "
             "to satisfy the six-DOF pose while making that drift costly. 0 = off; default 0.12 "
             "rad (7 degrees). It defaults ON because a correction that defaults to off is one "
             "every launcher has to remember to pass: a launch script that omits it would silently "
             "run the unregularized solve."),
    'gimbal_guard_wide': Tune(True, 'bool',
        help='Straight IK lines: (a) every line (approach, flush, shortfall, retreat) inherits '
             'gimbal_anchor_twist_rad; (b) the |j5| window is tested on the seed of every waypoint '
             'and the j4/j6 anchor engages at the first one inside it, so a line that crosses the '
             'window mid-way is anchored from there to its end. false = the window is tested once, '
             'on the line seed, and only the lines that pass their own threshold (the RETREAT '
             'lines) are guarded.'),
    'single_arc_gimbal_guard': Tune(False, 'bool',
        help='Experimental: extend gimbal_guard_wide to the single arc re-aim solver. Anchor j4/j6 '
             'at the first accepted seed with |j5| < gimbal_anchor_twist_rad, retain the anchor '
             'through the radial entry, and reject failed IK without retrying unanchored. Opt-in '
             'for paired geometry/wrist experiments; inert on non-arc approaches. Pose tolerances '
             'are constraints (0.2 mm / 0.1 deg); anchor distance is a secondary objective. The '
             'complete trajectory envelope requires --single_arc_calibration; this guard alone '
             'does not eliminate every wrist tail.'),
    'plan_same_branch': Tune(True, 'bool',
        help="cuRobo RETREAT and APPROACH_LINE* requests carry wrist_same_branch: the server keeps "
             "only goal IK solutions on the start's j4/j6 branch (within CUROBO_WRIST_BRANCH_MAX, "
             "0.35 rad) and fails the plan (reason=wrist_branch) if the endpoint still changes "
             "branch. Without it a RETREAT can end on another branch through a monotonic change "
             "the overshoot test cannot see, which SETTLE then unwinds. false = let the planner "
             "change branch."),
    'wrist_excursion_max_rad': Tune(0.5, 'float',
        help="HARD CAP on the excursion of BOTH twist joints, j4 and j6, of every planned leg, in "
             "radians (0 = off). cuRobo legs: the server measures max-min of j4 and of j6 along "
             "the plan, replans once on the start's wrist branch and fails the rung "
             "(reason=wrist_excursion) if that does not fit either; straight IK lines fail with "
             "reason=twist_drift when j4 or j6 leaves its start by more than this. Not a freeze: "
             "both stay free below the cap. Why both: at j5~0 the two counter-rotate for free, so "
             "a cap on j4 alone moves the excursion onto j6. It catches monotonic branch changes "
             "that neither CUROBO_WRIST_SWING_MAX (overshoot beyond [start,end]) nor "
             "CUROBO_WRIST_NEUTRAL_MAX (goal IK, non-soft only) can see. 0.5 rad = 28.6 deg sits "
             "above the span of legitimate legs (the basket approach has the largest) and below "
             "the branch swings."),
    'retreat_hold_orientation': Tune(True, 'bool',
        help="Post-detach RETREAT keeps the wrist orientation it has (goal quaternion = the "
             "planner's FK of the queued pose) instead of the RESET orientation that "
             "_section_start_pose() returns. Backing out of the canopy (post_detach_retreat_m) is "
             "then a pure translation. The RESET orientation can ask for a j6 far from the current "
             "wrist, which the excursion cap and the same-branch planner refuse, and the arm then "
             "folds directly without the retreat. false = retreat on the RESET orientation."),
    'grasp_arrival_overlap_m': Tune(-1.0, 'float',
        help="Lateral tracking margin for the pre-close arrival gate, in metres. A "
             "non-negative value sets the allowed realized-versus-planned TCP error to "
             "half the open-finger gap minus the fruit radius plus this margin; about "
             "0.005 gives 22.7 mm on a 37 mm apple. The lateral test is disabled for "
             "gap-threaded picks because their planned grasp deliberately consumes the "
             "finger clearance; the vertical arrival test still applies. A negative "
             "value (default) uses the radius-based fruit-centre tolerances: radius + "
             "15 mm on the outward test and radius + 5 mm on the rescue."),
    'grasp_shortfall_retry_max_m': Tune(0.02, 'float',
        help='When the pre-close arrival gate fails, retry once with the grasp goal extended by the measured 3D shortfall, clipped to this value. The retry is checked against the planned grasp. 0 = off.'),
    'grasp_arrival_max_drop_m': Tune(0.02, 'float',
        help='Maximum realized-below-planned grasp z error when GRASP_SYNC converged (all joints '
             'within contact_sync_tol). The default tolerates normal PD/gravity sag while '
             'rejecting low, misaligned grasps. When the sync did NOT converge, '
             'grasp_arrival_max_drop_sync_m also applies.'),
    'grasp_arrival_max_drop_sync_m': Tune(0.015, 'float',
        help='Maximum realized-below-planned grasp z error when GRASP_SYNC ended OUT of tolerance '
             '-- the arm holding a static joint offset against its command, which waiting does not '
             'remove (the PD has no integrator). Independent of grasp_arrival_max_drop_m and meant '
             'to be the tighter of the two: set above it, the plain cap wins (arrival_gate.py).'),
    'acquire_center_iters': Tune(2, 'int',
        help='Maximum visual centering replans before GRASP (backstop ACQUIRE segments only; the fused straight-line correction does not replan).'),
    'acquire_center_gain': Tune(0.65, 'float',
        help='Fraction of the ego-camera lateral apple offset applied per correction (both the fused straight-line servo and a backstop ACQUIRE replan).'),
    'acquire_center_max_shift': Tune(0.035, 'float',
        help='Max TCP shift (m) for one ego-centering correction. NOTE what this composes into: '
             'ACQUIRE is a full cuRobo replan toward a laterally shifted goal, it runs up to '
             '--acquire_center_iters times per pick, and its shift adds to the clear-side offset, '
             'the flush servo and the tug sidestep, none of which know about each other. A shift '
             'near an apple radius puts the gripper beside the fruit rather than around it; 0.015 '
             'keeps the centring useful without that.'),
    'acquire_center_neutral_cap_m': Tune(0.012, 'float',
        help='Cap (m) on fused ego centering for strict on-radial neutral picks. Limiting the perpendicular correction reduces wrist twist near full extension. If straight IK rejects the correction, the approach falls back to the cuRobo arc and the ACQUIRE backstop centers at pregrasp. A value of 0 disables in-line correction rather than making it uncapped.'),
    'acquire_hold_steps': Tune(0, 'int',
        help='Short open-gripper hold at the near PREGRASP/ACQUIRE pose so the dataset contains stable wrist frames of the target before GRASP. Default 0 keeps approach motion continuous.'),
    # --- radial entry ---
    'radial_entry': Tune(False, 'bool',
        help='For non-cluster picks, use a closer height-matched ENTRY waypoint before the horizontal radial approach. The tool stays aimed at the apple and the grasp orientation is interpolated along ENTRY->PREGRASP. An unplannable ENTRY falls back to PRE_APPROACH. Default OFF.'),
    'radial_entry_standoff': Tune(0.14, 'float',
        help='--radial_entry distance from the grasp centre along the radial, at grasp height. It leaves room for the straight-line servo after the gross cuRobo leg.'),
    'entry_descend_behind': Tune(True, 'bool',
        help='For --radial_entry, plan first to ENTRY_HIGH and then descend vertically to ENTRY when the height difference exceeds 3 cm. IK failure retries through cuRobo, then falls back to a single-stage ENTRY plan. Disable for single-stage entry.'),
    'entry_high_z': Tune(0.32, 'float',
        help="--entry_descend_behind: minimum world/robot-frame z (m) for the ENTRY_HIGH staging waypoint -- a height comfortably above the fruit wall so Stage A's cuRobo gross motion clears the canopy before Stage B's straight vertical descend takes over. No effect if the height-matched ENTRY point is already at or above this z (Stage A then lands exactly on ENTRY, no descend leg)."),
    'wrist_neutral_gross': Tune(True, 'bool',
        help='Keep the wrist near-neutral during cuRobo gross transits: select the goal-IK branch with minimal |j4|+|j6| and seed trajopt only with that branch. GRASP_ALIGN remains independent. Disabling this option uses unconstrained branch selection.'),
    # --- pick order & clusters ---
    'camera_driven_selection': Tune(True, 'bool',
        help="Order picks by front-camera prominence after tug safety and radial occlusion, but before depth band. Visible and central instance-segmentation boxes are favored, with a sublinear size term that does not starve small fruit. Front-first remains the tiebreak. Disabling this option uses nearest-depth-band order; missing segmentation data also falls back to depth order."),
    'visible_first_selection': Tune(True, 'bool',
        help='Sort apples visible in the wrist/front camera ahead of out-of-frame ones (dominates prominence/band/distance) so the collector never targets an apple the policy cannot see.'),
    'cluster_pick_order': Tune(True, 'bool',
        help='Within a cluster, prefer peripheral members for groups of three or more and the lower member for a pair. Tug safety and radial occlusion retain higher priority; isolated apples keep the base order.'),
    'cluster_gap_m': Tune(0.04, 'float',
        help='Surface gap (m) under which two apples belong to the same cluster (center dist < r_i + r_j + this).'),
    'front_first_band_m': Tune(0.04, 'float',
        help='Depth-band width for front-first ordering. The nearest radial band is cleared first; occlusion, cluster rank and centrality order apples within a band.'),
    'cluster_depth_tol': Tune(0.04, 'float',
        help="DEPTH-SPLIT (a cluster requires the same height; a front/back pair picks the front one first). Two apples form a peel-cluster / upper-neighbor stack ONLY if their radial distance from the base R=hypot(x,y) differs by less than this (m). A front/back pair (same height, |dR| above this) is NOT a cluster -> the normal occ+distance order picks the NEARER (front) apple first and no in-front-of-upper descent choreography fires."),
    'touch_pair_m': Tune(0.010, 'float',
        help="Margin (m) over REAL fruit contact below which two apples count as a touching pair "
             "for the pick order. The centre distance is compared with the two fruits' own radii "
             "along the line joining them (each spheroid at its spawn scale) plus this margin, so "
             "the same number means the same gap at every size and in every direction."),
    'reachability_gate_lower': Tune(True, 'bool',
        help='REACHABILITY PROBE before committing to touching-pair lower-first: when the sort '
             'puts a touching lower knock-victim ahead of its upper neighbour, first PLAN '
             '(non-mutating, collision-aware) a grasp to the lower apple. If no orientation '
             'reaches it (the upper apple blocks even the centre grasp), DEFER lower-first and '
             'fall back to FRONT-FIRST (pick the reachable upper; the lower falls on its tug -> '
             'keep_partial) instead of committing and aborting at a WORSE count. false picks '
             'lower-first on geometry alone.'),
    'cluster_lower_shoulder_grasp': Tune(True, 'bool',
        help='When the upper-neighbor guard would drop to a centre grasp because a CLUSTER member sits above the target, keep the shoulder offset instead (a centre grasp on the widest part rolls out of the pinch during the tug -> detach_failed). The upper cluster apple is the next pick, so brushing it is fine. Non-cluster upper apples still force a centre grasp.'),
    'cluster_gap_thread_roll': Tune(False, 'bool',
        help="VISUAL (learnable) gap-thread roll. When a close upper cluster neighbor is VISIBLE "
             "in the wrist cam at the final approach, roll the OPEN gripper about the approach "
             "axis by a FIXED magnitude (--cluster_gap_thread_roll_deg) so a finger threads the "
             "gap on the neighbor side (the intended 'one finger between the apples' placement), "
             "letting the arm reach the shoulder instead of ramming the neighbor and ducking low. "
             "The SIGN comes from the neighbor's BEARING in the wrist image (image-u = "
             "-tangential), so the decision is a function of a VISIBLE signal (no hidden mm-margin "
             "-> learnable). Applied ONLY on the GRASP leg; cuRobo-plan fallback reverts to roll=0 "
             "(GRASP_UNROLL) if the rolled grasp is infeasible."),
    'cluster_gap_thread_roll_deg': Tune(35.0, 'float',
        help='Fixed roll magnitude (deg) for --cluster_gap_thread_roll. The finger-solid grazes clear at ~37-40deg (IK-feasible, j6 within limit); discrete + visible-bearing sign = learnable.'),
        # 35 deg exceeds both `wrist_excursion_max_rad` (0.5 rad = 28.6 deg) and the
        # server's WRIST_BRANCH_MAX (0.35 rad), which bounds its same-branch replan: with
        # the roll enabled the rolled straight GRASP line is refused as `twist_drift` on j6
        # and its cuRobo fallback as `wrist_excursion`, so a rolled pick does not plan. The
        # roll defaults off; enabling it needs either a higher ceiling for a planned roll
        # or an excursion measured against the roll instead of against zero.
    'dag_pick_order': Tune(True, 'bool',
        help='Delegate pick ordering to the constraint-DAG planner in pick_order.py: two hard '
             'constraints (approach blocking and vertically dominant tug stacks) plus a '
             'visible-first score rank legal picks. On by default: observable-first ordering. Set '
             'false for the tuple-based order. Requires pick_order.py next to this file; '
             'top_down_fallback and cycle_broken decisions are logged for diagnostics.'),
    'cluster_gap_center': Tune(True, 'bool',
        help="Aim the NEAR finger at the inter-apple GAP (not apple_2's body). Gap point on the "
             "target surface toward the neighbour P_gap=C_t+(r_t-m)*d_hat; the near finger sits U "
             "along +opening, so gc=C_t-(U-r_t+m)*d_hat lands it at the gap. d_hat is the VISIBLE "
             "inter-apple bearing (wrist cam) -> learnable. Compliant stems then let the apples "
             "tilt aside as the finger enters the gap on descent."),
    'cluster_gap_center_U': Tune(0.0547, 'float',
        help='Near-finger inner-face offset from the TCP along the finger-opening axis (m). Real open value = 0.0547 (the +-19.7mm mount offset + 35mm stroke).'),
    'gap_center_margin_m': Tune(0.004, 'float',
        help="Safety margin (m) biasing the near finger a hair WIDER (toward the TARGET edge) than the exact tangent point, so any error grazes the target's own edge rather than ramming the neighbour. Better a hair too wide than too narrow."),
    # --- gripper & grip verify ---
    'close_steps': Tune(30, 'int',
        help='env.step() budget for the gripper CLOSE ramp (position interpolation from open toward closed, one step per env frame at the collection control rate). The ramp still stops early once contact reaches --grip_tau_target; this bounds how long it is allowed to keep closing on a miss. Scaled per pick by --close_steps_jitter.'),
    'gripper_binary': Tune(False, 'bool',
        help='Use binary full-close gripper control. Default OFF uses a position ramp until contact tau reaches --grip_tau_target. Dataset actions remain 7D in both modes.'),
    'grip_tau_target': Tune(1.2, 'float',
        help='Position-gripper CLOSE ramp stops when get_gripper_contact_tau >= this(contact). 1.0 = firm but not crushing (binary slam saturates ~1.25).'),
    'grip_both_min_n': Tune(0.5, 'float',
        help='Minimum force required independently on each finger before CLOSE may stop.'),
    'grip_hold_tau_min': Tune(1.2, 'float',
        help='Minimum tau that must remain after the CLOSE settle; weaker grasps are discarded.'),
    'grip_reclamp_steps': Tune(16, 'int',
        help='If settled tau is below --grip_hold_tau_min, progressively close farther for up to this many recorded steps before rejecting the grasp.'),
    'grip_reclamp_stable_steps': Tune(3, 'int',
        help='Consecutive reclamp frames that must satisfy the hold tau and bilateral contact.'),
    'require_verified_grip': Tune(True, 'bool',
        help='Discard an episode if CLOSE never reaches --grip_tau_target with both fingers or the settled grip falls below --grip_hold_tau_min.'),
    'grip_recenters': Tune(2, 'int',
        help='Maximum contact-driven re-centering attempts at CLOSE. Grossly asymmetric finger forces trigger a reopen and re-close compensated by the measured execution bias. 0 disables.'),
    'grip_asym_ratio': Tune(0.12, 'float',
        help='Asymmetry trigger: recenter when min(L,R) < ratio * max(L,R) (and max > 2N).'),
    'grip_open_late': Tune(False, 'bool',
        help='Keep the gripper fully closed during empty-hand transit and open it for the final approach, approximately 10-16 cm from the fruit. Fruit transport keeps the contact aperture.'),
    # --- tug / twist / detach ---
    'max_tug': Tune(0.12, 'float',
        help='Max downward tug depth (m). Detach needs ~0.097 m (break_force/joint_stiffness = 30/310), so 0.12 gives margin + pulls a touch lower.'),
    'tug_stride': Tune(2, 'int',
        help='Execute every Nth waypoint of the TUG pull -> a quicker, more decisive downward jerk to detach (HIGH_PD + stiff gripper still track/hold; check_detach still breaks as soon as the stem releases). 1 = no speedup.'),
    'post_detach_pull_m': Tune(0.035, 'float',
        help='Continue the downward TUG by this Cartesian distance after the stem first detaches. Prevents demos from reversing direction immediately at detach.'),
    'tug_back_deg': Tune(0.0, 'float',
        help='Angle the detach TUG toward the base by this many degrees while retaining its vertical drop. Values up to about 25 degrees remain IK-friendly; planning failure falls back to a vertical tug. 0 selects a vertical tug.'),
    'tug_below_caution': Tune(True, 'bool',
        help='Detect live neighbours below or touching the target and use cautious tug goals: '
             '60/40 mm with at least 32 degrees backward, or 40 mm/38 degrees for very close '
             'neighbours. With an identified neighbour, omit the extra post-detach pull and '
             'monitor its force. The top_down_fallback ordering flag can also trigger caution '
             'independently. The autocollector profile sets false: the shallow pull cannot break a '
             'near-rigid stem. Override with --tune tug_below_caution=false/true.'),
    'tug_side_avoid_always': Tune(False, 'bool',
        help='Apply the tug lateral sidestep whenever a live neighbour sits within 9 cm '
             'horizontally, instead of only inside the caution branch. That branch bundles a '
             'shallower pull, a steeper back angle and this sidestep, and the autocollector '
             'profile turns the whole branch OFF (tug_below_caution) because the shallow pull '
             'cannot break a near-rigid stem -- which switches off the sidestep as a side effect, '
             'though it has nothing to do with detachment. The sidestep moves the descending '
             'gripper away from the fruit beside the target; without it the descent goes straight '
             'down past a touching neighbour.'),
    'mate_guard_records_trip': Tune(False, 'bool',
        help="When the mate guard stops a TUG (a touching neighbour's stem force over its limit), record and count "
             "the simulator step that tripped it (and a detach in that same step) before the leg ends, and enter "
             "no further anchor-lag hold. Off: the leg ends at the guard and that executed step is not recorded."),
    'tug_side_avoid_m': Tune(0.025, 'float',
        help="TUG lateral-avoid (knock reduction for tight pairs). When the caution branch fires, or whenever --tug_side_avoid_always is enabled, and a live neighbor sits within 9cm horizontally of the target, shift the tug goal by this many metres AWAY from that neighbor (horizontal unit vector toward it, subtracted from the goal xy) so the descending gripper body doesn't graze/knock it. Applied to both the angled-back and pure-vertical tug candidates. 0 disables the shift."),
    # --- detach by rotation: the twist of the real teleoperation ---
    'detach_mode': Tune('tug', 'str',
        help="'tug' (default): the down+back pull. 'rotation': from the grasp, the arm still, j6 "
             "turns the fruit about the tool axis by a size drawn from the real twists "
             "(grasp_families.REAL_TWIST_DECILES_DEG, 84 deg median) in a drawn direction, inside "
             "the offer the screen made per candidate (protocol detach_rot_rungs, "
             "DETACH_ROT_RUNGS); the stem lets go by bending (adapter stem model 'rotation'). A "
             "candidate without an offer keeps the tug. Needs the scene's grasp candidates "
             "(GraspCandidates.rotation_offer).",
        choices=('tug', 'rotation')),
    'rot_fallback': Tune('discard', 'str',
        help="detach_mode=rotation: when the turn does not detach, 'discard' aborts the episode (rotation_detach_failed) "
             "so the dataset holds clean rotation picks only; 'tug' pulls from the turned wrist (a hybrid pick).",
        choices=('discard', 'tug')),
    'rot_post_detach_deg': Tune(10.0, 'float',
        help='detach_mode=rotation: how much further the turn goes once the stem has let go (deg); '
             'the leg then stops instead of running to the drawn size, so a freed fruit is not '
             'turned on inside a grasp it can slip out of. Negative: run the whole drawn turn.'),
    'rot_pitch_deg': Tune(0.0, 'float',
        help='detach_mode=rotation: j5 change overlaid on the turn (deg, + pitches the tool down). '
             'In the real twists j5 changes little while the arm compensates: 0 by default.'),
    'rot_speed_deg_s': Tune(43.0, 'float',
        help="detach_mode=rotation: mean j6 speed of the turn (deg/s; the eased leg peaks at "
             "1.5x). The default is the real twists' mean speed."),
    # --- transport like the real operator ---
    'transport_real': Tune(False, 'bool',
        help='After the detach: one FOLD_TURN leg to the real fold (j2 -88 u, j3 +97 u) with j1 '
             'turning to the basket concurrently and j5 already at the deposit value, the basket '
             'approached transport_approach_height_m above the release point with the tool '
             'transport_release_pitch_deg down, and one concurrent return leg. Each leg is checked '
             'against the planner world and the carried fruit against the live fruit; a refused '
             'leg falls back to the SETTLE/ROTATE legs and the three-leg return. OFF: '
             'SETTLE/ROTATE transport and the three-leg return.'),
    'transport_approach_height_m': Tune(0.085, 'float',
        help="transport_real: basket approach height above the release point (m); the default is "
             "the real operator's drop. Without transport_real, basket_approach_height applies."),
    'transport_release_pitch_deg': Tune(28.0, 'float',
        help="transport_real with basket_regular_deposit: tool pitch down at the deposit (deg); "
             "the default is the real operator's. The regular deposit without transport_real uses "
             "20."),
    'transport_speed_scale': Tune(0.7, 'float',
        help="transport_real: velocity scale of the FOLD_TURN and return legs below the section "
             "ceiling; the default brings the j1 peak close to the real operator's."),
    # --- the gripper command of the real operator ---
    'grip_command_closed': Tune(False, 'bool',
        help='CLOSE and hold command the gripper fully shut (joint7/8 = 0, the recorded action = 0 '
             'like the real operator, who squeezes fully and lets the effort cap stop the fingers '
             'on the fruit) instead of latching the contact pose. Needs grip_effort_n, or the '
             '10000 N/m drive crushes the fruit. OFF: the contact-pose latch.'),
    'grip_effort_n': Tune(0.0, 'float',
        help='Effort cap of the gripper drive (N per finger, written to PhysX at the first '
             'episode, with the drive stiffened to reach the cap within 1 mm); 0 = the USD 800 N. '
             '60 N is the contact force the latched grip settles at, so with grip_command_closed '
             'the squeeze is the same and the fingers stop on the fruit.'),
    # --- transport & basket ---
    'retention_geometry_audit': Tune(False, 'bool',
        help='Diagnostic only: after the last executed frame save all initial fruit root poses, '
             'quaternions, USD body-local mesh bounds/scale and basket transform/bounds to '
             'retention_geometry/epNNNN.json. Never changes motion, RNG or success flags.'),
    'basket_regular_deposit': Tune(False, 'bool',
        help='Centred Cartesian basket deposit with a fixed wrist orientation, including the '
             'Cartesian exit; on in autocollector. Disables the j5-only/pile-adaptive descent and '
             'the post-plan j4/j6 pinning for the basket only. The wrist-contact guard aborts '
             'rather than choosing a variable release point. The canonical orientation ignores '
             'reset jitter; the selected quaternion is reused on descent and exit. Speed settings '
             'and RNG are unchanged. Requires basket_visual_pitch=false.'),
    'basket_drop_height': Tune(0.06, 'float',
        help='Height (m) of the release pose used when dropping the apple into the basket. --basket_jitter_m adds uniform UP-only jitter in z on top of this value (never lower), so the descent still lands centred over the basket.'),
    'post_detach_retreat_m': Tune(0.12, 'float',
        help='After detach, retreat at constant height by this distance before folding to the tuck. This clears the canopy and keeps the fold inside the upper apples. 0 folds directly.'),
    'basket_approach_height': Tune(0.12, 'float',
        help='Safe height above the final basket drop pose. Pitch changes happen only at this height, before a vertical descent inside the rim.'),
    'basket_step_rad': Tune(0.035, 'float',
        help='Maximum joint command step near the basket.'),
    'basket_j5_descent': Tune(True, 'bool',
        help="Lower the grasped apple into the basket by pitching ONLY joint5 (single-joint descent; j1..j4,j6 stay frozen at the carry pose, so the gripper is not parallel to the ground) instead of a cuRobo Cartesian vertical. Faster + avoids the j4/j6 wrist reconfiguration. Falls back to the cuRobo descend if the j5-only solve can't reach the depth within the joint5 limit."),
    'basket_visual_pitch': Tune(False, 'bool',
        help='At the safe basket pose, lower pitch progressively until at least part of the basket rim is visible in the ego camera. Disabled by default: the collector keeps the carry posture and performs a guarded vertical drop.'),
    'basket_pitch_start_deg': Tune(20.0, 'float',
        help='First relative basket pitch tested at the safe pose.'),
    'basket_pitch_end_deg': Tune(85.0, 'float',
        help='Largest relative basket pitch tested at the safe pose.'),
    'basket_pitch_step_deg': Tune(10.0, 'float',
        help='Pitch increment used while searching for visible basket rim.'),
    'basket_rim_min_visible': Tune(2, 'int',
        help='Minimum projected rim samples that must be visible before descent/release.'),
    'basket_rim_occlusion_margin': Tune(0.025, 'float',
        help='Depth tolerance (m) for accepting a projected basket-rim sample.'),
    'basket_wrist_force_max_n': Tune(8.0, 'float',
        help='Abort if wrist/palm contact rises this many newtons above its pre-descent carry baseline during basket pitch, descent or retreat.'),
    'basket_wrist_force_consecutive_steps': Tune(3, 'int',
        help='Consecutive over-threshold frames required before declaring a basket collision.'),
    'basket_wrist_force_ignore_steps': Tune(3, 'int',
        help='Ignore this many initial frames of each guarded segment to avoid stale contact-sensor values at a phase boundary.'),
    'basket_pre_release_hold': Tune(8, 'int',
        help='Recorded closed-gripper hold frames at the final basket pose before RELEASE.'),
    'release_steps': Tune(20, 'int',
        help='env.step()s with gripper open over the basket so the apple falls + the bucket detector updates.'),
    'basket_jitter_m': Tune(0.015, 'float',
        help="Per-pick jitter (m) on the basket drop HEIGHT only: z + [0,this] UP (never lower). No lateral xy -> the gripper descends at the basket center and can't catch the rim/frame. Z-only arrival variation. 0 = off."),
    'basket_obstacle': Tune(False, 'bool',
        help='Add a static basket cuboid to the cuRobo world for non-basket legs, suspended during '
             'the basket choreography itself. Fruit obstacles are intentionally omitted; the '
             'basket takes one CUROBO_OBS_N slot, next to the branch boxes when the scene '
             'publishes them.'),
    'skip_basket_last_prob': Tune(0.0, 'float',
        help='Prob that the LAST pick of an episode ends right after detach (+short hold), '
             'skipping carry/basket/release/home: rebalances the share of frames those phases '
             'take. Keep gate counts that pick as successful if detached; home_ok/step_ratio '
             'adapted. Chunk padding at the new episode end is loss-masked, so training is safe.'),
    'skip_basket_hold': Tune(10, 'int',
        help="Recorded still-hold frames appended after detach when the skip-basket draw fires (a clean 'holding, stationary' episode tail)."),
    'bucket_settle': Tune(12, 'int',
        help='env.step()s holding HOME (gripper open) at the episode END before RE-COUNTING bucketed apples. The per-pick in_bucket check fires right after RELEASE while the apple is still falling -> false negatives for early picks; this settles first.'),
    'bucket_success_mode': Tune('ever', 'str',
        help="How to decide whether a picked apple counts as bucketed for KEEP. 'ever' counts an apple as successful once it was detected in the bucket after RELEASE; this keeps good robot demos even if the instantaneous final bucket-volume check later flickers or rejects a resting apple whose center is near the derived bounds. 'final' requires the apple to still be in the bucket after the episode-end settle.",
        choices=('ever', 'final')),
    'show_bucket_cube': Tune(False, 'bool',
        help='Spawn a translucent cyan DEBUG cube (+ orange rim markers) at the bucket containment volume after each reset, so the front cam shows the cube vs the basket walls. DISPLAY-ONLY (purpose=default, no physics collider) -> does not affect the sim. Uses the SAME derived bounds as the containment test, so with --bucket_overflow_m the cube shows exactly what get_apples_in_bucket accepts.'),
    'bucket_overflow_m': Tune(0.0, 'float',
        help="OUTWARD extension (m/side) of the bucket containment AABB: grows x/y outward on both "
             "sides and raises the z top, so the volume 'sfora' past the walls to catch apples "
             "landing on/just outside the rim. Applied INTO the cached derived bounds -> BOTH the "
             "debug cube and get_apples_in_bucket grow together. 0 = exact interior. e.g. 0.02 = "
             "+2cm/side."),
    'neutral_transit': Tune(True, 'bool',
        help='GUARANTEE (rotate the gripper only after the correct apple is centered, as late as '
             'possible). Force the wrist NEUTRAL (level, un-tilted) through every GROSS transit '
             'leg (FRONT_UPPER/PRE_APPROACH/APPROACH_LINE) for a tilted apple, independent of '
             '--defer_tilt_align, so the grasp-frame tilt is ALWAYS applied only at GRASP_ALIGN '
             'once the target fills the wrist cam. The grip roll (cluster/gap-thread) is likewise '
             '0 until the final GRASP leg. false lets --defer_tilt_align alone decide.'),
    # --- motion & retiming ---
    'transit_step_rad': Tune(0.07, 'float',
        help='Coarser max|dq|/step for the CARRYING transit phases (settle/rotate/basket) -> faster motion while holding the apple (kept fairly fine for retention). Grasp/tug keep the finer --max_step_rad.'),
    'return_step_rad': Tune(0.08, 'float',
        help='Maximum joint step for empty-gripper return-to-home legs. The default keeps recorded commands within the arm tracking envelope.'),
    'step_ratio': Tune(2.5, 'float',
        help='Sanity: keep only if max/min per-apple step count <= this (consistent per-apple '
             'durations). Raise to loosen. The default 2.5 tolerates the systematic '
             'first-pick-fast / from-home-vs-from-basket timing skew, which a tighter ratio would '
             'count as a failure.'),
    'max_step_rad': Tune(0.04, 'float',
        help='Planner waypoint spacing upper bound in rad. With arm_matched_motion enabled, the effective cap is additionally limited by hardware_vmax_deg_s / the FPS derived from env.step_dt.'),
    'arm_matched_motion': Tune(True, 'bool',
        help='Clamp generated joint velocity to the Piper tracking limit and resample each motion leg with a minimum-jerk time law. Disable to use unretimed cuRobo waypoint timing.'),
    'hardware_vmax_deg_s': Tune(55.0, 'float',
        help='Trackable Piper joint-velocity limit used by --arm_matched_motion.'),
    'section_motion': Tune(True, 'bool',
        help='Retime each free-space section as one 30 Hz velocity-continuous, acceleration-bounded spline with non-zero velocities at leg junctions. Disable for per-leg rest-to-rest minimum-jerk timing.'),
    'section_amax_rad_s2': Tune(4.0, 'float',
        help='Joint-space (L-inf) acceleration bound for section retiming. 4.0 = 0->55deg/s in ~0.24s (7 ticks), teleop-like ramps.'),
    'section_corner_ticks': Tune(2.0, 'float',
        help='Corner-speed budget: the velocity jump 2*v*sin(theta/2) at a polyline corner must fit in this many accel ticks (amax*ticks*dt). Bounds discrete jerk at leg junctions; a genuine reversal still decays to a crawl.'),
    'section_corner_blend_rad': Tune(0.0, 'float',
        help='Round polyline corners inside a retimed section by at most this joint-space '
             'deviation (rad) before timing it. The retimer passes exactly through every vertex, '
             'so a leg junction has to obey the one-tick corner budget above, and the arm crosses '
             'junctions at a fraction of its mid-leg speed. Spreading the same turn over a short '
             'Bezier lets the identical acceleration bound carry speed through the join instead of '
             'stuttering at it. Near-reversals (cos <= -0.7) are never rounded. 0 = exact planned '
             'geometry, timing unchanged.'),
    'perturb_recover_prob': Tune(0.0, 'float',
        help='Mid-transit perturb-and-recover corrective labels: per flushed free-space section, '
             'probability of cutting an eligible fruit-approach leg and recording a ramp to a '
             'nearby offset pose (j1-j3 plus half j5; j4/j6 untouched), an optional retrace, and '
             'the nominal approach tail. Basket, settle and return legs are ineligible. The '
             'default 0.0, also set by the autocollector profile, disables perturbations.'),
    'perturb_mag_min_rad': Tune(0.05, 'float',
        help='Min L-inf joint offset (rad) of the recorded perturbation (~3 deg).'),
    'perturb_mag_max_rad': Tune(0.10, 'float',
        help='Max L-inf joint offset (rad) of the recorded perturbation (~6 deg). Drawn uniform per event; j5 carries half the drawn magnitude, j4/j6 none.'),
    'perturb_retrace': Tune(False, 'bool',
        help="After any eligible fruit-approach perturbation, return along the recorded ramp before resuming the nominal tail. Without it the retimer joins the displaced pose straight to the cut waypoint -- an unchecked joint-space interpolation, since the planner carries no fruit obstacles. The reverse of the path just travelled is clear by construction. Off keeps the resume-from-offset variant."),
    'perturb_ramp_steps': Tune(10, 'int',
        help='Requested waypoint count for the recorded ramp into (and, with perturb_retrace, back out of) the perturbed pose. Section retiming enforces the 30 Hz hardware velocity/acceleration caps, so the recorded action and video remain continuous.'),
    'pacing_jitter': Tune(0.0, 'float',
        help='Per-section tempo variety: multiply the section velocity ceiling by uniform[1-x, '
             '1+x], drawn once per flushed section. Breaks metronome pacing (scripted motion '
             'varies less than teleoperation). Values > 0 can raise the ceiling above '
             'hardware_vmax_deg_s by the same fraction. 0 = off.'),
    'grip_tau_jitter': Tune(0.0, 'float',
        help='Per-pick closure-depth variety: draw the CLOSE tau target as grip_tau_target * '
             'uniform[1-x, 1+x], CLAMPED to [grip_hold_tau_min+0.02, 0.98*TAU_SAT=1.225]. The '
             'clamp makes the target always physically reachable (tau saturates at 1.25: an '
             'unclamped upward draw is never reached and the close times out). Real variety needs '
             'grip_hold_tau_min lowered (e.g. 0.4) -- at hold_min 1.2 the band collapses to [1.22, '
             '1.225]. 0 = off.'),
    'close_steps_jitter': Tune(0.0, 'float',
        help="Per-pick closure-ramp variety: scale close_steps by uniform[1-x, 1+x] (min 8 frames). Varies the CLOSE ramp rate and the recorded post-contact hold length without touching tau thresholds. 0 = off."),
    'grip_open_jitter': Tune(0.0, 'float',
        help='Per-pick open-aperture variety: scale the recorded OPEN finger pose by uniform[1-x, '
             '1]. Varies reopen amplitude, which teleoperation varies more than the scripted '
             'motion. Keep <= 0.10 so full open still clears the largest apple. 0 = off.'),
    'smooth_arm_actions': Tune(True, 'bool',
        help='De-notch the recorded ARM action label with a symmetric 3-tap moving average (x2, '
             'gripper untouched, endpoints fixed). Removes the isolated jerk spikes from '
             'anchor-lag holds (action delta==0 mid-cruise) and planned-leg-boundary velocity '
             'discontinuities, both of which the PD-tracked arm never physically made. Convex: it '
             'cannot exceed the vmax cap. false records the raw notched command.'),
    'smooth_arm_passes': Tune(2, 'int',
        help='Number of 3-tap smoothing passes for --smooth_arm_actions.'),
    'arm_damping_override': Tune(None, 'float',
        help='Explicit arm joint1-6 damping override. None preserves the selected environment '
             'profile (80 with match_eval_dynamics=true, 120 otherwise). An explicit value takes '
             'precedence even when matching evaluation and is reported at startup; use 140 for the '
             'real-Piper dynamics profile, or 45 for a softer arm. Effective PhysX gains and '
             'differences from default evaluation are logged and saved in collection_config.json.'),
    'match_eval_dynamics': Tune(True, 'bool',
        help='Preserve the environment/evaluation gravity and arm PD tuning (stiffness 400, damping 80). Disabling selects gravity-off HIGH_PD (400/120). Explicit arm_damping_override takes precedence and any mismatch is reported; matching refers to the same task with default evaluation tuning.'),
    'end_settle': Tune(8, 'int',
        help='env.step()s holding the final waypoint so the PD converges.'),
    'contact_sync_steps': Tune(40, 'int',
        help='Max recorded hold steps before closing the gripper. The arm command stays at the last planned grasp waypoint while the real PD-tracked arm catches up, so contact phases stay accurate without recording next-state actions.'),
    'contact_sync_tol': Tune(0.015, 'float',
        help='Per-joint rad tolerance for --contact_sync_steps. Set <=0 to disable the pre-close tracking wait.'),
    'anchor_lag_cap': Tune(0.3, 'float',
        help='Max allowed per-joint lag (rad) between the last commanded waypoint and the real PD-tracked arm before advancing to the next waypoint. When exceeded, the collector records hold frames at the same command, preserving command actions while preventing unbounded q_cmd drift.'),
    'spawn_min_skin_gap_m': Tune(0.002, 'float',
        help='Minimum gap between the skins of two apples at spawn, in metres. The default 0.002 '
             'is the repo\'s own and exists to prevent PENETRATION in PhysX, not to let a finger '
             'through: 2 mm already lets apples spawn almost touching. This is not the lever for '
             'more tight clusters in the dataset (see --tune cluster_gap_thread_roll=True): '
             'lowering it here does little, and below zero it penetrates.'),
    'anchor_lag_hold_steps': Tune(30, 'int',
        help='Max hold frames inserted per waypoint by --anchor_lag_cap. Prevents a stuck PD/IK edge case from hanging collection forever; diagnostics show when it saturates.'),
    # --- home / start / idle variety ---
    'home_return_settle': Tune(10, 'int',
        help='Extra recorded hold steps near q_step0 after each per-apple HOME_RETURN. Prevents the next apple from starting while the arm is still settling.'),
    'home_intermediate_settle_steps': Tune(0, 'int',
        help='Extra recorded hold frames after the intermediate return is flushed and before the '
             'first ego HOME_VOTE. Requires the home ego vote (dag_pick_order, camera_driven_selection '
             'and visible_first_selection). The two 2-frame HOME_VOTE holds remain: 10 adds up to '
             '14 frames at 30 Hz. Holds the current action anchor without resampling home or '
             'pacing. First pick, retarget resumes and final return are unchanged. Non-negative '
             'integer; 0 = off.'),
    'home_guard_tol': Tune(0.1, 'float',
        help='If the arm is farther than this from q_step0 before the next pick, run an extra open-gripper home guard. The final keep gate still uses --home_tol.'),
    'home_tol': Tune(0.15, 'float',
        help="Maximum per-joint |q - q_step0| for the end-in-home condition. The default accommodates the arm's steady-state PD offset."),
    'start_jitter_rad': Tune(0.15, 'float',
        help='Per-joint uniform jitter (rad) added to q_step0 during the unrecorded settle. HOME_RETURN targets the same jittered neighborhood, so the end-in-home keep gate is unaffected. 0 disables jitter.'),
    'start_jitter_min_rad': Tune(0.05, 'float',
        help='Minimum max-joint offset for --start_jitter_rad. This avoids recording the exact reset/home pose, which can put EE RPY near a singular representation.'),
    'home_target_jitter_rad': Tune(0.07, 'float',
        help='Per-return random target band around q_step0. The collector accepts home approximately via --home_tol, but avoids commanding/holding the exact same home pose where EE RPY can be ill-conditioned.'),
    'home_level_wrist': Tune(True, 'bool',
        help='Project home and return targets onto the level-wrist manifold (j4=j6=0, j2+j3+j5=LEVEL_J235_SUM). Disabling allows jitter on all joints.'),
    'home_wrist_pitch_deg': Tune(0.0, 'float',
        help='--home_level_wrist: pitch the tool UP by this many degrees at the episode start and '
             'at every return target (the level manifold shifted). With a level tool every pick '
             'starts with the tool below a fruit hanging above it, in the ego blind zone, and the '
             'fruit enters the picture only after some travel; pitching up brings it into the '
             'first frames. 0 = level.'),
    'start_recovery_prob': Tune(0.25, 'float',
        help='For scenes with at most --start_recovery_max_apples, probability of starting the recorded episode from a free pose in the apple spawn volume and first returning home.'),
    'start_recovery_max_apples': Tune(3, 'int',
        help='Apply start-recovery only to scenes with this many red apples or fewer.'),
    'start_recovery_min_apple_distance': Tune(0.16, 'float',
        help='Prefer recovery start poses at least this far from every apple.'),
    'start_recovery_samples': Tune(32, 'int',
        help='Number of free spawn-volume points sampled before choosing a recovery start.'),
    'start_recovery_interrupt_on_apple': Tune(True, 'bool',
        help='While recording the recovery toward home, interrupt it and pick a stable wrist-visible apple immediately instead of always reaching home first.'),
    'final_idle_prob': Tune(0.35, 'float',
        help='Probability that a complete, non-truncated harvest with valid per-pick timing and the arm back at HOME records an extra stationary tail.'),
    'final_idle_seconds': Tune(2.5, 'float',
        help='Duration of the optional final stationary HOME tail.'),
    'approach_standoff_jitter': Tune(0.006, 'float',
        help='Per-apple radial jitter (m) on the pre-grasp standoff. Small default makes approaches less planner-identical while keeping the wrist just outside the apple.'),
    'approach_pitch_jitter': Tune(0.0, 'float',
        help='Per-apple jitter (deg) around --grasp_axis_tilt_deg. Default 0 keeps the apple approach exactly parallel to the ground.'),
    'pregrasp_miscenter_m': Tune(0.0, 'float',
        help='RECOVERY demos (generalization): lateral offset (m), PERPENDICULAR to the approach axis, applied to the PREGRASP/align pose ONLY (grasp center stays true). The apple lands off-centre in the wrist cam at pregrasp and the final grasp leg must RE-CENTER -> teaches recovery + forces the policy to use the camera. 0 = off; try 0.02. Random direction per pick, magnitude 50-100%% of this.'),
    'pregrasp_miscenter_frac': Tune(0.7, 'float',
        help='Fraction of picks that get --pregrasp_miscenter_m (rest are clean) -> mixes corrective + clean demos. Default 0.7.'),
    # --- wrist visibility & retarget ---
    'wrist_retarget_camera': Tune('ego', 'str',
        help="Camera used for in-flight retargeting. Use 'ego' for camera_ego."),
    'ego_visibility_source': Tune('instance_id', 'str',
        help='Visibility source for wrist retarget/audit/keep. instance_id uses render-aligned camera instance-id segmentation to identify Apple_1/2/... directly; rgb_nearest uses the actual RGB apple blob and assigns it to the active apple nearest the TCP; projection uses camera pose + intrinsics.',
        choices=('instance_id', 'rgb_nearest', 'projection')),
    'ego_rgb_min_area_px': Tune(220, 'int',
        help='Minimum connected red/yellow blob area in wrist RGB for rgb_nearest visibility.'),
    'ego_instance_min_area_px': Tune(30, 'int',
        help='Minimum instance-id segmentation pixel area for an apple to count as visible in wrist.'),
    'order_mate_thread_check': Tune(False, 'bool',
        help="Gate the pick-order cluster-mate relax on a REAL finger thread. The relax drops an "
             "approach edge when the mate's body clears the centre ray, which is a "
             "zero-width-gripper test; with this on, the open two-finger solid is asked instead, "
             "rolled and laterally shifted the way the collector rescues a blocked corridor, and "
             "the edge stands when no thread exists. Cheap: about a millisecond per re-sort."),
    'order_radial_tol_m': Tune(-1.0, 'float',
        help='Radial frontier for pick ordering (metres). Among the candidates the constraint DAG '
             'already allows, keep only those within this distance of the SHALLOWEST one and let '
             'the existing ego-faithful score choose inside that shell. The arm approaches '
             'radially and the planner carries no fruit obstacles, so reaching past a shallower '
             'apple is checked by nothing downstream -- depth order among legal candidates is a '
             'safety property. 0 is strict shallowest-first; negative (default) disables the '
             'frontier and keeps the score-only choice; a frontier wider than the depth spread of '
             'the apples behaves like score-only.'),
    'order_front_metric': Tune('radial', 'str',
        help="Which member of a vertically stacked pair counts as 'in front' and is picked "
             "first: 'radial' = horizontal distance from the robot base, along the direction "
             "the arm travels, so a lower-but-deeper apple is reached THROUGH the shallower one "
             "above it; 'camera' = distance to the fixed home viewpoint, which reads a "
             "lower-but-deeper apple as nearer merely because it is closer in height."),
    'retarget_backoff_m': Tune(0.0, 'float',
        help="Retrace this far back along the leg being abandoned before re-aiming at a newly "
             "retargeted apple (metres, measured as TCP distance along the retraced path). A "
             "retarget executed in place drags the gripper sideways through the canopy at depth "
             "and nothing checks that transit: the planner carries no fruit obstacles and the "
             "swept-corridor margin runs on the GRASP leg only. A fresh line out is no safer -- "
             "it is still unchecked, and it can sweep across the very apple being abandoned. The "
             "one path known to be clear is the one just travelled, so the commanded waypoints of "
             "the leg are replayed BACKWARDS toward where the approach began. 0 retargets "
             "in place."),
    'retarget_min_mate_gap_m': Tune(0.025, 'float',
        help="Refuse a wrist retarget to an apple whose skin sits closer than this to the one "
             "currently being approached (metres). Swapping targets mid-grasp between apples in "
             "contact releases the first while the gripper is already inside the group, and it "
             "gets knocked off; direction does not matter, so this supersedes the vertical-only "
             "upper-neighbour rule for touching mates. 0 disables the proximity veto."),
    'wrist_retarget_score_min': Tune(0.003, 'float',
        help='Minimum normalized bbox prominence for an apple to count as visible in the wrist camera.'),
    'wrist_retarget_margin': Tune(1.1, 'float',
        help='Retarget to a non-current apple only if it is this much more prominent than the current target, or if the current target is not visible.'),
    'wrist_retarget_max_per_pick': Tune(4, 'int',
        help='Maximum chained wrist retargets before aborting the episode to avoid oscillation.'),
    'wrist_retarget_stable_frames': Tune(2, 'int',
        help='Require the same non-current wrist-dominant apple for this many consecutive frames before interrupting the current plan.'),
    'ego_keep_min_visible_frames': Tune(3, 'int',
        help='Minimum pre-close frames where the target is visible in the wrist camera.'),
    'ego_keep_min_good_frames': Tune(2, 'int',
        help='Minimum pre-close frames where the target is dominant or nearly dominant in the wrist camera.'),
    'ego_keep_near_dominant': Tune(0.75, 'float',
        help='Target counts as good if its ego score is at least this fraction of the dominant score.'),
    'ego_keep_max_center_err': Tune(0.38, 'float',
        help='Require the target bbox centre to get within this normalized image-centre distance before CLOSE.'),
    'ego_audit_images': Tune(False, 'bool',
        help='When --ego_audit is enabled, save occasional ego RGB overlays with target/dominant bboxes.'),
    'ego_audit_stride': Tune(8, 'int',
        help='Save one ego audit overlay image every N audited frames.'),
    'retarget_gross': Tune(False, 'bool',
        help='Allow wrist retargeting during gross and entry legs. Default OFF preserves deterministic front/geometry ordering until the approach and servo legs.'),
    # --- camera realism ---
    'camera_realism': Tune(True, 'bool',
        help="Per-EPISODE camera-realism domain randomization (raw base + occasional tuned). Most "
             "episodes keep the raw sim frames; a --camera_realism_prob fraction are 'tuned' to "
             "match the REAL dataset cameras (per-camera exposure bias + front blur). false -> all "
             "raw."),
    'camera_realism_prob': Tune(0.25, 'float',
        help='Fraction of episodes that get the tuned look (0=all raw, 1=all tuned). Per-episode decision -> a whole episode is raw OR tuned, no per-frame flicker.'),
    'ego_expo_bias': Tune(0.68, 'float',
        help='Tuned-episode exposure gain for the EGO/wrist cam: the default 0.68 darkens it '
             'toward the real ego camera. One value for every scene (no per-scene overlay); '
             'explicit --tune wins.'),
    'front_expo_bias': Tune(1.5, 'float',
        help='Tuned-episode exposure gain for the FRONT cam: the default 1.50 brightens it toward '
             'the real front camera. One value for every scene (no per-scene overlay); explicit '
             '--tune wins.'),
    'ego_blur_sigma': Tune(0.0, 'float',
        help='Tuned-episode Gaussian blur sigma for the EGO cam. 0 = none: the sim ego frame is '
             'already as sharp as the real ego camera.'),
    'front_blur_sigma': Tune(0.58, 'float',
        help='Tuned-episode Gaussian blur sigma for the FRONT cam. The sim front frame is sharper '
             'than the real front camera; the default 0.58 brings it to the real sharpness.'),
    'camera_expo_jit': Tune(0.2, 'float',
        help='Per-episode +/- fraction jittered onto the per-camera exposure bias in tuned '
             'episodes: one shared draw in [1-x, 1+x] for both cameras, times a per-camera draw in '
             '[1-x/4, 1+x/4]. One value for every scene (no per-scene overlay); explicit --tune '
             'wins.'),
    'ego_auto_expose': Tune(False, 'bool',
        help="Software auto-exposure for the EGO/wrist camera ONLY. Isaac's camera renderer has no auto-exposure, so the wrist cam renders dark relative to the front cam under the same scene lighting; the REAL RealSense auto-exposes. Per-frame DETERMINISTIC (no RNG) scalar gain = clip(--ego_ae_target / max(1, mean brightness), --ego_ae_min_gain, --ego_ae_max_gain), computed on a 4x-downsampled view (cheap) and applied to the full-res ego frame BEFORE --camera_realism's per-episode exposure/blur tuning. Default OFF (zero behavior change); orthogonal to --camera_realism (that is a per-EPISODE fixed bias + occasional blur, this is a per-FRAME brightness-tracking loop applied every frame regardless of --camera_realism)."),
    'ego_ae_target': Tune(105.0, 'float',
        help="--ego_auto_expose: target mean brightness (0-255) the ego frame is pushed toward. "
             "The default sits in the real dataset's stable ego gray range."),
    'ego_ae_max_gain': Tune(2.2, 'float',
        help='--ego_auto_expose: upper clip on the per-frame gain (prevents blow-out on a near-black frame, e.g. a dark corner or transient occlusion).'),
    'ego_ae_min_gain': Tune(1.0, 'float',
        help='--ego_auto_expose: lower clip on the per-frame gain (never DARKENS a frame that is already brighter than target; this feature only compensates for the missing real-camera auto-exposure, which brightens dim scenes).'),
    'ego_ae_match_front': Tune(True, 'bool',
        help="With --ego_auto_expose, track the front frame's mean brightness (+5 percent, EMA 0.05, floored at half --ego_ae_target) instead of using a fixed target. Disable for a fixed target."),
    # --- planner ---
    'curobo_ori_tol': Tune(0.02, 'float',
        help='cuRobo orientation tolerance in radians for grasp planning.'),
    # --- apple-tilt scenario ---
    'apple_tilt_max_deg': Tune(0.0, 'float',
        help="If >0, tilt each apple's stem axis away from vertical by a random magnitude in [0,this] toward a random azimuth (roll+pitch). The grasp reads root_quat_w and aligns perpendicular to the tilted stem. Also raises STEM_CONFIG.rot_stiffness so the tilt holds against gravity."),
    'apple_tilt_prob': Tune(0.2, 'float',
        help='Fraction of apples that spawn tilted when --apple_tilt_max_deg>0 (the rest stay '
             'upright). Tilted apples are meant to be a SMALL fraction; 1.0 tilts all, a stress '
             'test of the grasp.'),
    'apple_tilt_rot_stiffness': Tune(30.0, 'float',
        help='D6 rotational drive stiffness used when --apple_tilt_max_deg>0 (holds the tilted rest orientation; default 1.0 sags ~3deg under gravity).'),
    'apple_tilt_align_grip': Tune(True, 'bool',
        help="With --apple_tilt_max_deg>0: tilt the whole grasp frame from vertical onto the "
             "leaning apple's stem axis, so the gripper pitches into the lean and the fingers "
             "straddle the tilted equator. false grips level."),
    'apple_tilt_axis_margin_deg': Tune(4.0, 'float',
        help='Extra approach-axis-tilt gate tolerance when grip-align is on. The leaned grasp frame adds a few degrees of legitimate IK residual on the approach axis; without this, good aligned tilted picks are discarded.'),
    'defer_tilt_align': Tune(True, 'bool',
        help='For tilted apples, keep the wrist level through APPROACH_LINE/PREGRASP/ACQUIRE and rotate onto the grasp frame at GRASP_ALIGN. Disabling uses the tilted frame throughout transit.'),
    'grasp_align_min_deg': Tune(3.0, 'float',
        help='Skip GRASP_ALIGN when the stem-tilt rotation (_tilt_q angle) is below this; the near-level grasp orientation is absorbed by the GRASP leg (upright apples: zero added frames).'),
    # --- miss-recovery scenario ---
    'miss_recovery_prob': Tune(0.0, 'float',
        help="Prob that an episode STARTS at a 'missed grasp' pose beside/above/below the first target (transit UNRECORDED); the recorded episode then begins with the scripted correction: back-out along the radial (phase 12 RECOVER) + normal re-centering approach. Teaches recovery without ever recording the mistake (RaC/IntervenGen-style)."),
    'miss_recovery_offset_min': Tune(0.045, 'float',
        help="Min lateral/vertical miss distance from the apple SURFACE (m); the miss pose sits at "
             "radius+this..radius+max from the target center, in the plane orthogonal to the "
             "approach radial. Must clear the CLOSED-GRIPPER body (~2.5cm half-width) plus "
             "~1.5-2cm of air, so the 'miss' pose does not visually/physically intersect the "
             "fingers."),
    'miss_recovery_offset_max': Tune(0.07, 'float',
        help='Max lateral/vertical miss distance from the apple SURFACE (m); same gripper-body '
             'clearance rationale as --miss_recovery_offset_min.'),
    'miss_grip_frac': Tune(0.45, 'float',
        help="MISS pose gripper opening as a fraction of full open (partly closed, so the neighboring apple is visible past the fingers); applied to setup/slide/backout."),
    'miss_recovery_back_m': Tune(0.015, 'float',
        help="MISS pose sits this much radially BEHIND the apple's depth."),
    'miss_dir': Tune('any', 'str',
        help='DEBUG: force the miss-offset direction (default any=random).',
        choices=('any', 'up', 'down', 'left', 'right')),
    'miss_recovery_backout_m': Tune(0.07, 'float',
        help="Recorded back-out distance along the approach radial before the normal re-centering approach ('reverse out of the parking spot')."),
    # --- dataset & keep policy ---
    'save_incomplete': Tune(False, 'bool',
        help='Debug: keep an episode even if it fails the strict criterion. Default OFF -> keep ONLY episodes with ALL apples bucketed + robot back in home + similar per-apple step durations.'),
    'keep_partial_fallen': Tune(False, 'bool',
        help='CLEAN-PARTIAL keep: also keep an episode whose ONLY shortfall is apples that FELL on their own -- detached without our pick when the apple in front of them was tugged off (physics; the behind apple was resting against it). Every apple WE closed on must still be bucketed and the robot must end home; a genuine grasp/tug FAILURE (abort_reason) is still discarded. Turns a 2/3 or 4/5 that the front-first veto harvested cleanly into a KEPT partial demo instead of trashing the good picks. Default OFF (strict all-bucketed); enable for a re-collection that tolerates lost-behind apples.'),
    'keep_partial_min_apples': Tune(1, 'int',
        help='Minimum bucketed apples for --keep_partial_fallen to keep an episode.'),
    'record_phase': Tune(False, 'bool',
        help='Record a per-frame `phase` dataset feature (1=approach 2=acquire 3=grasp 4=close '
             '6=TUG/DETACH 8=settle/rotate/retreat 9=basket 10=release 11=home 12=recover). Filter '
             'phase==6 in training to occlude/black-out the wrist cam at the detach moment '
             '(simulate leaf occlusion). Opt-in; default off.'),
    'record_next_state_action': Tune(False, 'bool',
        help='Record sim8_post (PD next-state) as the action and keep the full ramp. Default OFF '
             'records the planned waypoint command and skips the lead.'),
    'continuous_action_anchor': Tune(True, 'bool',
        help='Anchor each planned segment at the last commanded waypoint so recorded actions remain continuous under PD lag. Disabling anchors each segment at read_arm().'),
    'include_ee_pose': Tune(False, 'bool',
        help='Record observation.state as 14D joints+tau+EE pose. Default OFF records 8D joints+tau, matching the joint SmolVLA datasets/checkpoints.'),
    # --- debug & visualization ---
    'bbox': Tune(False, 'bool',
        help="ALSO draw the boxes inline on the FRONT-camera RGB in this dataset (the 'augmented' view). If you don't need the inline boxes, leave this OFF and use --bbox_meta only."),
    'bbox_color': Tune([0, 255, 255], 'int3',
        help='Inline box RGB colour (default cyan; apples are red so avoid red).'),
    # Front apple boxes come directly from instance-id segmentation; geometric
    # projection and projection-specific recentering are not configurable.
    'gripper_bbox_meta': Tune(False, 'bool',
        help='Save per-frame gripper bboxes as dataset feature `gripper_bbox` (N,5), rows ordered by --gripper_bbox_cameras. Uses camera instance-id segmentation, not geometric projection.'),
    'gripper_bbox_cameras': Tune('ego,front', 'str',
        help='Comma-separated camera rows to store in gripper_bbox.'),
    'gripper_bbox_links': Tune('link6,link7,link8', 'str',
        help='Comma-separated robot link-name substrings considered part of the wrist/gripper bbox.'),
    'gripper_bbox_min_area_px': Tune(30, 'int',
        help='Minimum segmentation pixel area for a gripper bbox to count as visible.'),
    'ghost_goal': Tune(False, 'bool',
        help="Debug visual: draw a translucent cyan gripper marker at cuRobo's goal TCP pose (display-only, no physics). Shows what the planner is aiming at."),
    'figure_light': Tune(False, 'bool',
        help='Figure runs only: after each reset, override the randomized lighting with a bright ambient dome + a key light from BEHIND the robot (the external-camera side), so renders are brighter and the subject is front-lit instead of silhouetted by the default front-lit DR.'),
}


# --human_motion pacing overlay. apply() uses it only for keys that neither --tune
# nor the profile set: --tune > profile > overlay > TUNING default. The contact-sync budget covers the tracking lag near
# joint limits.
HUMAN_MOTION_OVERLAY: dict[str, object] = {
    "contact_sync_steps": 26,
    "final_approach_speed_scale": 0.65,
    "bucket_settle": 6,
    "hardware_vmax_deg_s": 78.0,
    "basket_pre_release_hold": 4,
}

_PROBABILITIES = {
    name for name in TUNING
    if name.endswith("_prob")
} | {"pregrasp_miscenter_frac", "miss_grip_frac"}
_MINUS_ONE_PROBABILITY_SENTINELS = {"special_config_prob", "lighting_b_prob"}
_POSITIVE = {
    "env_control_hz", "env_decimation", "sim_dt", "keep_partial_min_apples",
    "ego_rgb_min_area_px", "ego_instance_min_area_px", "ego_audit_stride",
    "gripper_bbox_min_area_px",
    "single_arc_slow_mm_s", "single_arc_cruise_mm_s",
}
_NONNEGATIVE_TIMES = {"final_idle_seconds"}
_NONNEGATIVE_DISTANCES = {"single_arc_decel_mm", "single_arc_slow_from_mm"}


def _validate_domain(name: str, value: object) -> object:
    """Validate generic, unambiguous domains without constraining signed knobs."""
    spec = TUNING[name]
    if value is None:
        return value
    if spec.kind == "float" and not math.isfinite(float(value)):
        raise ValueError(f"{name}: value must be finite, got {value!r}")
    if spec.kind == "int" and int(value) < 0:
        raise ValueError(f"{name}: count must be non-negative, got {value}")
    if name in _POSITIVE and float(value) <= 0:
        raise ValueError(f"{name}: value must be positive, got {value}")
    if name in _NONNEGATIVE_TIMES and float(value) < 0:
        raise ValueError(f"{name}: time must be non-negative, got {value}")
    if name in _NONNEGATIVE_DISTANCES and float(value) < 0:
        raise ValueError(f"{name}: distance must be non-negative, got {value}")
    if name == "arm_damping_override" and float(value) < 0:
        raise ValueError(f"{name}: damping must be non-negative, got {value}")
    if name == "single_arc_arrival_joint_scale" and not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name}: fraction of the arm ceiling must be in [0, 1], got {value}")
    if name == "single_arc_monotonic_seen_slack_pct" and not 0.0 <= float(value) <= 100.0:
        raise ValueError(f"{name}: percentage-point budget must be in [0, 100], got {value}")
    if name in _PROBABILITIES:
        numeric = float(value)
        if name in _MINUS_ONE_PROBABILITY_SENTINELS and numeric == -1.0:
            return value
        if not 0.0 <= numeric <= 1.0:
            raise ValueError(
                f"{name}: probability must be in [0, 1], got {value}"
            )
    return value


def _validate_string(name: str, value: str) -> None:
    if name == "single_arc_speed_profile":
        from single_arc import parse_speed_profile
        parse_speed_profile(value)


_ENGINE = TuningEngine(TUNING, _validate_domain,
    source="scripts/collect/collect_tuning.py", width=38, none_kinds=("float",),
    string_validator=_validate_string, unescape_percent=True)
parse_value = _ENGINE.parse_value

# Names that are not tunes but that --tune recognises, each with what to use instead: naming
# one is an error that says so.
REMOVED_TUNES = dict.fromkeys(
    ('twist_detach', 'twist_deg', 'twist_only_tilted', 'twist_follow_lean', 'twist_fallback'),
    'the twist-and-pull detach is gone: the detach by rotation is --tune detach_mode=rotation')


def _refuse_removed(tune_pairs) -> None:
    for pair in tune_pairs:
        name = str(pair).split('=', 1)[0].strip()
        if name in REMOVED_TUNES:
            raise ValueError(f"{name}: {REMOVED_TUNES[name]}")


def parse_tune_pairs(tune_pairs):
    """The --tune parser of the table; a name in REMOVED_TUNES is refused with its replacement."""
    _refuse_removed(tune_pairs)
    return _ENGINE.parse_pairs(tune_pairs)


def apply(args, tune_pairs: list[str], *, human_motion: bool) -> dict[str, object]:
    """Populate `args` with every TUNING attribute.

    Precedence per name: explicit --tune > collection profile > human_motion overlay > the
    TUNING default. The scene does not change any value. Returns the non-default assignments actually applied
    ({} when everything is stock).
    Raises ValueError on a malformed/unknown --tune token.
    """
    _refuse_removed(tune_pairs)
    overlay = dict(HUMAN_MOTION_OVERLAY) if human_motion else {}
    from collect_profiles import tuning_for

    overlay.update(tuning_for(getattr(args, "profile", None)))
    applied = _ENGINE.apply(args, tune_pairs, overlay=overlay)
    if args.basket_regular_deposit and args.basket_visual_pitch:
        raise ValueError('basket_regular_deposit requires basket_visual_pitch=false to keep the deposit orientation fixed')
    if args.approach_single_arc and args.single_arc_tip_cap:
        if args.single_arc_slow_mm_s > args.single_arc_cruise_mm_s:
            raise ValueError("single_arc_slow_mm_s must be <= single_arc_cruise_mm_s")
    return applied


format_table = _ENGINE.format_table
