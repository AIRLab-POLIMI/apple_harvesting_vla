"""Central tuning table for scripts/eval_policy.py (Isaac-free).

The evaluator reads these values through its argument namespace. Parameters
that vary routinely remain CLI flags; fixed QP/RTC, reset, dynamics and EE-IK
parameters live here to keep the command surface compact and reproducible.

Overriding one for a run does not need a code edit:

    --tune NAME=VALUE            (repeatable)
    --tune list                  print name, default, current help and exit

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
    kind: str                    # int | float | bool | str
    help: str = ""
    choices: tuple | None = None


TUNING: dict[str, Tune] = {
    # --- video recording (the --video_dir flag switches recording on) ---
    'video_camera': Tune('perspective', 'str',
        help="Camera label used for video recording.",
        choices=('perspective', 'basket_topdown')),
    'video_fps': Tune(30, 'int',
        help="Playback fps of the per-episode mp4."),
    'video_width': Tune(640, 'int',
        help="Perspective camera render width (px). Default 640."),
    'video_height': Tune(480, 'int',
        help="Perspective camera render height (px). Default 480."),
    # --- moving-target evaluation ---
    'apple_velocity_x': Tune(0.0, 'float',
        help="Constant linear vel along world X (m/s) applied to moving_apple_name each step. 0 = no movement."),
    'apple_velocity_y': Tune(0.0, 'float',
        help="Constant linear vel along world Y (m/s)."),
    'apple_velocity_z': Tune(0.0, 'float',
        help="Constant linear vel along world Z (m/s)."),
    'moving_apple_name': Tune('all', 'str',
        help="Name of the apple to drift (e.g. 'apple_1'), or 'all' to drift every attached apple with the same velocity. Default: 'all'."),
    'apple_velocity_reapply': Tune(False, 'bool',
        help="Re-apply the velocity each step (counters physics damping/drag). Forced on automatically whenever a velocity is non-zero (drift via anchor needs it)."),
    # --- QP-RTC real-time chunking (enable with --inference_mode) ---
    'sync_pause_ticks': Tune(0, 'int',
        help="Synchronous-policy inference pause (raw policy path only): at each chunk boundary (action queue empty), HOLD the last action for this many env steps before re-inferring the next chunk. The world keeps moving during the hold (the moving apple drifts), modelling the inference latency a truly synchronous policy pays. 0 = off (default)."),
    'sync_pause_file': Tune('', 'str',
        help="Like sync_pause_ticks, but the pause at each chunk boundary is drawn from an "
             "empirical distribution (JSON with 'tick' and 'counts', e.g. the delay measured on the "
             "real robot), with a generator reseeded at every episode from --seed, scene and "
             "repeat: two identical runs draw the same sequence. Empty = off (default). "
             "Alternative to sync_pause_ticks."),
    'sync_pause_obs': Tune('after', 'str',
        help="Which observation the synchronous policy with the pause infers on. 'after' "
             "(default): holds the last action for the pause, then infers on the fresh "
             "observation. 'before': infers on the boundary observation and executes the result "
             "after the pause, like a real synchronous arm with that latency.",
        choices=('after', 'before')),
    'rtc_execution_horizon': Tune(19, 'int',
        help="RTC prefix guidance horizon. For delay=9 and 10 guided update ticks, use 19."),
    'rtc_queue_threshold': Tune(22, 'int',
        help="Trigger new inference when ActionQueue depth <= this (default 22: horizon 19 plus a small slowdown margin)."),
    'rtc_chunk_size': Tune(40, 'int',
        help="Target RTC chunk length. If the checkpoint predicts a longer chunk, the engine truncates it before QP/queue merge (default 40)."),
    'rtc_runtime_blend_steps': Tune(10, 'int',
        help="Command-space runtime crossfade steps after a new RTC chunk lands. This is an extra queue-level blend on top of official RTC prefix guidance; set 0 for paper-faithful RTC behavior (default 10)."),
    'rtc_prefix_attention_schedule': Tune('EXP', 'str',
        help="Prefix-attention weight schedule (case-sensitive enum value).",
        choices=('ZEROS', 'ONES', 'LINEAR', 'EXP')),
    'rtc_max_guidance_weight': Tune(10.0, 'float',
        help="RTC max guidance weight."),
    'rtc_starvation_action': Tune('zero', 'str',
        help="What to send during cold-start starvation: 'zero'=sim joints zeros, 'hold'=last commanded action repeated.",
        choices=('zero', 'hold')),
    'rtc_simulated_delay_ticks': Tune(None, 'int',
        help="If set, the engine ignores wall-clock latency and uses this many ticks as the fixed production-HW delay (e.g. 7 ~ 230 ms @ 30 Hz). Eval loop throttles the consumer accordingly: after queue drops to (threshold - simulated_delay), it BLOCKS env.step until the engine produces the next chunk. This lets us evaluate the RTC pipeline in sim as if it ran on a fast production GPU."),
    'rtc_delay_file': Tune('', 'str',
        help="Arrival delay drawn, for each inference, from an empirical distribution (JSON "
             "with 'tick' and 'counts', e.g. the chunk delays measured on the real robot). "
             "Generator reseeded at every episode from --seed, scene and repeat. The chunk "
             "computed at tick t lands at tick t+d: during those d ticks the robot executes the "
             "rest of the old chunk and the world moves on; if d exceeds what is left in the queue "
             "the arm starves (holds the last command) until t+d, as on the robot. The sim waits "
             "only if the real inference is slower. Alternative to rtc_simulated_delay_ticks; "
             "requires rtc_starvation_action=hold. Empty = off (default)."),
    'rtc_guidance_delay_ticks': Tune(None, 'int',
        help="If set, the delay declared to RTC guidance (inference_delay: the prefix ticks at "
             "weight 1) is this value instead of the arrival delay. In the real-robot measurements "
             "the guidance received the maximum latency since startup, cold start included: 18-27 "
             "ticks, that is the whole prefix pinned with H=19. None = equal to the arrival delay "
             "(default)."),
    'rtc_block_timeout_s': Tune(30.0, 'float',
        help="Max wall-clock seconds to wait for the engine to merge a new chunk before giving up and treating it as starvation. Cold-start with torch.compile / first SmolVLA inference can exceed 10s; keep >= 30s."),
    # --- QP smoothing ---
    'qp_v_max_deg_s': Tune(55.0, 'float',
        help="QP velocity cap (deg/s). Default 55: measured Piper sustainable ceiling."),
    'qp_lambda_a': Tune(80.0, 'float',
        help='QP acceleration penalty.'),
    'qp_lambda_j': Tune(80.0, 'float',
        help='QP jerk penalty.'),
    'qp_action_unit': Tune('pct', 'str',
        help="Action unit consumed by QP. SmolVLA checkpoints trained on leader percentages use 'pct' (leader [-100,100]).",
        choices=('pct', 'deg', 'rad')),
    'qp_rate_hz': Tune(30.0, 'float',
        help="QP velocity-cap step rate; must match SIM_FPS (default 30)."),
    'qp_strict_anchor': Tune(False, 'bool',
        help="Raise instead of falling back when no anchor available (production: True)."),
    # --- episode termination ---
    'stall_timeout_s': Tune(30.0, 'float',
        help="Seconds without a new target detach before soft reset."),
    'max_consecutive_stall_resets': Tune(2, 'int',
        help="Terminate as stall_limit on the Nth consecutive soft reset that would happen without a target detach in between. Default 2: the 2nd attempt ends the episode (model gets 1 retry from stuck). <=0 disables this cap."),
    'max_total_resets': Tune(4, 'int',
        help="Terminate as stall_limit on the Nth total soft reset of the episode. Default 4: the 4th attempt ends the episode (3 resets actually performed). <=0 disables."),
    'gripper_release_tau_threshold': Tune(0.5, 'float',
        help="Below this gripper contact tau the gripper is considered empty."),
    'soft_reset_release_hold_s': Tune(5.0, 'float',
        help="Hold time after gripper release before a stall-triggered soft reset."),
    'end_grace_s': Tune(10.0, 'float',
        help="Once no targets are attached and the gripper is empty (= every apple has either landed in the basket or been lost), wait this many sim seconds before terminating. If a new detach happens during the wait the grace resets. The end_reason then becomes `all_in_bucket` if every target made it into the basket, else `fallen`. Whether the EE stayed at home for the whole grace is recorded as `stayed_at_home_after_done` in the CSV/JSON."),
    # --- control-rate / policy-refresh overrides ---
    'env_control_hz': Tune(None, 'float',
        help="Override Isaac env control rate by changing decimation while keeping the base physics dt. Use 60 for decimation=2 when sim.dt=1/120. This changes the simulation/control timing, unlike n_action_steps. Mutually exclusive with env_decimation."),
    'env_decimation': Tune(None, 'int',
        help="Direct env decimation override. Mutually exclusive with env_control_hz. Example: 2 gives 60 Hz with sim.dt=1/120."),
    'n_action_steps': Tune(None, 'int',
        help="Override SmolVLA n_action_steps at inference. The policy still predicts chunk_size actions, but only this many are queued/executed before re-querying. Use this to test a faster policy refresh without changing the Isaac control rate."),
    # --- fixed initial noise ---
    'fixed_noise_path': Tune('', 'str',
        help="If set, SmolVLA starts every chunk from this fixed initial noise instead of "
             "redrawing it: a tensor saved with torch.save, with the checkpoint's shape "
             "(1, chunk_size, max_action_dim), passed to select_action(..., noise=...). Also "
             "applies with --inference_mode rtc/qp_rtc. SmolVLA only: another checkpoint type "
             "or a different shape stops the eval before Isaac. Empty (default) = new noise at "
             "every chunk."),
    # --- EE-policy IK ---
    'ee_ref': Tune(False, 'bool',
        help='EE-only: re-reference the observation orientation to R_REF and invert the transform before IK. Enable for datasets converted with convert_joint_to_ee.py --rot ref_rpy (or --rot rot6d --rot6d_ref); default OFF uses world-frame EE.'),
    'ee_yaw_free': Tune(True, 'bool',
        help="EE-only: drop world-Z rotation from the IK task (yaw becomes a free DOF picked by the solver). On by default; set false to enforce the policy's yaw output (full 6D pose IK)."),
    'ee_null_space_weight': Tune(0.1, 'float',
        help="EE-only: null-space bias toward current joints (uses the redundant DOF when yaw is free). 0 disables; 0.05-0.3 typical."),
    'ee_null_space_target': Tune('neutral', 'str',
        help="EE-only: what the IK null-space bias pulls toward. 'neutral' (default): the current "
             "joints with the wrist straight, j4 = j6 = 0, as in every collected demo; near j5 = 0 "
             "this stops j4/j6 ratcheting away. 'seed': the current joints as they are, with no "
             "pull toward the straight wrist.",
        choices=('seed', 'neutral')),
    'ee_max_joint_step': Tune(0.30, 'float',
        help="EE-only: hard cap on |q_target - q_seed| per joint per IK call [rad]. Default 0.30 rad (~17 deg). Too tight causes back-and-forth between chunks; too loose lets policy emit big single-step jumps. 0 disables."),
    # --- optional gripper-action clamp ---
    'gripper_clamp_close_below': Tune(None, 'float',
        help="If set, intercept action.gripper.pos: when policy commands < this value (leader pct), force action to gripper_clamp_close_value. Convention: HIGH pct = jaws open, LOW pct = jaws closed (curobo dataset). Use e.g. gripper_clamp_close_below=50 gripper_clamp_close_value=10 to force a hard clamp whenever the policy is in 'closing' mode."),
    'gripper_clamp_close_value': Tune(None, 'float',
        help="Value (leader pct) to force action.gripper.pos when below threshold."),
    # --- arm dynamics overrides ---
    'arm_damping_override': Tune(None, 'float',
        help="Override arm-joint (joint1-6) damping at runtime. The environment default is 80; use 140 for the real-Piper dynamics profile documented on PIPER_SCOUT_CFG in apple_picking_env_cfg.py."),
    'arm_stiffness_override': Tune(None, 'float',
        help="Override arm-joint (joint1-6) stiffness at runtime. Default cfg = 400."),
    'arm_transport_delay_ticks': Tune(0, 'int',
        help="Opt-in MOTOR transport delay (default 0 = off): the arm receives the policy action from N ticks ago (FIFO on the env.step action), modelling the real Piper's ~2-3 tick CAN/firmware dead-time. Distinct from rtc_simulated_delay_ticks (inference latency). Pair with arm_damping_override=140 for the full real-calibrated sim. Applied on the default policy rollout path; reset per episode. Physical value 2-3."),
    'first_frames_dir': Tune('', 'str',
        help="If set, saves the front and wrist frames of the first step of every episode as "
             "PNG in this folder, then continues normally. Pair with a short "
             "--episode_duration_s for a preview of the scenes without paying for full "
             "rollouts."),
    'stem_physics': Tune('eval', 'str',
        help="Apple stems in the eval. 'eval' (default): setup_episode_hedge recreates the "
             "constraints with the base STEM_CONFIG (lateral 250, along the stem 1000, travel "
             "35/25 mm). 'v1': the nearly rigid stems of the hedge_v1 collection "
             "(V1_STEM_OVERRIDES: 5000/5000, travel 10 mm). The two values give different "
             "numbers: compare evals only at the same value.",
        choices=('eval', 'v1')),
    'spawn_hold': Tune(True, 'bool',
        help="Holds each apple still at its scene-file position until its stem is created. "
             "With false, an apple already used in the process falls freely in the first frames "
             "and its stem is created ~51 mm lower: only the first scene that uses each apple has "
             "it at the right height. Compare evals only at the same value."),
    # --- checkpoint-compat switches ---
    'apple_red_color': Tune('', 'str',
        help="Diffuse color of ripe apples, 'R,G,B' in [0,1], applied before the material "
             "bake exactly as in the collector (`RANDOM_CONFIG.apple_red_color`). Needed to "
             "evaluate a policy under the SAME appearance it was collected under: a different "
             "texture can shift the apples' rendered color balance, so a "
             "checkpoint trained under one palette can score worse under another for a "
             "reason that has nothing to do with the policy. The collector's approved "
             "palette is 'scarlet' 0.55,0.06,0.045, about 1.31x the red channel of the "
             "environment default 0.42,0.055,0.05. Empty = environment default. Evaluations "
             "compare only under the same value, so set it explicitly and only together with "
             "the matching collection."),
    'swap_cam_1_3': Tune(False, 'bool',
        help='Swap camera1 and camera3 for checkpoints trained with those image keys inverted.'),
}


_POSITIVE = {
    "video_fps", "video_width", "video_height", "rtc_chunk_size",
    "qp_rate_hz", "env_control_hz", "env_decimation", "n_action_steps",
}
_NONNEGATIVE_FLOAT = {
    "rtc_max_guidance_weight", "rtc_block_timeout_s", "qp_v_max_deg_s",
    "qp_lambda_a", "qp_lambda_j", "stall_timeout_s",
    "gripper_release_tau_threshold", "soft_reset_release_hold_s", "end_grace_s",
    "ee_null_space_weight", "ee_max_joint_step", "arm_damping_override",
    "arm_stiffness_override",
}


def _validate_domain(name: str, value: object) -> object:
    spec = TUNING[name]
    if value is None:
        return value
    if spec.kind == "float" and not math.isfinite(float(value)):
        raise ValueError(f"{name}: value must be finite, got {value!r}")
    if spec.kind == "int" and int(value) < 0:
        raise ValueError(f"{name}: count must be non-negative, got {value}")
    if name in _POSITIVE and float(value) <= 0:
        raise ValueError(f"{name}: value must be positive, got {value}")
    if name in _NONNEGATIVE_FLOAT and float(value) < 0:
        raise ValueError(f"{name}: value must be non-negative, got {value}")
    return value


_ENGINE = TuningEngine(TUNING, _validate_domain,
    source="scripts/eval_tuning.py", width=32, none_kinds=None)
parse_value = _ENGINE.parse_value
parse_tune_pairs = _ENGINE.parse_pairs


def apply(args, tune_pairs: list[str]) -> dict[str, object]:
    """Populate `args` with every TUNING attribute.

    Explicit ``--tune NAME=VALUE`` overrides the TUNING default. Returns the
    non-default assignments actually applied ({} when everything is stock).
    Raises ValueError on a malformed/unknown --tune token.
    """
    return _ENGINE.apply(args, tune_pairs)


format_table = _ENGINE.format_table
