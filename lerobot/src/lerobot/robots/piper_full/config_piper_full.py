from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.robots.config import RobotConfig


@RobotConfig.register_subclass("piper_full")
@dataclass
class PiperFullConfig(RobotConfig):
    """AgileX Piper 6-DOF arm + parallel gripper, full joint-space control via piper_sdk.

    Observation / action semantics (stable across policies):
      joint_{1..6}.pos   — normalized to [-100, 100] (use_degrees=False) or degrees
      gripper.pos        — normalized to [0, 100] (0 = closed, 100 = fully open at ``gripper_max_mm``)
      gripper.tau        — EMA-filtered gripper force in N (observation only)
    """

    # --- CAN transport ---
    can_channel: str = "can0"
    can_interface: str = "socketcan"
    can_bitrate: int = 1_000_000

    # --- Piper firmware variant ---
    # "default" (≤ S-V1.8-2) | "v183" (S-V1.8-3..7) | "v188" (≥ S-V1.8-8)
    firmware: str = "v188"

    # --- Arm kinematics ---
    joint_names: list[str] = field(default_factory=lambda: [f"joint_{i + 1}" for i in range(6)])
    joint_signs: list[int] = field(default_factory=lambda: [-1, 1, 1, -1, 1, -1])

    # --- Normalization ---
    use_degrees: bool = False
    # SDK-frame joint limits (deg) that define the pct scale. They belong to the
    # dataset convention, not to the firmware: firmware S-V1.8-8 reports joint_6 as
    # ±120 instead of ±180, which would shrink every joint_6 command to 2/3.
    # Firmware limits still clamp the commands. None = take the scale from the firmware.
    pct_reference_limits_deg: list[tuple[float, float]] | None = field(
        default_factory=lambda: [
            (-150.0, 150.0),
            (0.0, 180.0),
            (-170.0, 0.0),
            (-100.0, 100.0),
            (-70.0, 70.0),
            (-180.0, 180.0),
        ]
    )

    # Usable gripper stroke (mm). The SDK can report up to ~100 mm, but the last
    # ~30 mm are a mechanical dead zone.
    gripper_max_mm: float = 70.0
    gripper_min_mm: float = 0.0

    # --- Dynamics / runtime ---
    tau_lowpass_alpha: float = 0.1
    gripper_tau_deadband_n: float = 0.2
    speed_percent: int = 50
    enable_timeout_s: float = 5.0
    # Stop with an error when the joint feedback is older than this (seconds).
    feedback_timeout_s: float = 1.0
    gripper_force_n: float = 1.0

    # Multiplies only the opening commanded to the gripper, not the observation.
    # 1.0 = unchanged; with 1.3 an opening of 0.70 becomes 0.91. Capped at gripper_action_max_mm.
    gripper_action_gain: float = 1.0
    gripper_action_max_mm: float = 100.0

    # Optional safety: cap max |Δpos| per step. See `ensure_safe_goal_position`.
    max_relative_target: float | dict[str, float] | None = None

    # --- Home (all joints at physical 0 deg) ---
    # Move slowly to home right after connect() and right before disconnect(), so
    # teleop / record / rollout sessions start and end there. The arm has no brakes:
    # on Ctrl-C or any problem the move stops and holds the measured pose, motors on.
    home_on_connect: bool = True
    home_on_disconnect: bool = True
    # Peak joint speed of the homing trajectory (minimum-jerk profile).
    home_speed_deg_s: float = 15.0

    # --- Cameras ---
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    # Software exposure correction for camera3, whose sensor has no auto-exposure.
    # Enable it only for policies trained on images corrected in the same way.
    camera3_autoexposure: bool = False

    # ------------------------------------------------------------------
    # EE-policy execution (engine-side EE→joint conversion)
    # ------------------------------------------------------------------
    # Used only when an ee.* pose policy runs through the qp_sync/qp_rtc
    # engines: each chunk is projected, batch-IK'd and joint-QP-smoothed, and
    # the arm receives plain SDK joint commands.  Kinematics come from the
    # bundled Piper URDF (requires pinocchio, lazily imported).
    ee_urdf_path: str | None = None
    # Yaw handling for the IK: "free" ignores the policy's yaw channel — the
    # realized yaw emerges from the kinematics (one natural yaw per x/y with
    # the wrist kept still).  See PiperEEConfig for the full rationale.
    ee_yaw_mode: str = "free"
    ee_yaw_weight: float = 0.10
    # Guard against the slow-motion wrist flip near the home singularity.
    ee_fallback_joint_jump_rad: float = 0.6
    # Yaw-free neutral-posture bias for EE policies executed on piper_full.
    #
    # In "free" mode the IK ignores EE yaw and solves only position + roll/pitch.
    # That removes the singular yaw task, but it also leaves one wrist/yaw
    # direction underdetermined. The seed bias keeps chunks continuous and
    # prevents sudden wrist flips, but if the command stream has already drifted
    # to j4=40deg, j6=-40deg, "stay near the seed" also keeps the awkward pose.
    #
    # These targets add a soft pull inside the same null-space. They are not hard
    # limits: the EE task wins when it genuinely needs those angles. They only
    # drain free-yaw drift when redundant motion is available. Set either target
    # to None to leave that joint unbiased. Increase weight for faster recovery;
    # decrease it if the projected chunk starts carrying too much EE residual.
    ee_null_space_neutral_j4_deg: float | None = 0.0
    ee_null_space_neutral_j6_deg: float | None = 0.0
    ee_null_space_neutral_weight: float = 0.15
    ee_null_space_neutral_tolerance_deg: float = 2.0
    # Per-step projector caps, as velocities (per-step = vel / engine rate).
    ee_projector_max_lin_vel_m_s: float = 0.5
    ee_projector_max_ang_vel_rad_s: float = 2.0
