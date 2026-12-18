"""PiPER arm on its Scout base, as spawned in the simulator."""
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from harvest import joints

ASSETS = Path(__file__).parent / "assets"
JOINTS = [f"joint{i}" for i in range(1, 9)]     # six arm joints in radians, then the two fingers in metres
HOME = dict(zip(JOINTS, joints.HOME))

PIPER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ASSETS / "usd" / "Final_PiperAndScout_v2.usd"),      # the Scout base is static in this file
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=64, solver_velocity_iteration_count=4),
    ),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos=HOME),
    actuators={
        "arm": ImplicitActuatorCfg(joint_names_expr=JOINTS[:6], effort_limit_sim=250, stiffness=400.0, damping=80.0),
        # stiffer than the arm, for a firm grip
        "gripper": ImplicitActuatorCfg(joint_names_expr=JOINTS[6:], effort_limit_sim=800, stiffness=10000.0, damping=500.0),
    },
)
