"""Domain randomization of an episode (`harvest.randomize.Episode`), applied to one environment with Isaac Lab setters.

`enable(cfg)`, called before the environment is built, gives the arm a motor delay (`mdp.DelayedJointPositionAction`,
zero until set); then, after `Stager.stage`, `Randomizer.apply(env_id, episode)` sets the stems, apple mass and
friction, arm stiffness, gripper damping, finger friction, the delay, both cameras and the lamp. Every episode starts
from the values at simulation start, as Isaac Lab's own terms do (isaaclab.envs.mdp.events randomize_rigid_body_mass,
randomize_actuator_gains), but one value is drawn per environment, not per joint or shape: the two fingers are one
motor and one material. The tensor views take CPU indices, as in those terms.
"""
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.utils.math import convert_camera_frame_orientation_convention as convention
from isaacsim.core.prims import XFormPrim
from isaacsim.core.simulation_manager import SimulationManager
from pxr import UsdLux

from harvest import randomize
from harvest.env import mdp

FINGERS = ("link7", "link8")


def enable(cfg):
    """Give the arm of the environment a motor delay, set by `Randomizer`."""
    cfg.actions.joints.class_type = mdp.DelayedJointPositionAction


def shapes(robot, bodies: tuple[str, ...]) -> list[int]:
    """Indices of the collision shapes of these bodies among all robot shapes, in view order."""
    physics = SimulationManager.get_physics_sim_view()       # the physics view that the robot view was created from
    counts = [physics.create_rigid_body_view(path).max_shapes for path in robot.root_physx_view.link_paths[0]]
    assert sum(counts) == robot.root_physx_view.max_shapes, "the robot's shapes per body do not add up"
    starts = np.cumsum([0, *counts])
    return [s for name in bodies for b in [robot.body_names.index(name)] for s in range(starts[b], starts[b + 1])]


class Mount:
    """Pose of a camera under its parent prim and its focal length, as set in the cfg; `place` changes them."""

    def __init__(self, env, name: str, target=None):
        cfg, self.camera, self.target = getattr(env.cfg.scene, name), env.scene[name], target
        ros = convention(torch.tensor([cfg.offset.rot]), origin=cfg.offset.convention, target="ros")[0]
        self.pose = (cfg.offset.pos, tuple(ros.tolist()))
        self.intrinsics = self.camera.data.intrinsic_matrices.clone()     # (N, 3, 3)
        self.focal_mm = cfg.spawn.focal_length
        self.view = XFormPrim([cfg.prim_path.replace("{ENV_REGEX_NS}", path) for path in env.scene.env_prim_paths],
                              reset_xform_properties=False)

    def place(self, env_id: int, d: randomize.CameraDraw):
        position, ros, focal_px = randomize.placed(self.pose, float(self.intrinsics[env_id, 0, 0]), d, self.target)
        device = self.intrinsics.device
        usd = convention(torch.tensor([ros], dtype=torch.float32), origin="ros", target="opengl").to(device)
        self.view.set_local_poses(torch.tensor([position], dtype=torch.float32, device=device), usd,
                                  indices=torch.tensor([env_id], device=device))
        matrix = self.intrinsics[env_id].clone()
        matrix[0, 0] = matrix[1, 1] = focal_px
        self.camera.set_intrinsic_matrices(matrix[None], focal_length=self.focal_mm, env_ids=[env_id])


class Randomizer:
    """Applies the draws of each episode to the environments of `env`."""

    def __init__(self, env):
        self.env, self.stems, self.robot, self.apples = env, mdp.stems_of(env), env.scene["robot"], env.scene["apples"]
        assert isinstance(env.action_manager.get_term("joints"), mdp.DelayedJointPositionAction), \
            "the environment has no motor delay: call randomizer.enable(cfg) before building it"
        self.delay = env.action_manager.get_term("joints").delay
        self.arm, self.gripper = self.robot.actuators["arm"], self.robot.actuators["gripper"]
        self.stiffness, self.damping = self.arm.stiffness.clone(), self.gripper.damping.clone()   # (N, 6), (N, 2)
        view = self.apples.root_physx_view          # slot-major: apple k of environment e is row k N + e
        self.mass, self.inertia = view.get_masses().clone(), view.get_inertias().clone()
        self.apple_material = view.get_material_properties().clone()                          # (K N, shapes, 3)
        self.robot_material = self.robot.root_physx_view.get_material_properties().clone()    # (N, shapes, 3)
        self.fingers = shapes(self.robot, FINGERS)
        self.cameras = {"wrist": Mount(env, "camera_ego", randomize.REAL_WRIST), "front": Mount(env, "camera_front")}
        stage = sim_utils.get_current_stage()
        self.lamps = [] if env.cfg.scene.lamp is None else [
            UsdLux.DiskLight(stage.GetPrimAtPath(f"{path}/Lamp")) for path in env.scene.env_prim_paths]

    def apply(self, env_id: int, e: randomize.Episode):
        """Apply episode `e` to environment `env_id`, after `Stager.stage` has set its scene and lamp."""
        n, k = self.env.num_envs, self.apples.num_objects
        assert len(e.apple_mass) == k, f"a draw for {len(e.apple_mass)} apples, the environment has {k}"
        rows = torch.arange(k) * n + env_id
        view = self.apples.root_physx_view
        scale = torch.tensor(e.apple_mass, dtype=self.mass.dtype)
        mass, inertia = self.mass.clone(), self.inertia.clone()
        mass[rows] *= scale[:, None]
        inertia[rows] *= scale[:, None]
        view.set_masses(mass, rows)
        view.set_inertias(inertia, rows)
        material = self.apple_material.clone()
        material[rows, :, :2] = torch.tensor(e.apple_friction, dtype=material.dtype)[:, None, None]   # static, dynamic
        view.set_material_properties(material, rows)
        ids = torch.tensor([env_id], device=self.env.device)
        self.stems.set_strength(ids, e.stem_force_n, e.stem_give_m)               # after the masses, which set the sag
        self.arm.stiffness[env_id] = self.stiffness[env_id] * torch.tensor(e.arm_stiffness, dtype=self.stiffness.dtype,
                                                                            device=self.env.device)
        self.robot.write_joint_stiffness_to_sim(self.arm.stiffness[ids], joint_ids=self.arm.joint_indices, env_ids=ids)
        self.gripper.damping[env_id] = self.damping[env_id] * float(e.gripper_damping)
        self.robot.write_joint_damping_to_sim(self.gripper.damping[ids], joint_ids=self.gripper.joint_indices, env_ids=ids)
        material = self.robot_material.clone()
        material[env_id, self.fingers, :2] = float(e.finger_friction)
        self.robot.root_physx_view.set_material_properties(material, torch.tensor([env_id]))
        self.delay[env_id] = int(e.delay_steps)
        self.cameras["wrist"].place(env_id, e.wrist)
        self.cameras["front"].place(env_id, e.front)
        if self.lamps:
            power = self.lamps[env_id].GetIntensityAttr()
            power.Set(power.Get() * float(e.lamp))
