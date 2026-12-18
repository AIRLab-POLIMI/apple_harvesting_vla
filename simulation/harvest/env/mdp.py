"""MDP terms of the apple-picking environment: Isaac Lab's own terms, then the apples on their stems.

Every environment has K apple slots (five on the hedge, `harvest.row.scenes.SLOTS` in the orchard row), and every
apple has a stem: a D6 joint from the world to the apple, created once and reused by every episode. `Stems.stage`
starts an episode in some environments with the apples of a scene. Then at every control step, after physics and
before the observations, the `Stems` event settles the staged apples and applies the detach rule of `harvest.stems`.
A slot the scene leaves empty keeps its apple hidden below the scene, held by its stem, so no apple falls before its
stem breaks.

The size of every hedge apple is fixed before the simulation starts (`make_apples`): PhysX computes mass and inertia
only at that point, and would keep them after a later change of scale.

The apple mass is what PhysX computes for its hull at 1000 kg/m^3 (0.18 kg at scale 0.8), and the skin has the
scene's default material (friction 0.5): no mass or material is set on the apple.
"""
import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.envs.mdp import (  # noqa: F401  Isaac Lab terms, imported by the cfgs from here as in the lift task
    JointPositionAction, JointPositionActionCfg, image, joint_pos, reset_joints_by_offset)
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from harvest import policy_io, stems
from harvest.randomize import RANGES
from harvest.robot import ASSETS
from harvest.scenes import APPLES

MAX_DELAY = RANGES.delay_steps[1]
HIDDEN = (0.3, 0.0, -2.0)   # hidden slot i waits at (0.3 i, 0, -2) m from the environment origin, clear of everything
GRAVITY = 9.81
TRAVEL_MARGIN_M = 0.004     # extra stem travel beyond the give and the apple sag, before the joint limit
BASKET = f"Robot/piper_camera/{stems.BASKET_PRIM}"     # path under each environment


def apple(slot: int) -> RigidObjectCfg:
    # no mass and no material: see the module docstring. Gravity stays on; the stem holds the apple from the start.
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Apple_{slot + 1}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ASSETS / "usd" / "apple0.usda"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, linear_damping=0.5, angular_damping=0.3)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(HIDDEN[0] * slot, *HIDDEN[1:])))


APPLES_CFG = RigidObjectCollectionCfg(rigid_objects={f"apple_{slot + 1}": apple(slot) for slot in range(APPLES)})


def make_apples(env, env_ids, scales):
    """Prestartup: set the scale of every apple, (N, 5), or (5,) for all environments."""
    stage = sim_utils.get_current_stage()
    rows = torch.as_tensor(scales, dtype=torch.float64).expand(env.num_envs, APPLES).tolist()
    for env_path, row in zip(env.scene.env_prim_paths, rows):
        for slot, scale in enumerate(row):
            prim = stage.GetPrimAtPath(f"{env_path}/Apple_{slot + 1}")
            prim.GetAttribute("xformOp:scale").Set(Gf.Vec3d(scale, scale, scale))


def make_stem(stage, path: str, body: str, stem: stems.Stem, socket_units: list[float]) -> UsdPhysics.Joint:
    """D6 joint from the world to `body`, holding it at `socket_units` (in the body units); disabled until staged."""
    joint = UsdPhysics.Joint.Define(stage, path)        # no axis locked: a D6 with a limit and a drive per axis
    joint.CreateBody1Rel().SetTargets([body])
    joint.CreateLocalPos1Attr(Gf.Vec3f(*socket_units))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
    joint.CreateJointEnabledAttr(False)
    side = (stem.side_stiffness, stem.side_damping, stem.side_travel_m)
    along = (stem.along_stiffness, stem.along_damping, stem.along_travel_m)
    turn = (stem.turn_stiffness, stem.turn_damping, stem.turn_limit_deg)
    for axis, (stiffness, damping, limit) in {"transX": side, "transY": side, "transZ": along,
                                              "rotX": turn, "rotY": turn, "rotZ": turn}.items():
        travel = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
        travel.CreateLowAttr(-limit)
        travel.CreateHighAttr(limit)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), axis)
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(stiffness)
        drive.CreateDampingAttr(damping)
        drive.CreateTargetPositionAttr(0.0)
    return joint


class Stems(ManagerTermBase):
    """Stems of every environment. As an event it runs at every control step: first the settling, then the rule.

    State per environment and slot: `present` (the scene has this apple), `attached` (the stem holds), `anchor`
    (socket position after settling, world frame); per environment: `age` (control steps since staging).
    `slots` holds the apple data the stems and the basket need (`measure`: the hedge's; `harvest.env.row`: the row's).
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stem = stems.STEMS[cfg.params["stem"]]
        self.apples, self.robot = env.scene["apples"], env.scene["robot"]
        n, k, stage = self.num_envs, self.apples.num_objects, sim_utils.get_current_stage()
        # the view lists the bodies slot by slot: apple 1 of every environment, then apple 2, ...
        bodies = [self.apples.root_physx_view.prim_paths[slot * n:(slot + 1) * n] for slot in range(k)]
        self.slots = self.measure(bodies)
        socket = stems.socket(self.slots.scale, self.stem.socket_up_m)                          # (N, K, 3) m
        units = (socket / self.slots.unit_m[..., None]).tolist()
        self.joints = [[make_stem(stage, f"{env_path}/Stem_{slot + 1}", bodies[slot][e], self.stem, units[e][slot])
                        for slot in range(k)] for e, env_path in enumerate(env.scene.env_prim_paths)]
        hidden = torch.tensor([[HIDDEN[0] * slot, *HIDDEN[1:], 1.0, 0.0, 0.0, 0.0] for slot in range(k)])
        origins = torch.cat([env.scene.env_origins, torch.zeros(n, 4, device=self.device)], dim=-1)
        self.hidden = hidden.to(self.device) + origins[:, None]                               # (N, K, 7)
        self.present = torch.zeros(n, k, dtype=torch.bool, device=self.device)
        self.attached = torch.ones_like(self.present)
        self.anchor = torch.zeros(n, k, 3, device=self.device)
        self.age = torch.zeros(n, dtype=torch.long, device=self.device)
        self.break_force = torch.full((n,), self.stem.break_force, device=self.device)   # threshold of the detach rule
        nowhere = torch.zeros(n, k, 7, device=self.device)
        self.stage(torch.arange(n, device=self.device), nowhere, torch.zeros_like(self.present))     # all hidden

    def measure(self, bodies: list[list[str]]) -> stems.Slots:
        """Slot data of the hedge apples: apple0.usda, with the scale of each slot read from the prim above its body
        (`make_apples`). `bodies` (K) lists the body in every environment for each slot."""
        stage = sim_utils.get_current_stage()
        scale = [[stage.GetPrimAtPath(body.rsplit("/", 1)[0]).GetAttribute("xformOp:scale").Get()[0] for body in row]
                 for row in zip(*bodies)]
        return stems.hedge_slots(torch.tensor(scale, device=self.device))

    def stage(self, env_ids: torch.Tensor, pose: torch.Tensor, present: torch.Tensor):
        """Start an episode in env_ids (E,): place the apple of each slot at pose (E, K, 7) where present (E, K).

        A pose is the apple frame (on the hedge, its root at the lower pole) relative to the arm root (the arm_base
        body) along the world axes, then wxyz, as in the scene files. Each stem is anchored at the current socket
        position and holds its apple from then on; slots not present are hidden.
        """
        assert pose.shape == (len(env_ids), self.present.shape[1], 7) and present.shape == pose.shape[:2], \
            f"pose must be (E, K, 7) and present (E, K), got {tuple(pose.shape)} and {tuple(present.shape)}"
        arm = self.robot.data.root_link_pos_w[env_ids]                                        # (E, 3)
        placed = torch.cat([pose[..., :3] + arm[:, None], pose[..., 3:]], dim=-1)
        world = torch.where(present[..., None], placed, self.hidden[env_ids])                 # (E, K, 7)
        self.apples.write_object_link_pose_to_sim(world, env_ids)
        self.apples.write_object_com_velocity_to_sim(torch.zeros(*world.shape[:2], 6, device=self.device), env_ids)
        sockets = stems.socket_world(world[..., :3], world[..., 3:], self.slots.scale[env_ids], self.stem.socket_up_m)
        for e, rows in zip(env_ids.tolist(), zip(sockets.tolist(), world[..., 3:].tolist())):
            for joint, socket, quat in zip(self.joints[e], *rows):
                joint.GetLocalPos0Attr().Set(Gf.Vec3f(*socket))     # the world end of the stem
                joint.GetLocalRot0Attr().Set(Gf.Quatf(*quat))       # rest orientation: the apple as staged
                joint.GetJointEnabledAttr().Set(True)
        self.present[env_ids], self.attached[env_ids] = present, True
        self.anchor[env_ids], self.age[env_ids] = sockets, 0

    def set_strength(self, env_ids: torch.Tensor, force_n: float, give_m: float):
        """Make the stems of env_ids break when pulled with `force_n`, the socket dropped by `give_m`: the spring along
        each stem gets stiffness force_n / give_m, and travel to stretch past the give under the apple weight."""
        stiffness, masses = force_n / give_m, self.apples.root_physx_view.get_masses()      # (K N, 1), slot-major
        self.break_force[env_ids] = self.stem.test_stiffness * give_m
        for e in env_ids.tolist():
            for slot, joint in enumerate(self.joints[e]):
                sag = float(masses[slot * self.num_envs + e, 0]) * GRAVITY / stiffness
                travel = max(self.stem.along_travel_m, give_m + sag + TRAVEL_MARGIN_M)
                UsdPhysics.DriveAPI(joint.GetPrim(), "transZ").GetStiffnessAttr().Set(stiffness)
                limit = UsdPhysics.LimitAPI(joint.GetPrim(), "transZ")
                limit.GetLowAttr().Set(-travel)
                limit.GetHighAttr().Set(travel)

    def drop(self, env_id: int, slot: int):
        """Break the stem of this apple so that it falls; used by the clumsy expert (`harvest.collect.clumsy`)."""
        self.attached[env_id, slot] = False
        self.joints[env_id][slot].GetJointEnabledAttr().Set(False)

    def sockets(self) -> torch.Tensor:
        """Current socket positions (N, K, 3), world frame."""
        data = self.apples.data
        return stems.socket_world(data.object_link_pos_w, data.object_link_quat_w, self.slots.scale,
                                  self.stem.socket_up_m)

    def counted(self) -> torch.Tensor:
        """Current position (N, K, 3), world frame, of the point of each apple that must be in the basket to count."""
        data = self.apples.data
        return data.object_link_pos_w + stems.rotate(data.object_link_quat_w, self.slots.counted)

    def __call__(self, env, env_ids, stem: str):
        self.age += 1
        settling = (self.age <= stems.SAG_STEPS).nonzero()[:, 0]
        if len(settling):       # zero velocity after every step: the apples sag onto their stems without swinging
            still = torch.zeros(len(settling), *self.present.shape[1:], 6, device=self.device)
            self.apples.write_object_com_velocity_to_sim(still, settling)
        socket = self.sockets()
        settled = self.age == stems.SAG_STEPS
        self.anchor[settled] = socket[settled]
        armed = (self.age > stems.SAG_STEPS)[:, None] & self.present & self.attached
        broken = stems.pull(socket, self.anchor, armed, self.stem) > self.break_force[:, None]   # (N, K)
        self.attached &= ~broken
        for e, slot in broken.nonzero().tolist():
            self.joints[e][slot].GetJointEnabledAttr().Set(False)


def stems_of(env) -> Stems:
    return env.event_manager.get_term_cfg("stems").func


def detached(env) -> torch.Tensor:
    """(N, K) bool: apples of the scene that are off their stems."""
    term = stems_of(env)
    return term.present & ~term.attached


class in_basket(ManagerTermBase):
    """(N, K) bool: apples whose counted point is inside the basket cavity: the root (lower pole) on the hedge, the
    body centre in the row (`Stems.counted`).

    The cavity is the bounding box of the basket meshes in the basket frame, inset by stems.BASKET_INSET_M. The basket
    is fixed on the Scout, so its frame is read once.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        frames = [basket(f"{env_path}/{BASKET}") for env_path in env.scene.env_prim_paths]
        self.to_basket, self.low, self.high = (torch.stack(part).to(self.device) for part in zip(*frames))

    def __call__(self, env) -> torch.Tensor:
        pos = stems_of(env).counted()                                               # (N, K, 3)
        local = pos @ self.to_basket[:, :3, :3] + self.to_basket[:, None, 3, :3]    # USD matrices act on rows
        return ((local >= self.low[:, None]) & (local <= self.high[:, None])).all(dim=-1)


def basket(path: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """World-to-basket matrix (4, 4) and the low and high corners (3,) of the cavity in the basket frame."""
    stage = sim_utils.get_current_stage()
    prim = stage.GetPrimAtPath(path)
    assert prim.IsValid(), f"no basket at {path}"
    to_basket = UsdGeom.XformCache().GetLocalToWorldTransform(prim).GetInverse()
    boxes = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    corners = torch.tensor([list(to_basket.Transform(boxes.ComputeWorldBound(mesh).ComputeAlignedRange().GetCorner(i)))
                            for mesh in Usd.PrimRange(prim) if mesh.GetTypeName() == "Mesh" for i in range(8)])
    assert len(corners), f"the basket at {path} has no meshes"
    inset_low, inset_high = torch.tensor(stems.BASKET_INSET_M, dtype=torch.float64)
    return (torch.tensor([list(row) for row in to_basket], dtype=torch.float32),
            (corners.min(dim=0).values + inset_low).float(), (corners.max(dim=0).values - inset_high).float())


def finger_force(env, left: SceneEntityCfg, right: SceneEntityCfg) -> torch.Tensor:
    """(N,) newtons: total contact force on the two fingers."""
    return policy_io.finger_force(env.scene[left.name].data.net_forces_w, env.scene[right.name].data.net_forces_w)


def apple_slots(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """(N, H, W) uint8: apple slot at each camera pixel, 1 to K, and 0 where there is no apple.

    The semantic segmentation gives ids that Replicator assigns per camera and frame, with the labels of each id; each
    apple is labelled with its slot name (`harvest.env.variants.segment_wrist`)."""
    camera, names = env.scene[sensor_cfg.name], env.scene["apples"].object_names
    ids = camera.data.output["semantic_segmentation"][..., 0]       # (N, H, W) int32
    slots = torch.zeros_like(ids, dtype=torch.uint8)
    for env_id, info in enumerate(camera.data.info):
        for label_id, labels in info["semantic_segmentation"]["idToLabels"].items():
            if labels.get("class") in names:
                slots[env_id][ids[env_id] == int(label_id)] = names.index(labels["class"]) + 1
    return slots


class DelayedJointPositionAction(JointPositionAction):
    """Absolute joint targets that reach the motors `delay` physics steps late, per environment (0 by default, as in
    JointPositionAction; set by `harvest.env.randomizer`). Staging does not flush the queue: for `delay` physics steps
    after it the motors still receive the last targets of the previous episode, then the settling command
    (`staging.SETTLE_COMMAND`), which lasts 160 physics steps before the first frame."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.envs = torch.arange(self.num_envs, device=self.device)
        self.sent = None        # (MAX_DELAY + 1, N, J): targets of the last physics steps, most recent first

    def apply_actions(self):
        newest = self.processed_actions[None]
        self.sent = (newest.repeat(MAX_DELAY + 1, 1, 1) if self.sent is None else
                     torch.cat([newest, self.sent[:-1]]))
        self._asset.set_joint_position_target(self.sent[self.delay, self.envs], joint_ids=self._joint_ids)
