"""Environment of the orchard rows (the SNAP row and the hard row): one unit per environment replaces the hedge for
the whole process.

A unit (`harvest.row.scenes.Unit`) holds the bank trees placed in front of the robot, their ground, the platform and
colliders for whatever the arm may touch. The movable apples of the unit fill the `SLOTS` apple slots of the hedge:
slot k of an environment holds apple k of its unit, and each leftover slot holds the first apple of the unit, hidden.
The Scout, the arm, the two cameras, the basket and the stems are those of the hedge; there is no lamp, backdrop or
floor. The sun and a sky dome light every environment, with one World per round as on the hedge: the dome shows the
sky of the bank scene or another sky of `harvest.row.scenes.SKIES`, and the sun shines from the bank scene's bearing.

    cfg = RowEnvCfg()           # or RowCollectEnvCfg, with wrist segmentation
    cfg.place(folders, sky=<file of a bank scene>)
    env = ManagerBasedEnv(cfg)
    stager = RowStager(env)
"""
from dataclasses import MISSING

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass
from pxr import Usd, UsdLux, UsdPhysics

from harvest import joints, stems
from harvest.collect.sample import ARM_ROOT_Z
from harvest.env import mdp, staging, variants
from harvest.env.cfg import HarvestEnvCfg
from harvest.robot import JOINTS
from harvest.row import bank, scenes

ROW_SPACING_M = 70.0    # a placed unit extends 33 m from the environment origin: units 66 m or more apart never overlap
SUN_ANGLE_DEG = 2.0     # angular size of the bank sun
SUN_KELVIN = 6500.0     # colour temperature of the bank sun
DOME_SPECULAR = 0.10    # bank sky: no sky glints on the leaves


def row_apple(slot: int) -> RigidObjectCfg:
    """Hedge apple of this slot, with one USD file per environment (`RowEnvCfg.place`)."""
    apple = mdp.apple(slot)
    apple.spawn = sim_utils.MultiUsdFileCfg(random_choice=False, rigid_props=apple.spawn.rigid_props)
    return apple


@configclass
class RowEnvCfg(HarvestEnvCfg):
    kind: str = "row"
    units: list = MISSING           # unit folder of each environment (`place`)
    sun_rotation: tuple = MISSING   # wxyz: sun orientation of the bank scene that provides the sky (`place`)

    def __post_init__(self):
        super().__post_init__()
        s, e = self.scene, self.events
        s.env_spacing, s.lamp = ROW_SPACING_M, None
        # at the origin, as written by the unit; the hedge collision properties would disable all unit colliders
        s.environment = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Environment",
                                     spawn=sim_utils.MultiUsdFileCfg(random_choice=False))
        s.apples = RigidObjectCollectionCfg(rigid_objects={f"apple_{k + 1}": row_apple(k) for k in range(scenes.SLOTS)})
        s.sun.spawn = sim_utils.DistantLightCfg(angle=SUN_ANGLE_DEG, normalize=True, enable_color_temperature=True,
                                                color_temperature=SUN_KELVIN)
        s.dome.spawn = sim_utils.DomeLightCfg(visible_in_primary_ray=True)     # the sky behind the trees
        e.apples = e.backdrop = e.floor_and_backdrop = None
        e.units = EventTermCfg(func=check_units, mode="prestartup")
        e.stems.func = RowStems

    def place(self, units: list[str], sky: str):
        """One unit per environment, from these folders; the dome starts with the sky of the bank scene `sky`, and the
        sun with the orientation of that scene."""
        loaded = [scenes.load_unit(folder) for folder in units]
        empty = [unit.name for unit in loaded if not unit.apples]
        assert not empty, f"{', '.join(empty)} have no apple to pick: leave them out"
        self.units, self.scene.num_envs = list(units), len(units)
        self.scene.environment.spawn.usd_path = [unit.usd for unit in loaded]
        for apple, files in zip(self.scene.apples.rigid_objects.values(), scenes.files(loaded), strict=True):
            apple.spawn.usd_path = files
        self.scene.dome.spawn.texture_file, self.scene.dome.init_state.rot, self.sun_rotation = bank.sky(sky)


@configclass
class RowCollectEnvCfg(RowEnvCfg):
    """Row for automatic collection and DAgger: collection stems and wrist segmentation."""

    def __post_init__(self):
        super().__post_init__()
        variants.collecting(self)


def referenced(stage, path: str) -> list[str]:
    """Files referenced by the prim at `path`, as written in the root layer."""
    refs = stage.GetRootLayer().GetPrimAtPath(path).referenceList
    return [ref.assetPath for items in (refs.explicitItems, refs.prependedItems, refs.appendedItems) for ref in items]


def check_units(env, env_ids):
    """Prestartup: check that each environment got its unit (Isaac Lab assigns the files in the order it finds the
    environments), its wall, all its colliders and the file of each apple slot; set the dome specular."""
    stage = sim_utils.get_current_stage()
    units = [scenes.load_unit(folder) for folder in env.cfg.units]
    for env_path, unit in zip(env.scene.env_prim_paths, units, strict=True):
        assert referenced(stage, f"{env_path}/Environment") == [unit.usd], f"{env_path} did not get {unit.name}"
        assert stage.GetPrimAtPath(f"{env_path}/Environment/Context").GetChildren(), \
            f"{env_path}: no wall, {unit.name}'s /Orchard/Context is empty"
        found = sum(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in Usd.PrimRange(stage.GetPrimAtPath(
            f"{env_path}/Environment")))
        assert found == unit.colliders, f"{env_path}: {found} colliders, {unit.name}/unit.json {unit.colliders}"
        for slot, apple in enumerate(scenes.slots(unit)):
            assert referenced(stage, f"{env_path}/Apple_{slot + 1}") == [apple.usd], f"{env_path}/Apple_{slot + 1}"
    UsdLux.DomeLight(stage.GetPrimAtPath("/World/Dome")).CreateSpecularAttr().Set(DOME_SPECULAR)


class RowStems(mdp.Stems):
    """Hedge stems on the unit apples, whose files are in metres and which count in the basket at the body centre
    (`stems.row_slots`)."""

    def measure(self, bodies: list[list[str]]) -> stems.Slots:
        table = scenes.table([scenes.load_unit(folder) for folder in self._env.cfg.units])
        return stems.row_slots(table.scale.to(self.device), table.centre.to(self.device))


class RowStager:
    """Stages row scenes: the apples of each scene go back on their stems at the unit positions, the others are hidden,
    and the arm goes home. Also keeps the World, sun and sky dome shared by every environment."""

    def __init__(self, env):
        self.env, self.stems, self.robot = env, mdp.stems_of(env), env.scene["robot"]
        self.joint_ids, _ = self.robot.find_joints(JOINTS, preserve_order=True)
        self.units = [scenes.load_unit(folder) for folder in env.cfg.units]
        self.names = [tuple(apple.name for apple in unit.apples) for unit in self.units]     # apple of each slot
        table = scenes.table(self.units)
        self.pose, self.present = table.pose.to(env.device), table.present.to(env.device)      # (N, K, 7), (N, K)
        self.home = torch.tensor(joints.HOME, device=env.device)                                 # (8,)
        self.sky, self.world = staging.Sky(sim_utils.get_current_stage()), None
        self.bank_sky = env.cfg.scene.dome.spawn.texture_file      # sky of the bank scene, on the dome at start
        arm = self.robot.data.root_link_pos_w - env.scene.env_origins      # origin of the unit poses
        assert torch.allclose(arm, torch.tensor([0.0, 0.0, ARM_ROOT_Z], device=env.device).expand_as(arm), atol=1e-3), \
            f"the arm root is at {arm.tolist()} in its environment, the units expect (0, 0, {ARM_ROOT_Z})"

    def set_world(self, world: scenes.RowWorld):
        """Set the sun, the sky dome and its sky in every environment; call it when no episode is running."""
        assert world.backdrop is None, "the row has no backdrop"
        file = scenes.SKIES[world.sky].file
        self.sky.dome.GetTextureFileAttr().Set(self.bank_sky if file is None else str(bank.SNAP / "skies" / file))
        self.sky.set(world)
        self.world = world

    def stage(self, env_ids: torch.Tensor, chosen: list[scenes.Scene]):
        """Stage chosen[i] in environment env_ids[i] (E,). Raise an error before anything moves if a scene belongs to
        a unit other than the environment's, or to a World other than the current one."""
        for env_id, scene in zip(env_ids.tolist(), chosen, strict=True):
            assert scene.unit == self.units[env_id].name, f"environment {env_id} holds {self.units[env_id].name}"
            assert scene.world == self.world, "the scene's World is not the one in force: call set_world first"
        present = scenes.present([self.units[env_id] for env_id in env_ids.tolist()], chosen).to(self.env.device)
        self.stems.stage(env_ids, self.pose[env_ids], present)
        home = self.home.expand(len(env_ids), -1)
        self.robot.write_joint_state_to_sim(home, torch.zeros_like(home), joint_ids=self.joint_ids, env_ids=env_ids)
