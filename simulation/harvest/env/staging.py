"""Stage explicit scenes (`harvest.scenes.Setup`) in some environments: everything the first frame of an episode shows.

The apples with their textures and fruits (`harvest.env.fruits`), the arm, the lamp and, in the orchard, the trees are
per environment: `Stager.stage` sets them, together with the hedge_v2 patchwork, leaves and branches
(`looks.Dressing`). The sun, the sky dome, the light exposure and the hedge backdrop are shared by all environments:
`Stager.set_world` sets them when no episode is running, and `stage` accepts only scenes of the environment kind
under the current World. Then the arm holds SETTLE_COMMAND for SETTLE_STEPS control steps while the stems settle; the
observation after the last of these steps is the first frame.
"""
import isaaclab.sim as sim_utils
import torch
from isaacsim.core.prims import XFormPrim
from pxr import Gf, Sdf, Usd, UsdLux, UsdShade

from harvest import scenes
from harvest.env import fruits, looks, mdp
from harvest.robot import ASSETS, JOINTS

SETTLE_STEPS = 40               # control steps from staging to the first frame
# joint targets held while settling: zeros, so the fingers, open at staging, close. Staging them closed gives the same
# joints but a different wrist frame, because the renderer keeps a history of previous frames.
SETTLE_COMMAND = (0.0,) * 8
BACKDROP = "/World/Looks/Backdrop"


def make_backdrop(env, env_ids):
    """Prestartup: bind one matte material to the plane behind every hedge; each staging sets its colour.

    A UsdPreviewSurface with roughness 1, bound before the first render, when RTX compiles the materials.
    """
    sim_utils.spawn_preview_surface(BACKDROP, sim_utils.PreviewSurfaceCfg(roughness=1.0))
    for env_path in env.scene.env_prim_paths:
        sim_utils.bind_visual_material(f"{env_path}/Environment/Plane", BACKDROP)


def solid_floor_and_backdrop(env, env_ids):
    """Prestartup: enable collisions on the floor and on the mesh named Plane (behind the hedge; a strip of grass in
    the orchard), so they stop falling or flying apples. The rest of the environment (hedge leaves, orchard trees) has
    no collisions."""
    for env_path in env.scene.env_prim_paths:
        for part in ("GroundPlane/CollisionMesh", "Plane"):
            sim_utils.define_collision_properties(f"{env_path}/Environment/{part}",
                                                  sim_utils.CollisionPropertiesCfg(collision_enabled=True))


def one_copy_of_asset_lights(env, env_ids, lights: tuple[str, ...]):
    """Prestartup: keep one copy of the lights included in the assets, at these paths within an environment (the
    robot USD has a distant light of 3000 from +x at 45 degrees, the orchard USD a sky dome). Each additional
    environment would add a copy, so only the first one keeps them."""
    stage = sim_utils.get_current_stage()
    for env_path in env.scene.env_prim_paths[1:]:
        for path in lights:
            light = stage.GetPrimAtPath(f"{env_path}/{path}")
            assert light.HasAPI(UsdLux.LightAPI), f"no light at {env_path}/{path}"
            light.SetActive(False)


def texture_inputs(stage, path: str) -> list[Usd.Attribute]:
    """Diffuse-texture inputs of the shaders under an apple, excluding those of the lemon."""
    return [shader.GetAttribute("inputs:diffuse_texture") for shader in fruits.apple_shaders(stage, path)]


class Sky:
    """Sun and sky dome shared by every environment of a process."""

    def __init__(self, stage):
        self.sun = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Sun"))
        self.sun_pose = XFormPrim("/World/Sun", reset_xform_properties=False)
        self.dome = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Dome"))

    def set(self, world: scenes.World):
        """Set the sun and dome of the World; call it when no episode is running."""
        self.sun.GetIntensityAttr().Set(world.sun.intensity)
        self.sun.GetColorAttr().Set(Gf.Vec3f(*world.sun.color))
        self.sun_pose.set_local_poses(orientations=torch.tensor([world.sun.rotation]))
        self.dome.GetIntensityAttr().Set(world.dome.intensity)
        self.dome.GetColorAttr().Set(Gf.Vec3f(*world.dome.color))
        for light in (self.sun, self.dome):
            light.CreateExposureAttr().Set(world.exposure)


class Stager:
    """Stages scenes in some environments and keeps the World (sun, dome, exposure, backdrop) shared by all of them."""

    def __init__(self, env):
        self.env, self.kind, self.stems, self.robot = env, env.cfg.kind, mdp.stems_of(env), env.scene["robot"]
        self.joint_ids, _ = self.robot.find_joints(JOINTS, preserve_order=True)
        stage, paths = sim_utils.get_current_stage(), env.scene.env_prim_paths
        self.textures = [[texture_inputs(stage, f"{path}/Apple_{slot + 1}") for slot in range(scenes.APPLES)]
                         for path in paths]                                     # [N][5] lists of inputs
        self.lamps = [UsdLux.DiskLight(stage.GetPrimAtPath(f"{path}/Lamp")) for path in paths]
        self.lamp_poses = XFormPrim([f"{path}/Lamp" for path in paths], reset_xform_properties=False)
        self.environment_poses = XFormPrim([f"{path}/Environment" for path in paths], reset_xform_properties=False)
        self.sky = Sky(stage)
        shader = stage.GetPrimAtPath(f"{BACKDROP}/Shader")      # hedge backdrop (make_backdrop); the orchard has none
        self.backdrop = UsdShade.Shader(shader).GetInput("diffuseColor") if shader.IsValid() else None
        self.dressing = looks.Dressing(env) if self.kind == "hedge_v2" else None
        self.fruits = fruits.Fruits(stage, paths) if env.cfg.lemons else None
        self.names = [scenes.SLOT_NAMES] * env.num_envs      # apple name of each slot, in every environment
        self.world = None       # current World: None until set_world

    def set_world(self, world: scenes.World):
        """Set the sun, sky dome, exposure and backdrop of every environment; call it when no episode is running."""
        self.sky.set(world)
        for lamp in self.lamps:
            lamp.CreateExposureAttr().Set(world.exposure)
        assert (world.backdrop is None) == (self.backdrop is None), \
            f"a World {'without' if world.backdrop is None else 'with'} a backdrop does not fit {self.kind}"
        if world.backdrop is not None:
            self.backdrop.Set(Gf.Vec3f(*world.backdrop))
        self.world = world

    def stage(self, env_ids: torch.Tensor, chosen: list[scenes.Scene]):
        """Stage chosen[i] in environment env_ids[i] (E,); raise an error before anything moves if they do not fit."""
        assert len(set(env_ids.tolist())) == len(env_ids) == len(chosen), "one scene for each of distinct env_ids"
        scenes.check_staging(chosen, self.kind, self.stems.slots.scale[env_ids].tolist(), self.world)
        setups = [scene.setup for scene in chosen]
        assert self.fruits or all(a.fruit == "apple" for setup in setups for a in setup.apples), \
            "a lemon in an environment without lemons (harvest.env.variants.with_lemons)"
        self.place_environment(env_ids, setups)
        self.place_apples(env_ids, setups)
        if self.dressing is not None:
            self.dressing.dress(env_ids, setups, self.in_env)
        self.place_arm(env_ids, setups)
        self.light_lamps(env_ids, setups)

    def in_env(self, env_ids: torch.Tensor, poses: list) -> tuple[torch.Tensor, torch.Tensor]:
        """Poses (E, 7) relative to each arm root along the world axes, as translations (E, 3) and orientations (E, 4)
        in the environment frame, as needed by a prim directly under an environment."""
        pose = torch.tensor(poses, device=self.env.device)
        arm = self.robot.data.root_link_pos_w[env_ids] - self.env.scene.env_origins[env_ids]
        return pose[:, :3] + arm, pose[:, 3:]

    def place_environment(self, env_ids: torch.Tensor, setups: list[scenes.Setup]):
        """Place the orchard where each scene puts it; the hedge stays at its cfg position."""
        assert len({setup.environment is None for setup in setups}) == 1, "scenes with and without an orchard pose"
        if setups[0].environment is not None:
            pose = self.in_env(env_ids, [setup.environment for setup in setups])
            self.environment_poses.set_local_poses(*pose, indices=env_ids)

    def place_apples(self, env_ids: torch.Tensor, setups: list[scenes.Setup]):
        """Place the apples of each scene on their stems in their slots, with their textures and fruits; hide the other
        slots."""
        pose = torch.zeros(len(env_ids), scenes.APPLES, 7, device=self.env.device)
        pose[..., 3] = 1.0
        present = torch.zeros(len(env_ids), scenes.APPLES, dtype=torch.bool, device=self.env.device)
        for e, (env_id, setup) in enumerate(zip(env_ids.tolist(), setups)):
            for apple in setup.apples:
                pose[e, apple.slot] = torch.tensor(apple.pose, device=self.env.device)
                present[e, apple.slot] = True
                for texture in self.textures[env_id][apple.slot]:
                    if apple.texture:
                        texture.Set(Sdf.AssetPath(str(ASSETS / apple.texture)))
                    else:       # restore the texture of the apple USD
                        texture.Clear()
                if self.fruits:
                    self.fruits.show(env_id, apple.slot, apple.fruit)
        self.stems.stage(env_ids, pose, present)

    def place_arm(self, env_ids: torch.Tensor, setups: list[scenes.Setup]):
        joints = torch.tensor([setup.joints for setup in setups], device=self.env.device)      # (E, 8)
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), joint_ids=self.joint_ids, env_ids=env_ids)

    def light_lamps(self, env_ids: torch.Tensor, setups: list[scenes.Setup]):
        """Set the lamp of each environment, posed relative to the arm root like the apples."""
        self.lamp_poses.set_local_poses(*self.in_env(env_ids, [setup.lamp.pose for setup in setups]), indices=env_ids)
        for env_id, setup in zip(env_ids.tolist(), setups):
            lamp = self.lamps[env_id]
            lamp.GetIntensityAttr().Set(setup.lamp.intensity)
            lamp.GetColorAttr().Set(Gf.Vec3f(*setup.lamp.color))
            lamp.GetRadiusAttr().Set(setup.lamp.radius)
