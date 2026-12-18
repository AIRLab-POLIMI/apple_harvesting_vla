"""hedge_v2 appearance: the hedge_v1 hedge restyled to look like the lab hedge in the real cameras.

At prestartup, before RTX compiles the materials: waxy leaves in three greens with a normal map, and brown wood
(`leaves`); a satin dark-green basket (`basket`); glossy crimson apples (`gloss`); the sky dome specular (`dome`); two
panels of patches in place of the plane behind the hedge (`panels`; the plane is hidden but still solid); and the
renderer tone mapping and white balance for the whole process (`tone`). Each scene then sets its patchwork, leaf
textures and pegs (`Dressing`, called by `harvest.env.staging.Stager`). The pegs are visual only: nothing collides
with them. The front camera image is the only observation that hedge_v2 changes: it is rendered like the real front
camera (`front_image`) for every reader of the environment observations (collection, evaluation, DAgger,
teleoperation, look.py).

The colours are fitted to the first frames of real episodes on the lab hedge, from both cameras.
"""
from pathlib import Path

import carb
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import AssetBaseCfg
from isaacsim.core.prims import XFormPrim
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from harvest import scenes
from harvest.collect import sample
from harvest.env import fruits, mdp
from harvest.robot import ASSETS

TEXTURES = ASSETS / "usd" / "textures"
RENDER = {      # Reinhard tone mapping at ISO 100, then a cool white balance: the real cameras render grey slightly
    # blue, the renderer slightly yellow. Indirect diffuse lighting stays off (the Isaac Lab default) because it lowers
    # the frame rate
    "/rtx/post/tonemap/op": 2, "/rtx/post/tonemap/filmIso": 100.0, "/rtx/post/colorcorr/enabled": True,
    "/rtx/post/colorcorr/mode": 1, "/rtx/post/colorcorr/gain": [0.94, 1.0, 1.07]}
PANELS = {      # name: (height relative to the plane, offset from the plane toward the arm (m), rise (m))
    "PatchesLow": (1.5, 0.25, 0.0), "PatchesHigh": (1.05, 0.95, 0.80)}
PATCHES = "/World/Looks/Patches"
WHITE_GLOW = 100.0          # glow of the white patches, which look like bright gaps in the foliage
WAX = {"useSpecularWorkflow": (Sdf.ValueTypeNames.Int, 1), "roughness": (Sdf.ValueTypeNames.Float, 0.28),
       "specularColor": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.028))}
LEAF_ALBEDO = {     # scale of each leaf texture: the lab hedge mixes lighter yellow-green leaves with bluer ones
    "hedge_leaf_001": Gf.Vec4f(0.22, 0.27, 0.18, 1.0), "hedge_leaf_002": Gf.Vec4f(0.30, 0.33, 0.14, 1.0),
    "hedge_leaf_003": Gf.Vec4f(0.22, 0.27, 0.18, 1.0), "hedge_leaf_004": Gf.Vec4f(0.15, 0.24, 0.20, 1.0)}
BASKET = {      # Scout material of each basket part -> meshes of the part
    "_0129_WhiteSmoke": ("group_0/group_0", "group_0_001/group_0_001"),     # the rim
    "__": ("group_1_004/group_1_004",)}                                    # the mesh wall, whose opacity cuts the holes
SATIN = {"diffuseColor": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.002, 0.025, 0.014)),
         "metallic": (Sdf.ValueTypeNames.Float, 0.0), "roughness": (Sdf.ValueTypeNames.Float, 0.28),
         "useSpecularWorkflow": (Sdf.ValueTypeNames.Int, 1), "specularColor": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.04))}
GLOSS = {     # apple colour comes from the texture alone (scripts/build_apple_textures.py)
    "metallic_texture_influence": 0.0, "metallic_constant": 0.0, "reflection_roughness_texture_influence": 0.0,
    "reflection_roughness_constant": 0.18, "specular_level": 0.40, "albedo_brightness": 0.5}
BRANCH_COLOR = (0.45, 0.30, 0.18)       # linear RGB: light wood, like the lab pegs
PARKED_Z = -2.0             # unused branches are parked below the floor, like the hidden apples
# The real front camera sees the hedge through a light haze: greens duller and yellower than the renderer's, apples
# still red. FRONT_A, FRONT_B: affine colour transform of the front image, sRGB 0-1 to sRGB 0-1 (x @ FRONT_A.T +
# FRONT_B), fitted between hedge_v2 front frames rendered without it and real first frames: the colour mean and
# covariance transfer with white mapped to grey, adjusted minimally so that it also maps the mean apple colour, the
# darkest tenth of the pixels and the mean of all pixels to the real ones, and white to grey (0.96).
FRONT_A = ((0.781, 0.096, -0.068), (-0.162, 0.898, 0.099), (-0.189, 0.074, 0.920))
FRONT_B = (0.151, 0.125, 0.158)


def tone(env, env_ids):
    """Prestartup: apply the renderer settings RENDER to every environment of the process."""
    settings = carb.settings.get_settings()
    for key, value in RENDER.items():
        assert settings.get(key) is not None, f"no renderer setting {key}"
        settings.set(key, value)


def front_image(env, sensor_cfg) -> torch.Tensor:
    """Front camera image (N, H, W, 3) uint8 as the real front camera renders it: FRONT_A and FRONT_B applied to the
    rendered image, after all renderer processing (light exposure included)."""
    rgb = mdp.image(env, sensor_cfg=sensor_cfg, normalize=False).float() / 255.0
    a, b = torch.tensor(FRONT_A, device=rgb.device), torch.tensor(FRONT_B, device=rgb.device)
    return ((rgb @ a.T + b).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)


def set_inputs(shader: UsdShade.Shader, values: dict):
    """Set shader inputs {name: (type, value)}, disconnecting any source connected to them."""
    for name, (kind, value) in values.items():
        given = shader.CreateInput(name, kind)
        given.DisconnectSource()
        given.Set(value)


def hedge_textures(stage, env_path: str) -> list[tuple[UsdShade.Shader, UsdShade.Shader]]:
    """(surface, diffuse texture) of each of the five hedge materials: four for leaves, one for wood."""
    found = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(f"{env_path}/Environment/hedge")):
        surface = UsdShade.Shader(prim)
        if prim.GetTypeName() == "Shader" and surface.GetIdAttr().Get() == "UsdPreviewSurface":
            source = surface.GetInput("diffuseColor").GetConnectedSources()[0][0].source
            found.append((surface, UsdShade.Shader(source.GetPrim())))
    assert len(found) == 5, f"{env_path}: {len(found)} textured materials in the hedge, not 5"
    return found


def is_leaf(texture: UsdShade.Shader) -> bool:
    return Path(texture.GetInput("file").Get().path).name.startswith("hedge_leaf_")


def leaves(env, env_ids):
    """Prestartup: give the leaves of every hedge the LEAF_ALBEDO greens, a waxy finish and a normal map that spreads
    the highlights; make the wood brown."""
    stage = sim_utils.get_current_stage()
    for env_path in env.scene.env_prim_paths:
        for surface, texture in hedge_textures(stage, env_path):
            if not is_leaf(texture):
                texture.GetInput("file").Set(Sdf.AssetPath(str(TEXTURES / "branch_brown_v0.jpg")))
                set_inputs(surface, {"roughness": (Sdf.ValueTypeNames.Float, 0.25)})
                continue
            texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                LEAF_ALBEDO[Path(texture.GetInput("file").Get().path).stem])
            set_inputs(surface, WAX)
            normal = UsdShade.Shader.Define(stage, surface.GetPath().GetParentPath().AppendChild("Normal"))
            normal.CreateIdAttr("UsdUVTexture")
            normal.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(str(ASSETS / "usd" / "hedge_v2" / "leaf_smooth_normal.png")))
            normal.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")    # vectors, not colours
            normal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
            normal.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
            uv = texture.GetInput("st").GetConnectedSources()[0][0]
            normal.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.source, uv.sourceName)
            surface.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                normal.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))


def basket(env, env_ids):
    """Prestartup: make the rim and mesh wall of every basket satin dark-green plastic. Other Scout parts share these
    materials, so the basket gets copies, which keep the inputs not set here (the holes of the mesh wall)."""
    stage = sim_utils.get_current_stage()
    for env_path in env.scene.env_prim_paths:
        for k, (source, meshes) in enumerate(BASKET.items()):
            material = UsdShade.Material.Define(stage, f"{env_path}/Looks/Basket_{k}")
            material.GetPrim().GetReferences().AddInternalReference(
                f"{env_path}/Robot/piper_camera/scouAIRLab/_materials/{source}")
            surface = UsdShade.Shader.Get(stage, material.GetPath().AppendChild("Principled_BSDF"))
            assert surface, f"no Principled_BSDF in the Scout's material {source}"
            set_inputs(surface, SATIN)
            for mesh in meshes:
                prim = stage.GetPrimAtPath(f"{env_path}/{mdp.BASKET}/{mesh}")
                assert prim.IsValid(), f"no basket mesh {mesh}"
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def gloss(env, env_ids):
    """Prestartup: make the apples glossy; RTX reads these OmniPBR shader inputs only when it compiles the shaders."""
    stage = sim_utils.get_current_stage()
    for env_path in env.scene.env_prim_paths:
        for slot in range(scenes.APPLES):
            for shader in fruits.apple_shaders(stage, f"{env_path}/Apple_{slot + 1}"):
                for name, value in GLOSS.items():
                    shader.CreateAttribute(f"inputs:{name}", Sdf.ValueTypeNames.Float).Set(value)


def dome(env, env_ids, specular: float):
    """Prestartup: set the specular contribution of the sky dome; at 0.1 it puts no glints on the leaves."""
    UsdLux.DomeLight(sim_utils.get_current_stage().GetPrimAtPath("/World/Dome")).CreateSpecularAttr().Set(specular)


def panels(env, env_ids):
    """Prestartup: hide the plane behind every hedge and add two panels of patches in front of it, painted by one
    material with the colour and glow of each patch read from the panel primvars. The primvars are written before the
    material so that RTX compiles it with them; each scene then repaints them (`paint`)."""
    stage = sim_utils.get_current_stage()
    corners, colors = sample.patchwork(0)
    meshes = []
    for env_path in env.scene.env_prim_paths:
        plane = UsdGeom.Mesh(stage.GetPrimAtPath(f"{env_path}/Environment/Plane"))
        assert np.allclose(np.abs(np.array(plane.GetPointsAttr().Get())[:, :2]), 0.5), "the plane is not a unit square"
        plane.MakeInvisible()
        square = plane.GetLocalTransformation()       # transform of the unit square (x up, y across) in the environment
        for name, (height, forward, rise) in PANELS.items():
            mesh = UsdGeom.Mesh.Define(stage, f"{env_path}/Environment/{name}")
            mesh.CreateFaceVertexCountsAttr([4] * len(colors))
            mesh.CreateFaceVertexIndicesAttr(list(range(len(corners))))
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDoubleSidedAttr(True)
            mesh.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, 0.0), Gf.Vec3f(0.5, 0.5, 0.0)])
            stretch = Gf.Matrix4d(1.0).SetScale(Gf.Vec3d(height, 1.0, 1.0))
            shift = Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(-forward, 0.0, rise))       # in the environment
            mesh.MakeMatrixXform().Set(stretch * square * shift)
            paint(mesh, corners, colors)
            meshes.append(mesh)
    material = patch_material(stage)
    for mesh in meshes:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def patch_material(stage) -> UsdShade.Material:
    """Matte material with the colour and glow of each patch read from the primvars `displayColor` and `glow`."""
    material = UsdShade.Material.Define(stage, PATCHES)
    surface = UsdShade.Shader.Define(stage, f"{PATCHES}/Shader")
    surface.CreateIdAttr("UsdPreviewSurface")
    for given, primvar in (("diffuseColor", "displayColor"), ("emissiveColor", "glow")):
        reader = UsdShade.Shader.Define(stage, f"{PATCHES}/{primvar}")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(primvar)
        surface.CreateInput(given, Sdf.ValueTypeNames.Color3f).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float3))
    set_inputs(surface, {"roughness": (Sdf.ValueTypeNames.Float, 1.0), "metallic": (Sdf.ValueTypeNames.Float, 0.0),
                         "useSpecularWorkflow": (Sdf.ValueTypeNames.Int, 1),
                         "specularColor": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.0))})
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return material


def paint(mesh: UsdGeom.Mesh, corners: np.ndarray, colors: np.ndarray):
    """Write the patches of a panel (`collect.sample.patchwork`): corners (4 P, 3), one colour (P, 3) and glow each."""
    glow = np.all(colors == sample.PATCH_COLORS[0], axis=1)[:, None] * np.full(3, WHITE_GLOW)
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(corners.astype(np.float32)))
    primvars = UsdGeom.PrimvarsAPI(mesh)
    for name, values in (("displayColor", colors), ("glow", glow)):
        primvars.CreatePrimvar(name, Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform).Set(
            Vt.Vec3fArray.FromNumpy(values.astype(np.float32)))


def branch(slot: int) -> AssetBaseCfg:
    """Visual-only peg of an apple slot: a light wooden cylinder along x, parked below the floor until a scene places
    it."""
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Branch_{slot + 1}",
        spawn=sim_utils.CylinderCfg(radius=sample.BRANCH_RADIUS_M, height=sample.BRANCH_LENGTH_M, axis="X",
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=BRANCH_COLOR,
                                                                                roughness=0.85)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=parked(slot)))


def parked(slot: int) -> tuple[float, float, float]:
    return 0.3 * slot, 1.0, PARKED_Z


class Dressing:
    """Elements of a hedge_v2 scene besides apples and lamp: patchwork, leaves and pegs."""

    def __init__(self, env):
        stage, self.paths = sim_utils.get_current_stage(), env.scene.env_prim_paths
        self.panels = [[UsdGeom.Mesh(stage.GetPrimAtPath(f"{path}/Environment/{name}")) for name in PANELS]
                       for path in self.paths]
        self.leaves = [[(texture.GetInput("file"), Path(texture.GetInput("file").Get().path).stem)    # hedge_leaf_00k
                        for _, texture in hedge_textures(stage, path) if is_leaf(texture)] for path in self.paths]
        self.branches = XFormPrim([f"{path}/Branch_{slot + 1}" for path in self.paths for slot in range(scenes.APPLES)],
                                  reset_xform_properties=False)
        self.parked = torch.tensor([parked(slot) for slot in range(scenes.APPLES)], device=env.device)    # (5, 3)

    def dress(self, env_ids: torch.Tensor, setups: list[scenes.Setup], in_env):
        """Set patchwork, leaves and pegs of environments env_ids (E,) for these scenes; `in_env` is `Stager.in_env`."""
        for env_id, setup in zip(env_ids.tolist(), setups, strict=True):
            assert setup.patches is not None and setup.leaves is not None, "a hedge_v2 scene needs patches and leaves"
            corners, colors = sample.patchwork(setup.patches)
            for mesh in self.panels[env_id]:
                paint(mesh, corners, colors)
            for file, name in self.leaves[env_id]:
                file.Set(Sdf.AssetPath(str(TEXTURES / f"{name}_cf{setup.leaves}.jpg")))
        self.place_branches(env_ids, setups, in_env)

    def place_branches(self, env_ids: torch.Tensor, setups: list[scenes.Setup], in_env):
        """Place the pegs of each scene, level along x, above the apples that have one; park the pegs of other slots."""
        centres = {(e, apple.slot): np.mean(sample.branch(apple.pose, apple.scale, apple.branch_m), axis=0)
                   for e, setup in enumerate(setups) for apple in setup.apples if apple.branch_m is not None}
        poses = [(*centres.get((e, slot), (0.0, 0.0, 0.0)), 1.0, 0.0, 0.0, 0.0)
                 for e in range(len(setups)) for slot in range(scenes.APPLES)]
        where, turn = in_env(env_ids.repeat_interleave(scenes.APPLES), poses)                     # (5 E, 3), (5 E, 4)
        used = torch.tensor([(e, slot) in centres for e in range(len(setups)) for slot in range(scenes.APPLES)],
                            device=where.device)
        where = torch.where(used[:, None], where, self.parked.repeat(len(setups), 1))
        slots = torch.arange(scenes.APPLES, device=env_ids.device).repeat(len(setups))
        self.branches.set_local_poses(where, turn, indices=env_ids.repeat_interleave(scenes.APPLES) * scenes.APPLES + slots)
