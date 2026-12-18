"""Assets and geometry shared by the orchard rows: the scene bank (sky, sun and ground of a unit), the apple models
and the Fuji skins, and the apples and meshes of a wall in front of the robot. Plain numpy and pxr, no Isaac.

The scene bank (`harvest/assets/row`) has 24 scenes made with Blender: a unit takes the sky dome, the sun bearing and,
in the SNAP row, the ground texture from one of them (`sky`, `bank_folder`). Positions are in the environment frame:
origin on the ground under the Scout, x toward where the arm faces, z up.

Each apple names its model (`MODELS`), the mesh its body is measured on: the hard row uses the Fuji with the skins of
the paper's orchard scenes (`skin`); the SNAP row uses the hedge apple, whose frame and socket both models share.
"""
import zlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from harvest.collect.sample import ARM_ROOT_Z
from harvest.stems import SOCKET_M

ASSETS = Path(__file__).parents[1] / "assets"


def _seed(path: Path) -> int:
    """Seed in the file name of a bank scene, scene_<seed>.usdc; a malformed name fails the import."""
    seed = path.stem.removeprefix("scene_")
    assert seed.isdigit(), f"unexpected file in harvest/assets/row: {path.name}"
    return int(seed)


ROW = ASSETS / "row"
SNAP = ASSETS / "snap"      # tree bank of the SNAP row (`harvest.row.snap`)
SPINDLES = ASSETS / "spindles"  # spindle bank of the hard row, with the Fuji model, its skins and the ground texture
SCENES = tuple(sorted(_seed(path) for path in ROW.glob("scene_*.usdc")))
ARM_ROOT = np.array([0.0, 0.0, ARM_ROOT_Z])
REACH_M = 1.05                      # a mesh whose box is closer than this to the arm root may be touched by the arm
HULL_CORNERS = 64                   # PhysX cooks convex colliders with at most this many corners (hullVertexLimit)
# Each model file holds the apple mesh at /World/Apple, in centimetres: below BODY_TOP_CM is the body, above the stalk.
# apple0.usda loads its mesh from apple0_mesh/ next to it; pxr reads the byte-identical copy in the SNAP bank instead
MODELS = {"fuji": ROW / "apple_fuji.usda",          # BODY_TOP_CM is its apple:bodyZMaxCm
          "apple0": SNAP / "apple" / "Apple.usd"}   # and the body/stalk cut of the SNAP trees' apple
BODY_TOP_CM = 8.4
# Fuji skins: the apple textures of the paper's orchard scenes, bicolours included, with the hue turned 8 deg
# toward orange: four yellow with a red blush and two red. Each apple of the hard row gets one (`skin`). The Blender
# bank's own skin, apple_albedo_yellow_crown.png, is a dark crimson, more than half of it toward magenta.
FUJI_SKINS = tuple(f"spindles/apple/textures/{name}_tint.png" for name in (
    "apple_bicolour_1", "apple_bicolour_2", "apple_bicolour_3", "apple_bicolour_4", "apple_albedo2", "apple_albedo3"))
# Draw probability of each skin, chosen to match the hues of the real orchard's apples: 0.5 for the third bicolour,
# which lies between the two palest skins and the reds, and 0.1 for each of the other five.
FUJI_WEIGHTS = (0.1, 0.1, 0.5, 0.1, 0.1, 0.1)
FUJI_SKIN_SHADER = "_materials/HedgeNativeAppleSatin/Image_Texture"     # shader under a Fuji prim that reads the skin
# Blender writes the dome rotation for USD's dome, whose pole (zenith) is +y; Isaac Sim puts the pole on the stage up
# axis, +z, where Blender's rotation alone would tip the sky on its side: a quarter turn about x comes first
POLE_TO_Y = Rotation.from_euler("x", -90.0, degrees=True)


@dataclass(frozen=True)
class Apple:
    name: str               # t<NN>_p<id> (snap.apple) or s<i>_p<id> (snap_unit): tree or slot, then point id
    prim: str               # prim path in the scene, or in the model file
    position: np.ndarray    # (3,) world: origin of the model mesh, below the body's lower pole
    rotation: np.ndarray    # (3, 3)
    scale: float            # size factor: the prim scales the model, drawn in cm, by 0.01 * scale to metres
    model: str = "fuji"     # key of MODELS
    texture: str | None = None      # skin, relative to harvest/assets as on the hedge; None: the model's own

    @property
    def socket(self) -> np.ndarray:
        """(3,) stem attachment point in the apple frame (m)."""
        return self.scale * np.array(SOCKET_M)

    @property
    def anchor(self) -> np.ndarray:
        return self.position + self.rotation @ self.socket

    @property
    def centre(self) -> np.ndarray:
        """(3,) centre of the body's box in the apple frame (m); the origin is below the body and off to one side."""
        corners = body_corners(self.model)
        return 0.005 * self.scale * (corners.min(axis=0) + corners.max(axis=0))

    @property
    def radius(self) -> float:
        """Horizontal radius of the body (m): the mean of its half widths along x and y."""
        corners = body_corners(self.model)
        return 0.01 * self.scale * float(np.ptp(corners[:, 0]) + np.ptp(corners[:, 1])) / 4

    def pose(self) -> list[float]:
        """(7,) apple frame relative to the arm root, along the world axes, then wxyz with w >= 0."""
        q = Rotation.from_matrix(self.rotation).as_quat(scalar_first=True)
        return [*(self.position - ARM_ROOT), *(q if q[0] >= 0 else -q)]

    def body(self) -> np.ndarray:
        """(V, 3) world: corners of the body collider (`body_hull`)."""
        return self.position + body_hull(self.model)[0] @ (0.01 * self.scale * self.rotation.T)


@dataclass(frozen=True)
class Mesh:
    points: np.ndarray      # (P, 3) float32, world
    counts: np.ndarray      # (F,) vertices of each face
    indices: np.ndarray     # (sum of counts,)


def scene_path(scene: int):
    return ROW / f"scene_{scene}.usdc"


def bank_folder(scene: int) -> Path:
    """Folder of the bank scene that the file of `scene` is layered on."""
    layer = Sdf.Layer.FindOrOpen(str(scene_path(scene)))
    return Path(layer.ComputeAbsolutePath(layer.subLayerPaths[0])).parent


def sky(scene_file: str) -> tuple[str, tuple, tuple]:
    """Sky texture of a bank scene file, its dome rotation in Isaac Sim (`POLE_TO_Y`) and its sun rotation, wxyz,
    read from the prims of the bank's environment.usdc, on which the scene is layered."""
    layer = Sdf.Layer.FindOrOpen(scene_file)
    bank = Sdf.Layer.FindOrOpen(layer.ComputeAbsolutePath(layer.subLayerPaths[0]))
    dome, sun = bank.GetPrimAtPath("/root/env_light"), bank.GetPrimAtPath("/root/OrchardSun")
    turn = lambda prim: Rotation.from_euler(      # noqa: E731  USD's rotateXYZ: about x first, all extrinsic
        "xyz", prim.attributes["xformOp:rotateXYZ"].default, degrees=True)
    wxyz = lambda rotation: tuple(rotation.as_quat(scalar_first=True).tolist())     # noqa: E731
    return (bank.ComputeAbsolutePath(dome.attributes["inputs:texture:file"].default.path),
            wxyz(turn(dome) * POLE_TO_Y), wxyz(turn(sun)))


def skin(seed: int, key: str) -> str:
    """Skin from FUJI_SKINS for the apple `key` in a unit whose apples are drawn with `seed`. It uses a separate
    random stream, so the unit's other draws do not depend on it."""
    return FUJI_SKINS[int(np.random.default_rng([seed, zlib.crc32(key.encode())]).choice(len(FUJI_SKINS),
                                                                                          p=FUJI_WEIGHTS))]


@cache
def body_corners(model: str = "fuji") -> np.ndarray:
    """(V, 3) cm: all corners of the convex hull of the model mesh below the stalk."""
    stage = Usd.Stage.Open(str(MODELS[model]))
    points = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath("/World/Apple")).GetPointsAttr().Get(), dtype=float)
    body = points[points[:, 2] < BODY_TOP_CM]
    return body[ConvexHull(body).vertices]


@cache
def body_hull(model: str = "fuji") -> tuple[np.ndarray, np.ndarray]:
    """Corners (HULL_CORNERS, 3) in cm and triangles (F, 3) of the body collider, which PhysX cooks unchanged."""
    corners = fewer_corners(body_corners(model), HULL_CORNERS)
    return corners, ConvexHull(corners).simplices


def fewer_corners(corners: np.ndarray, count: int) -> np.ndarray:
    """Select `count` of a hull's corners (V, 3) as quickhull grows a hull: start from the extremes along each axis,
    then add the corner farthest outside the hull of those chosen so far. PhysX would reduce a larger hull its own
    way; reducing it here makes the CPU check against the wood use the hull the simulator collides with."""
    assert len(corners) >= count, f"a hull of {len(corners)} corners cannot give {count}: they would repeat"
    chosen = list(dict.fromkeys(int(i) for k in range(3) for i in (corners[:, k].argmin(), corners[:, k].argmax())))
    while len(chosen) < count:
        planes = ConvexHull(corners[chosen]).equations                 # (F, 4): n . x + d <= 0 inside
        chosen.append(int((corners @ planes[:, :3].T + planes[:, 3]).max(axis=1).argmax()))
    return corners[chosen]


def within_reach(points: np.ndarray) -> bool:
    return np.linalg.norm(np.clip(ARM_ROOT, points.min(axis=0), points.max(axis=0)) - ARM_ROOT) < REACH_M


