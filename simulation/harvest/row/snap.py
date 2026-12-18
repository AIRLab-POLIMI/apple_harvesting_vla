"""The SNAP row and the hard row: three trees from a bank of trees grown without apples, in front of the robot, and
the apples they can hold. Plain numpy, scipy and pxr, no Isaac.

Each orchard (`ORCHARDS`) has a bank of 52 trees grown without apples: 48 for the datasets and 4 for the evaluation
only (`splits`). The SNAP bank (`harvest/assets/snap`, bank_v4.json) holds trees of a SNAP orchard (Simple, Narrow,
Accessible, Productive: tall spindles trained flat on trellis wires, Li et al. 2023) and uses the hedge apple. The
hard bank (`harvest/assets/spindles`, bank_d_v1.json) holds spindles modelled on a real orchard, with a central leader
and long laterals, 0.85 m apart, and uses the Fuji.
A tree consists of its wood as tubes, its stake, its leaves as a PointInstancer where leaf k has id k (`tree.usdc`),
and its points (`tree.json`): the spur tips where an apple may hang, the hanging orientation at twist 0 (any twist
about the stalk is also valid), the largest scale that keeps 3 mm from the tree's own wood, stake and wires, the side
of the wall, and the leaves such an apple would cross.

The wall of a unit is three trees of one split, in random order, spaced by the bank spacing along x of the wall frame
(the tree frame: row along x, y across, z up from the ground), with a post half a spacing beyond each end tree and
the bank's wires from post to post. The robot stands in the alley on one side of the wall (`side`: +1 on the trees'
+y, -1 on their -y, where stakes and wires are) and faces it: a wall point p maps to Rz(-yaw) (Rz(side 90 deg) p +
(trunk, -side along, -lift)), so the row axis is `trunk` from the arm root along x, the robot stands at x = along in
the wall frame, and the orchard ground is `lift` below the Scout's wheels. The Scout stands on a platform, as in the
scenes of the scene bank (`harvest.row.bank`), whose frame is used for everything here.

The sky and the ground come from a scene of the scene bank (`Placement.sky`): its sky dome, sun direction and ground
texture, unless the orchard has its own ground (`Orchard.ground`).

A unit shows the leaves of a tree as one mesh (`foliage`), built from the bank's instancer into the orchard's `leaves`
folder, with the faces of leaf k at k F ... k F + F - 1: Isaac Sim 5.1 renders instancer leaves far smaller than their
size as soon as there is more than one environment, and renders every leaf regardless of invisibleIds, written before
or after loading. A unit hides the faces of the leaves its apples cross (`holeIndices`), which Isaac honours in every
environment.
"""
import json
import os
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from harvest.row import bank, clearance, picks
from harvest.row.bank import ARM_ROOT, REACH_M, Apple, Mesh
from harvest.stems import SOCKET_M

GROUND_HALF_M = 30.0        # half side of the ground square, within the 70 m between environments (harvest.env.row)
GROUND_CELL_M = 2.0         # ground cell size: PhysX collides poorly with triangles tens of metres long
WIRE_SIDES = 6
FACE_M = 0.05               # max wood face width: a face with a corner this far beyond REACH_M is out of reach
LEAF_REACH_M = 0.25         # a leaf whose stalk is farther than this from an apple centre cannot reach the apple body
LEAF_MARGIN_M = 0.002       # a leaf within this distance of an apple body is hidden, as in the bank's walls


@dataclass(frozen=True)
class Draws:
    """Ranges a unit is drawn from (lengths in m, angles in degrees): the robot placement, chosen so that the apple
    roots fill the hedge box, and the apples. The defaults are those of the SNAP row."""
    trunk_m: tuple[float, float] = (0.57, 0.62)     # distance of the row axis from the arm root along x
    along_m: tuple[float, float] = (-0.5, 0.5)      # robot position along the row, from the middle tree
    yaw_deg: tuple[float, float] = (-4.0, 4.0)
    lift_m: tuple[float, float] = (0.4, 1.5)       # platform height: the hedge box spans the wall from 0.9 to 2.3 m
    targets: tuple[int, int] = (1, 5)               # apples to pick in the hedge box, both ends included
    # Crop outside the arm's reach, as in a SNAP orchard (Li et al. 2023): apples per square metre of wall in height
    # layers above the ground (bottom, top, density), over each tree's metre of row: 21 per tree, 88 % from 1.0 to 2.5 m
    crop: tuple = ((1.0, 1.75, 12.5), (1.75, 2.5, 12.5), (2.5, 3.0, 5.0))
    load: tuple[float, float] = (0.6, 1.2)          # factor on each tree's crop
    tries: int = 10                                 # placements drawn per unit until one has an apple to pick
    sides: tuple[int, ...] = (1, -1)                # wall sides the robot may work from (`Placement.side`)
    clear_of_scout: bool = False                    # redraw a placement with wood inside the Scout's box


@dataclass(frozen=True)
class Scenery:
    """Visual-only trees around the robot's wall, as in the paper's orchard scenes: more trees of the row
    beyond each end, and rows behind it, with low-poly apples in flat colours (`harvest.row.snap_unit.scenery`)."""
    along: int = 2                  # trees beyond each end of the wall
    rows_behind: int = 1            # rows behind the wall, each as long as the wall plus the trees beyond
    row_spacing_m: float = 3.3      # rows of the real orchard are 3.2 to 3.5 m apart


@dataclass(frozen=True)
class Posts:
    """The two end posts of a wall, where they differ from the bank's: colour and (x, y) cross-section."""
    colour: tuple[float, float, float]
    section_m: tuple[float, float]


@dataclass(frozen=True)
class Orchard:
    """A tree bank and what a unit draws from it."""
    name: str           # kind of its units
    folder: Path        # bank folder
    bank_json: str      # bank file in `folder`
    model: str          # apple model (`bank.MODELS`)
    shown: Path         # file whose /World/Apple is the apple's visual (`harvest.row.unit.visual`)
    leaves: Path        # folder of the per-tree leaf meshes built from the bank (`foliage`)
    draws: Draws
    leaf_gain: float = 2.0          # factor on the bank's leaf texture (`harvest.row.snap_unit.context`): the SNAP
                                    # bank's texture is dark green, and the cameras see the leaves lighter, from below
    crop_in_reach: bool = False     # the crop also hangs within the arm's reach, everywhere outside the hedge box
    hand: picks.Hand = picks.QUIET  # hand turn limits for the plans of the targets
    scenery: Scenery | None = None  # visual-only trees around the wall
    ground: Path | None = None      # ground texture over GROUND_HALF_M; None: that of the sky's bank scene
    posts: Posts | None = None      # end posts; None: the bank's section, colour from harvest.row.snap_unit.LOOKS


SNAP = Orchard("snap", bank.SNAP, "bank_v4.json", "apple0", bank.ASSETS / "usd" / "apple0.usda",
               bank.ASSETS / "snap_leaves", Draws())
# The hard row: spindles modelled on a real orchard, fully grown (long laterals, many leaves) by the bank's generator,
# worked from their pruned +y side. The platform goes up to 1.4 m, so that the hedge box spans the trees from 0.5 to
# 2.2 m, where their crop hangs (0.4-2.4 m); above 0.75 m a lateral may enter the Scout's box, and such a placement is
# drawn again. In the hedge box hang only apples with a plan, all of them targets, as many as the trees allow; around
# it, also within the arm's reach, the crop hangs static: its layers give 50 to 76 apples per tree (load 0.8-1.2 on the
# bank's 0.85 m spacing), close to the real orchard's 52 to 79. The expert's hand may turn further here
# (`picks.FREE`): with the default hand, branches and other apples block too many approaches. The ground is patchy
# grass in the colour of the real orchard, without the mowing stripes of the scene bank's ground; the end posts are
# thin and light concrete, as in the real orchard.
HARD_GROUND = bank.SPINDLES / "textures" / "ground_grass.png"
HARD_POSTS = Posts(colour=(0.70, 0.69, 0.66), section_m=(0.07, 0.07))
HARD_DRAWS = Draws(trunk_m=(0.62, 0.75), along_m=(-0.46, 0.46), lift_m=(0.0, 1.4), targets=(16, 16),
                   crop=((0.4, 1.0, 40.0), (1.0, 1.8, 45.0), (1.8, 2.4, 25.0)), load=(0.8, 1.2), tries=30, sides=(1,),
                   clear_of_scout=True)
HARD = Orchard("hard", bank.SPINDLES, "bank_d_v1.json", "fuji", bank.SPINDLES / "apple" / "fuji.usda",
               bank.ASSETS / "spindle_leaves", HARD_DRAWS, leaf_gain=1.0, crop_in_reach=True, hand=picks.FREE,
               scenery=Scenery(), ground=HARD_GROUND, posts=HARD_POSTS)
ORCHARDS = {orchard.name: orchard for orchard in (SNAP, HARD)}


@dataclass(frozen=True)
class Placement:
    orchard: str                # key of ORCHARDS
    split: str                  # "collection" or "evaluation": the bank trees it uses
    trees: tuple[str, ...]      # in order along the wall's x
    side: int                   # +1 or -1: the wall side the robot works from
    trunk_m: float
    along_m: float
    yaw_deg: float              # robot rotation to the left
    lift_m: float
    sky: int                    # scene of the scene bank that provides the sky and ground, one of bank.SCENES
    apple_seed: int             # seed of the apple draws

    def matrix(self) -> np.ndarray:
        """(4, 4) transform from the wall frame to the world, acting on columns."""
        yaw = Rotation.from_euler("z", -self.yaw_deg, degrees=True).as_matrix()
        out = np.eye(4)
        out[:3, :3] = yaw @ Rotation.from_euler("z", 90.0 * self.side, degrees=True).as_matrix()
        out[:3, 3] = yaw @ [self.trunk_m, -self.side * self.along_m, -self.lift_m]
        return out


@dataclass(frozen=True)
class Tree:
    name: str               # tree_NN
    usd: str                # its tree.usdc
    wood: Mesh              # both bark meshes joined, in the tree frame
    stake: Mesh
    points: list            # points of tree.json
    leaf_origin: np.ndarray     # (L, 3)
    leaf_turn: np.ndarray       # (L, 3, 3)
    leaf_size: np.ndarray       # (L, 3) instancer scales
    leaf_shape: np.ndarray      # (L,) prototype index of each leaf
    shapes: np.ndarray          # (S, P, 3) prototype points: vertices, and the midpoints of edges and faces
    leaf_faces: int             # face count of every prototype

    def leaves(self, ids: np.ndarray) -> np.ndarray:
        """(len(ids), P, 3) points of these leaves, in the tree frame."""
        local = self.shapes[self.leaf_shape[ids]] * self.leaf_size[ids, None]
        return self.leaf_origin[ids, None] + np.einsum("lij,lpj->lpi", self.leaf_turn[ids], local)

    def faces(self, ids) -> np.ndarray:
        """Face indices of these leaves in the tree's foliage mesh (`foliage`)."""
        ids = np.asarray(sorted(ids), dtype=np.int32)
        return (ids[:, None] * self.leaf_faces + np.arange(self.leaf_faces, dtype=np.int32)).ravel()


@dataclass
class Wall:
    """Three trees in front of the robot. The colliders (`wood`, `infrastructure`, `ground`) are in the world frame,
    the visual-only meshes (`wires`, `posts`, `ground_shown`) in the wall frame; `solid` holds everything apples must
    keep clear of."""
    placement: Placement
    trees: list[str]
    to_world: np.ndarray            # (4, 4) from the wall frame
    wood: list[Mesh]                # wood of each tree within the arm's reach
    infrastructure: list[Mesh]      # stakes, wires and posts within reach
    ground: Mesh
    wires: list[Mesh]
    posts: list[Mesh]
    ground_shown: Mesh
    solid: clearance.Obstacles      # all wood, stakes, wires and posts
    in_scout: bool                  # some wood or stake inside the Scout's box (`clearance.scout_box`)
    apples: list[Apple] = field(default_factory=list)      # hanging apples, placed by `harvest.row.snap_unit`

    @property
    def orchard(self) -> Orchard:
        return ORCHARDS[self.placement.orchard]

    def tree_to_world(self, k: int) -> np.ndarray:
        """(4, 4) from the frame of tree k to the world."""
        return self.to_world @ along(offset(self.orchard, k, len(self.trees)))


@cache
def bank_file(orchard: Orchard) -> dict:
    return json.loads((orchard.folder / orchard.bank_json).read_text())


def splits(orchard: Orchard) -> dict[str, tuple[str, ...]]:
    """Bank trees for the datasets ("collection") and for the evaluation only ("evaluation")."""
    return {split: tuple(names) for split, names in bank_file(orchard)["split"].items()}


def number(tree_name: str) -> int:
    return int(tree_name.split("_")[1])


def offset(orchard: Orchard, k: int, trees: int) -> float:
    """x of tree k of `trees` in the wall frame, with the middle tree at 0."""
    return bank_file(orchard)["spacing_m"] * (k - (trees - 1) / 2)


def along(x: float) -> np.ndarray:
    """(4, 4) translation along the wall's x."""
    out = np.eye(4)
    out[0, 3] = x
    return out


def mesh(stage: Usd.Stage, path: str) -> Mesh:
    prim = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    return Mesh(np.asarray(prim.GetPointsAttr().Get(), dtype=np.float32),
                np.asarray(prim.GetFaceVertexCountsAttr().Get()), np.asarray(prim.GetFaceVertexIndicesAttr().Get()))


def joined(meshes: list[Mesh]) -> Mesh:
    starts = np.cumsum([0] + [len(m.points) for m in meshes[:-1]])
    return Mesh(np.concatenate([m.points for m in meshes]), np.concatenate([m.counts for m in meshes]),
                np.concatenate([m.indices + s for m, s in zip(meshes, starts)]))


def moved(m: Mesh, matrix: np.ndarray) -> Mesh:
    """The mesh `m` transformed by `matrix` (4, 4)."""
    return Mesh((m.points @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32), m.counts, m.indices)


def refined(grid: np.ndarray) -> np.ndarray:
    """(R, C, 3) to (2R - 1, 2C - 1, 3): a leaf's vertices plus the midpoints of its edges and faces."""
    for axis in (0, 1):
        a = np.moveaxis(grid, axis, 0)
        b = np.empty((2 * len(a) - 1, *a.shape[1:]))
        b[::2], b[1::2] = a, (a[:-1] + a[1:]) / 2
        grid = np.moveaxis(b, 0, axis)
    return grid


@cache
def tree(orchard: Orchard, name: str) -> Tree:
    """A tree of the orchard's bank, read from its files."""
    entry = next(t for t in bank_file(orchard)["trees"] if t["name"] == name)
    folder = orchard.folder / entry["folder"]
    stage = Usd.Stage.Open(str(folder / "tree.usdc"))
    leaves = UsdGeom.PointInstancer(stage.GetPrimAtPath(bank_file(orchard)["leaves"]["prim"]))
    ids = list(leaves.GetIdsAttr().Get())
    assert ids == list(range(len(leaves.GetPositionsAttr().Get()))), f"{name}: its leaves' ids are not 0 ... L - 1"
    prototypes = [mesh(stage, p) for p in leaves.GetPrototypesRel().GetTargets()]
    assert len({len(p.counts) for p in prototypes}) == 1, f"{name}: leaves of different numbers of faces"
    # the bank writes each prototype as a grid: rows along the blade, five points across it
    shapes = np.array([refined(p.points.astype(float).reshape(-1, 5, 3)).reshape(-1, 3) for p in prototypes])
    turns = [[q.GetReal(), *q.GetImaginary()] for q in leaves.GetOrientationsAttr().Get()]
    points = json.loads((folder / "tree.json").read_text())["points"]
    assert all(point["id"] == i for i, point in enumerate(points)), f"{name}: a point's id differs from its index"
    return Tree(name, str(folder / "tree.usdc"),
                joined([mesh(stage, f"/Tree/Wood/{bark}") for bark in ("trunk_bark", "twig_bark")]),
                mesh(stage, "/Tree/Stake"), points,
                np.asarray(leaves.GetPositionsAttr().Get(), dtype=float),
                Rotation.from_quat(turns, scalar_first=True).as_matrix(),
                np.asarray(leaves.GetScalesAttr().Get(), dtype=float), np.asarray(leaves.GetProtoIndicesAttr().Get()),
                shapes, len(prototypes[0].counts))


def foliage(orchard: Orchard, name: str) -> Path:
    """File of the tree's leaves as one mesh, in the tree frame. It is written from the bank's instancer if missing or
    older than the tree file (through a temporary file, so that parallel builders never read a partial one), and
    reused otherwise."""
    path, t = orchard.leaves / f"{name}.usdc", tree(orchard, name)
    if path.exists() and path.stat().st_mtime >= Path(t.usd).stat().st_mtime:
        return path
    stage = Usd.Stage.Open(t.usd)
    instancer = UsdGeom.PointInstancer(stage.GetPrimAtPath(bank_file(orchard)["leaves"]["prim"]))
    prototypes = [UsdGeom.Mesh(stage.GetPrimAtPath(p)) for p in instancer.GetPrototypesRel().GetTargets()]
    points = [np.asarray(p.GetPointsAttr().Get(), dtype=float) for p in prototypes]
    normals = [np.asarray(p.GetNormalsAttr().Get(), dtype=float) for p in prototypes]
    st = [np.asarray(UsdGeom.PrimvarsAPI(p).GetPrimvar("st").Get(), dtype=float) for p in prototypes]
    faces = [mesh(stage, str(p.GetPath())) for p in prototypes]
    starts = np.cumsum([0] + [len(points[s]) for s in t.leaf_shape[:-1]])
    orchard.leaves.mkdir(exist_ok=True)
    out = Usd.Stage.CreateNew(str(path.with_suffix(f".{os.getpid()}.usdc")))
    UsdGeom.SetStageMetersPerUnit(out, 1.0)
    UsdGeom.SetStageUpAxis(out, UsdGeom.Tokens.z)
    leaves = UsdGeom.Mesh.Define(out, "/Foliage")
    out.SetDefaultPrim(leaves.GetPrim())
    every = np.concatenate([t.leaf_origin[k] + (points[s] * t.leaf_size[k]) @ t.leaf_turn[k].T
                            for k, s in enumerate(t.leaf_shape)]).astype(np.float32)
    leaves.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(every))
    leaves.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.concatenate(
        [normals[s] @ t.leaf_turn[k].T for k, s in enumerate(t.leaf_shape)]).astype(np.float32)))
    leaves.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    leaves.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.concatenate([faces[s].counts for s in t.leaf_shape])
                                                            .astype(np.int32)))
    leaves.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.concatenate(
        [faces[s].indices + start for s, start in zip(t.leaf_shape, starts)]).astype(np.int32)))
    leaves.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    leaves.CreateDoubleSidedAttr(True)
    leaves.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([every.min(axis=0), every.max(axis=0)])))
    UsdGeom.PrimvarsAPI(leaves).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        Vt.Vec2fArray.FromNumpy(np.concatenate([st[s] for s in t.leaf_shape]).astype(np.float32)))
    out.Save()
    os.replace(path.with_suffix(f".{os.getpid()}.usdc"), path)
    return path


def draws(orchard: Orchard, seed: int, index: int, split: str):
    """Placements of unit `index` of `split` drawn with `seed`, in sequence: the first, then further ones while the
    unit has no apple to pick."""
    rng, ranges = np.random.default_rng([seed, index]), orchard.draws
    while True:
        trees = tuple(str(name) for name in rng.choice(splits(orchard)[split], 3, replace=False))
        side = int(rng.choice(ranges.sides))
        trunk, along, yaw, lift = (float(rng.uniform(lo, hi)) for lo, hi in (
            ranges.trunk_m, ranges.along_m, ranges.yaw_deg, ranges.lift_m))
        yield Placement(orchard.name, split, trees, side, trunk, along, yaw, lift, int(rng.choice(bank.SCENES)),
                        int(rng.integers(2**31)))


def tube(a, b, radius: float, sides: int) -> Mesh:
    """A straight open-ended tube from a (3,) to b (3,): a wire."""
    axis = np.subtract(b, a) / np.linalg.norm(np.subtract(b, a))
    u = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    angles = np.arange(sides) * 2 * np.pi / sides
    ring = radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * np.cross(axis, u))
    k = np.arange(sides)
    quads = np.stack([k, (k + 1) % sides, sides + (k + 1) % sides, sides + k], axis=1)
    return Mesh(np.concatenate([np.add(a, ring), np.add(b, ring)]).astype(np.float32), np.full(sides, 4), quads.ravel())


def infrastructure(orchard: Orchard, trees: int) -> tuple[list[Mesh], list[Mesh]]:
    """Wires and posts of a wall of `trees` trees, in the wall frame (as in the bank file)."""
    wires, posts = bank_file(orchard)["wires"], bank_file(orchard)["posts"]
    end = bank_file(orchard)["spacing_m"] * trees / 2       # half a spacing beyond each end tree
    half = np.array(orchard.posts.section_m if orchard.posts else posts["section_m"]) / 2
    across, height = posts["across_m"], posts["height_m"]
    post_meshes = [clearance.box_mesh((x - half[0], across - half[1], -0.05), (x + half[0], across + half[1], height))
                   for x in (-end, end)]
    wire_meshes = [tube((-end, wires["across_m"], z), (end, wires["across_m"], z), wires["radius_m"], WIRE_SIDES)
                   for z in wires["heights_m"]]
    return wire_meshes, post_meshes


def ground() -> Mesh:
    """The orchard ground: a square around the wall origin, split into cells, in the wall frame."""
    n = round(2 * GROUND_HALF_M / GROUND_CELL_M)
    edges = np.linspace(-GROUND_HALF_M, GROUND_HALF_M, n + 1)
    x, y = np.meshgrid(edges, edges, indexing="ij")
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    corner = (i * (n + 1) + j).ravel()
    quads = np.stack([corner, corner + n + 1, corner + n + 2, corner + 1], axis=1)      # counterclockwise from above
    return Mesh(np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1).astype(np.float32), np.full(n * n, 4),
                quads.ravel())


def within_reach(m: Mesh) -> Mesh | None:
    """Faces of `m` (world) that may come within REACH_M of the arm root, or None."""
    near = np.linalg.norm(m.points - ARM_ROOT, axis=1) <= REACH_M + FACE_M
    starts = np.cumsum(m.counts) - m.counts
    keep = np.maximum.reduceat(near[m.indices], starts) if len(m.counts) else np.zeros(0, bool)
    if not keep.any():
        return None
    corners = np.repeat(keep, m.counts)
    used, indices = np.unique(m.indices[corners], return_inverse=True)
    return Mesh(m.points[used], m.counts[keep], indices.astype(m.indices.dtype))


def place(placement: Placement) -> Wall:
    """Wall of `placement` in front of the robot, without apples."""
    orchard = ORCHARDS[placement.orchard]
    to_world, trees = placement.matrix(), [tree(orchard, name) for name in placement.trees]
    to_trees = [to_world @ along(offset(orchard, k, len(trees))) for k in range(len(trees))]
    wood = [moved(t.wood, m) for t, m in zip(trees, to_trees)]
    stakes = [moved(t.stake, m) for t, m in zip(trees, to_trees)]
    wires, posts = infrastructure(orchard, len(trees))
    structure = stakes + [moved(m, to_world) for m in wires + posts]
    lo, hi = clearance.scout_box()
    in_scout = any(((m.points >= lo) & (m.points <= hi)).all(axis=1).any() for m in wood + stakes)
    reached, floor = [within_reach(m) for m in wood], ground()
    return Wall(placement, list(placement.trees), to_world, [m for m in reached if m is not None],
                [m for m in structure if bank.within_reach(m.points)], moved(floor, to_world), wires, posts, floor,
                clearance.Obstacles(wood + structure), bool(in_scout))


def apple(wall: Wall, k: int, point: dict, scale: float, twist: float, texture: str | None) -> Apple:
    """The orchard's apple at this scale, hung at a point of tree k of the wall and twisted by `twist` (radians)
    about its stalk, with its socket on the point's anchor. Named t<tree number>_p<point id>."""
    to_world = wall.tree_to_world(k)
    hang = Rotation.from_quat(point["quaternion_wxyz"], scalar_first=True) * Rotation.from_euler("z", twist)
    turn = to_world[:3, :3] @ hang.as_matrix()
    anchor = to_world[:3, :3] @ point["anchor"] + to_world[:3, 3]
    return Apple(f"t{number(wall.trees[k]):02d}_p{point['id']:03d}", "/World/Apple",
                 anchor - turn @ (scale * np.array(SOCKET_M)), turn, scale, wall.orchard.model, texture)


def listed(wall: Wall, apples: list[Apple]) -> list[set[int]]:
    """For each tree of the wall, the leaves listed by the points where `apples` hang."""
    out = [set() for _ in wall.trees]
    for a in apples:
        tree_number, point = (int(part[1:]) for part in a.name.split("_"))
        k = [number(name) for name in wall.trees].index(tree_number)
        out[k] |= set(tree(wall.orchard, wall.trees[k]).points[point]["leaves"])
    return out


def crossed(wall: Wall, apples: list[Apple]) -> list[set[int]]:
    """For each tree of the wall, the leaves within LEAF_MARGIN_M of the body of any of `apples`, testing each leaf's
    vertices and edge and face midpoints against the planes of the body hull."""
    out = []
    for k, name in enumerate(wall.trees):
        t, to_world, hit = tree(wall.orchard, name), wall.tree_to_world(k), set()
        origins = t.leaf_origin @ to_world[:3, :3].T + to_world[:3, 3]
        for a in apples:
            near = np.flatnonzero(np.linalg.norm(origins - (a.position + a.rotation @ a.centre), axis=1) < LEAF_REACH_M)
            if len(near):
                points = t.leaves(near) @ to_world[:3, :3].T + to_world[:3, 3]
                planes = ConvexHull(a.body()).equations             # (F, 4): n . x + d <= 0 inside
                depth = (points @ planes[:, :3].T + planes[:, 3]).max(axis=-1).min(axis=-1)
                hit |= set(near[depth < LEAF_MARGIN_M].tolist())
        out.append(hit)
    return out
