"""Files of an orchard row unit, and the helpers that write them (`harvest.row.snap_unit` builds the units).
CPU only: pxr, numpy and coal.

A unit is a folder:
- `unit.usdc`: `/Orchard/Context` the wall, `/Orchard/Apples` the static apples, `/Orchard/Physics` the colliders
  (`physics`), copied into the world and invisible: the wood and the static apples within reach, the ground, and the
  posts, wires, drip line and stakes within reach; `/Orchard/Platform` the box the Scout stands on.
- `apples/<name>.usda`, one per movable apple: a rigid body whose `Visual` shows its model (`visual`), with the
  64-corner body hull as collider (`bank.body_hull`, also used for the static apples) and a `socket` where the stem
  holds it (`apple_file`). PhysX derives its mass from the hull.
- `unit.json`: the placement; the movable apples with their poses relative to the arm root (as
  `harvest.scenes.Apple.pose`, but of the model mesh frame), scales, sockets, anchors, and body centre and radius
  (what `picks.as_grasp` and the simulator use to locate an apple, `harvest.row.scenes`); the plan of each apple the
  arm can pick (`record`: `picks.plan`, from home to the certified pull descent and the exit length); why the other
  candidates have none; and the number of colliders of each kind.

Every file outside the unit folder is referenced by its real path (`real`), and unit.json stores the sha256 of each
foliage file whose faces it hides (`harvest.row.snap_unit`): `harvest.row.scenes.load_unit` rejects a unit whose
foliage has changed since the build.

The plans are checked on CPU against the colliders the unit writes, the same shapes PhysX collides (`world`,
`clearance`). A unit is written into a draft folder that is renamed once complete (`drafted`).
"""
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

from harvest.row import bank, clearance, picks
from harvest.row.bank import Apple, Mesh

CONTACT_OFFSET_M = 0.001
SCOUT_XY = ((-0.357, -0.785), (0.342, 0.145))   # m: footprint of the Scout's chassis and wheels (its USD)
PLATFORM_COLOR = (0.35, 0.33, 0.30)
SKINS = {      # per model: the shader under the apple prim that reads the skin, and its input
    "apple0": ("Looks/Apple_Mat/Shader", "inputs:diffuse_texture"),     # in the mesh loaded by apple0.usda
    "fuji": (bank.FUJI_SKIN_SHADER, "inputs:file")}


def real(path) -> str:
    """Absolute path of a file a unit refers to, with any links resolved."""
    return str(Path(path).resolve())


def reach(apple: Apple) -> float:
    """Distance from the arm root at which the level radial hand closes on the apple (m)."""
    return float(np.linalg.norm(picks.way(*picks.as_grasp(apple), (0, 0, 0)).grasp))


def platform_mesh(lift_m: float) -> list[Mesh]:
    """Mesh of the box the Scout stands on; an empty list when the Scout is on the ground."""
    (x0, y0), (x1, y1) = SCOUT_XY
    return [clearance.box_mesh((x0, y0, -lift_m), (x1, y1, 0.0))] if lift_m > 0 else []


def world(wall) -> picks.World:
    """Obstacles that plans on a wall (`harvest.row.snap.Wall`) are checked against, with every apple static; the
    builder then makes the movable ones free (`snap_unit.moving`)."""
    meshes = wall.wood + wall.infrastructure + [wall.ground] + platform_mesh(wall.placement.lift_m)
    return picks.World(clearance.Obstacles(meshes, [a.body() for a in wall.apples]), clearance.Obstacles(hulls=[]),
                       [], {}, {}, picks.basket_way())


def collide(prim: Usd.Prim, approximation: str | None):
    """Make `prim` a collider with the contact offsets shared by all colliders of the unit; a mesh also gets its
    PhysX approximation."""
    UsdPhysics.CollisionAPI.Apply(prim)
    if approximation:
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False).Set(CONTACT_OFFSET_M)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)


def collider_mesh(stage: Usd.Stage, path: str, mesh: Mesh, approximation: str):
    """An invisible collider made of `mesh`."""
    out = UsdGeom.Mesh.Define(stage, path)
    out.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(mesh.points.astype(np.float32)))
    out.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(mesh.counts.astype(np.int32)))
    out.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh.indices.astype(np.int32)))
    out.CreateSubdivisionSchemeAttr("none")
    out.CreateVisibilityAttr("invisible")
    collide(out.GetPrim(), approximation)


def hull_mesh(points: np.ndarray, model: str) -> Mesh:
    """Body hull mesh of a model with its corners at `points` (V, 3), in the order of `bank.body_hull`."""
    faces = bank.body_hull(model)[1]
    return Mesh(points.astype(np.float32), np.full(len(faces), 3), faces.ravel())


def new_stage(path: Path, root: str) -> Usd.Stage:
    """Create a layer whose references are composed without payloads (only apple0.usda has one: its mesh)."""
    stage = Usd.Stage.CreateNew(str(path), load=Usd.Stage.LoadNone)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    return stage


def visual(stage: Usd.Stage, path: str, apple: Apple, source: str) -> UsdGeom.Xform:
    """Visual of an apple at `path`, in the apple frame: its prim in `source` (the orchard's shown apple: the hedge's
    apple0.usda or the Fuji, `snap.Orchard.shown`) scaled from centimetres, with its skin. The apple0.usda apple is a
    rigid body with its own collider; here it is visual only, so its physics schemas are removed. The skin is set on
    the shader input given by SKINS."""
    out = UsdGeom.Xform.Define(stage, path)
    out.GetPrim().GetReferences().AddReference(real(source), apple.prim)
    out.GetPrim().SetInstanceable(False)     # an instanceable prim would ignore the skin set below
    out.ClearXformOpOrder()                  # replace the source's apple pose with the body's
    out.AddScaleOp(opSuffix="centimetres").Set(Gf.Vec3f(0.01 * apple.scale))
    for part in Usd.PrimRange(out.GetPrim(), Usd.PrimAllPrimsPredicate):
        schemas = part.GetMetadata("apiSchemas")        # all schemas: pxr without Isaac does not know PhysX schemas
        for schema in schemas.GetAddedOrExplicitItems() if schemas else ():
            if schema.startswith(("Physics", "Physx")):
                part.RemoveAppliedSchema(schema)
    if apple.texture:
        shader, name = SKINS[apple.model]
        skin = stage.OverridePrim(f"{path}/{shader}").CreateAttribute(name, Sdf.ValueTypeNames.Asset, custom=False)
        skin.Set(Sdf.AssetPath(real(bank.ASSETS / apple.texture)))
    return out


def apple_file(path: Path, apple: Apple, source: str):
    """Write the file of a movable apple, in its model frame and in metres, showing its prim in `source`."""
    stage = new_stage(path, "/World")
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, "/World/Apple").GetPrim())
    visual(stage, "/World/Apple/Visual", apple, source)
    collider_mesh(stage, "/World/Apple/Collider", hull_mesh(0.01 * apple.scale * bank.body_hull(apple.model)[0],
                                                            apple.model), "convexHull")
    UsdGeom.Xform.Define(stage, "/World/Apple/socket").AddTranslateOp().Set(Gf.Vec3d(*apple.socket))
    stage.Save()


def platform(stage: Usd.Stage, lift_m: float):
    """Box under the Scout, from the orchard ground (lift_m down) to the Scout's wheels."""
    (x0, y0), (x1, y1) = SCOUT_XY
    box = UsdGeom.Cube.Define(stage, "/Orchard/Platform")
    box.CreateSizeAttr(1.0)
    box.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, -lift_m / 2))
    box.AddScaleOp().Set(Gf.Vec3f(x1 - x0, y1 - y0, lift_m))
    box.CreateDisplayColorAttr([PLATFORM_COLOR])
    collide(box.GetPrim(), None)


def pick_record(plan: picks.Plan) -> dict:
    """Plan record for unit.json, rounded to the micrometre: the expert recomputes its straight lines from it."""
    r = lambda values: np.round(np.asarray(values, dtype=float), 6).tolist()      # noqa: E731
    return {"direction": list(plan.direction), "hand": r(plan.hand), "pregrasp": r(plan.pregrasp),
            "grasp": r(plan.grasp), "yaw": round(plan.yaw, 6), "stops": r(plan.stops), "side": r(plan.side),
            "descent_m": plan.descent_m, "retreat_share": plan.retreat_share}


def physics(stage: Usd.Stage, wall, moved: set[str]) -> dict:
    """Write the colliders of a wall (`harvest.row.snap.Wall`) under /Orchard/Physics, and the platform: the wood,
    the bodies of the static apples within reach, the ground and the infrastructure. Returns the count of each kind."""
    still_bodies = [hull_mesh(a.body(), a.model) for a in wall.apples if a.name not in moved]
    colliders = {"wood": wall.wood, "still_apple": [m for m in still_bodies if bank.within_reach(m.points)],
                 "ground": [wall.ground], "infrastructure": wall.infrastructure}
    for kind, meshes in colliders.items():
        approximation = "convexHull" if kind == "still_apple" else "none"      # "none": the triangles themselves
        for i, mesh in enumerate(meshes):
            collider_mesh(stage, f"/Orchard/Physics/{kind}_{i:04d}", mesh, approximation)
    if wall.placement.lift_m > 0:
        platform(stage, wall.placement.lift_m)
    return {kind: len(m) for kind, m in colliders.items()} | {"platform": int(wall.placement.lift_m > 0)}


def record(apple: Apple, plans: dict) -> dict:
    """Record of a movable apple for unit.json."""
    return ({"name": apple.name, "prim": apple.prim, "usd": f"apples/{apple.name}.usda", "pose": apple.pose(),
             "scale": apple.scale, "socket": apple.socket.tolist(), "anchor": (apple.anchor - bank.ARM_ROOT).tolist(),
             "centre": apple.centre.tolist(), "radius": apple.radius}
            | ({"pick": pick_record(plans[apple.name])} if apple.name in plans else {}))


@contextmanager
def drafted(out: Path):
    """Yield a draft folder for the unit `out`, renamed to `out` once the unit is complete: an interrupted build
    leaves only a hidden draft, .unit_<i>.<pid>, which no unit reader (unit_*) picks up. `out` must not exist."""
    assert not out.exists(), f"{out} already exists"
    draft = out.with_name(f".{out.name}.{os.getpid()}")
    draft.mkdir(parents=True)
    yield draft
    draft.rename(out)


