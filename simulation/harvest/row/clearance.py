"""Clearance between the arm and a unit's scene, at a joint pose and along a joint path. CPU only: pxr, numpy, coal.

The arm is modelled by the collision meshes of the robot USD, each as its convex hull (as PhysX cooks them): the base,
link1 to link6 with the wrist camera and its mount, and the two fingers at a given opening. The USD joints place
them, so they match the simulator. The scene is meshes (`bank.Mesh`, used as triangles: wood, posts, ground,
platform) and convex hulls (apples). Everything is in the unit's world frame (`bank`), with the arm root at ARM_ROOT.

A path is a list of waypoints (six joints and the finger opening), linear between consecutive ones. `sweep` certifies
it by conservative advancement: from a sample with slack s (distance minus margin), the next sample is placed where
no point can have moved more than s, since joint i moves any point of the arm, or of an apple in the hand, at most
levers()[i] metres per radian (an analytic bound from the chain lengths, not a sampled one). Between two samples the
arm may come at most STEP_M closer than certified.
"""
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import coal
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from harvest import joints
from harvest import kinematics as kin
from harvest.row.bank import ARM_ROOT, Mesh
from harvest.stems import BASKET_INSET_M, BASKET_PRIM

ROBOT_USD = Path(__file__).parents[1] / "assets" / "usd" / "Final_PiperAndScout_v2.usd"
ROBOT = "/Environment/piper_camera"
ARM_BASE = f"{ROBOT}/arm_base"
BASKET = f"{ROBOT}/{BASKET_PRIM}"   # basket prim; harvest.env.mdp finds its cavity the same way (harvest.stems)
OPEN_M = joints.FINGER_OPEN_M       # travel of each finger with the gripper open
FINGER_TRAVEL_M = 0.05              # maximum finger travel
CARRY_M = 0.075                     # a held apple lies within this distance of the fingertips (7.1 cm at scale 1)
CUTOFF_M = 0.05                     # distances beyond this are not computed and read as CUTOFF_M
STEP_M = 0.0005                     # a path may come this much closer than certified between two samples


def matrix(position, rotation) -> np.ndarray:
    """(4, 4) acting on columns, from a USD translation and quaternion."""
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat([rotation.GetReal(), *rotation.GetImaginary()], scalar_first=True).as_matrix()
    out[:3, 3] = position
    return out


def convex(points: np.ndarray) -> coal.Convex:
    vertices = coal.StdVec_Vec3s()
    for p in np.asarray(points, dtype=float):
        vertices.append(p)
    return coal.Convex.convexHull(vertices, True, "Qt")


def triangles(mesh: Mesh) -> np.ndarray:
    """(T, 3) faces of `mesh` split into triangle fans."""
    starts = np.cumsum(mesh.counts) - mesh.counts
    return np.concatenate([mesh.indices[np.stack([starts, starts + k, starts + k + 1], axis=1)[mesh.counts > k + 1]]
                           for k in range(1, mesh.counts.max() - 1)])


def bvh(mesh: Mesh) -> coal.BVHModelOBBRSS:
    model = coal.BVHModelOBBRSS()
    model.beginModel(0, len(mesh.points))
    model.addVertices(mesh.points.astype(float))
    model.addTriangles(triangles(mesh))
    model.endModel()
    return model


def box_mesh(lo, hi) -> Mesh:
    """An axis-aligned box from corner `lo` (3,) to corner `hi` (3,), as a mesh of six quads."""
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return Mesh(corners.astype(np.float32), np.full(6, 4), np.ravel(faces))


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str             # body paths
    child: str
    before: np.ndarray      # (4, 4) joint frame in the parent body frame
    after: np.ndarray       # (4, 4) child body frame in the joint frame
    kind: str               # "revolute", "prismatic" or "fixed"
    axis: int


@dataclass(frozen=True)
class Part:
    label: str
    geom: coal.CollisionGeometry
    place: coal.Transform3s
    lo: np.ndarray          # (3,) world bounding box
    hi: np.ndarray


class Arm:
    """Robot collision hulls on the USD joints. `frames` and `parts` take a waypoint: six joints and the opening."""

    def __init__(self):
        stage, cache_ = Usd.Stage.Open(str(ROBOT_USD)), UsdGeom.XformCache()
        world = lambda prim: np.asarray(cache_.GetLocalToWorldTransform(prim)).T     # noqa: E731
        found = []
        for prim in stage.Traverse():
            joint = UsdPhysics.Joint(prim)
            if prim.IsA(UsdPhysics.Joint) and joint.GetBody0Rel().GetTargets():
                kind = "revolute" if prim.IsA(UsdPhysics.RevoluteJoint) else \
                    "prismatic" if prim.IsA(UsdPhysics.PrismaticJoint) else "fixed"
                axis = prim.GetAttribute("physics:axis").Get()
                found.append(Joint(prim.GetName(), str(joint.GetBody0Rel().GetTargets()[0]),
                                   str(joint.GetBody1Rel().GetTargets()[0]),
                                   matrix(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                                   np.linalg.inv(matrix(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())),
                                   kind, "XYZ".index(axis) if axis else 0))
        self.roots = {ARM_BASE: world(stage.GetPrimAtPath(ARM_BASE))}     # root of the arm chain, fixed on the Scout
        self.joints, solved = [], {ARM_BASE}
        while ready := [j for j in found if j.parent in solved and j not in self.joints]:    # parents before children
            self.joints += ready
            solved |= {j.child for j in ready}
        assert len(self.joints) == 9, f"{ROBOT_USD.name}: {len(self.joints)} joints under the arm's base, not 9"
        self.hulls = []     # (label, body, convex shape, corners), shape and corners in the body frame
        for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT), Usd.TraverseInstanceProxies()):
            path = str(prim.GetPath())
            if "/collisions/" in path and (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
                body = f"{ROBOT}/{path[len(ROBOT) + 1:].split('/')[0]}"
                points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float) if prim.IsA(UsdGeom.Mesh) \
                    else (np.indices((2, 2, 2)).reshape(3, -1).T - 0.5) * UsdGeom.Cube(prim).GetSizeAttr().Get()
                local = np.linalg.inv(world(stage.GetPrimAtPath(body))) @ world(prim)
                points = points @ local[:3, :3].T + local[:3, 3]
                label = f"{body.rsplit('/', 1)[1]}:{path.split('/collisions/')[1].split('/')[0]}"
                self.hulls.append((label, body, convex(points), points[ConvexHull(points).vertices]))
        self.hand = f"{ROBOT}/link6"
        tip = np.append(kin.tip(*kin.fk(np.zeros(6))) + ARM_ROOT, 1.0)
        self.tip = (np.linalg.inv(self.frames(np.zeros(7))[self.hand]) @ tip)[:3]      # fingertips in the hand frame

    def frames(self, waypoint) -> dict[str, np.ndarray]:
        """{body: (4, 4) world pose} for a waypoint (7,): six joints, then the travel of each finger."""
        values = {f"joint{i + 1}": v for i, v in enumerate(waypoint[:6])} | {"joint7": waypoint[6], "joint8": -waypoint[6]}
        out = dict(self.roots)
        for j in self.joints:
            move, value = np.eye(4), values.get(j.name, 0.0)
            if j.kind == "revolute":
                c, s = np.cos(value), np.sin(value)
                a, b = [(1, 2), (2, 0), (0, 1)][j.axis]
                move[a, a], move[a, b], move[b, a], move[b, b] = c, -s, s, c
            elif j.kind == "prismatic":
                move[j.axis, 3] = value
            out[j.child] = out[j.parent] @ j.before @ move @ j.after
        return out

    def parts(self, waypoint, only: tuple[str, ...] = ()) -> list[Part]:
        """Hulls placed at a waypoint (7,); with `only`, just those of the named bodies (e.g. "link7")."""
        frames = self.frames(waypoint)
        return [placed(label, geom, corners, frames[body]) for label, body, geom, corners in self.hulls
                if not only or body.rsplit("/", 1)[1] in only]


def placed(label: str, geom: coal.CollisionGeometry, corners: np.ndarray, m: np.ndarray) -> Part:
    """Part for a hull whose corners (V, 3) are in a frame placed in the world by `m` (4, 4)."""
    points = corners @ m[:3, :3].T + m[:3, 3]
    return Part(label, geom, coal.Transform3s(m[:3, :3], m[:3, 3]), points.min(axis=0), points.max(axis=0))


@cache
def arm() -> Arm:
    return Arm()


@cache
def wrist_reach() -> tuple[np.ndarray, float]:
    """Shoulder position (joint2 origin, on the joint1 axis, relative to the arm root) and the maximum distance of the
    joint6 origin from it: the sum of the distances between consecutive joint origins."""
    chain = [next(j for j in arm().joints if j.name == f"joint{i}") for i in range(2, 7)]
    shoulder = arm().frames(np.zeros(7))[chain[0].parent] @ chain[0].before[:, 3]
    return shoulder[:3] - ARM_ROOT, sum(float(np.linalg.norm(k.before[:3, 3] - np.linalg.inv(j.after)[:3, 3]))
                                        for j, k in zip(chain, chain[1:]))


def within_reach(tip, rotation: np.ndarray) -> bool:
    """Whether fingertips at `tip` (3,) relative to the arm root, with hand orientation `rotation` (3, 3), may be
    within reach: the joint6 origin (tip - R @ fingertip point in the hand) must lie within the shoulder's reach. A
    necessary condition, used to skip the inverse kinematics."""
    shoulder, reach = wrist_reach()
    return bool(np.linalg.norm(np.asarray(tip) - rotation @ arm().tip - shoulder) <= reach)


@cache
def levers() -> np.ndarray:
    """(7,) maximum displacement of any point of the arm, or of an apple within CARRY_M of the fingertips: metres per
    radian of each arm joint, then per metre of finger travel. Per radian of a joint, a point moves at most its
    distance from the joint origin, which the chain bounds: the distances between consecutive joint origins, the
    finger travel, and the farthest hull corner of each body from its joint."""
    a = arm()
    corners = {body: np.concatenate([c for _, b, _, c in a.hulls if b == body] or [np.zeros((1, 3))])
               for body in {j.child for j in a.joints}}

    def reach(j: Joint) -> float:
        origin = np.linalg.inv(j.after)[:3, 3]                  # joint origin in the child frame
        out = np.linalg.norm(corners[j.child] - origin, axis=1).max()
        if j.child == a.hand:
            out = max(out, np.linalg.norm(a.tip - origin) + CARRY_M)
        for k in (k for k in a.joints if k.parent == j.child):
            slide = FINGER_TRAVEL_M if k.kind == "prismatic" else 0.0
            out = max(out, np.linalg.norm(k.before[:3, 3] - origin) + slide + reach(k))
        return float(out)
    return np.array([reach(next(j for j in a.joints if j.name == f"joint{i + 1}")) for i in range(6)] + [1.0])


class Obstacles:
    """Static meshes (as triangles) and convex hulls (V, 3), with their bounding boxes."""

    def __init__(self, meshes: list[Mesh] = (), hulls: list[np.ndarray] = ()):
        self.geoms = [bvh(m) for m in meshes] + [convex(h) for h in hulls]
        points = [m.points for m in meshes] + list(hulls)
        self.lo = np.array([p.min(axis=0) for p in points]).reshape(-1, 3)
        self.hi = np.array([p.max(axis=0) for p in points]).reshape(-1, 3)

    def __len__(self):
        return len(self.geoms)

    def distances(self, parts: list[Part]) -> np.ndarray:
        """(N,) minimum distance of each obstacle to any of `parts`, CUTOFF_M if farther (negative: overlap; the
        penetration depth into a mesh is not resolved)."""
        out, here = np.full(len(self), CUTOFF_M), coal.Transform3s()
        for part in parts:
            bound = np.linalg.norm(np.maximum(self.lo - part.hi, 0) + np.maximum(part.lo - self.hi, 0), axis=1)
            for i in np.nonzero(bound < out)[0]:
                d = coal.distance(part.geom, part.place, self.geoms[i], here, coal.DistanceRequest(), coal.DistanceResult())
                out[i] = min(out[i], d)
        return out


def sweep(waypoints: np.ndarray, slack) -> bool:
    """Whether the path through `waypoints` (K, 7), linear between consecutive ones, keeps every value of
    `slack(waypoint)` (a distance minus its margin) at or above 0, sampled by conservative advancement. `slack` is
    called in order along the path, so it may lower a margin as the path proceeds."""
    rates = levers()
    s = np.min(slack(waypoints[0]))
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        rate, done = float(np.abs(b - a) @ rates), 0.0
        while done < 1.0 and s >= 0:
            done = min(1.0, done + max(s, STEP_M) / max(rate, 1e-12))
            s = np.min(slack(a + done * (b - a)))
    return bool(s >= 0)


SCOUT_PRIM = "/Environment/piper_camera/scouAIRLab"     # the Scout under the arm, in ROBOT_USD


@cache
def scout_box() -> np.ndarray:
    """(2, 3) corners of the Scout's bounding box (the bounds of its prim) in the robot frame, which is the world
    frame of a wall (`harvest.row.snap`)."""
    stage = Usd.Stage.Open(str(ROBOT_USD))
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = bounds.ComputeWorldBound(stage.GetPrimAtPath(SCOUT_PRIM)).ComputeAlignedRange()
    return np.array([box.GetMin(), box.GetMax()])


def basket_top() -> np.ndarray:
    """Centre of the top of the basket cavity (3,) relative to the arm root, computed as harvest.env.mdp.basket does."""
    stage = Usd.Stage.Open(str(ROBOT_USD))
    prim = stage.GetPrimAtPath(BASKET)
    to_basket = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim).GetInverse()).T
    boxes = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    corners = np.array([[*boxes.ComputeWorldBound(mesh).ComputeAlignedRange().GetCorner(i), 1.0]
                        for mesh in Usd.PrimRange(prim) if mesh.GetTypeName() == "Mesh" for i in range(8)])
    local = corners @ to_basket.T
    low, high = local[:, :3].min(axis=0) + BASKET_INSET_M[0], local[:, :3].max(axis=0) - BASKET_INSET_M[1]
    top = np.append([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[2]], 1.0)
    return (np.linalg.inv(to_basket) @ top)[:3] - ARM_ROOT
