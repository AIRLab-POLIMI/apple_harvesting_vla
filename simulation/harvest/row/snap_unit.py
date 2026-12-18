"""Build a unit of the SNAP row or of the hard row: the wall in front of the robot (`snap`), the apples hung on it and
the plan of each apple the arm is to pick, written in the row unit format (`harvest.row.unit`), which the row
environment, collection, check and evaluation use unchanged. CPU only: pxr, numpy and coal.

The apples use the orchard's model (`snap.Orchard`: the hedge's apple0.usda, or the Fuji) at points of the wall's
trees, each with a scale from the bank's palette that its point allows and a twist about its stalk. In the SNAP row
all apples share one hedge skin, drawn per unit as the hedge draws one per scene, from the list in bank_v4.json (the
same list as `collect.sample.HEDGE_V1.textures`, kept in sync by hand); in the hard row each Fuji gets one of
FUJI_SKINS (`bank.skin`). Every apple within the arm's reach is to be picked, in the hard row only those in the hedge
box; so two kinds of apple hang (`hang`):
- the crop, at points out of the arm's reach (where the level radial hand would close beyond `bank.REACH_M`), or in
  the hard row at every point outside the hedge box (`snap.Orchard.crop_in_reach`), as distractors: in each layer of
  the orchard's crop (`snap.Draws.crop`) of each tree, as many apples as the density gives over the tree's length of
  row, times the tree's load. They are static, and those the arm may touch collide;
- the targets, as many as drawn from the orchard's range (1 to 5 in the SNAP row; in the hard row as many as the
  points allow, up to the row's 16 slots), at points where the apple root falls in the box where the hedge draws its
  apples (HEDGE_V1.spawn_lo, spawn_hi). Points are tried in random order until that number is reached: an apple
  becomes a target if it keeps its gaps, `picks.plan` finds its plan with the targets so far hanging, and their plans
  still pass with it hanging (`again`). The targets are the unit's movable apples; each rejection reason is kept.
Each apple keeps HEDGE_V1.min_gap_m from the other apples and GAP_M from the wall's wood, stakes, wires and posts:
the bank keeps its points that far from their own tree, and here the neighbouring trees count as well.

The leaves that cross an apple are hidden as holes in their tree's foliage (`snap.foliage`): the leaves listed by its
point, and the leaves of any tree that come within `snap.LEAF_MARGIN_M` of its body.

unit.usdc: `/Orchard/Context` is the wall, placed with three ops: the trees (the bank files, with the foliage mesh as
leaves), the wires, the posts and the ground, with the ground texture of the bank scene that provides the unit's
sky; `/Orchard/Apples` holds the static apples, in the world frame; `/Orchard/Physics` and `/Orchard/Platform` are
written by `unit.physics`. unit.json follows the row unit format, with the orchard as "kind", the apple model and
skin, the number of targets drawn, each tree's load and crop, the static apples, the rejected points, the hidden
leaves and the sha256 of each foliage file they are hidden in; its "scene" is the bank scene of the sky
(`bank.sky`). Every file is referenced by its real path (`unit.real`).
"""
import itertools
import json
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from scipy.spatial.transform import Rotation

from harvest.collect.sample import HEDGE_V1 as HEDGE
from harvest.row import bank, clearance, picks, snap, unit
from harvest.row import scenes as rows
from harvest.row.bank import Apple, Mesh

GAP_M = 0.003               # minimum gap from an apple to the wall's wood, stakes, wires and posts: the bank's gap_m
APART_M = 0.15              # two apples whose centres are farther apart than this cannot touch
LOOKS = {   # materials of the wall besides its trees, as in the bank's walls
    "wire": {"colour": (0.55, 0.56, 0.57), "roughness": 0.35, "metallic": 1.0},
    "post": {"colour": (0.15, 0.145, 0.135), "roughness": 0.9}}
GROUND_ROUGHNESS = 0.95     # ground roughness of the scene bank's scenes
GROUND_TEXTURE = "textures/ground_color.png"     # in the folder of a scene of the scene bank: 60 m across


class Hanging(NamedTuple):
    texture: str | None     # skin shared by all apples, drawn per unit; None: the model's own, or one skin per Fuji
    wanted: int             # number of targets drawn; fewer are placed if the points run out
    targets: list[Apple]    # in the order they were added
    plans: dict             # name -> picks.Plan
    others: list[Apple]     # the static crop: out of reach, or in the hard row around the box
    refused: dict           # name of a tried apple that does not hang -> reason
    crop: dict              # tree -> its load, and the number of static apples its layers asked for and got


def centre(apple: Apple) -> np.ndarray:
    return apple.position + apple.rotation @ apple.centre


def gap(apple: Apple, obstacles: clearance.Obstacles) -> float:
    """Distance from the apple body to the nearest of `obstacles` (clearance.CUTOFF_M if none is that close)."""
    body = apple.body()
    hull = clearance.placed("apple", clearance.convex(body), body, np.eye(4))
    return float(obstacles.distances([hull]).min(initial=clearance.CUTOFF_M))


def fits(apple: Apple, wall: snap.Wall, hung: list[Apple]) -> str | None:
    """Reason the apple cannot hang on the wall among `hung` ("apple" or "wood"), or None."""
    near = [a.body() for a in hung if np.linalg.norm(centre(a) - centre(apple)) < APART_M]
    if gap(apple, clearance.Obstacles(hulls=near)) < HEDGE.min_gap_m:
        return "apple"
    return "wood" if gap(apple, wall.solid) < GAP_M else None


def layer(wall: snap.Wall, apple: Apple) -> int | None:
    """Crop layer of the apple, by the height of its centre above the orchard ground."""
    height = centre(apple)[2] + wall.placement.lift_m
    return next((i for i, (bottom, top, _) in enumerate(wall.orchard.draws.crop) if bottom <= height < top), None)


def in_box(apple: Apple) -> bool:
    """Whether the apple root lies in the box where the hedge draws its apple roots."""
    root = apple.position - bank.ARM_ROOT
    return bool(((root >= HEDGE.spawn_lo) & (root <= HEDGE.spawn_hi)).all())


def moving(still: picks.World, apples: list[Apple]) -> picks.World:
    """`still` (a World without movable apples) with these apples made movable."""
    names, by_name = sorted(a.name for a in apples), {a.name: a for a in apples}
    return replace(still, moving=clearance.Obstacles(hulls=[by_name[n].body() for n in names]), names=names,
                   hulls={n: by_name[n].body() for n in names}, roots={n: picks.as_grasp(by_name[n]) for n in names})


def again(world: picks.World, name: str, plan: picks.Plan, hand: picks.Hand) -> picks.Plan | str:
    """Recheck the plan of `name` in `world`, along the direction where it was found."""
    root, radius = world.roots[name]
    return picks.attempt(world, name, root, radius, [n for n in world.names if n != name], plan.direction, hand)


def hang(wall: snap.Wall) -> Hanging:
    """Draw the apples of the wall's unit from the placement's apple seed."""
    rng, orchard = np.random.default_rng(wall.placement.apple_seed), wall.orchard
    model, ranges, spacing = snap.bank_file(orchard)["apple"], orchard.draws, snap.bank_file(orchard)["spacing_m"]
    texture = model["textures"][int(rng.integers(len(model["textures"])))]
    wanted = int(rng.integers(ranges.targets[0], ranges.targets[1] + 1))
    load = rng.uniform(*ranges.load, size=len(wall.trees))
    asked = {(k, i): round(load[k] * density * spacing * (top - bottom))
             for k in range(len(wall.trees)) for i, (bottom, top, density) in enumerate(ranges.crop)}

    def scale(point: dict) -> float:
        fits = [s for s in model["scales"] if s <= point["max_scale"]]
        assert fits, f"point {point['id']}: no scale of {model['scales']} is within its max_scale {point['max_scale']}"
        return float(rng.choice(fits))
    drawn = [(k, snap.apple(wall, k, point, scale(point), float(rng.uniform(0.0, 2 * np.pi)), texture))
             for k, name in enumerate(wall.trees) for point in snap.tree(orchard, name).points]
    if orchard.model == "fuji":     # each Fuji gets a skin from a separate stream, independent of the draws above
        drawn = [(k, replace(a, texture=bank.skin(wall.placement.apple_seed, a.name))) for k, a in drawn]
    drawn = [drawn[i] for i in rng.permutation(len(drawn))]
    others, got = [], dict.fromkeys(asked, 0)
    for k, apple in drawn:
        key = (k, layer(wall, apple))
        wanted_here = got.get(key, 0) < asked.get(key, 0)
        around = not in_box(apple) if orchard.crop_in_reach else unit.reach(apple) > bank.REACH_M
        if wanted_here and around and fits(apple, wall, others) is None:
            others.append(apple)
            got[key] += 1
    crop = {name: {"load": round(float(load[k]), 3), "asked": sum(n for (j, _), n in asked.items() if j == k),
                   "hung": sum(n for (j, _), n in got.items() if j == k)} for k, name in enumerate(wall.trees)}
    still = unit.world(replace(wall, apples=others))
    targets, plans, refused = [], {}, {}
    for apple in (a for _, a in drawn if in_box(a)):
        if len(targets) == wanted:
            break
        why = fits(apple, wall, others + targets)
        if why is None:
            world = moving(still, targets + [apple])
            found = picks.plan(world, apple.name, orchard.hand)
            if isinstance(found, str):
                why = found
            else:
                checked = {t.name: again(world, t.name, plans[t.name], orchard.hand) for t in targets}
                if any(isinstance(plan, str) for plan in checked.values()):
                    why = "blocks"          # the apple obstructs a target's plan
                else:
                    targets.append(apple)
                    plans |= checked | {apple.name: found}
        if why:
            refused[apple.name] = why
    return Hanging(texture, wanted, targets, plans, others, refused, crop)


def material(stage, path: str, roughness: float, metallic: float = 0.0, colour=None, texture: Path | None = None):
    """A UsdPreviewSurface with a flat colour, or with a texture mapped by the primvar st."""
    look = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    if texture is None:
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    else:
        reader = UsdShade.Shader.Define(stage, f"{path}/St")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        image = UsdShade.Shader.Define(stage, f"{path}/Texture")
        image.CreateIdAttr("UsdUVTexture")
        image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(unit.real(texture)))
        image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), "rgb")
    look.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return look


def shown(stage, path: str, mesh: Mesh, look: UsdShade.Material) -> UsdGeom.Mesh:
    """A visual-only, double-sided mesh."""
    out = UsdGeom.Mesh.Define(stage, path)
    out.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(mesh.points.astype(np.float32)))
    out.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(mesh.counts.astype(np.int32)))
    out.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh.indices.astype(np.int32)))
    out.CreateSubdivisionSchemeAttr("none")
    out.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(out.GetPrim()).Bind(look)
    return out


def context(stage, wall: snap.Wall, hidden: list[set[int]]):
    """Write the wall under /Orchard/Context, in the wall frame: trees with hidden leaves, wires, posts and ground."""
    p = wall.placement
    root = UsdGeom.Xform.Define(stage, "/Orchard/Context")
    root.AddRotateZOp(opSuffix="yaw").Set(-p.yaw_deg)
    root.AddTranslateOp(opSuffix="placement").Set(Gf.Vec3d(p.trunk_m, -p.side * p.along_m, -p.lift_m))
    root.AddRotateZOp(opSuffix="alley").Set(90.0 * p.side)
    for k, name in enumerate(wall.trees):
        tree_prim(stage, f"/Orchard/Context/tree_{k}", wall.orchard, name,
                  (snap.offset(wall.orchard, k, len(wall.trees)), 0.0), snap.tree(wall.orchard, name).faces(hidden[k]))
    own = wall.orchard.posts
    looks = LOOKS | ({"post": LOOKS["post"] | {"colour": own.colour}} if own else {})
    for kind, meshes in (("wire", wall.wires), ("post", wall.posts)):
        look = material(stage, f"/Orchard/Looks/{kind}", **looks[kind])
        for i, mesh in enumerate(meshes):
            shown(stage, f"/Orchard/Context/{kind}_{i}", mesh, look)
    look = material(stage, "/Orchard/Looks/ground", GROUND_ROUGHNESS,
                    texture=wall.orchard.ground or bank.bank_folder(p.sky) / GROUND_TEXTURE)
    ground = shown(stage, "/Orchard/Context/Ground", wall.ground_shown, look)
    st = (wall.ground_shown.points[:, :2] + snap.GROUND_HALF_M) / (2 * snap.GROUND_HALF_M)
    UsdGeom.PrimvarsAPI(ground).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        Vt.Vec2fArray.FromNumpy(st.astype(np.float32)))


def tree_prim(stage, path: str, orchard: snap.Orchard, name: str, at: tuple[float, float], holes: np.ndarray):
    """A tree of the orchard's bank at (x, y) in the wall frame, with the foliage mesh as leaves, minus `holes`."""
    tree = UsdGeom.Xform.Define(stage, path)
    tree.GetPrim().GetReferences().AddReference(unit.real(snap.tree(orchard, name).usd))
    tree.AddTranslateOp().Set(Gf.Vec3d(*at, 0.0))
    stage.OverridePrim(f"{path}/Leaves").SetActive(False)       # the bank's instancer, replaced by the foliage mesh
    foliage = stage.DefinePrim(f"{path}/Foliage")
    foliage.GetReferences().AddReference(unit.real(snap.foliage(orchard, name)))
    UsdGeom.Mesh(foliage).CreateHoleIndicesAttr(Vt.IntArray.FromNumpy(holes))
    UsdShade.MaterialBindingAPI.Apply(foliage).Bind(UsdShade.Material(stage.GetPrimAtPath(f"{path}/Looks/leaf")))
    UsdShade.Shader(stage.OverridePrim(f"{path}/Looks/leaf/colour")).CreateInput(
        "scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*[orchard.leaf_gain] * 3, 1.0))


@cache
def ball(rings: int = 5, segments: int = 8) -> Mesh:
    """A low-poly unit sphere: quads, and triangles at the poles, all facing outward (counter-clockwise seen from
    outside)."""
    theta = np.pi * np.arange(1, rings) / rings
    phi = 2 * np.pi * np.arange(segments) / segments
    ring = np.stack([np.sin(theta)[:, None] * np.cos(phi), np.sin(theta)[:, None] * np.sin(phi),
                     np.cos(theta)[:, None] * np.ones_like(phi)], axis=-1).reshape(-1, 3)
    points = np.concatenate([[[0.0, 0.0, 1.0]], ring, [[0.0, 0.0, -1.0]]])
    k, last = np.arange(segments), len(points) - 1
    faces = [[0, 1 + s, 1 + (s + 1) % segments] for s in k]
    faces += [[1 + r * segments + s, 1 + (r + 1) * segments + s, 1 + (r + 1) * segments + (s + 1) % segments,
               1 + r * segments + (s + 1) % segments] for r in range(rings - 2) for s in k]
    faces += [[1 + (rings - 2) * segments + s, 1 + (rings - 2) * segments + (s + 1) % segments, last][::-1] for s in k]
    return Mesh(points, np.array([len(f) for f in faces]), np.concatenate(faces))


@cache
def flat_colour(skin: str) -> tuple[float, float, float]:
    """Mean colour of a skin texture, linear RGB."""
    rgb = np.asarray(Image.open(bank.ASSETS / skin).convert("RGB"), dtype=float).reshape(-1, 3).mean(axis=0)
    return tuple(float(c) for c in (rgb / 255) ** 2.2)


def scenery(stage, wall: snap.Wall) -> dict:
    """Visual-only trees around the wall (`snap.Scenery`), under /Orchard/Context/Scenery: trees of the wall's split
    beyond each end of its row and in rows behind it, away from the robot, each with as many low-poly apples as its
    crop layers ask, one mesh per skin in its flat colour. Drawn from a stream separate from the unit's other draws."""
    orchard, p, s = wall.orchard, wall.placement, wall.orchard.scenery
    rng, spacing = np.random.default_rng([p.apple_seed, 1]), snap.bank_file(orchard)["spacing_m"]
    model, n = snap.bank_file(orchard)["apple"], len(wall.trees)
    spots = [(k, 0) for k in [*range(-s.along, 0), *range(n, n + s.along)]]
    spots += [(k, r) for r in range(1, s.rows_behind + 1) for k in range(-s.along, n + s.along)]
    names = [str(name) for name in rng.choice(snap.splits(orchard)[p.split], len(spots))]
    crop = sum(density * spacing * (top - bottom) for bottom, top, density in orchard.draws.crop)
    meshes = {}
    for i, ((k, r), name) in enumerate(zip(spots, names)):
        at = (snap.offset(orchard, k, n), -p.side * r * s.row_spacing_m)
        tree_prim(stage, f"/Orchard/Context/Scenery/tree_{i}", orchard, name, at, np.zeros(0, dtype=np.int32))
        points = snap.tree(orchard, name).points
        count = min(len(points), round(crop * rng.uniform(*orchard.draws.load)))
        for point in (points[j] for j in rng.choice(len(points), count, replace=False)):
            scale = float(rng.choice([v for v in model["scales"] if v <= point["max_scale"]]))
            turn = Rotation.from_quat(point["quaternion_wxyz"], scalar_first=True).as_matrix()
            position = np.array([*at, 0.0]) + point["anchor"] - turn @ (scale * np.array(snap.SOCKET_M))
            apple = Apple(f"s{i}_p{point['id']}", "/World/Apple", position, turn, scale, orchard.model)
            body = apple.position + apple.rotation @ apple.centre + apple.radius * ball().points
            meshes.setdefault(bank.skin(p.apple_seed, apple.name), []).append(body)
    for j, (skin, balls) in enumerate(sorted(meshes.items())):
        look = material(stage, f"/Orchard/Looks/scenery_{j}", 0.4, colour=flat_colour(skin))
        b = ball()
        mesh = Mesh(np.concatenate(balls), np.tile(b.counts, len(balls)),
                    np.concatenate([b.indices + i * len(b.points) for i in range(len(balls))]))
        shown(stage, f"/Orchard/Context/Scenery/apples_{j}", mesh, look)
    return {"trees": names, "apples": sum(len(balls) for balls in meshes.values())}


def still_apples(stage, apples: list[Apple], shown: Path):
    """Static apples, each at its world pose, showing the apple of `shown`."""
    for a in apples:
        frame = UsdGeom.Xform.Define(stage, f"/Orchard/Apples/{a.name}")
        frame.AddTranslateOp().Set(Gf.Vec3d(*a.position))
        frame.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*a.pose()[3:]))
        unit.visual(stage, f"/Orchard/Apples/{a.name}/Visual", a, str(shown))


def write(wall: snap.Wall, hanging: Hanging, out: Path, tries: int, in_scout: list[float]) -> dict:
    """Write the unit of `wall` with these apples into the empty folder `out` and return the content of unit.json;
    `tries` is the number of placements drawn for it, `in_scout` the platform heights of those redrawn because some
    wood came inside the Scout's box."""
    (out / "apples").mkdir(parents=True)
    wall.apples = hanging.others + hanging.targets
    listed, crossed = snap.listed(wall, wall.apples), snap.crossed(wall, wall.apples)
    hidden = [a | b for a, b in zip(listed, crossed)]
    stage = unit.new_stage(out / "unit.usdc", "/Orchard")
    context(stage, wall, hidden)
    seen = scenery(stage, wall) if wall.orchard.scenery else None
    still_apples(stage, hanging.others, wall.orchard.shown)
    colliders = unit.physics(stage, wall, {a.name for a in hanging.targets})
    stage.Save()
    for apple in hanging.targets:
        unit.apple_file(out / "apples" / f"{apple.name}.usda", apple, str(wall.orchard.shown))
    written = {"kind": wall.orchard.name, "model": wall.orchard.model, "placement": asdict(wall.placement),
               "scene": unit.real(bank.scene_path(wall.placement.sky)), "trees": wall.trees, "tries": tries,
               "in_scout_lift_m": in_scout,
               "texture": hanging.texture, "targets_drawn": hanging.wanted, "arm_margin_m": picks.ARM_MARGIN_M,
               "apples": [unit.record(a, hanging.plans) for a in hanging.targets],
               "crop": hanging.crop,
               "others": [{"name": a.name, "pose": a.pose(), "scale": a.scale, "reach_m": round(unit.reach(a), 4)}
                          for a in hanging.others],
               "unpicked": hanging.refused,
               "leaves_hidden": {name: {"listed": len(a), "crossing_only": len(b - a), "hidden": len(a | b)}
                                 for name, a, b in zip(wall.trees, listed, crossed)},
               # the holes index the faces of these files: a file rebuilt from a changed tree would hide other leaves
               "foliage_sha256": {file: rows.foliage_sha256(file) for file in
                                  sorted({unit.real(snap.foliage(wall.orchard, name)) for name in wall.trees})},
               "colliders": colliders} | ({"scenery": seen} if seen else {})
    (out / "unit.json").write_text(json.dumps(written, indent=1) + "\n")
    return written


def build(orchard: snap.Orchard, seed: int, index: int, out: Path, split: str) -> dict:
    """Build unit `index` of the orchard's `split` units drawn with `seed` and write it into `out` once complete
    (`unit.drafted`): the first placement (`snap.draws`) where an apple can be picked, or the last one tried. Where
    the orchard requires it (`Draws.clear_of_scout`), a placement with some wood inside the Scout's box is redrawn
    and counts as a try: the robot would stand inside the tree."""
    tries_most, in_scout, last = orchard.draws.tries, [], None
    for tries, placement in enumerate(itertools.islice(snap.draws(orchard, seed, index, split), tries_most), start=1):
        wall = snap.place(placement)
        if wall.in_scout and orchard.draws.clear_of_scout:
            in_scout.append(round(placement.lift_m, 3))
            continue
        last = wall, hang(wall), tries
        if last[1].targets:
            break
    assert last, f"unit {index} of seed {seed}: some wood within the Scout in all its {tries_most} placements"
    with unit.drafted(out) as draft:
        return write(*last[:2], draft, last[2], in_scout)
