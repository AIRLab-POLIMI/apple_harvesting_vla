"""Lemons on the hedge apples: a lemon mesh drawn on an apple body, which keeps the apple collider, mass and stem, so
the expert grasp, the stem rule and the basket work as for an apple. The lemon is as tall as the apple flesh and
narrower (60 mm against 71 mm at scale 0.8), in the proportions of a real lemon: the closed fingers stop about 5 mm
short of it on each side.

Before the simulation starts, `lemons` attaches a hidden lemon to every apple body (`variants.with_lemons`); each
staging then shows either the apple mesh or the lemon for every apple of the scene (`Fruits.show`). The apple mesh is
also the collider, so it still collides when hidden.
"""
from pathlib import Path

from pxr import Gf, Usd, UsdGeom

from harvest import scenes

LEMON_USD = Path(__file__).parents[1] / "assets" / "usd" / "fruits" / "lemon" / "lemon.usda"
# Lemon prim transform: LEMON_SCALE along the asset axes, then LEMON_ORIENT (wxyz: turns the long x axis of the asset
# upright, like the apple axis), then LEMON_SHIFT (body units, cm). 1.5682 makes it as tall as the apple flesh, and the
# extra 1.2 across makes it 60 mm wide instead of 50 (scale 0.8); the shift puts it back on the axis of the flesh, with
# its bottom at the bottom of the apple (measured with pxr).
LEMON_SCALE = (1.5682, 1.5682 * 1.2, 1.5682 * 1.2)
LEMON_ORIENT = (0.7071068, 0.0, 0.7071068, 0.0)
LEMON_SHIFT = (0.0774, -0.2332, 0.0)
LEMON = "Lemon"                 # lemon prim, a sibling of the apple mesh under the apple body
MESH = "Apple"                  # apple mesh under the apple body


def body(env_path: str, slot: int) -> str:
    """Rigid body of an apple slot: /World/Apple of apple0.usda, under the slot prim."""
    return f"{env_path}/Apple_{slot + 1}/Apple"


def hang_lemon(stage: Usd.Stage, body_path: str):
    """Add a hidden lemon to an apple body as a sibling of the mesh: RTX does not draw children of a Mesh."""
    lemon = UsdGeom.Xform.Define(stage, f"{body_path}/{LEMON}")
    lemon.AddTranslateOp().Set(Gf.Vec3d(*LEMON_SHIFT))
    lemon.AddOrientOp().Set(Gf.Quatf(*LEMON_ORIENT))
    lemon.AddScaleOp().Set(Gf.Vec3f(*LEMON_SCALE))
    lemon.GetPrim().GetReferences().AddReference(str(LEMON_USD))
    lemon.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)


def lemons(env, env_ids):
    """Prestartup: add a hidden lemon to every apple of every environment."""
    for env_path in env.scene.env_prim_paths:
        for slot in range(scenes.APPLES):
            hang_lemon(env.scene.stage, body(env_path, slot))


def apple_shaders(stage: Usd.Stage, apple_path: str) -> list[Usd.Prim]:
    """Shaders with a diffuse texture under an apple, excluding those of the lemon: the apple texture and gloss are set
    only on these."""
    found, prims = [], iter(Usd.PrimRange(stage.GetPrimAtPath(apple_path)))
    for prim in prims:
        if prim.GetName() == LEMON:
            prims.PruneChildren()
        elif prim.HasAttribute("inputs:diffuse_texture"):
            found.append(prim)
    assert found, f"no shader with a diffuse texture under {apple_path}"
    return found


class Fruits:
    """The two visuals of every apple in every environment: the apple mesh and the lemon."""

    def __init__(self, stage: Usd.Stage, env_paths: list[str]):
        look = lambda path, slot, name: UsdGeom.Imageable(stage.GetPrimAtPath(f"{body(path, slot)}/{name}"))
        self.looks = [[(look(path, slot, MESH), look(path, slot, LEMON)) for slot in range(scenes.APPLES)]
                      for path in env_paths]                                   # [N][5] (apple, lemon)
        missing = [str(one.GetPath()) for row in self.looks for pair in row for one in pair
                   if not one.GetPrim().IsValid()]
        assert not missing, f"no apple mesh or lemon at {missing[:2]}: hang the lemons first (variants.with_lemons)"

    def show(self, env_id: int, slot: int, fruit: str):
        """Show the apple of this slot as `fruit`, one of scenes.FRUITS."""
        shown = {"apple": 0, "lemon": 1}[fruit]
        for k, look in enumerate(self.looks[env_id][slot]):
            look.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if k == shown else UsdGeom.Tokens.invisible)
