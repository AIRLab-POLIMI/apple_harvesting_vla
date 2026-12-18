"""V2-only white and saturated-colour backdrop, authored on the live USD stage.

The original plane and its collider stay intact. A recessed wall and a closer
upper panel supply visual surfaces; an explicit texture bank
(``V2_PLANE_PATCH_BANK``) hides both and shows the plane again.
No textures or shared assets are written.
"""

from __future__ import annotations

import numpy as np

# Linear reflectances, not sRGB bytes. Broad colour regions vary across resets.
PALETTE = (
    (0.82, 0.84, 0.85),  # white
    (0.64, 0.012, 0.025),  # red
    (0.90, 0.16, 0.012),  # orange
    (0.88, 0.70, 0.018),  # yellow
    (0.015, 0.09, 0.64),  # blue
    (0.018, 0.55, 0.74),  # cyan
    (0.025, 0.46, 0.07),  # green
    (0.29, 0.025, 0.62),  # violet
    (0.70, 0.02, 0.28),  # magenta
    (0.24, 0.085, 0.025),  # brown
)

# Bright openings behind the foliage, independent of the front key light.
# Coloured patches remain matte and non-emissive.
WHITE_EMISSION = 100.0
WHITE_PROBABILITY = 0.60
BACKDROP_RECESS_M = 0.75
BACKDROP_HEIGHT_SCALE = 1.5
# The dense upper hedge hides a distant wall. Keep its upper visual panel
# just behind the original plane, raised above the lower gaps and basket view.
UPPER_BACKDROP_RECESS_M = 0.05
UPPER_BACKDROP_HEIGHT_SCALE = 1.05
UPPER_BACKDROP_RAISE_M = 0.80


def white_patch_emission(colors, intensity=WHITE_EMISSION):
    """Neutral emission only on white faces; never lift the saturated colours."""
    colors = np.asarray(colors)
    white = np.all(np.isclose(colors, PALETTE[0]), axis=1)
    return np.where(white[:, None], float(intensity), 0.0) * np.ones_like(colors)


def patchwork_geometry(rng, *, rows=3, columns=8):
    """A unit XY plane, tiled without gaps; every face has a constant colour.

    Jitter the row heights independently for each column to avoid a regular
    chessboard. The recessed 1.95m x 5m visual wall has broad regions around
    0.6m across, so the saturated colours do not form a fine mosaic behind leaves.
    """
    points, colors = [], []
    widths = rng.uniform(0.7, 1.3, columns)
    ys = np.concatenate(([0.0], np.cumsum(widths) / widths.sum())) - 0.5
    for col in range(columns):
        heights = rng.uniform(0.7, 1.3, rows)
        xs = np.concatenate(([0.0], np.cumsum(heights) / heights.sum())) - 0.5
        for row in range(rows):
            points.extend(
                (
                    (xs[row], ys[col], 0.0),
                    (xs[row + 1], ys[col], 0.0),
                    (xs[row + 1], ys[col + 1], 0.0),
                    (xs[row], ys[col + 1], 0.0),
                )
            )
            color = 0 if rng.random() < WHITE_PROBABILITY else int(rng.integers(1, len(PALETTE)))
            colors.append(PALETTE[color])
    return np.asarray(points, dtype=np.float32), np.asarray(colors, dtype=np.float32)


def set_backdrop(stage, env_id: int, *, seed: int | None):
    """``seed=None`` restores the original plane for an explicit texture bank."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    root = f"/World/envs/env_{env_id}"
    plane = stage.GetPrimAtPath(f"{root}/Environment/Plane")
    if not plane.IsValid():
        return
    panels = (
        (f"{root}/Environment/V2ColourBackdrop", BACKDROP_HEIGHT_SCALE, BACKDROP_RECESS_M, 0.0),
        (
            f"{root}/Environment/V2UpperColourBackdrop",
            UPPER_BACKDROP_HEIGHT_SCALE,
            UPPER_BACKDROP_RECESS_M,
            UPPER_BACKDROP_RAISE_M,
        ),
    )
    if seed is None:
        for path, *_ in panels:
            existing = stage.GetPrimAtPath(path)
            if existing.IsValid():
                UsdGeom.Imageable(existing).CreateVisibilityAttr().Set("invisible")
        UsdGeom.Imageable(plane).CreateVisibilityAttr().Set("inherited")
        return

    # Check the authored unit-plane convention before using its transform.
    authored = np.asarray(UsdGeom.Mesh(plane).GetPointsAttr().Get())
    if (
        authored.shape != (4, 3)
        or not np.allclose(authored[:, 2], 0.0)
        or not np.allclose(authored.min(0), [-0.5, -0.5, 0.0])
        or not np.allclose(authored.max(0), [0.5, 0.5, 0.0])
    ):
        raise ValueError("V2 backdrop expects the authored unit XY plane")

    points, colors = patchwork_geometry(np.random.default_rng(seed))
    # Author primvars before the material so RTX picks up per-face emission
    # during initial shader compilation, including on a fresh headless stage.
    transform = UsdGeom.Xformable(plane).GetLocalTransformation()
    for path, height_scale, recess_m, raise_m in panels:
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr().Set([Gf.Vec3f(*p.tolist()) for p in points])
        mesh.CreateFaceVertexCountsAttr().Set([4] * len(colors))
        mesh.CreateFaceVertexIndicesAttr().Set(list(range(len(points))))
        mesh.CreateSubdivisionSchemeAttr().Set("none")
        mesh.CreateDoubleSidedAttr().Set(True)
        mesh.CreateExtentAttr().Set([Gf.Vec3f(-0.5, -0.5, 0.0), Gf.Vec3f(0.5, 0.5, 0.0)])
        # Always derive from the original plane so offsets cannot accumulate.
        # Local X is vertical; parent X points into the hedge and Z points up.
        scale = Gf.Matrix4d(1.0)
        scale.SetScale(Gf.Vec3d(height_scale, 1.0, 1.0))
        offset = Gf.Matrix4d(1.0)
        offset.SetTranslate(Gf.Vec3d(recess_m, 0.0, raise_m))
        UsdGeom.Xformable(mesh).MakeMatrixXform().Set(scale * transform * offset)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, "uniform"
        ).Set([Gf.Vec3f(*c.tolist()) for c in colors])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "whiteEmission", Sdf.ValueTypeNames.Color3fArray, "uniform"
        ).Set([Gf.Vec3f(*c.tolist()) for c in white_patch_emission(colors, WHITE_EMISSION)])
        mesh.CreateVisibilityAttr().Set("inherited")

    mat_path = f"{root}/Looks/V2ColourBackdrop"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{mat_path}/ColorReader")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    emission_reader = UsdShade.Shader.Define(stage, f"{mat_path}/EmissionReader")
    emission_reader.CreateIdAttr("UsdPrimvarReader_float3")
    emission_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("whiteEmission")
    emission_reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        emission_reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0))
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for path, *_ in panels:
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(mat)
    UsdGeom.Imageable(plane).CreateVisibilityAttr().Set("invisible")
