# Scenes

A **scene** (task preset) selects the Gym environment and its layout family.
Every scene-building entry point takes `--scene <name>`. Presets are defined in
`source/piper_harvest_lab/piper_harvest_lab/task_presets.py`; the environments
are registered in the `apple_picking/` package.

## Preset table

| `--scene` | Gym env ID | Assets | Summary |
| --- | --- | --- | --- |
| `hedge_v1` | `Lerobot-Piper-Apple-Picking-HedgeV1` | in-repo | **The production scene.** Everything is built on it: the teleoperated dataset, the autonomous collections, the evaluation batteries. Hedge pose set once at spawn, solid randomized ground colour, randomized lighting, `apple_1..apple_5` plain random + 40%-weighted special layouts. |
| `hedge_v2` | `Lerobot-Piper-Apple-Picking-HedgeV2` | in-repo | Real-oriented collection scene: fixed hedge pose, up to 5 active red apples, glossy leaves/fruit, aimed soft key light, and randomized white/saturated-colour backdrop. Visual overrides belong exclusively to V2. |

All scenes require no external assets (beyond the first-run Omniverse
content-server props; see [installation.md](installation.md)).

## `hedge_v1` vs `hedge_v2` (V2)

Both are static-hedge scenes. `hedge_v1` is the hedge of the paper's datasets
and of the standard evaluation battery. `hedge_v2` is the same hedge with a look
closer to the real camera images. Its materials and lighting are authored on the
live V2 stage; the shared USD and texture files remain unchanged.

The autonomous collector runs its one profile, `autocollector`, on either scene,
and the scene changes no tuning value ([collector.md](collector.md)). The 40%
special-layout share below is the scene default; the profile sets it to 20%.

| | `hedge_v1` | `hedge_v2` |
| --- | --- | --- |
| Hedge pose | random, set once at spawn | fixed, re-applied every reset |
| Backdrop plane | static at spawn | original plane moved forward ~1 m; native wall recessed 75 cm, plus a closer upper panel |
| Apple pool | `apple_1..apple_5` | `apple_1..apple_5` active; sixth slot reserved |
| Apple layout | plain random **+ 40%-weighted special layouts** (clusters / lines / arcs) | plain random **+ 40%-weighted special layouts** (clusters / lines / arcs) |
| Ground color | solid randomized | solid randomized |
| Foliage texture DR | none | per-episode texture variations with explicit leaf specular workflow |
| Plane-patch DR | none | native white/saturated-colour patchwork, regenerated per reset |
| Lighting DR | randomized lighting | diffuse dome fill, sun, and a soft key aimed at the fruit volume; shared light exposure from −1 to +2 stops (0.5×–4× power) |
| Gripper normalization | authored 50 mm per finger: a 35 mm opening records 70 | 35 mm per finger: the same opening records 100 |

V2 uses `gripper_normalization_open_m=0.035`: normalized position 0 means
closed and 100 means 70 mm combined finger travel, matching the
`piper_full` 70 mm profile. Forward commands and inverse observations share
this mapping in collection, teleop, DAgger and evaluation. The shared USD joint
limits, actuator force settings and the V1 mapping are not affected. A lower position
target closes farther; it is not a force setting.

V2 datasets recorded with the authored 50 mm bounds (without
`meta/gripper_mapping.json`) need an explicit
state **and** action conversion before mixing with this profile: multiply
gripper slot 6 by `100/70` and clamp to `[0,100]`, reporting clipped samples.
Do not apply this conversion twice or infer a real dataset's physical scale
from its `robot_type`. Preserve the original dataset and its source snapshot.
V2 recordings save `meta/gripper_mapping.json`; resume rejects absent or
different calibration instead of silently mixing units.

Use `hedge_v1` to reproduce the paper's benchmarks and `hedge_v2` for the look
of the real cameras; results in the two scenes are not interchangeable.
The default backdrop mixes white (60% probability per patch) with saturated red,
orange, yellow, blue, cyan, green, violet, magenta and brown. Broad irregular
regions, roughly 60 cm across, make up the patchwork: the native mesh
has 3 × 8 patches on a 1.95 m × 5 m wall, 75 cm behind the original plane
(world X about 1.67 m at the default placement). A second, non-colliding upper
panel sits 5 cm behind the original plane, 70 cm closer than the lower wall,
with its centre raised 80 cm. It measures 1.365 m × 5 m and spans approximately
Z 0.81–2.18 m at the default placement. This brings background openings into
the dense upper foliage while retaining the existing lower wall. Both panels
use the same per-reset patch colours. The full palette varies across resets;
an individual view need not contain every colour.
Only its white faces emit neutral light (USD emissive RGB 100),
so they read as bright openings behind the leaves instead of grey surfaces in
shadow; coloured faces remain non-emissive. The original plane's collider and
all shared assets stay intact.
An explicit `V2_PLANE_PATCH_BANK` selects a texture bank (`trellis`,
`posters`, `posters_real`, or `both`); the collector exposes this through
`--tune plane_patch_bank=...`. Switching banks hides both native panels, shows
the original plane and clears stale emissive connections. Explicit banks retain
the original plane's placement; the recess and larger patches belong to the
native V2 backdrop only. The collector's `plane_forward_m` still moves the
original plane, with both native panels following at their fixed offsets.

V2 samples light exposure once per reset and holds it for the entire episode.
80% of draws use the daylight range +0.5 to +1.5 stops; 20% use the broader
−1 to +2 range to retain dark and very bright conditions. Both ranges are
uniform in stops. It scales all three lights together, preserving their
relative strength and colour; it does not alter the saved RGB images after
rendering. The sampled value is printed as `[V2][LIGHT]`. This provides dark,
intermediate and strong-light episodes, rather than flicker within a trajectory.
The diffuse dome uses 16.8–21.6k intensity and the camera-side key 50–65k with a
20–25 cm radius. Dome specular strength is 0.10, GI scale 1.5 and flat ambient
intensity 0.6: the key keeps lit surfaces bright while foliage retains shadows.
Backdrop emission stays fixed while scene lights vary, retaining bright white
openings even when the foreground is in shadow.
The collector applies the same camera exposure on every scene: the wrist camera
at 0.68, the front one at 1.5 and a per-episode jitter of ±20%
(`--tune ego_expo_bias`, `front_expo_bias`, `camera_expo_jit`). The front camera
also keeps its occasional blur.

The V2 leaf profile retains the green `cf` texture family and uses neutral
specular reflectance 0.028, roughness 0.28 and a light clearcoat (0.04). A private
tangent-space normal map (`usd/hedge_v2/leaf_smooth_normal.png`) gives highlights
a gradual bend instead of leaving the nearly planar faces uniformly matte.
It affects shading only, without changing geometry, collisions or shared assets.
Apples use the dedicated V2 atlas
`usd/hedge_v2/apple_albedo_yellow_crown.png`: a red body with irregular yellow
streaks around the stem and shoulders, derived from `apple_albedo2_r13f` without
editing that shared asset. Diffuse brightness is 0.50, tint `(1.0, 0.65, 0.40)`,
roughness 0.18 and specular 0.40. The yellow is skin colour; bright white highlights
still come from scene lighting. V1 keeps its own texture bank.
These are visual calibration choices checked against real dataset frames;
they are not a measured reconstruction of real optical material properties.

V2's basket rim and perforated sides use private satin-plastic materials with
a deeper green/teal diffuse colour, roughness 0.28 and no metalness. This keeps
the basket from looking pale and flat under the brighter V2 lights. The copies
retain the authored alpha-cutout texture and UVs, so the mesh remains perforated.
Only three basket meshes are rebound; the shared source materials, wooden
handle, metal support, geometry and collisions are unchanged. The materials
are bound before the first render, exclusively by V2's prestartup event.

Branches above apples extend **3 cm toward the robot beyond the socket**;
their far tips stay inside the hedge. The full cylinder is
26 cm long. PhysX, the planner obstacle and fruit-clearance checks use that
same extended geometry. Branches that would intersect another apple are omitted.
Their axes are sampled **3–5 cm above the settled apple socket**. The same
pose drives rendering, PhysX and cuRobo. Apple positions, the hedge itself,
the shared layout defaults and V1 are not affected.

V2 leaf material overrides are applied before the first render and after each
texture reset. Camera poses, intrinsics, apple geometry and physics are not
changed by this visual profile. Keep future visual edits in V2 events or new
V2-only assets; editing shared files would alter the V1 scene.
The collector's opt-in `v1_renderer_config` diagnostic applies the V2 renderer
profile to V1 with its own GI/ambient values (6.0/2.8).

## Scene JSON schema

`scene_picker` writes, and `eval_policy` reads, a single canonical schema
(`source/piper_harvest_lab/piper_harvest_lab/scene_schema.py`). A file is a JSON
object with root metadata plus a `scenes` list.

**Root**

| Field | Meaning |
| --- | --- |
| `source` | Tool that wrote the file (e.g. `scene_picker`). |
| `scene_count` | Number of scenes. |
| `task` | Scene/task type (optional root-level default). |

**Per scene** (in `scenes`)

| Field | Required | Meaning |
| --- | --- | --- |
| `apple_names` | yes | Full list of apples present in the scene. |
| `target_names` | yes | Subset of `apple_names` that are targets. May be `[]` for a distractor-only scene. Must be a subset of `apple_names`. |
| `pose_ranges` **or** `apple_world_positions` | yes (one of) | Serialized spatial configuration needed to rebuild the scene exactly. |
| `scene` / `task` | fallback to root | Environment variant. |
| `instruction` | fallback | Text prompt for the scene. |
| `aux_cam` | defaults `front` | `front` or `right`. |
| `object_appearance` | optional | Per-object appearance / texture / color. |
| target/distractor colors, `scene_label`, `appearance_seed` | optional | Inspection & reproducibility metadata. |

**Distractor-only semantics.** Distractors are still apples listed in
`apple_names`; a distractor-only scene is `apple_names` non-empty with
`target_names = []`. The consumer never infers targets from color: the source
of truth is always `target_names`.

`validate_scene_config()` in `scene_schema.py` enforces the required fields,
validates `scene` against the two task presets (`hedge_v1`, `hedge_v2`), checks the
`apple_names`/`target_names` types and subset rule, and requires a spatial
config; its errors name the field and the offending scene. `load_scenes_json()`
runs it on every scene after normalization, so
`eval_policy`, `dagger_collect` and `render_scene` reject a malformed file at
load time (`load_scenes_json(path, validate=False)` skips it, for inspecting
older files). Loading fills in missing
`target_names` (all apples become targets), `scene` (from root `task`),
`instruction` (from `task_prompt`) and `aux_cam` (`front`).

## Ready-made scene batteries

`examples/scenes/` holds JSONs produced with `scene_picker.py` and consumed by
`eval_policy.py`. Each pins apple layouts, appearance and instruction; the
domain randomization that is not pinned (lighting, backdrop, foliage) re-rolls
every episode.

| File | Scene | # | Purpose |
|---|---|---|---|
| `curated_60_battery.json` | hedge_v1 | 60 | Main in-distribution checkpoint benchmark (`--num_repeats 3` → 180 episodes). |
| `curated_ood_colors_3.json` | hedge_v1 | 3 | Out-of-distribution apple colours (visual robustness probe). |
| `curated_ood_objects_3.json` | hedge_v1 | 3 | Non-apple distractors (lemon/orange/kiwi/onion, resolved from Omniverse; first run needs internet). |
| `moving_1apple_8_filtered.json` | hedge_v1 | 8 | Single-apple scenes for the moving-target eval (pair with `--tune apple_velocity_x=...`). |

```bash
python scripts/eval_policy.py --checkpoint <ckpt_dir> \
    --scenes_file examples/scenes/curated_60_battery.json \
    --output_dir outputs/eval_demo --num_repeats 1 --headless
```

Every hedge battery is tagged `hedge_v1`, the environment in which its benchmark
results are comparable. A scene JSON records
the apple poses but **not** the hedge's own pose, and `hedge_v2` repositions the
hedge on every reset, so replaying these elsewhere puts the same apples in a
differently placed hedge.

**A pinned layout may be adjusted by the separation guard.**
`reset_apple_stems_d6` enforces `spawn_min_skin_gap_m` (2 mm) during replay as
well as random generation. Apples saved closer than this gap can be resampled
within an expanded ±6 cm box, preventing preloaded D6 stems near the detach
threshold. Each adjustment is reported with a `[SPAWN-SEP]` log line.

## Adding a scene variant

Tasks live under `piper_harvest_lab/tasks/manager_based/apple_picking/` as Isaac
Lab *manager-based* environments: each variant is a `ManagerBasedRLEnvCfg`
subclass registered with `gym.register` in that folder's `__init__.py`. The
robot is always the AgileX Piper arm: the SO-101 appears only as the
teleoperation leader, never simulated.

1. Create `apple_picking_<name>_env_cfg.py` subclassing the base cfg in
   `apple_picking_env_cfg.py` (`apple_picking_v2_env_cfg.py` is the full
   example: scene tweaks plus a custom `EventCfg` for domain randomization).
2. Register a gym id in `__init__.py`, pattern
   `Lerobot-Piper-Apple-Picking-<Name>`.
3. Add a preset entry in `task_presets.py`: every entry point's `--scene`
   choices come from that registry automatically.
