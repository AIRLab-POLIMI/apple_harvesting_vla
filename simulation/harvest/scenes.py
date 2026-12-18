"""Battery scenes: which apples exist, which of them to pick, the policy prompt, and how to stage the scene.

A scene with a `setup` block specifies everything in the first frame of its episode: where the apples hang, how they
look, the arm pose and the lighting (units in the file's `units`). The environment stages only such scenes; the
others still load, for their apples, targets, prompts and seeds.
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

TRAINING_PROMPT = "Pick the red apples one by one and place them into the green basket"
KINDS = ("hedge_v1", "hedge_v2", "orchard")
FRUITS = ("apple", "lemon")    # possible appearances of an apple (harvest.env.fruits)
RIGHT_CAMERA_PRESETS = ("scout_base_right", "legacy_right")
UINT32 = 0xFFFFFFFF
APPLES = 5                  # apple slots in every environment, apple_1 ... apple_5
SLOT_NAMES = tuple(f"apple_{slot + 1}" for slot in range(APPLES))
DEFAULT_SCALE = 0.8         # scale of a slot no scene of the run uses: the middle of the 0.70-0.90 palette
# Apple asset at scale 1: a spheroid with these semi-axes (x, y, z), and the nominal radius the collection uses to size
# an apple. An apple's dimensions are these values times its scale.
APPLE_SEMI_AXES_M = (0.04462, 0.04370, 0.05235)
APPLE_RADIUS_M = 0.05


@dataclass(frozen=True)
class Light:
    intensity: float                    # USD units
    color: tuple[float, float, float]   # linear RGB


@dataclass(frozen=True)
class Sun(Light):
    rotation: tuple[float, ...]         # (4,) wxyz in the world frame


@dataclass(frozen=True)
class Lamp(Light):
    radius: float                       # m
    pose: tuple[float, ...]             # (7,) position relative to the arm root, then wxyz


@dataclass(frozen=True)
class World:
    """Lighting shared by every environment of a process: the real-time renderer cannot restrict a light to one
    environment, and the backdrops of neighbouring hedges overlap."""
    sun: Sun
    dome: Light
    backdrop: tuple[float, float, float] | None     # linear RGB of the plane behind hedge_v1; other kinds have none
    exposure: float = 0.0       # stops added to the sun, the dome and every lamp, not to the lights inside the assets


@dataclass(frozen=True)
class Apple:
    slot: int                   # 0 ... 4: apple_1 is slot 0
    pose: tuple[float, ...]     # (7,) root (lower pole) relative to the arm root, then wxyz, before sagging
    scale: float
    texture: str | None         # relative to harvest/assets; None keeps the apple's own
    branch_m: float | None = None   # hedge_v2: a branch drawn this high above the stem (`collect.sample.branch`)
    fruit: str = "apple"            # one of FRUITS: "lemon" renders the apple body as a lemon


@dataclass(frozen=True)
class Setup:
    apples: tuple[Apple, ...]   # in the order of Scene.apples
    joints: tuple[float, ...]   # (8,) joint1 ... joint8 of the staged arm
    lamp: Lamp
    world: World
    environment: tuple[float, ...] | None = None   # (7,) orchard pose relative to the arm root; the hedge does not move
    patches: int | None = None      # hedge_v2: seed of the patchwork behind the hedge (`collect.sample.patchwork`)
    leaves: int | None = None       # hedge_v2: leaf texture theme, 0 ... 3


@dataclass(frozen=True)
class Scene:
    kind: str                   # one of KINDS: the environment the scene is set in
    apples: tuple[str, ...]
    targets: tuple[str, ...]    # apples to pick; the others are distractors
    prompt: str
    seed: int                   # seed of everything random in the scene
    aux_camera: str             # "front" or "right": position of the second camera
    spec: dict                  # scene as written in the file
    setup: Setup | None         # staging data; None for a scene without a setup block

    @property
    def world(self) -> World:
        return self.setup.world


def prompt(spec: dict) -> str:
    """Instruction of a scene; a scene without one gets the prompt the policies were trained with."""
    instruction = spec.get("instruction", spec.get("task_prompt"))
    return TRAINING_PROMPT if instruction is None else instruction


def seed(spec: dict, base_seed: int) -> int:
    """The scene's `appearance_seed`, or a seed derived from the run seed and the scene's `source_scene_index`."""
    own = spec.get("appearance_seed")
    assert own is None or isinstance(own, int), f"appearance_seed must be an integer, got {own!r}"
    return (base_seed * 1000003 + spec.get("source_scene_index", 0) if own is None else own) & UINT32


def inference_seed(scene_seed: int, repeat: int) -> int:
    """Seed of the policy noise in a DAgger scene (`harvest.collect.dagger`). The evaluation also keys its noise on
    the scene index (`scripts/eval.py`), because scenes there may share a seed."""
    return (scene_seed + repeat) & UINT32


def tuples(block: dict) -> dict:
    """A file block with its lists converted to tuples, for the frozen dataclasses."""
    return {key: tuple(value) if isinstance(value, list) else value for key, value in block.items()}


def setup(block: dict, apples: tuple[str, ...]) -> Setup:
    """Parse the `setup` block of a scene, with its apples in the scene's order."""
    world = block["world"]
    staged = tuple(Apple(SLOT_NAMES.index(name), **tuples(block["apples"][name])) for name in apples)
    assert all(len(a.pose) == 7 for a in staged) and len(block["joints"]) == 8, "poses need 7 numbers, joints 8"
    assert all(a.fruit in FRUITS for a in staged), f"an apple's fruit is one of {FRUITS}"
    backdrop = None if world["backdrop"] is None else tuple(world["backdrop"])
    environment = tuple(block["environment"]) if "environment" in block else None
    lights = World(Sun(**tuples(world["sun"])), Light(**tuples(world["dome"])), backdrop, world.get("exposure", 0.0))
    return Setup(staged, tuple(block["joints"]), Lamp(**tuples(block["lamp"])), lights, environment,
                 block.get("patches"), block.get("leaves"))


def spec_of(scene: Scene) -> dict:
    """A staged scene as written in a battery file, the inverse of `load`: it loads back as this scene, bit for bit,
    except for its spec. Fields a kind lacks are omitted (a branch, the orchard pose, the hedge_v2 patches and
    leaves, an apple's fruit); an apple's texture and the backdrop are written even when None, since `setup`
    requires them."""
    setup = scene.setup
    apples = {SLOT_NAMES[a.slot]: {"pose": a.pose, "scale": a.scale, "texture": a.texture}
              | ({} if a.branch_m is None else {"branch_m": a.branch_m})
              | ({} if a.fruit == "apple" else {"fruit": a.fruit}) for a in setup.apples}
    assert tuple(apples) == scene.apples, f"the setup's apples {tuple(apples)} are not the scene's {scene.apples}"
    optional = {"environment": setup.environment, "patches": setup.patches, "leaves": setup.leaves}
    block = {"apples": apples, "joints": setup.joints, "lamp": asdict(setup.lamp), "world": asdict(setup.world),
             **{key: value for key, value in optional.items() if value is not None}}
    return {"scene": scene.kind, "apple_names": scene.apples, "target_names": scene.targets,
            "instruction": scene.prompt, "appearance_seed": scene.seed, "aux_cam": scene.aux_camera, "setup": block}


def repeated(names) -> list[str]:
    """Names that occur more than once: a target named twice would count twice in the basket."""
    return sorted({name for name in names if list(names).count(name) > 1})


def problem(spec: dict, kind: str, apples: tuple, targets: tuple) -> str | None:
    """Reason a scene cannot be set up, or None."""
    staged = spec.get("setup")
    return (f"unknown kind {kind!r}, expected one of {KINDS}" if kind not in KINDS else
            "no apples" if not apples else
            "no targets" if not targets else
            f"apples {repeated(apples)} are named more than once" if repeated(apples) else
            f"targets {repeated(targets)} are named more than once" if repeated(targets) else
            f"targets {sorted(set(targets) - set(apples))} are not among the apples" if set(targets) - set(apples) else
            "no apple positions: needs pose_ranges, apple_world_positions or setup"
            if not (spec.get("pose_ranges") or spec.get("apple_world_positions") or staged) else
            f"the apples of a staged scene are among {SLOT_NAMES}" if staged and set(apples) - set(SLOT_NAMES) else
            f"setup has apples {sorted(staged['apples'])}, the scene {sorted(apples)}"
            if staged and sorted(staged["apples"]) != sorted(apples) else None)


def load(path, base_seed: int = 42) -> list[Scene]:
    """Load the scenes of a battery file. A scene that cannot be set up raises an error that names it."""
    battery = json.loads(Path(path).read_text())
    right = battery.get("front_camera_preset") in RIGHT_CAMERA_PRESETS
    scenes = []
    for index, spec in enumerate(battery["scenes"]):
        kind = spec.get("scene", spec.get("scene_kind", battery.get("task")))
        apples = tuple(spec.get("apple_names", ()))
        targets = tuple(spec.get("target_names", apples))
        if trouble := problem(spec, kind, apples, targets):
            raise ValueError(f"scene {index} of {path}: {trouble}")
        scenes.append(Scene(kind, apples, targets, prompt(spec), seed(spec, base_seed),
                            spec.get("aux_cam", "right" if right else "front"), spec,
                            setup(spec["setup"], apples) if "setup" in spec else None))
    return scenes


def slot_scales(scenes: list[Scene]) -> tuple[float, ...]:
    """Scale of each slot (5,) requested by the staged scenes, DEFAULT_SCALE for a slot none of them uses: the
    environment fixes the scales before the simulation starts. Raises an error naming the scene if one has no setup."""
    asked = {}
    for i, scene in enumerate(scenes):
        if scene.setup is None:
            raise ValueError(f"scene {i} has no setup: the environment stages only explicit scenes")
        for apple in scene.setup.apples:
            if asked.get(apple.slot, apple.scale) != apple.scale:
                raise ValueError(f"scenes disagree on the scale of {SLOT_NAMES[apple.slot]}: "
                                 f"{asked[apple.slot]} and {apple.scale}")
            asked[apple.slot] = apple.scale
    return tuple(asked.get(slot, DEFAULT_SCALE) for slot in range(APPLES))


def check_staging(scenes: list[Scene], kind: str, env_scales: list[list[float]], world: World | None):
    """Check that scenes fit environments of this kind with apple scales env_scales (E, 5), under the current World:
    raise an error if a scene is set in another kind, has no setup, needs a camera the environment lacks, has apples
    of other scales, or has another World.
    """
    if world is None:
        raise ValueError("no sun, dome and backdrop yet: call set_world first")
    for i, (scene, scales) in enumerate(zip(scenes, env_scales, strict=True)):
        if scene.kind != kind:
            raise ValueError(f"scene {i} is set in {scene.kind}, the environment is {kind}: run them in separate "
                             "processes (harvest.env.variants)")
        if scene.setup is None:
            raise ValueError(f"scene {i} has no setup: the environment stages only explicit scenes")
        if scene.aux_camera != "front":
            raise ValueError(f"scene {i} wants the {scene.aux_camera} camera: the environment has the front one")
        wrong = [f"{SLOT_NAMES[a.slot]} {a.scale} (environment {scales[a.slot]:.4f})" for a in scene.setup.apples
                 if abs(a.scale - scales[a.slot]) > 1e-6]
        if wrong:
            raise ValueError(f"scene {i} has apples of other scales: {', '.join(wrong)}; "
                             "scales are fixed when the simulation starts (events.apples)")
        if scene.setup.world != world:
            raise ValueError(f"scene {i} has another sun, dome or backdrop than those in force, which every "
                             "environment shares: call set_world first, when no episode is running")
