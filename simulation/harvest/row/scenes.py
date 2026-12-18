"""The orchard rows (the SNAP row and the hard row) in the simulator: units as the environments load them, the scenes
staged on them, and the light and sky of a round. Plain json, numpy, scipy and torch: no Isaac, no pxr, no coal.

A unit is a folder written by `harvest.row.snap_unit`, in the format of `harvest.row.unit`. Each environment holds one
unit for the whole process, in place of the hedge: apple slot k holds apple k of `unit.json`, and each slot beyond the
unit's apples holds the unit's first apple again, hidden on its own stem (`harvest.env.mdp.Stems`). The apples hang
where the unit placed them. Some have the plan the arm follows to pick them (`Plan`). A scene names its unit, which of
the apples with a plan hang and are to be picked (the other apples with a plan are hidden; apples without a plan
always hang), and the sun, sky dome and sky (a `RowWorld`), which all environments share.

The sky of a round is the bank scene's own, hazy and bright, or one of two others in the SNAP bank, each with its own
sun (`SKIES`). An evaluation battery is split into groups, one process each: the units of a group, one per
environment, and the bank scene whose sky and sun bearing they share.
"""
import hashlib
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from harvest import scenes, stems
from harvest.collect.sample import HEDGE_V1 as HEDGE
from harvest.scenes import Light, Sun, World

SLOTS = 16              # apple slots per row environment: maximum number of movable apples in a unit
MAX_LIFT_M = 1.5        # at this platform height the orchard ground would reach the hidden apples, 2 m down
WHITE = (1.0, 1.0, 1.0)     # sun colour comes from its temperature (harvest.env.row), sky colour from its texture
BANK_SKY = "bank"       # the sky of the bank scene that gives a unit its sky, sun and ground
EVERY_TARGET = ("hard",)    # rows whose apples in the box are all targets


class Sky(NamedTuple):
    """A sky that the dome of a round may show, with its matching sun."""
    file: str | None                    # in the SNAP bank's skies/; None: the bank scene's own
    sun_colour: tuple[float, float, float]      # multiplies the colour of the sun's temperature
    sun_elevation_deg: float | None     # None: the bank scene's elevation, 37 to 49 degrees


SKIES = {BANK_SKY: Sky(None, WHITE, None),
         "blue_clouds": Sky("blue_clouds.hdr", WHITE, None),
         "autumn_clear": Sky("autumn_clear.hdr", (1.0, 0.84, 0.64), 22.0)}     # a late October afternoon


@dataclass(frozen=True)
class Draws:
    """Light of a round: the sky dome intensity is log-uniform, the sun a multiple of it. In the front camera the bank
    scene's sky ranges from the dark grey of an overcast sky at the bottom of the range to light grey, and starts to
    saturate to white at the top; the two blue skies of the SNAP and hard rows range from navy to pale blue."""
    dome: tuple[float, float] = (100.0, 6400.0)
    sun_ratio: tuple[float, float] = (1.4, 2.8)


LIGHT = Draws()


@dataclass(frozen=True)
class RowWorld(World):
    """World of a round in the row, with the sky shown by the dome: a key of SKIES."""
    sky: str = BANK_SKY


@dataclass(frozen=True)
class Plan:
    """How the arm picks an apple, as found by `harvest.row.picks.plan` and checked on CPU with every apple of the
    unit hanging, so it also holds with fewer. Positions: fingertips relative to the arm root; hand: wxyz."""
    hand: tuple[float, ...]         # (4,) hand orientation during the approach and the pull
    pregrasp: tuple[float, ...]     # (3,) in front of the apple, where the waypoints end
    grasp: tuple[float, ...]        # (3,) straight in from there
    yaw: float                      # azimuth of the radial line through the grasp centre
    stops: tuple[tuple[float, ...], ...]    # (S, 6) joint waypoints from home to the pregrasp, linear in joint space
    side: tuple[float, ...]         # (3,) side step of the pull
    descent_m: float                # maximum actual hand descent in the pull, as far as the check covered
    retreat_share: float            # fraction of `grasp.DEFAULT.retreat_m`: the longest straight retreat that passed
    level: bool                     # hand level along the radial direction; otherwise turned, tilted or rolled


@dataclass(frozen=True)
class Apple:
    """A movable apple, as written in unit.json."""
    name: str
    usd: str                            # apple file
    pose: tuple[float, ...]             # (7,) model frame relative to the arm root, then wxyz
    scale: float
    centre: tuple[float, float, float]  # m: body centre in the apple frame, whose origin is below the body
    radius: float                       # m: horizontal radius of the body
    plan: Plan | None                   # pick plan; None for an apple that only moves with its neighbours
                                        # (snap_unit writes only targets, which all have a plan)


@dataclass(frozen=True)
class Unit:
    name: str                   # folder name
    usd: str                    # unit.usdc
    scene: str                  # bank scene that provides its sky, sun and (SNAP row) ground
    apples: tuple[Apple, ...]   # apple k goes in slot k
    colliders: int              # in unit.usdc: wood, static apples within reach, ground, stakes, wires, posts, platform
    lift_m: float
    kind: str                   # orchard in harvest.row.snap: "snap" or "hard"
    split: str                  # bank tree split it uses: "collection" or "evaluation"


class Table(NamedTuple):
    """Apples of several units, slot by slot. A slot beyond a unit's apples holds its first apple, marked absent."""
    pose: torch.Tensor          # (N, K, 7) relative to the arm root, then wxyz
    present: torch.Tensor       # (N, K) bool
    scale: torch.Tensor         # (N, K)
    centre: torch.Tensor        # (N, K, 3) m
    radius: torch.Tensor        # (N, K) m


@dataclass(frozen=True)
class Scene:
    unit: str                   # name of its unit, which selects the environment holding that unit
    apples: tuple[str, ...]     # hanging apples: those without a plan, and the targets
    targets: tuple[str, ...]    # hanging apples with a plan, to pick; the unit's other apples with a plan are hidden
    world: RowWorld             # sun, sky dome and sky during the scene
    seed: int                   # seed of everything random in the episode
    prompt: str = scenes.TRAINING_PROMPT
    idle_s: float = 0.0         # time the arm rests at home once the apples are in the basket
    unseen: tuple[str, ...] = ()    # targets on trees that no dataset unit uses: all targets, in an evaluation


class Group(NamedTuple):
    """Units of a battery held by one process, one per environment, and the scenes set on them."""
    sky: str                    # bank scene that sets the dome's first sky and the sun bearing
    units: tuple[Unit, ...]
    scenes: tuple[int, ...]     # indices of the battery's scenes, from 0


@cache
def foliage_sha256(file: str) -> str | None:
    """sha256 of a tree's foliage file (`harvest.row.snap.foliage`), None if the file does not exist; cached per
    process, since many units share a tree."""
    return hashlib.sha256(Path(file).read_bytes()).hexdigest() if Path(file).is_file() else None


@cache
def load_unit(folder: str) -> Unit:
    """Load the unit in `folder`. Raises an error if it has more movable apples than slots, stands too high, or hides
    faces of a foliage file that differs from the one it was built on (a unit.json without `foliage_sha256` skips
    this check). A unit where no apple has a plan has no movable apple: it loads, and callers that place units skip
    it (`planned`)."""
    path = Path(folder).resolve()
    written = json.loads((path / "unit.json").read_text())
    changed = [file for file, digest in written.get("foliage_sha256", {}).items() if foliage_sha256(file) != digest]
    assert not changed, (f"{path.name} hides leaves in {', '.join(changed)}, which is missing or not the foliage it was "
                         "built on (made again from a tree that changed?): its holes would hide other leaves; build "
                         "the unit again")
    apples = tuple(Apple(a["name"], str(path / a["usd"]), tuple(a["pose"]), a["scale"], tuple(a["centre"]),
                         a["radius"], plan(a["pick"]) if "pick" in a else None) for a in written["apples"])
    lift = written["placement"]["lift_m"]
    assert len(apples) <= SLOTS, f"{path.name} has {len(apples)} apples that move: the row has {SLOTS} slots"
    assert lift < MAX_LIFT_M, f"{path.name} stands {lift:.2f} m up: its ground would reach the hidden apples"
    return Unit(path.name, str(path / "unit.usdc"), written["scene"], apples, sum(written["colliders"].values()), lift,
                written["kind"], written["placement"]["split"])


def plan(pick: dict) -> Plan:
    """Plan of an apple as written in unit.json (`harvest.row.unit.pick_record`)."""
    vector = lambda key: tuple(pick[key])      # noqa: E731
    return Plan(vector("hand"), vector("pregrasp"), vector("grasp"), pick["yaw"], tuple(map(tuple, pick["stops"])),
                vector("side"), pick["descent_m"], pick["retreat_share"], pick["direction"] == [0, 0, 0])


def planned(unit: Unit) -> tuple[str, ...]:
    """Names of the apples of `unit` that have a plan."""
    return tuple(apple.name for apple in unit.apples if apple.plan)


def slots(unit: Unit) -> list[Apple]:
    """Apple in each slot of an environment holding `unit`: the unit's apples, then its first apple repeated."""
    return [unit.apples[k] if k < len(unit.apples) else unit.apples[0] for k in range(SLOTS)]


def files(units: list[Unit]) -> list[list[str]]:
    """File of every slot: K lists with one file per environment, the assets each slot spawns."""
    rows = [slots(unit) for unit in units]
    return [[row[k].usd for row in rows] for k in range(SLOTS)]


def table(units: list[Unit]) -> Table:
    """The apples of `units`, one unit per environment, slot by slot."""
    rows = [slots(unit) for unit in units]
    column = lambda key: torch.tensor([[getattr(apple, key) for apple in row] for row in rows])     # noqa: E731
    present = torch.tensor([[k < len(unit.apples) for k in range(SLOTS)] for unit in units])
    return Table(column("pose"), present, column("scale"), column("centre"), column("radius"))


def scene_on(unit: Unit, targets: tuple[str, ...], world: RowWorld, seed: int, **rest) -> Scene:
    """Scene on `unit` that picks `targets`, which hang together with the apples without a plan."""
    apples = tuple(apple.name for apple in unit.apples if apple.plan is None or apple.name in targets)
    return Scene(unit.name, apples, tuple(targets), world, seed, **rest)


def present(units: list[Unit], chosen: list[Scene]) -> torch.Tensor:
    """(E, K) bool: the slots each scene stages on its unit."""
    return torch.tensor([[k < len(unit.apples) and unit.apples[k].name in scene.apples for k in range(SLOTS)]
                         for unit, scene in zip(units, chosen, strict=True)])


def centres(pos: torch.Tensor, quat: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
    """Body centres (..., 3) of apples with frames at pos (..., 3) and orientation quat (..., 4) wxyz; `centre`
    (..., 3) is each body centre in the apple frame (`Apple.centre`)."""
    return pos + stems.rotate(quat, centre)


def roots(pos: torch.Tensor, quat: torch.Tensor, centre: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Roots (..., 3) of apples with frames at pos (..., 3) and orientation quat (..., 4) wxyz, in the form `grasp`
    expects: one radius below the body centre along world z, as in `harvest.row.picks.as_grasp`."""
    up = torch.tensor([0.0, 0.0, 1.0], dtype=pos.dtype, device=pos.device)
    return centres(pos, quat, centre) - radius[..., None] * up


def picking(unit: Unit, world: RowWorld, seed: int) -> Scene:
    """Collection scene on `unit`, drawn from `seed`: how many apples with a plan hang (one to all, uniformly; all of
    them on the rows of EVERY_TARGET, whose episodes aim at the evaluation goal of five apples, as their batteries
    do), which ones, and whether the arm rests at home at the end, as on the hedge."""
    rng, names = np.random.default_rng(seed), planned(unit)
    assert names, f"{unit.name} has no apple with a plan: nothing to pick"
    count = len(names) if unit.kind in EVERY_TARGET else int(rng.integers(1, len(names) + 1))
    chosen = sorted(rng.choice(len(names), size=count, replace=False))
    idle = HEDGE.idle_s if rng.random() < HEDGE.idle_prob else 0.0
    return scene_on(unit, tuple(names[i] for i in chosen), world, seed, idle_s=idle)


def skies(units: list[Unit]) -> tuple[str, ...]:
    """Skies the rounds of these units draw from: all of SKIES. All units in one process must share an orchard."""
    kinds = {unit.kind for unit in units}
    assert len(kinds) == 1, f"units of {sorted(kinds)} in one process"
    return tuple(SKIES)


def sun_at(rotation: tuple[float, ...], elevation_deg: float) -> tuple[float, ...]:
    """wxyz: the sun with orientation `rotation` (shining along its -z) moved to `elevation_deg`, same bearing."""
    to_sun = Rotation.from_quat(rotation, scalar_first=True).apply([0.0, 0.0, 1.0])
    bearing = np.degrees(np.arctan2(to_sun[1], to_sun[0]))
    turn = Rotation.from_euler("yz", [90.0 - elevation_deg, bearing], degrees=True)
    return tuple(turn.as_quat(scalar_first=True).tolist())


def world(seed: int, sun_rotation: tuple[float, ...], quantile: float | None = None,
          skies: tuple[str, ...] = (BANK_SKY,)) -> RowWorld:
    """Sun and sky dome of a round, drawn from `seed`, then one of `skies` with its sun colour and elevation; the sun
    shines from the bearing of `sun_rotation` (wxyz). With a `quantile` the dome intensity is not drawn but set to
    that quantile of its log-uniform range."""
    rng, (low, high) = np.random.default_rng(seed), np.log(LIGHT.dome)
    dome = float(np.exp(rng.uniform(low, high) if quantile is None else low + quantile * (high - low)))
    sun = dome * float(rng.uniform(*LIGHT.sun_ratio))
    name = skies[int(rng.integers(len(skies)))]         # drawn after the intensities, so they do not depend on `skies`
    sky = SKIES[name]
    turn = tuple(sun_rotation) if sky.sun_elevation_deg is None else sun_at(sun_rotation, sky.sun_elevation_deg)
    return RowWorld(Sun(sun, sky.sun_colour, turn), Light(dome, WHITE), None, sky=name)


def problem(spec: dict, unit: Unit | None) -> str | None:
    """Reason a battery scene cannot be staged, or None."""
    names = {apple.name: apple for apple in unit.apples} if unit else {}
    targets, unseen = spec.get("targets", []), spec.get("unseen", [])
    return ("its unit is not in any group of the battery" if unit is None else
            "no targets" if not targets else
            f"targets {scenes.repeated(targets)} are named more than once" if scenes.repeated(targets) else
            f"targets {sorted(set(targets) - set(names))} are not among the unit's apples" if set(targets) - set(names)
            else f"targets {sorted(t for t in targets if not names[t].plan)} have no plan in the unit"
            if any(not names[t].plan for t in targets) else
            f"unseen apples {sorted(set(unseen) - set(targets))} are not targets" if set(unseen) - set(targets) else None)


def load(path) -> tuple[list[Group], list[Scene]]:
    """Load a row battery: its groups (unit folders relative to the file) and its scenes. A scene that cannot be
    staged, or a unit in two groups, raises an error that names it."""
    battery, folder = json.loads(Path(path).read_text()), Path(path).parent
    groups = [(group["sky"], [load_unit(str(folder / name)) for name in group["units"]]) for group in battery["groups"]]
    group_of = {}
    for g, (_, units) in enumerate(groups):
        for unit in units:
            assert group_of.setdefault(unit.name, g) == g, f"{path}: {unit.name} is in two groups"
    by_name, out = {unit.name: unit for _, units in groups for unit in units}, []
    for index, spec in enumerate(battery["scenes"]):
        if trouble := problem(spec, by_name.get(spec["unit"])):
            raise ValueError(f"scene {index} of {path}: {trouble}")
        light = spec["world"]
        assert light.get("sky", BANK_SKY) in SKIES, f"scene {index} of {path}: no sky {light['sky']!r} in SKIES"
        world = RowWorld(Sun(**scenes.tuples(light["sun"])), Light(**scenes.tuples(light["dome"])), None,
                         sky=light.get("sky", BANK_SKY))
        out.append(scene_on(by_name[spec["unit"]], tuple(spec["targets"]), world, spec["seed"],
                            prompt=scenes.prompt(spec), unseen=tuple(spec.get("unseen", ()))))
    return [Group(sky, tuple(units), tuple(i for i, scene in enumerate(out) if group_of[scene.unit] == g))
            for g, (sky, units) in enumerate(groups)], out
