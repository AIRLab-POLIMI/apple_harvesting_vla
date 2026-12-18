"""Scenes with two or three fruit varieties for the collection on hedge_v1: red apples, green apples and lemons. The
instruction names one variety in the scene; its fruits (one to three) are the targets, and the others are distractors
that the expert leaves on the tree. Each variety has one sentence, so the instruction alone tells the policy what to
pick.

`dress` takes a scene from `sample.scene`, which places the apples, and draws the rest: the target variety
(uniformly), the number of targets, the other varieties and their counts, the variety of each slot, and a texture for
each red apple. A target must not wait for a distractor in pick order (one in front of it, or below it within the
pull's reach), since the expert would have to pick the distractor: the fruits are redrawn on the same apples, up to
TRIES times, so the apple placement stays as in every collection (redrawing the placement would under-represent
crowded scenes, whose first draws are often blocked). `dress` returns None, and the scene is drawn again, when it has
fewer than two apples or no draw passes (rare).

`scene` is the dressed scene of an attempt, as drawn by a collection (`collection.hedge`) and a battery
(`scripts/hedge_battery.py`); `asking` switches the instruction of a dressed scene to another variety in it: a
battery runs each scene once per variety.
"""
import itertools
from dataclasses import dataclass, replace

import numpy as np

from harvest import scenes
from harvest.collect import order, sample
from harvest.seeds import MIXED, SCENES, seed_of


@dataclass(frozen=True)
class Variety:
    fruit: str                          # one of scenes.FRUITS
    textures: tuple[str | None, ...]    # one drawn per fruit of the variety; None keeps the apple's own
    instruction: str


VARIETIES = {
    "red": Variety("apple", sample.HEDGE_V1.textures, scenes.TRAINING_PROMPT),
    "green": Variety("apple", ("usd/extra/textures_apples/green_apple.png",),
                     "Pick the green apples one by one and place them into the green basket"),
    "lemon": Variety("lemon", (None,), "Pick the lemons one by one and place them into the green basket"),
}
MOST_TARGETS = 3
TRIES = 10                      # fruit draws on the same apples before the scene is redrawn
RULES = order.CAREFUL           # the expert's pick order (expert.Expert.rules)


def varieties(rng: np.random.Generator, n: int) -> tuple[str, list[str]]:
    """Target variety and the variety of each of `n` apples (n >= 2): 1-3 targets and at least one distractor. The
    distractors are of one other variety or, half of the time when there are at least two, of both."""
    target = list(VARIETIES)[int(rng.integers(len(VARIETIES)))]
    k = int(rng.integers(1, min(MOST_TARGETS, n - 1) + 1))
    others = [v for v in VARIETIES if v != target]
    rng.shuffle(others)
    rest = n - k
    first = int(rng.integers(1, rest)) if rest >= 2 and rng.random() < 0.5 else rest     # both, or the first only
    kinds = [target] * k + [others[0]] * first + [others[1]] * (rest - first)
    return target, [kinds[i] for i in rng.permutation(n)]


def blocked(apples: dict, targets: set[str]) -> bool:
    """Whether a target waits for a distractor in pick order; `apples` is {name: (root (3,), radius)}."""
    return any(first not in targets and then in targets for first, then in order.constraints(apples, RULES))


def dress(scene: scenes.Scene, seed: int) -> scenes.Scene | None:
    """`scene` with its apples dressed as two or three varieties and an instruction naming one of them, whose fruits
    are the targets; None if no valid dressing is found (see the module docstring)."""
    n = len(scene.setup.apples)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    roots = {name: (np.array(a.pose[:3]), scenes.APPLE_RADIUS_M * a.scale)
             for name, a in zip(scene.apples, scene.setup.apples)}
    for _ in range(TRIES):
        target, kinds = varieties(rng, n)
        targets = tuple(name for name, kind in zip(scene.apples, kinds) if kind == target)
        if not blocked(roots, set(targets)):
            break
    else:
        return None
    apples = tuple(replace(apple, fruit=VARIETIES[kind].fruit,
                           texture=VARIETIES[kind].textures[int(rng.integers(len(VARIETIES[kind].textures)))])
                   for apple, kind in zip(scene.setup.apples, kinds))
    spec = scene.spec | {"target": target, "fruits": dict(zip(scene.apples, kinds))}
    return replace(scene, targets=targets, prompt=VARIETIES[target].instruction, spec=spec,
                   setup=replace(scene.setup, apples=apples))


def scene(seed: int, attempt: int, scales: tuple[float, ...], world: scenes.World, draws: sample.Draws
          ) -> scenes.Scene:
    """Dressed scene of a collection attempt: the `sample.scene` with key (seed, SCENES, attempt, k), dressed with
    (seed, MIXED, attempt, k), for the first k = 0, 1 ... that can be dressed. The key (seed, SCENES, attempt, 0)
    equals (seed, SCENES, attempt), so k = 0 places the apples as the same attempt of a plain collection."""
    for k in itertools.count():
        plain = sample.scene(seed_of(seed, SCENES, attempt, k), scales, world, draws)
        if (dressed := dress(plain, seed_of(seed, MIXED, attempt, k))) is not None:
            return dressed


def asking(scene: scenes.Scene, variety: str) -> scenes.Scene:
    """The dressed scene with the instruction naming `variety`, which must be present: its fruits become the targets.
    The targets may then wait for a distractor in pick order, which `dress` does not allow: harder, but valid."""
    fruits = scene.spec["fruits"]
    assert variety in fruits.values(), f"the scene shows {sorted(set(fruits.values()))}, not {variety}"
    return replace(scene, targets=tuple(name for name in scene.apples if fruits[name] == variety),
                   prompt=VARIETIES[variety].instruction, spec=scene.spec | {"target": variety})
