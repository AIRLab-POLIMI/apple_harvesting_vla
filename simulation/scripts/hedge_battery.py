"""Write a hedge battery for scripts/eval.py, on CPU: scenes drawn as in the collection (`harvest.collect.sample`),
each apple slot with the same scale in all of them, and a new World every PER_WORLD scenes.

    PYTHONPATH=. python -B scripts/hedge_battery.py --scene hedge_v2 --seed 102 --scenes 60 --out <file>.json
    ... --apples 3-5        min-max apples of a random scene: 1-5 if not given
    ... --mixed             hedge_v1 with red apples, green apples and lemons (`harvest.collect.mixed`), each scene
                            once for every variety it shows, with the instruction naming it ("asked" in the file)

An evaluation fixes the scale of each slot for the whole run, and runs in parallel only scenes under the same sun, sky
dome and exposure: with --num_envs PER_WORLD a World's scenes run at once. Then: scripts/eval.py --scenes <file>.
A seed draws as in a collection or DAgger run (`harvest.collect.collection`), so a battery should use an unused seed.
With a used seed the scenes have the layouts, apples and textures of the first attempts of that run, but all with the
apple sizes of environment 0 (`harvest.seeds`): an attempt in another environment had other sizes, and may have had
other roots and another lamp. The Worlds change every PER_WORLD scenes, in a collection every round. The same seed and
Python version give a byte-identical file (numpy versions differ in the last digit of a colour).
"""
import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

from harvest import scenes
from harvest.collect import mixed, sample
from harvest.seeds import SCALES, SCENES, WORLDS, seed_of

PER_WORLD = 10                      # scenes under one World
UNITS = "as in harvest/assets/scenes/curated_60.json; patches, leaves, branch_m and exposure: harvest.scenes"


def battery(kind: str, seed: int, count: int, apples: str | None, fruits: bool = False
            ) -> tuple[tuple[float, ...], list[scenes.Scene]]:
    """The scale of each slot, and `count` scenes of `kind` with a new World every PER_WORLD scenes; with `fruits`,
    the scenes are dressed as in a mixed collection, each once for every variety it shows."""
    draws = sample.counted(sample.DRAWS[kind], apples)
    scales = sample.slot_scales(seed_of(seed, SCALES), draws)
    worlds = [sample.world(seed_of(seed, WORLDS, g), draws) for g in range(-(-count // PER_WORLD))]
    if not fruits:
        return scales, [sample.scene(seed_of(seed, SCENES, i), scales, worlds[i // PER_WORLD], draws)
                        for i in range(count)]
    dressed = [mixed.scene(seed, i, scales, worlds[i // PER_WORLD], draws) for i in range(count)]
    return scales, [mixed.asking(s, v) for s in dressed for v in sorted(set(s.spec["fruits"].values()))]


def line(g: int, chosen: list[scenes.Scene]) -> str:
    world, apples = chosen[0].world, [apple for scene in chosen for apple in scene.setup.apples]
    text = (f"world {g + 1}  {len(chosen)} scenes   sun {world.sun.intensity:5.0f}   "
            f"dome {world.dome.intensity:5.0f}   exposure {world.exposure:+.2f}   apples {len(apples)}")
    if chosen[0].setup.patches is None:
        return text
    return f"{text} ({sum(apple.branch_m is not None for apple in apples)} with a peg)"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, choices=("hedge_v1", "hedge_v2"))
    parser.add_argument("--seed", type=int, required=True, help="seed of the apple scales, the scenes and the lights")
    parser.add_argument("--scenes", type=int, required=True)
    parser.add_argument("--apples", help="min-max apples of a random scene, e.g. 3-5; 1-5 if not given. "
                                         "Special layouts keep their own count")
    parser.add_argument("--mixed", action="store_true", help="hedge_v1: mixed fruits, each scene once per variety")
    parser.add_argument("--out", type=Path, required=True, help="battery file")
    args = parser.parse_args()
    assert not args.out.exists(), f"{args.out} already exists"
    assert not args.mixed or args.scene == "hedge_v1", "--mixed: on hedge_v1 only"
    scales, drawn = battery(args.scene, args.seed, args.scenes, args.apples, args.mixed)
    source = f"scripts/hedge_battery.py --scene {args.scene} --seed {args.seed} --scenes {args.scenes}" + (
        f" --apples {args.apples}" if args.apples else "") + (" --mixed" if args.mixed else "")
    written = [{**scenes.spec_of(scene), "layout": scene.spec["layout"]}
               | ({"asked": scene.spec["target"]} if args.mixed else {}) for scene in drawn]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"task": args.scene, "source": source, "units": UNITS, "scenes": written},
                                   indent=1) + "\n")
    assert [replace(s, spec={}) for s in scenes.load(args.out)] == [replace(s, spec={}) for s in drawn], \
        f"{args.out} does not read back as the scenes drawn"
    for g, (_, chosen) in enumerate(itertools.groupby(drawn, key=lambda scene: scene.world)):
        print(line(g, list(chosen)))
    special = sum(scene.spec["layout"] != "random" for scene in drawn)
    print(f"scales of {' '.join(scenes.SLOT_NAMES)}: {' '.join(f'{s:.2f}' for s in scales)}")
    print(f"battery of {len(drawn)} scenes of {args.scene} ({special} with a special layout) in {args.out}")


if __name__ == "__main__":
    main()
