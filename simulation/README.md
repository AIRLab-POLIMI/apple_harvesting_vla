# Simulation guide

How to collect datasets, evaluate policies and run DAgger and teleoperation in the simulator. The three environments
and the assets come from the [installation](../README.md#installation):

| Variable | Python | Runs |
|---|---|---|
| `SIM` | Isaac Sim 5.1, Python 3.11 | every script in `scripts/` but the three below |
| `BUILD` | Python 3.12 with `usd-core` | `build_row.py`, `row_battery.py`, `build_apple_textures.py` |
| `HARVEST_POLICY_PYTHON` | LeRobot 0.7.0, Python 3.12 | the policy, the dataset recorder and the leader arm, each in a process of its own |

Every command runs from `simulation/`. The scripts that start Isaac take `--headless --enable_cameras` (leave out
`--headless` to watch), and `--help` lists all options.

- [Collect a dataset](#collect-a-dataset)
- [Evaluate a policy](#evaluate-a-policy)
- [Orchard rows](#orchard-rows)
- [DAgger](#dagger)
- [Teleoperation](#teleoperation)
- [Train](#train)
- [Check the installation](#check-the-installation)

## Collect a dataset

A scripted expert picks the apples of random hedge scenes, one demonstration per episode, and records a LeRobot
dataset: wrist and front cameras at 360×640 and 30 fps, joint state (8) and joint action (7).

**1. Collect.**

```bash
PYTHONPATH=. $SIM -B scripts/collect.py --out data/hedge --episodes 600 --num_envs 8 --seed 1 \
    --headless --enable_cameras
```

| Option | Effect |
|---|---|
| `--scene hedge_v2` | the second hedge: brighter light, other apple textures |
| `--apples 3-5` | apples per scene, fewest-most (1-5 if not given) |
| `--mixed` | red apples, green apples and lemons; the instruction names the fruit to pick |
| `--empty 0.05` | this share of scenes has no apple: the arm rests at home |
| `--randomize` | physics, cameras and light drawn per episode, within the ranges of `harvest/randomize.py` |
| `--drift` | a slow drift on the executed commands; the dataset records the clean ones, so it shows how to recover |

**2. Check what was kept.** The screen gives a line per attempt, and `data/hedge/attempts.csv` a row, with the reason
an attempt was not kept (`no_basket_path`, `unreachable`, `target_gone`, `no_grip`, `no_detach`, `apple_knocked`,
`apple_dropped`, `not_home`). Look at an episode with LeRobot's viewer:

```bash
$(dirname $HARVEST_POLICY_PYTHON)/lerobot-dataset-viz --repo-id hedge --root data/hedge/dataset --episode-index 0
```

**3. Upload** to the Hub, with the tag LeRobot looks for:

```bash
HF=$(dirname $HARVEST_POLICY_PYTHON)/hf
$HF upload <user>/hedge data/hedge/dataset --repo-type dataset
$HF repos tag create <user>/hedge v3.0 --repo-type dataset
```

Good to know:
- `--episodes` is the least number of demonstrations kept: rounds of `--num_envs` attempts run until there are that
  many.
- The same seed and number of environments give the same attempts. Give every collection a seed of its own.
- A run that stops, or that you stop with Ctrl+C, keeps the episodes saved so far as its dataset. A second Ctrl+C
  ends the process at once.
- `--out` must be a new folder: a run never writes over a dataset.

## Evaluate a policy

A battery is a fixed list of scenes. The default is the 60 scenes of the lab hedge, `harvest/assets/scenes/curated_60.json`:

```bash
PYTHONPATH=. $SIM -B scripts/eval.py --checkpoint <folder with config.json> --actions joint \
    --out results/<name> --num_envs 8 --headless --enable_cameras
```

| Option | Effect |
|---|---|
| `--actions` | what the checkpoint commands: `joint`, or the hand pose as `rpy`, `ref_rpy`, `rot6d` or `ref_rot6d` |
| `--mode rtc --delays real` | chunks arrive late, with the delays measured on the real arm, and continue the previous one |
| `--mode qp_rtc --delays real` | as `rtc`, and each chunk is smoothed into the arm's last command |
| `--repeats 3` | episodes per scene, each with its own noise |
| `--only 26-35` | a part of the battery |
| `--scenes harvest/assets/scenes/orchard_10.json` | another battery |
| `--randomize` | physics and cameras drawn per episode, the light per group of scenes |

`results/<name>/` holds:
- `summary.txt`: a line per episode and the totals, as on the screen;
- `episodes.csv` and `targets.csv`: one row per episode and per target apple;
- `run.json`: the settings, so that a run continues only as it began;
- `eval.log`: Isaac's messages.

Good to know:
- `--actions` is not guessed from the checkpoint. A wrong format of the same width gives an arm that flails without
  an error.
- The same command again continues a run that stopped. A different checkpoint, battery or setting needs a new `--out`.
- Two runs of the same command can end a few scenes differently: SmolVLA computes partly in 16 bits and the
  simulator is not deterministic across processes. Compare delivery rates over a battery, not single scenes:
  `PYTHONPATH=. $SIM -B scripts/compare.py results/<a> results/<b>` gives the difference with a 95 % bootstrap
  interval over the scenes.
- Scenes run side by side only under the same light; scenes with a light of their own run one at a time.
- A new battery of the hedge, drawn as the collection draws its scenes: `PYTHONPATH=. $SIM -B scripts/hedge_battery.py
  --scene hedge_v2 --seed 102 --scenes 60 --apples 3-5 --out results/v2_60.json`. Give it a seed that no collection
  used.
- SmolVLA and X-VLA run without a camera the simulator does not have; ACT and Diffusion Policy need every camera they
  were trained with.

## Orchard rows

A row is a folder of units built on CPU, each with three trees, their wires and posts and the apples within the arm's
reach; every environment holds one unit. `snap` is a trellised row; `hard` is a dense row of spindles with clustered
fruit, where the expert may turn the wrist up to 45° and picks by pulling down.

```bash
# 100 units for the datasets, then a look at the first 16 in the simulator
PYTHONPATH=. $BUILD -B scripts/build_row.py --orchard snap --seed 1 --units 100 --out data/snap_units --workers 8
PYTHONPATH=. $SIM -B scripts/check_row.py --units data/snap_units --count 16 --out results/check_row \
    --headless --enable_cameras

# collect in parts of 16 units, each with its own --only, --seed and --out, then merge the parts
PYTHONPATH=. $SIM -B scripts/collect.py --out data/snap/part_1 --row data/snap_units --only 1-16 --rounds 30 \
    --seed 1 --headless --enable_cameras
PYTHONPATH=. $SIM -B scripts/collect.py --out data/snap/part_2 --row data/snap_units --only 17-32 --rounds 30 \
    --seed 2 --headless --enable_cameras
$(dirname $HARVEST_POLICY_PYTHON)/lerobot-edit-dataset --new_repo_id snap --new_root data/snap/dataset \
    --operation.type merge --operation.repo_ids "['part_1', 'part_2']" \
    --operation.roots "['data/snap/part_1/dataset', 'data/snap/part_2/dataset']"

# an evaluation battery on trees the datasets never see: 12 groups of 4 units, one process per group
PYTHONPATH=. $BUILD -B scripts/row_battery.py --orchard snap --seed 2 --units 48 --per_group 4 \
    --out results/snap_battery --workers 8
for g in $(seq 1 12); do PYTHONPATH=. $SIM -B scripts/eval.py --checkpoint <folder with config.json> \
    --actions joint --scenes results/snap_battery/battery.json --group $g --out results/<name> \
    --headless --enable_cameras; done
```

Good to know:
- `--orchard hard` for the dense row.
- `build_row.py` and `row_battery.py` draw from different trees; the collection refuses a battery's units.
- 16 units per process keep the simulation fast and fit in about 10 GB of GPU memory.
- The parts of one row merge; a hedge dataset and a row dataset do not, as their apple-box columns differ in width.
- An episode's goal is five targets in the basket, or all of them if it has fewer.
- `--slots` in `eval.py` sets how many apples of a unit can move (16 if not given). Batteries from `row_battery.py`
  need no more; a battery where every apple of the canopy can be picked needs more slots, 100 for the paper's dense
  row.
- A unit keeps the hash of the foliage it was built on and refuses to load once that changes: build it again.
- `eval.py --driver expert`, in place of `--checkpoint` and `--actions`, runs the scripted expert on a row battery.

## DAgger

A joint-space checkpoint drives, and where it fails the scripted expert takes over from where the arm is. Every
segment is an episode of `<out>/dataset`; LeRobot's `intervention` column marks the corrections, listed in
`<out>/corrections.json`, and the policy's segments are in `<out>/policy.json`.

```bash
PYTHONPATH=. $SIM -B scripts/dagger.py --checkpoint <folder with config.json> --out data/dagger --scenes 24 \
    --num_envs 8 --seed 1001 --headless --enable_cameras
```

| Option | Effect |
|---|---|
| `--randomize --apples 3-5` | as in the collection |
| `--row data/snap_units --only 1-16 --rounds 3` | on a row, in place of `--scenes` and `--num_envs` |
| `--clumsy` | no policy: an expert that misses every pick, and the corrections that follow; only the corrections are recorded |

Train on the corrections only, or cut them into a dataset of their own:

```bash
LEROBOT=$(dirname $HARVEST_POLICY_PYTHON)
$LEROBOT/lerobot-train --dataset.repo_id=dagger --dataset.root=data/dagger/dataset \
    --dataset.episodes="$(cat data/dagger/corrections.json)" ...
$LEROBOT/lerobot-edit-dataset --repo_id dagger --root data/dagger/dataset --new_repo_id corrections \
    --new_root data/dagger/corrections --operation.type delete_episodes \
    --operation.episode_indices "$(cat data/dagger/policy.json)"
```

Give DAgger a seed that the checkpoint's datasets did not use.

## Teleoperation

An SO-101 leader with seven motors drives the arm in Isaac's window: S starts and saves an episode, C redoes the
scene, N goes to the next, Q quits. It needs `lerobot[feetech]==0.7.0` in the LeRobot environment and the
calibration file written by the fork's `lerobot-calibrate` (see [`lerobot/README.md`](../lerobot/README.md#leader-calibration)):

```bash
CALIBRATION=path/to/leader.json
PYTHONPATH=. $SIM -B scripts/teleop.py --out data/teleop --port /dev/ttyACM0 --calibration $CALIBRATION \
    --enable_cameras
```

`--replay data/hedge --attempt 3` plays back a kept attempt of a collection on its own scene, with no leader; the
collection must be of the hedge, made without `--randomize` and `--drift`.

## Train

Training uses LeRobot's `lerobot-train`. On Colab, `notebooks/train_smolvla.ipynb` fine-tunes SmolVLA with the recipe
of the paper's main policy; prepare the dataset first with `notebooks/train_tools.py` (its docstring gives the
steps: merging with real data, then the wrist normalization floor). A short local run checks that a dataset trains:

```bash
LEROBOT=$(dirname $HARVEST_POLICY_PYTHON)
CAMERAS='{"observation.images.ego": "observation.images.camera1",
         "observation.images.front": "observation.images.camera2"}'
$LEROBOT/lerobot-train --policy.path=Faless/smolvla_base_adapted --dataset.repo_id=hedge \
    --dataset.root=data/hedge/dataset --rename_map="$CAMERAS" --dataset.video_backend=torchcodec --batch_size=8 \
    --steps=10 --save_freq=10 --policy.push_to_hub=false --output_dir=results/hedge_train --job_name=hedge
```

Its checkpoint, `results/hedge_train/checkpoints/000010/pretrained_model`, goes to `eval.py` like any other.

## Check the installation

| Command | What it shows |
|---|---|
| `scripts/look.py --kind hedge_v2 --scenes 8 --seed 1 --out results/look` | the first frames of generated scenes, in a mosaic per camera |
| `scripts/benchmark.py --scene hedge_v2 --num_envs 8` | simulated frames per second |
| `scripts/check_stems.py --num_envs 4 --stem eval` | apples settle, hold still and break off under a growing pull |
| `scripts/check_randomize.py --out results/check_randomize` | every quantity of `--randomize` changes what it should |
| `scripts/check_row.py --units <folder> --count 16 --out results/check_row` | units side by side, apples restaged, camera images, speed |

Run each as `PYTHONPATH=. $SIM -B <command> --headless --enable_cameras`. The `check_*` scripts end with code 1 when
a criterion fails, after printing every number.
