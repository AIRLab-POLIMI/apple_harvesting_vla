# Simulation

The simulator of the paper: an [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) scene of an **AgileX
PiPER** arm on an **AgileX Scout** harvesting apples. It records LeRobot demonstrations by teleoperation or with a
[cuRobo](https://github.com/NVlabs/curobo) motion planner, samples reproducible evaluation scenes, evaluates policy
checkpoints and collects DAgger corrections. The commands behind the paper's tables are in the
[README of this branch](../README.md); the real arm runs through [`../lerobot/`](../lerobot).

![The two scenes](docs/img/scenes.png)

*Two scenes, one robot: an AgileX PiPER arm on a Scout base, carrying the basket it fills. `hedge_v1` is the hedge
of the paper's datasets, and `hedge_v2` the same hedge with a visual profile closer to the real cameras.*

![The three cameras](docs/img/cameras.png)

*The policy is given the 640×360 **front** and **ego** frames; **right** is the other mount for the fixed camera, not
a third stream.*

Each apple hangs on a compliant 6-DOF joint that breaks at **30 N**, and only in the vertical direction, so the arm
has to pull rather than nudge. The joint is anchored to the world instead of to a branch. For the rest of the tour (one pick end to end, the fruit, the seventeen
special layouts and real-time chunking) see **[docs/simulator.md](docs/simulator.md)**.

## Features

- **Teleop recording**: drive the PiPER with an SO-101 leader arm and record LeRobot v3 datasets (`ego` +
  front/right cameras, joint or EE-pose schema).
- **Autonomous collection**: a cuRobo planner picks apples from ground-truth positions, with no teleop. The wrist
  camera is still in the loop: it corrects the grasp on the final approach, and the apple that dominates the ego view
  becomes the target if it holds for a few consecutive frames.
- **Scene sampling**: build reproducible, curated scene sets (apple counts, colors, distractor objects, hard-scene
  biasing) as portable JSON, so a run uses a curated set of scenes instead of random ones.
- **Policy evaluation in sim**: evaluate one or more checkpoints across scene sets.
- **DAgger**: roll out a policy and take over with the leader to correct it, including a failure-harvest workflow
  that targets exactly the scenes a policy gets wrong.
- **Scenes**: `hedge_v1`, the hedge of the paper's datasets; `hedge_v2`, the same hedge with its own materials,
  lighting and gripper mapping.

## Layout

```
simulation/
├── source/piper_harvest_lab/      # installable Isaac Lab extension (env cfgs, assets, library)
├── scripts/
│   ├── record_dataset.py          # teleop + dataset recording
│   ├── scene_picker.py            # sample scenes → JSON
│   ├── eval_policy.py             # evaluate checkpoints × scenes
│   ├── dagger_collect.py          # policy rollout + manual intervention
│   ├── replay_dataset.py          # offline inspection of recorded images and joint values
│   ├── collect/                   # autonomous cuRobo collector (+ AUTOCOLLECT_GUIDE.md)
│   ├── rendering/                 # figure + episode-video renderers
│   └── qp_rtc/                    # QP real-time-chunking inference engine
├── envs/                          # conda env setup script and the installer of vendor_patch/
├── vendor_patch/                  # 7-DOF SO-101 leader / PiPER follower LeRobot patch
├── examples/scenes/               # scene JSONs; paper/ holds the paper's batteries
├── examples/delays/               # chunk delays measured on the real arm, and constant ones
├── LICENSES/                      # third-party licence texts (see NOTICE.md)
└── docs/                          # documentation (see below)
```

## First run

Follow [docs/installation.md](docs/installation.md) for the one Isaac environment; `$SIM` below is its interpreter,
as in the [README of this branch](../README.md#installation).

This smallest live check needs an NVIDIA GPU but no leader arm or checkpoint. The first render can take longer while
Isaac compiles shaders and caches its props.

```bash
SMOKE_DIR="$(mktemp -d)"
OMNI_KIT_ACCEPT_EULA=YES env -u PYTHONPATH -u LD_LIBRARY_PATH $SIM -B \
  scripts/scene_picker.py --scene hedge_v1 --headless --num_scenes 1 --seed 0 \
  --output_json "$SMOKE_DIR/scene.json"
test -s "$SMOKE_DIR/scene.json"
```

## The seven commands

Full flag tables are in [usage.md](docs/usage.md); what follows is one working example each.

### Sample scenes: `scene_picker.py`

Builds the scene JSONs everything else consumes. Start here: it needs no hardware and proves the install in about a
minute.

```bash
$SIM -B scripts/scene_picker.py --scene hedge_v1 --headless \
    --num_scenes 25 --output_json scenes/eval25.json
```

`--scene` and `--output_json` are required. `--num_scenes N` is batch mode: it saves N scenes and exits on its own.
Omit it and the Isaac window opens and you decide: `S` saves the scene on screen, `R` builds a new one, `Q` ends the
session. `--seed 7` makes the set reproducible: same seed, same scenes.

### Record by teleoperation: `record_dataset.py`

Drives the PiPER with the SO-101 leader and records a LeRobot dataset. Like DAgger, this command needs a physical
leader arm.

```bash
$SIM -B scripts/record_dataset.py --output_dir datasets/my_run --scene hedge_v1 \
    --leader_port /dev/ttyACM0 --leader_type 6dof
```

`--output_dir` is required, `--leader_port` is not: it already defaults to `/dev/ttyACM0`, so pass it only if the
leader sits elsewhere. Your user has to be in the `dialout` group (`sudo usermod -aG dialout $USER`, then log out and
back in) or the port will not open at all. In the viewport, `S` starts and stops a recording, `C` discards it, `R`
builds a new scene. `--record_fps` defaults to 25 and throttles the cameras, which is the knob that matters when the
GPU cannot keep up with the leader in real time. The full flag table, the keyboard map and the 7-DOF/6-DOF leader
difference are in [usage.md](docs/usage.md).

### Collect without a robot: `collect/auto_collect_curobo.py`

cuRobo plans the arm from ground-truth apple positions, so datasets can be recorded without physical hardware:

```bash
$SIM -B scripts/collect/auto_collect_curobo.py --scene hedge_v1 \
    --output_dir outputs/collect/run1 --num_episodes 1000 \
    --target_frames 300000 --seed 0 --startup_seed 0 --headless
```

| Scene | Use |
|---|---|
| `hedge_v1` (default) | the paper's datasets and the standard evaluation battery |
| `hedge_v2` | collections and evaluations with the look of the real cameras |

There is one profile, `autocollector`, the default and the same on every scene, and the scene changes no tuning
value. A dataset of the recipe takes no `--tune`. An explicit `--tune NAME=VALUE` wins over the
profile; `--tune list` prints every value, and `--print_config` prints the resolved configuration without
starting Isaac.

`--output_dir` must be new, and `--resume` appends to an existing dataset of the same profile. `--num_episodes` caps
the attempts, so with a frame target give it enough of them. Blocks collected in parallel need different seeds and
are joined with `scripts/collect/merge_collections.py`. The short guide is [docs/collector.md](docs/collector.md);
flags, outputs and post-processing are in [AUTOCOLLECT_GUIDE.md](scripts/collect/AUTOCOLLECT_GUIDE.md).

### Evaluate checkpoints: `eval_policy.py`

Rolls checkpoints against scene sets, writes one row per episode to `episodes_simple.csv`, and closes with a summary
of the whole run.

```bash
$SIM -B scripts/eval_policy.py \
    --checkpoint /path/to/smolvla_ckpt \
    --scenes_file examples/scenes/curated_60_battery.json \
    --output_dir results/battery --num_repeats 3 --headless
```

`--checkpoint`, `--scenes_file` and `--output_dir` are required, and the first two are repeatable: pass
`--checkpoint` twice to compare two policies on the same scenes. Scene, apples, cameras and instruction come only
from the JSON. **Outcomes do not reproduce exactly across processes**, so compare outcomes rather than durations and
always use `--num_repeats`; see the warning in [usage.md](docs/usage.md#comparing-two-checkpoints).

The run writes `summary.txt` into `--output_dir` and prints the same lines:

```
<checkpoint> · curated_60_battery · 180 episodes (60 scenes x 3 repeats)
targets <k>/<n> (<p> % [<low>, <high>])   complete episodes <k>/180   <r> resets   median episode <t> s
ended: every apple in the basket <k>, an apple was lost on the way <k>, no progress, resets spent <k>

episodes not complete
scene  repeat  apples  end                 resets  seconds
   ...
```

**Targets** is the share of target apples that reached the basket, with its 95 % Wilson interval; **complete
episodes** counts the episodes in which every target did. The count is taken from the basket itself, not from the
task flag, and a top-down screenshot of the basket is saved per episode, so a disputed count can be checked by eye.
Because the outcome is not deterministic, one pass over a scene set is a sample, not a measurement: `--num_repeats`
runs each scene several times. The same summary can be recomputed from any results directory with
`$SIM -m piper_harvest_lab.eval_report <dir>`; see [usage.md](docs/usage.md#reading-the-result).

### Correct a policy by hand: `dagger_collect.py`

Runs a policy and lets you grab the leader mid-episode to fix it, recording both the policy frames and your
corrections.

The handover runs on `TAB`, and the leader's motors are on for exactly one phase of it. The policy drives, leader
**torque off**, so the arm you are holding stays limp. Press `TAB`: the simulated pose is converted to leader
coordinates and written as the goal *before* torque comes on (otherwise the servo would snap toward a stale
register), then **torque on**, and the leader drives itself to where the arm currently is. Policy inference pauses
here, real-time chunking included, so its thread is not competing with the teleop loop. Press `TAB` again once the
leader is within `--leader_align_tolerance`: **torque off**, and it is yours. A third `TAB` hands control back to the
policy, motors still off.

Both the policy frames and your corrections land in the same episode; there is no switch to keep only the
corrections. `--include_dagger_metadata` adds an `intervention_flag` column (with `a_base_proposed` and
`scene_index`) so the two can be told apart afterwards. It is off by default, which keeps the schema identical to a
standard PiPER dataset.

```bash
$SIM -B scripts/dagger_collect.py --checkpoint /path/to/ckpt \
    --output_dir datasets/dagger_run --scenes_file scenes/eval25.json --leader_type 6dof
```

Needs the leader arm. `--checkpoint` and `--output_dir` are required. `--leader_type 6dof` is the stock SO-101
leader; the 7-motor leader needs the vendor patch (see [Hardware requirements](#hardware-requirements)).

### Look at a dataset: `replay_dataset.py`

Replays a recorded dataset without starting the simulator. Its real use is sim-to-real alignment: record an episode
on the physical robot, replay it here, and compare the two camera streams frame by frame to see whether the simulated
cameras match the real ones or need moving.

```bash
$SIM -B scripts/replay_dataset.py --dataset_dir datasets/my_run
```

Four flags in total: `--dataset_dir` is required, `--save_video` writes an MP4.

### Pictures and videos: `rendering/render_scene.py`

```bash
$SIM -B scripts/rendering/render_scene.py --capture_policy_views --headless \
    --scene hedge_v1 --seed 42 --output_dir shots
```

Renders exactly what the policy sees, which is the quickest way to check a change to the environment.
`--capture_doc_view` instead renders a free perspective view of the scene, aimed with `--doc_eye` / `--doc_target`;
that is what made the figures in [simulator.md](docs/simulator.md). Add `--natural_ground` for either, or the
backdrop comes out a different palette colour every run. Rendering notes are in
[usage.md](docs/usage.md#rendering).

## Datasets and checkpoints

Datasets and checkpoints live on the Hugging Face Hub, not in this repository; the
[README of this branch](../README.md#checkpoints) lists those of the paper.

The teleoperated-data policies are trained on the 1M-frame dataset
[`AIRLab-POLIMI/piper-apples-sim-teleop`](https://huggingface.co/datasets/AIRLab-POLIMI/piper-apples-sim-teleop),
collected by hand in `hedge_v1`; the automatic-data policy on
[`AIRLab-POLIMI/piper-apples-sim-planner`](https://huggingface.co/datasets/AIRLab-POLIMI/piper-apples-sim-planner),
written by the cuRobo collector in the same format.

Evaluation does not read a dataset at all: `eval_policy.py` rolls a checkpoint out in the simulator against a scene
set, so what it needs is the scene JSON that `scene_picker.py` writes. Point `--checkpoint` at a downloaded
checkpoint directory.

## Hardware requirements

- **GPU**: NVIDIA with driver **570-589**, not 590 or newer: Isaac Sim 5.1 crashes at startup on 595 (validated: RTX
  5070 Ti, driver 580, Ubuntu 24.04). ~35 GB disk for the single conda env (it holds Isaac Sim, Isaac Lab, LeRobot
  and cuRobo together). System packages and conda are **not** installed by the setup script; see
  `docs/installation.md`.
- **Leader arm** (teleop / DAgger only): SO-101 leader on `/dev/ttyACM0` (user in the `dialout` group). A stock
  6-DOF leader uses `--leader_type 6dof`. The 7-DOF leader needs device modules that the pinned LeRobot 0.4.4
  install does not provide; the bundled 0.4.0 overlay cannot be applied to that install. See the
  [hardware setup](docs/installation.md#the-lerobot-vendor-patch). Scene picking, evaluation and replay need no
  hardware.

## Documentation

- [docs/simulator.md](docs/simulator.md), **what the simulation contains**: the two scenes and the three camera
  mounts, one pick end to end, the fruit and its real shape, the seventeen special layouts and how their frequency is
  set, what a recorded row contains, and real-time chunking.
- [docs/usage.md](docs/usage.md), **how to run it**: every entry point, full flag tables, worked commands, keyboard
  controls, the DAgger failure-harvest workflow.
- [docs/installation.md](docs/installation.md): the single conda environment, why the planner still needs its own
  process, the LeRobot vendor patch, `PHL_` environment variables, the Omniverse props that download on first run,
  troubleshooting.
- [docs/scenes.md](docs/scenes.md): the scene presets in detail and the scene JSON schema, which is the contract
  `scene_picker.py` writes and `eval_policy.py` reads.
- [docs/inference_and_test.md](docs/inference_and_test.md), **running a trained checkpoint**: the one inference entry
  point, the real-time-chunking layer and the rules on what a result may be compared with.
- [docs/api_spec.md](docs/api_spec.md): the options of the entry points other than `render_scene.py`, and how each
  one is checked.
- [docs/collector.md](docs/collector.md), **the collector in one page**: the command, the scenes and the rules.
- [scripts/collect/AUTOCOLLECT_GUIDE.md](scripts/collect/AUTOCOLLECT_GUIDE.md): the autonomous cuRobo collector in
  depth.

## Acknowledgments

Built with
[NVIDIA Isaac Lab / Isaac Sim](https://github.com/isaac-sim/IsaacLab),
[Hugging Face LeRobot](https://github.com/huggingface/lerobot), and
[NVIDIA cuRobo](https://github.com/NVlabs/curobo).

Third-party notices are collected in [NOTICE.md](NOTICE.md).
