# Usage

Five public entry points live in `scripts/`. Run each with the Isaac Lab env
interpreter (see [installation.md](installation.md)). Examples below assume the
env python is on `PATH` as `python`; substitute the full interpreter path if
not. GUI runs need a display; headless-capable modes are noted.

| Script | What it does | Needs leader HW |
| --- | --- | --- |
| `record_dataset.py` | Teleop demonstrations → LeRobot dataset | yes |
| `scene_picker.py` | Sample scene layouts → scene JSON | no |
| `eval_policy.py` | Evaluate checkpoints × scene JSONs | no |
| `dagger_collect.py` | Policy rollout + manual leader intervention | yes |
| `replay_dataset.py` | Replay a recorded dataset (no sim) | no |

`record_dataset`, `scene_picker` and `dagger_collect` take `--scene`, one of the
task presets `hedge_v2` and `hedge_v1` (see [scenes.md](scenes.md)).
The auto-collector takes `hedge_v1` (its default) or `hedge_v2`.

On `hedge_v2`, normalized gripper 100 is 35 mm of travel per finger (70 mm
combined), in both recorded states and commands, and a new dataset gets
`meta/gripper_mapping.json`. `hedge_v1` normalizes on the authored finger limits
and writes no marker. `--resume` rejects a dataset whose marker differs from the
scene's. To mix datasets with different gripper scales, convert copies with the
[offline merge](#merge-calibrated-simreal-datasets). The
scale changes the data mapping, not the gripper force.

---

## `record_dataset.py`: teleop recording

Teleoperate the Piper with the SO-101 leader and record a LeRobot-format
dataset. Requires the leader arm on `--leader_port` (default `/dev/ttyACM0`).

**Core flags**

| Flag | Default | Meaning |
| --- | --- | --- |
| `--output_dir` | required | Dataset output directory. |
| `--resume` | off | Continue recording into an existing dataset (errors if the dir exists without `--resume`). |
| `--scene` | `hedge_v2` | Task preset. |
| `--distractor_colors` | – | Apple colours present but not to be picked. |
| `--distractor_objects` | – | `lemon`, `orange`, `kiwi`, `onion` as visual overrides. |
| `--apple_colors [C ...]` | `red` | Target-color pool; every target is assigned one of these visuals. Pass `--apple_colors` with no values together with distractors for a distractor-only recording. The default instruction follows this pool. |
| `--min_apples` / `--max_apples` | scene preset | Apple-count range, enforced on every scene kind and re-applied on every reset (`R` included). Passing either one turns enforcement on; leaving both out keeps the scene's own sampling. A range wider than the scene's apple slots is clamped with a warning, and the count the reset actually produced is printed as `[INFO] Apples in scene: N`. |
| `--aux_cam {front,right}` | `front` | Auxiliary camera saved alongside `ego` (`right` = Scout base right-side mount). |
| `--instruction` | derived | Task text stored in the dataset `task` field; by default it names the selected target-color pool. |
| `--record_fps` | `25` | Recording rate. |
| `--leader_port` | `/dev/ttyACM0` | Leader serial port (Advanced). |

**Keyboard** (in the viewport):

| Key | Action |
| --- | --- |
| `S` | Start / stop recording (stopping saves the episode) |
| `C` | Cancel recording (discard current episode) |
| `R` | Reset the world (new scene) |
| `T` | Replay the last scene layout |
| `Q` | Quit |

```bash
# Fresh dataset, default hedge scene, red apples
python scripts/record_dataset.py --output_dir datasets/my_run --scene hedge_v2

# Resume an existing dataset
python scripts/record_dataset.py --output_dir datasets/my_run --resume

# Red + green apples, right-side aux camera
python scripts/record_dataset.py --output_dir datasets/mixed \
    --scene hedge_v1 --apple_colors red green --aux_cam right
```

### Leader arm type: `--leader_type` (7dof / 6dof)

- `7dof` (default): the project's **custom 7-DOF SO-101** leader (6 arm joints +
  gripper). It needs the [LeRobot vendor patch](installation.md#the-lerobot-vendor-patch),
  which applies to LeRobot 0.4.0 only; the install ships 0.4.4 without it.
- `6dof`: a **stock SO-ARM/SO-101 leader** (plain `so101_leader`, 5 arm joints +
  gripper), no patch needed. Piper joint 4 (`j4`) is pinned to `0.0`; the recorded
  dataset format is identical to `7dof`.

---

## `scene_picker.py`: sample scenes to JSON

Build reproducible scene layouts and save them to a JSON that `eval_policy`
(and the renderers) consume. **No teleop, no leader hardware**: the robot sits
in home pose. Passing `--num_scenes` enables unattended batch mode; add
`--headless` to avoid the GUI.

**Core flags**

| Flag | Default | Meaning |
| --- | --- | --- |
| `--scene` | required | Task preset. |
| `--apple_colors [C ...]` | `red` | Target-color pool, applied to the saved scene visuals. Pass the flag with no values when distractors are given to create `target_names=[]`. The default instruction follows this pool. |
| `--distractor_colors [C ...]` | – | Non-target apple colors present in the scene. |
| `--distractor_objects [O ...]` | – | Non-apple distractor objects (`lemon`, `orange`, `kiwi`, `onion`) as visual USD overrides. |
| `--min_apples` / `--max_apples` | `1` / `5` | Apple-count range, enforced on every scene kind. Passing either one turns enforcement on; leaving both out keeps the scene's own sampling. A range wider than the scene's slots is clamped with a warning. |
| `--seed` | – | Seed the sampling: same seed + same flags = same scenes. Recorded in the JSON. Unset = a different set every run. |
| `--aux_cam {front,right}` | `front` | Auxiliary camera recorded in the scene metadata. |
| `--instruction` | derived | Instruction stored per scene (becomes the eval prompt); by default it names the target-color pool. |
| `--num_scenes` | – | Enable batch mode: auto-save/resample and quit after this many scenes. Omit for interactive S/R/Q control. |
| `--output_json` | required | Output JSON path (resolved relative to CWD). |
| `--overwrite` | off | Overwrite the output file if it exists (else errors). |

**Keyboard**: `S` save current scene · `R` resample (new scene) · `Q` quit.

```bash
# Interactive: pick 25 hedge scenes by hand
python scripts/scene_picker.py --scene hedge_v2 \
    --output_json scenes/eval25.json

# OOD set: red targets + green distractors + non-apple objects
python scripts/scene_picker.py --scene hedge_v2 --apple_colors red \
    --distractor_colors green --distractor_objects lemon orange \
    --num_scenes 20 --output_json scenes/ood.json

# Unattended batch of 60 hard scenes (bias toward 4-5 apples), headless
python scripts/scene_picker.py --scene hedge_v2 --headless \
    --num_scenes 60 --min_apples 4 --max_apples 5 \
    --output_json scenes/hard60.json

# Reproducible: same --seed and flags rebuild the same scenes
python scripts/scene_picker.py --scene hedge_v1 --headless \
    --num_scenes 10 --min_apples 2 --max_apples 4 --seed 7 \
    --output_json scenes/hedge10.json
```

---

## `eval_policy.py`: evaluate checkpoints on scenes

Roll out one or more checkpoints against one or more scene JSONs (the Cartesian
product) and write per-episode results. Scene, apples, cameras and instruction
come **only from the JSON**: there are no scene-override flags.
Needs no leader hardware. Ready-made scene sets live in
[`examples/scenes/`](scenes.md#ready-made-scene-batteries): two 3-scene OOD smoke sets,
the 8-scene moving-target set and the 60-scene `curated_60_battery.json` used for the main
in-distribution benchmark.

**Core flags**

| Flag | Default | Meaning |
| --- | --- | --- |
| `--checkpoint PATH` | required, repeatable | A checkpoint dir, or a parent `checkpoints/` dir that expands to all checkpoints inside. Pass multiple times to compare policies. |
| `--scenes_file PATH` | required, repeatable | Scene JSON. Pass multiple times to concatenate sets. |
| `--output_dir` | required | Where results are written (`episodes_simple.csv` is the primary output, rewritten after every episode). |
| `--num_repeats` | `1` | Repeats per scene per checkpoint. |
| `--episode_duration_s` | `400` | Max duration of a single episode (sim seconds). |
| `--time_budget_s` | off | Wall-clock cap for the whole run, from process start. Checked between episodes: once exceeded the run stops cleanly (`run_exit_reason=time_budget`), keeping every finished episode in the CSV; the running episode is never truncated. |
| `--resume` | off | Resume only when checkpoint(s), scene-file contents and effective eval configuration match `run_manifest.json`; then skip every completed (scene, repeat) in `episodes_simple.csv`, keep those rows, and continue episode numbering. On an output directory that does not exist yet it simply starts the run, so the same `--time_budget_s --resume` command can be re-issued from the first invocation to the last. |
| `--seed` | `42` | Base seed for deterministic scene appearance and inference. |
| `--policy_format {auto,joint,ee}` | `auto` | Policy action/state format; auto-detected from each checkpoint by default. |
| `--headless` | off | Run without the GUI viewport. |
| `--tune NAME=VALUE` | – | Override one fixed tuning value (repeatable); `--tune list`, given with the required flags, prints the table. See below. |

**Inference mode**: `--inference_mode {sync,rtc,qp_rtc}` selects the raw
synchronous policy, RTC background chunking, or RTC with QP smoothing. The
scene JSON's `instruction` is authoritative for language-conditioned policies.

**Diagnostics & artifacts**: `--trace` (the per-event log: every detach, every
apple entering the basket, every stall; off by default, when a run prints two
lines per episode and the closing summary), `--save_reset_screenshots`,
`--no_capture_lost_detaches`,
`--capture_detach_ego`, `--detach_clip_frames N`, `--export_failed_scenes` (see
workflow below), `--video_dir` (per-episode mp4), `--rtc_dump_dir` (see below).
Basket screenshots and Fabric are fixed production behavior.

`--detach_clip_frames N` exists because one frame cannot say what happened. The
`lost`/`held` label (and the `lost_detaches/` screenshot) read the gripper's
contact tau **one step after the apple has already left the stem**, so a fruit
that was struck and knocked down is indistinguishable from one that was held and
dropped: tau may have peaked an instant earlier. The flag saves the N frames
either side of each target detach, both cameras, with every frame's own tau in
its filename, under `detach_clips/ep###_t####_apple_(held|lost)/`. 30 is one
second either side. Use `--video_dir` instead when the whole episode is wanted.

**Tuning values**: fixed runtime parameters (QP-RTC engine
`rtc_*`/`qp_*`/
`sync_pause_ticks`, stall/reset budgets `stall_timeout_s`/`max_total_resets`/
`end_grace_s`/..., EE-IK `ee_*`, arm dynamics `arm_*`, gripper clamp
`gripper_*`, moving-target `apple_velocity_*`/`moving_apple_name`, video
format `video_*`, control rate `env_control_hz`/`env_decimation`/
`n_action_steps`, checkpoint compat `swap_cam_1_3`) lives in
[`scripts/eval_tuning.py`](../scripts/eval_tuning.py), with their defaults and
behavior documented in the help text. Override any
of them per run:

```bash
python scripts/eval_policy.py --checkpoint /path/to/ckpt \
    --scenes_file examples/scenes/curated_ood_objects_3.json \
    --output_dir results/tuned --headless \
    --tune arm_damping_override=140 --tune arm_transport_delay_ticks=2
```

```bash
# One checkpoint, one scene set, headless
python scripts/eval_policy.py \
    --checkpoint /path/to/smolvla_ckpt \
    --scenes_file examples/scenes/curated_ood_objects_3.json \
    --output_dir results/run1 --headless

# The 60-scene battery in wall-clock chunks: each invocation runs for up to
# 15 minutes and stops cleanly; re-issuing the same command resumes where it
# left off until all 180 episodes are in the CSV. Raise the budget or drop it
# to run in one shot.
python scripts/eval_policy.py \
    --checkpoint /path/to/smolvla_ckpt \
    --scenes_file examples/scenes/curated_60_battery.json \
    --output_dir results/battery --num_repeats 3 --headless \
    --time_budget_s 900 --resume

# Compare two policies on the same two scene sets
python scripts/eval_policy.py \
    --checkpoint /path/to/policyA --checkpoint /path/to/policyB \
    --scenes_file examples/scenes/curated_ood_objects_3.json \
    --scenes_file examples/scenes/curated_ood_colors_3.json \
    --output_dir results/compare --headless

```

### Reading the result

A run ends by writing `summary.txt` into `--output_dir` and printing the same
thing:

```
<checkpoint> · curated_60_battery · 180 episodes (60 scenes x 3 repeats)
targets <k>/<n> (<p> % [<low>, <high>])   complete episodes <k>/180   <r> resets   median episode <t> s
ended: every apple in the basket <k>, an apple was lost on the way <k>, no progress, resets spent <k>

episodes not complete
scene  repeat  apples  end                 resets  seconds
   ...
```

**Targets** is the share of target apples that reached the basket, with its 95 % Wilson interval; **complete
episodes** counts the episodes in which every target did; the two
move independently and a comparison should quote both. Below them is where the
rest of the episodes went: `fallen` points at the grasp (`lost_detaches/` has
a picture of each one), `stall_limit` at approach or perception.

The same roll-up runs offline over any results directory, and over a directory
of several runs (one block each, plus a comparison table):

```bash
python -m piper_harvest_lab.eval_report results/battery           # print
python -m piper_harvest_lab.eval_report results/battery --write   # + summary.txt
```

### Comparing two checkpoints

Outcomes are **not reproducible across processes**: the same command can flip
individual scenes and does not reproduce its own trajectories. `--seed` fixes the
scene appearance and the inference, not the physics timing underneath.

- **Compare outcomes, never durations.** Wall-clock and in-episode timings vary
  between identical runs.
- **Use repeats.** `--num_repeats 3` on the 60-scene battery gives 180 episodes
  per checkpoint; a single pass can flip on individual scenes.

The same applies to any A/B test in this repository (collision settings,
geometry, collector tuning). Two identical results do not prove determinism.

### Inspecting the real-time-chunking output

`--rtc_dump_dir DIR` makes the QP-RTC engine write one `chunk_NNN.npz` per
inference chunk. `scripts/qp_rtc/plot_eval_dumps.py --rtc_dump_dir DIR` reads
them back and plots the chunk transitions: the raw chunk against the smoothed
one, the boundary jerk, and how far the smoother had to pull the new chunk to
meet the previous commanded action.

```bash
python scripts/eval_policy.py --checkpoint /path/to/ckpt \
    --scenes_file examples/scenes/curated_ood_objects_3.json \
    --output_dir results/rtc --headless \
    --inference_mode qp_rtc --rtc_dump_dir results/rtc/dumps
python scripts/qp_rtc/plot_eval_dumps.py --rtc_dump_dir results/rtc/dumps \
    --out_dir results/rtc/plots
```

Nothing else writes or reads these `.npz` files.

---

## `dagger_collect.py`: DAgger collection

Roll out a policy, then take over with the leader to correct it; both policy
and teleop frames land in the same episode. Requires the leader on
`--leader_port`. Shares `record_dataset`'s scene/recording flags plus:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--checkpoint` | required | Policy checkpoint (single dir). |
| `--scenes_file PATH` | – | Replay EXACT scenes from a JSON (e.g. `failed_scenes.json`) instead of sampling. Repeatable. `R` advances scenes; `S`/discard re-apply the same scene. |
| `--policy_format {auto,joint,ee}` | `auto` | Proprio + action format the policy expects (auto-detected from checkpoint). |
| `--dataset_format {auto,joint,ee}` | `auto` | Schema written to disk (auto follows policy format). |
| `--include_dagger_metadata` | off | Add `intervention_flag` / `a_base_proposed` / `scene_index` columns (off keeps the schema identical to standard Piper datasets). |
| `--leader_align_tolerance` | `5.0` | Max leader-space joint error before `TAB` hands control to teleop. |

DAgger exposes its own `--use_qp_rtc` switch for its intervention workflow.

**Keyboard**:

| Key | Action |
| --- | --- |
| `S` | Start policy + recording / save the episode |
| `TAB` | Cycle: policy → align leader to sim pose → teleop → policy |
| `C` | Discard episode, reset robot only |
| `R` | New scene (only while idle) |
| `Q` | Quit (saves an active episode) |

The session starts idle with the leader torque-free. `TAB` into teleop is only
allowed once the leader has physically reached the simulated robot's pose
within `--leader_align_tolerance`.

```bash
python scripts/dagger_collect.py --output_dir datasets/dagger_run \
    --checkpoint /path/to/ckpt --scene hedge_v2
```

---

## `replay_dataset.py`: offline dataset replay

Reload and view a locally recorded dataset. No simulation, no task logic.

**On the reference install there is no replay window**: the Isaac Lab env pins
`opencv-python-headless` (the GUI build's Qt conflicts with Isaac Sim's), and a
headless `cv2` cannot open windows. The script detects this up front: with
`--save_video` it exports the MP4 and says it is skipping the window; without
it, it exits with an explanation instead of replaying invisibly. To get the
interactive window, run the script from any Python env with a GUI OpenCV: it
needs LeRobot but no Isaac.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--dataset_dir` | required | Local LeRobot dataset root. |
| `--episode` | `0` | Episode index to replay. |
| `--save_video` | off | Export the episode as an MP4. |
| `--loop` | off | Loop the episode indefinitely. |

```bash
python scripts/replay_dataset.py --dataset_dir datasets/my_run --episode 3
python scripts/replay_dataset.py --dataset_dir datasets/my_run --episode 0 --save_video
```

---

## DAgger failure-harvest workflow

Find the scenes a policy gets wrong, then collect DAgger corrections on exactly
those scenes:

```bash
# 1. Build a scene set (bias toward hard, multi-apple scenes)
python scripts/scene_picker.py --scene hedge_v2 --headless \
    --num_scenes 60 --min_apples 4 --max_apples 5 \
    --output_json scenes/harvest.json

# 2. Evaluate and export the FAILED scenes
python scripts/eval_policy.py --checkpoint /path/to/ckpt \
    --scenes_file scenes/harvest.json --output_dir results/harvest \
    --num_repeats 2 --headless --export_failed_scenes
#    -> results/harvest/failed_scenes.json

# 3. Collect DAgger interventions on just those failures
python scripts/dagger_collect.py --output_dir datasets/dagger_fixes \
    --checkpoint /path/to/ckpt \
    --scenes_file results/harvest/failed_scenes.json
```

A scene counts as "failed" when the episode ends without every target apple in
the basket (stall-timeout budget exhausted, or an apple dropped). The
failure-harvest replay supports `hedge_v2` scenes only.

---

## Autonomous collection (auto-collector)

`scripts/collect/auto_collect_curobo.py` records LeRobot datasets without
teleop: cuRobo plans the arm from the ground-truth apple positions, and the
cameras drive the visibility checks, the wrist retarget and the keep/discard
decision. The planner runs as a separate process
([why](installation.md#why-the-planner-is-a-separate-process)); `--curobo_python`
or `$PHL_CUROBO_PYTHON` selects its interpreter, otherwise the collector's own is used.

```bash
python -u scripts/collect/auto_collect_curobo.py \
    --output_dir outputs/collect/run1 --num_episodes 1000 \
    --target_frames 300000 --seed 0 --startup_seed 0 --headless

# Inspect only: no Isaac boot, dataset creation, or planner process.
python scripts/collect/auto_collect_curobo.py \
    --output_dir outputs/collect/example --print_config
```

- One collection profile, `autocollector` (`scripts/collect/collect_profiles.py`),
  used by default. A dataset of the recipe takes no `--tune`.
- `--scene hedge_v1` (default) or `--scene hedge_v2`; the scene changes no tuning value.
- `--tune NAME=VALUE` overrides one value of `scripts/collect/collect_tuning.py`
  (explicit `--tune` > profile > `--human_motion` overlay > default); `--tune list`
  prints the table.
- Every run appends its resolved configuration to `meta/collection_config.json`;
  `--resume` refuses a dataset recorded with another profile.

Flags, outputs, resume rules and the post-processing pipeline are in
**[`scripts/collect/AUTOCOLLECT_GUIDE.md`](../scripts/collect/AUTOCOLLECT_GUIDE.md)**;
the command, the scenes and the training floors in [collector.md](collector.md).

---

## Merge calibrated sim/real datasets

These offline tools use the supported LeRobot environment without starting
Isaac. Sources remain read-only and the destination must be new:

```bash
python scripts/collect/merge_sim_real.py --manifest manifest.json --out datasets/mix --workers 3
python scripts/collect/verify_sim_real_merge.py datasets/mix --samples 18
```

The manifest supplies explicit camera maps, gripper calibration, output FPS
and shuffle seed:

```json
{
  "fps": 30, "gripper_max_mm": 70, "seed": 0,
  "sources": [{
    "label": "sim_A", "root": "datasets/sim_A", "gripper_max_mm": 70,
    "cameras": {"observation.images.camera1": "observation.images.ego",
                "observation.images.camera2": "observation.images.front"}
  }]
}
```

Add one entry per source. Optional per source: `playback_fps` to retime its
frames instead of resampling them, and `quarantined_episodes`
(`{"<episode index>": "<reason>"}`). Relative source paths are resolved from
the working directory; the saved manifest contains absolute paths. Whole-episode exclusions need an
explicit reason, and excluding every episode across all sources is an error.
The verifier checks all numeric rows and samples decoded images through LeRobot;
`--samples` controls the random episode sample, supplemented by the first and
last retained episode from each source.

Each source declares its travel at gripper 100 (`gripper_max_mm`); a `hedge_v2`
dataset already stores 100 = 70 mm, so declare 70 for it.

---

## Rendering

`scripts/rendering/` makes presentation images and episode videos.

`render_scene.py` captures what the policy sees.
`--capture_policy_views --scene <preset>` renders the front and ego cameras of
one seeded scene to `front.png` / `ego.png`, the quickest way to eyeball a
change to the environment. `--capture_scene_fronts --scenes_file <json>` renders
one front-cam PNG per curated scene, for reviewing a battery before evaluating
against it. `--capture_doc_view` is the third mode: a free perspective
"beauty" view of the scene to `perspective.png`, placed with `--doc_eye`,
aimed with `--doc_target` and framed with `--doc_focal` (pass the negative
coordinates as `--doc_eye=-1.5,-1.8,1.3`, or argparse reads the leading minus
as a flag). All three are headless-capable.

Add `--natural_ground` whenever the image is for a document. Without it the
`reset_ground_color` event repaints the backdrop from a vivid palette on every
reset, so the same scene photographs a different colour each run: domain
randomisation that is doing its job in training and only adds noise to a
figure.

`render_episode_video.py` turns a recorded dataset into MP4s, all episodes in
one file or one file per episode, optionally with a reward overlay. It needs no
simulator at all.

Rules for captures:

- A new capture camera sets a short near clip, as the existing ones do
  (clipping range 0.01–100 m); otherwise close-ups of the gripper or an apple
  render empty.
- Apple material changes go in at prestartup, through the env's
  `_apply_apple_visual_spec` path: RTX bakes the MDL material on first render, so
  edits made at reset are ignored.
- The policy cameras stay at 640x360. Captures attach their own render product to
  the same prim; `--resolution` sets the capture size.

---

## Troubleshooting: a run that wedges with no output

A long collector or eval run can stop making progress while still looking
alive: the process stays up, CPU and GPU stay busy, and nothing more is written.
A retry usually gets past it, so stop the run and `--resume` it.

Watch the `write_bytes` counter in `/proc/<pid>/io`:

```bash
watch -n 30 "awk '/^write_bytes/{print \$2}' /proc/<pid>/io"
```

A healthy counter is bursty: flat during the Isaac boot and while planning
between episodes, then large jumps when an episode is written. A counter that
never moves again for several minutes while the process keeps burning CPU means
the run is wedged. Resume works only on a readable dataset: a hard kill can leave
a parquet without footer, which `--resume` rejects.

For the collector, `--resume` reads `total_episodes` and `total_frames` from
`meta/info.json`, checks them against the dataset the recorder loads and
continues at attempt `ep = total_episodes`, reseeding as `seed + ep`. Missing or
inconsistent metadata is a hard error. After discards, follow the
[collector's resume rules](../scripts/collect/AUTOCOLLECT_GUIDE.md#stop-resume-reproduce).
