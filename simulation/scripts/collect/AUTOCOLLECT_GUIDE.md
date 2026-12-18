# Auto-collector guide

`scripts/collect/auto_collect_curobo.py` records LeRobot v3 datasets of the Piper
apple-picking task without teleop. cuRobo plans the arm from the ground-truth apple
positions; the cameras drive the visibility checks, the wrist retarget and the
keep/discard decision.

## Run

```bash
python -u scripts/collect/auto_collect_curobo.py \
    --output_dir <dir> --num_episodes <attempts> \
    --seed <seed> --startup_seed <seed> --target_frames <frames> \
    --headless > <dir>.log 2>&1
```

Rules:

- Run from `simulation/` with the Isaac Lab env interpreter.
- `--output_dir` must not exist; `--resume` appends to an existing dataset.
- A dataset of the recipe takes no `--tune`. The reference command and the wrist std
  floors to apply before training are in [docs/collector.md](../../docs/collector.md).
- Blocks collected in parallel need different `--seed` values.
- Keep the log at `<dir>.log`: `fallen_in_kept.py` looks for it there.

Inspect without collecting (both exit at once):

```bash
python scripts/collect/auto_collect_curobo.py --output_dir <new dir> --print_config  # resolved configuration as JSON, no Isaac, no dataset
python scripts/collect/auto_collect_curobo.py --output_dir <dir> --tune list         # every tuning value with its help
```

## The recipe

There is one collection profile, `autocollector`, in [`collect_profiles.py`](collect_profiles.py).
It is the default: without `--profile` the collector runs it, and `--profile autocollector`
is the same. It fixes the tuning values in `AUTOCOLLECTOR_TUNING` and these settings:

| Setting | Value |
|---|---|
| `--min_apples` / `--max_apples` | 1 / 5 |
| `--acquire_center` | off |
| `--retarget_mate_veto` | on |
| `--ego_audit`, `--bbox_meta`, `--diag` | on |

An explicit flag wins over the profile, e.g. `--no-diag` or `--no-retarget_mate_veto`.

## Scenes

`--scene hedge_v1` (default) or `--scene hedge_v2`. Each scene is a `SceneSpec` in
[`collect_scenes.py`](collect_scenes.py) that names its Gym task (from
`piper_harvest_lab.task_presets`) and what differs:

| | `hedge_v1` | `hedge_v2` |
|---|---|---|
| Basket release point | basket centre | 2 cm along world +X, away from the rear support |
| Branch above each apple where there is room, also a planner obstacle (`--tune hedge_branch`) | – | on |
| Backdrop bank (`--tune plane_patch_bank`) | – | read |
| Apple-count weights (`--tune num_apples_weights`) | – | read |
| Renderer profile (`--tune v1_renderer_config=true`) | applied | – |
| Gripper at 100 | authored finger limits | 35 mm per finger (70 mm combined, in `meta/gripper_mapping.json`) |

The scene changes no tuning value. On `hedge_v1` the collector warns about
`num_apples_weights`, `plane_patch_bank` and `hedge_branch` and ignores them. What the
scenes contain: [scenes.md](../../docs/scenes.md).

## Tuning

Fixed parameters live in the `TUNING` table of [`collect_tuning.py`](collect_tuning.py).
`--tune NAME=VALUE` (repeatable) overrides one. Precedence: explicit `--tune` > profile >
`--human_motion` overlay > table default. An unknown name or a bad value fails before
Isaac starts. Keys that change what a run records or how it proceeds:

| Key | Effect |
|---|---|
| `include_ee_pose=true` | 14-D state (adds EE xyz + rpy) |
| `gripper_bbox_meta=true` | adds the `gripper_bbox` feature |
| `record_phase=true` | adds a per-frame `phase` feature |
| `ego_audit_images=true`, `ego_audit_stride=N` | overlay PNGs in `ego_audit/epNNNN/`, one every N audited frames |
| `grip_open_late=true` | the empty hand stays fully closed in transit and opens for the final approach; transport keeps the contact aperture |
| `gripper_binary=true` | binary full-close gripper instead of the position ramp that stops at contact |
| `special_config_prob=P` | share of special layouts (clusters, lines, stacks), 0.2 in the profile |
| `num_apples_weights=1:w,...,5:w` | `hedge_v2` only; needs `--min_apples 0 --max_apples 0` |
| `remaining_stop_weights`, `truncate_high_prob` | stop some episodes before the last apple; the profile stops none |
| `final_idle_prob`, `final_idle_seconds` | stationary tail at home after a complete harvest (resolved: 0.75, 2.5 s) |
| `resume_from_audit=true` | see [Stop, resume, reproduce](#stop-resume-reproduce) |
| `env_control_hz` or `env_decimation`, `sim_dt` | control rate, which is also the dataset FPS |
| `match_eval_dynamics`, `arm_damping_override` | arm gravity and PD; default: the eval's (400/80, gravity on) |
| `ego_visibility_source` | keep the default `instance_id` |

The control rate is 30 Hz (`sim_dt` 1/120 s, decimation 4). Integer decimation gives
60/40/30/24/20 Hz; exactly 25 Hz needs `--tune sim_dt=0.01 --tune env_decimation=4`.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--output_dir DIR` | required | dataset directory |
| `--profile autocollector` | `autocollector` | the collection recipe |
| `--scene {hedge_v1,hedge_v2}` | `hedge_v1` | registered scene |
| `--num_episodes N` | 1 | maximum attempts |
| `--target_frames N` | 0 (off) | stop when the dataset holds N frames, including those already there on `--resume` |
| `--target_saved N` | 0 (off) | stop after N saved episodes |
| `--seed S` | 0 | scene seed; attempt `ep` uses `S + ep` |
| `--startup_seed S` | -1 (= `--seed`) | seed of the one-off apple-scale draw at startup |
| `--resume` | off | append to an existing dataset |
| `--curobo_python PATH` | see [Planner](#planner) | planner interpreter |
| `--scene_json J` | – | replay the apple layout of a `failed_episodes/epNNNN.json` in every episode |
| `--min_apples N`, `--max_apples N` | 1, 5 | apple-count range; 0 and 0 leave the count to the scene |
| `--max_apples_per_scene N` | 0 (all) | pick at most N apples per episode |
| `--human_motion` | on | teleop pacing overlay (`HUMAN_MOTION_OVERLAY` in `collect_tuning.py`) |
| `--wrist_retarget` | on | switch to a more visible apple during PREGRASP/GRASP |
| `--retarget_mate_veto` | on | refuse a retarget to an apple touching the current target |
| `--ego_keep_gate` | on | discard an episode whose target was not visible enough to the wrist camera before CLOSE |
| `--acquire_center` | off | wrist-camera centering on the approach |
| `--bbox_meta` | on | `apple_bbox`, `apple_bbox_ego` and `target_idx` dataset features |
| `--ego_audit` | on | per-attempt audit JSON |
| `--diag` | on | per-pick log, read by `summarise_run.py` |
| `--fail_dump` | on | JSON of each discarded attempt in `failed_episodes/` |
| `--keep_all_videos` | off | also export the discarded attempts' camera streams to `failed_episodes/` |
| `--print_config` | off | print the resolved configuration and exit |
| `--tune NAME=VALUE` | – | override one tuning value; `--tune list` prints the table |
| `--headless` | off | no viewport |
| `--natural_approach`, `--gaze_transport`, `--single_arc_calibration JSON` | off | experimental approaches outside the recipe; `--help` lists their requirements |

`--no-NAME` turns off a switch that is on, e.g. `--no-human_motion`.

## Planner

The collector runs inside Isaac and starts `curobo_server.py` as a subprocess;
`curobo_client.py` talks to it over JSON lines. cuRobo must not be imported into the Isaac
process ([why](../../docs/installation.md#why-the-planner-is-a-separate-process)).

- Interpreter: the first existing path among `--curobo_python`, `$PHL_CUROBO_PYTHON` and
  `$CUROBO_PY`, else the collector's own interpreter when it has cuRobo. If none resolves,
  the run exits before Isaac starts.
- The planner's stderr goes to `<dir>.planner.log`.
- The planner sees no fruit. Its world holds at most the basket cube
  (`--tune basket_obstacle=true`) and, on `hedge_v2`, one box per branch.

## What it records

- `observation.state`: 8-D = 6 arm joints + gripper + `tau` (contact); 14-D with
  `--tune include_ee_pose=true`.
- `action`: 7-D = 6 arm joint commands + gripper command. It is the planned command, not
  the next state: with `action ≈ state` the policy ignores the camera.
- Gripper: 0 = closed, 100 = open, the same scale in state and action.
- An episode starts at home with the gripper closed. With probability
  `start_recovery_prob` (0.25), a scene with at most `start_recovery_max_apples` (3)
  apples starts instead from a free pose in the apple spawn volume and returns home
  first, or goes straight to an apple that the wrist camera sees on the way.
- Cameras: `observation.images.ego` (wrist) and `observation.images.front`, 640×360, AV1.
- `task` = `"Pick the red apples one by one and place them into the green basket"`. Eval
  scene JSONs must use the same string in `instruction`.
- With `--bbox_meta`: `apple_bbox` (front camera) and `apple_bbox_ego` (wrist camera),
  5×5 = per apple `[visible, x0, y0, x1, y1]` normalised, from instance-id segmentation,
  plus `target_idx`.
- Arm dynamics match the eval by default. At startup the collector reads the PhysX gains,
  limits and gravity back, saves them under `arm_dynamics` in `meta/collection_config.json`
  and aborts on a mismatch.

## Files next to the dataset

| Path | Content |
|---|---|
| `meta/collection_config.json` | one record per run: `collection_profile`, `scene`, `profile_tune`, `explicit_tune`, `collection_settings`, `resolved_tune`, `argv`, `git_rev`, module sha256s, `arm_dynamics` |
| `meta/gripper_mapping.json` | `hedge_v2` only: combined finger travel at gripper 100 (70 mm) |
| `ego_audit/epNNNN.json` | audit of each attempt, kept or discarded |
| `ego_audit/epNNNN/` | overlay PNGs, with `--tune ego_audit_images=true` |
| `failed_episodes/epNNNN.json` | each discarded attempt: reasons, scene, per-apple results, actions |
| `retention_geometry/epNNNN.json` | after the last frame: pose and mesh bounds of every apple, basket transform and bounds (diagnostic only) |
| `<dir>.planner.log` | planner stderr |

`NNNN` is the attempt index, the `N` of `[EP N]` in the log. The basket check tests
each apple's root point: before calling an apple whose root sits just below the
basket floor an ejection, look at its mesh in `retention_geometry/`.

### `ego_audit/epNNNN.json`

Root: `episode` (attempt index), `dataset_episode_index` (`null` for a discarded attempt),
`apples0` (the apples placed), `apple_records` (one per pick, with its result),
`visibility_source`, `camera_pose`. In `apple_records`, `in_bucket_final` is read before
the final return home and `in_bucket_last_frame` after the last executed frame.

`camera_pose` is one value per file, not a per-frame lens pose: reconstruct the lens from
FK on the recorded states.

`rows`, one per audited frame:

| Field | Meaning |
|---|---|
| `frame` | executor frame counter in the episode |
| `dataset_frame` | index of this frame in the dataset |
| `recorded` | false when the frame did not reach the dataset |
| `phase` | leg tag (`APPROACH_LINE1`, `GRASP`, `CLOSE`, ...) |
| `target` | apple this pick aims at |
| `dominant` | apple with the largest box in the wrist camera |
| `target_score`, `dominant_score` | normalised box prominence |
| `center_err` | distance of the target's box centre from the picture centre |
| `target_bbox` | target box `[x0, y0, x1, y1]`, normalised |
| `good` | target visible and dominant, or close to the dominant |
| `all` | per apple with a box in this frame: `s` = prominence, `b` = `[visible, x0, y0, x1, y1]`; apples without a box are omitted |

## Keep or discard

An attempt is saved only if every selected apple reaches the basket, no other apple is
knocked off, the grip is verified on both fingers, the target was visible enough to the
wrist camera before CLOSE, the arm ends at home and the per-apple durations stay within
`step_ratio`.
Otherwise it is discarded, with its reasons (`abort=...`, `bucketed=X/Y`,
`fallen_apple=[...]`, `step_ratio=...`, `home_err=...`) in the `[EP N] OUTCOME` log line
and in `failed_episodes/epNNNN.json`. A run that saves nothing exits with status 2.

Rank runs by apples bucketed (`summarise_run.py`), not by saved episodes.

## Stop, resume, reproduce

- **Stop**: `kill -TERM <pid>` of the Python process, not of a wrapper shell. The first
  signal ends the current episode and finalizes the dataset; a second one finalizes at
  once. `kill -9` loses the dataset: the parquet footer is written at finalize.
- **Resume**: the same command plus `--resume`. The run continues from `total_episodes`
  and `total_frames` in `meta/info.json`. It refuses a dataset recorded with another
  profile, gripper calibration, FPS or feature schema, and one whose metadata is
  unreadable (a hard kill can leave a parquet without footer: use a new `--output_dir`).
- **After discards**, resume with `--tune resume_from_audit=true`: the next attempt follows
  the highest index in `ego_audit/` and `failed_episodes/`, so no scene seed repeats and
  no audit is overwritten. It needs both inventories complete.
- **Reproduce** attempt N of a run with base seed B: `--startup_seed B --seed <B+N>
  --num_episodes 1`, into a new `--output_dir`.

## After collection

```bash
python scripts/collect/summarise_run.py <dir>.log                # apples bucketed, losses, aborts
python scripts/collect/check_curobo_dataset_signal.py <dir>       # action signal, task string, boxes
python scripts/collect/merge_collections.py <dir_A> <dir_B> --out <merged>
python scripts/collect/fallen_in_kept.py <dir_A> <dir_B>           # kept episodes that knocked an apple off
python scripts/collect/exclude_episodes.py <merged> --out <clean> --episodes <i> <j>
python scripts/collect/push_dataset_hf.py <clean> --repo_id <user>/<name>
```

Rules:

- Run the signal check on each collection before merging: the merge drops the
  `apple_bbox`, `apple_bbox_ego` and `target_idx` columns.
- `fallen_in_kept.py` prints indices of the merged dataset (sources in merge order);
  `exclude_episodes.py` takes those indices.
- `exclude_episodes.py` hardlinks the source videos instead of re-encoding them: its
  `--out` must be on the same filesystem.
- Before training, set the wrist std floors of [docs/collector.md](../../docs/collector.md).
- `push_dataset_hf.py` uploads, writes the dataset card and creates the codebase-version
  tag that `lerobot-train` needs.
