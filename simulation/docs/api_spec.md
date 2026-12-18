# Command-line reference

The options of the entry points in `scripts/`: what each one does and how it is checked. The practical how-to (worked
commands, keyboard controls) is in [usage.md](usage.md).

## `record_dataset`

Entry point for teleoperating and recording a local dataset.

### Semantics

- `--output_dir`: required.
- `--resume`: default `false`.
  If `output_dir` exists:
  with `--resume`, continue.
  without `--resume`, error.
  if the folder exists but the dataset is invalid or incomplete: error, without
  automatically deleting anything.
  On resume the dataset's `meta/gripper_mapping.json` must match the scene's
  gripper calibration: `hedge_v2` records 70 mm combined travel at normalized 100
  and writes the marker, `hedge_v1` writes none. A mismatch is an error: use a new
  output directory or convert a copy offline.
- `--scene`: one of the presets in `piper_harvest_lab.task_presets.TASK_PRESETS`
  (`hedge_v1`, `hedge_v2`), default `hedge_v2`.
- `--apple_colors`: one or more allowed colors in the episode. The default is
  just `red`.
- `--distractor_colors` / `--distractor_objects`: same semantics as in
  `scene_picker`: a random subset of the apples becomes non-target distractors
  (a different colour, or a lemon/orange/kiwi/onion visual override), with at
  least one apple always left as a target. Shared implementation in
  `piper_harvest_lab.distractors`.
- `--min_apples` / `--max_apples`: both default to `None`, meaning the scene
  preset's own sampling. Passing either one is what makes the range explicit; it
  is then enforced on the scene `--scene` selected, and a range wider than the
  scene's apple slots is clamped with a warning. When a range is in force the
  total is sampled uniformly between `min` and `max`, then distributed randomly
  among the allowed colors.
- `--aux_cam front|right`: default `front`.
  `aux_cam=right` means: apply `scout_base_right` to the auxiliary camera, use it in
  the viewport and save it in place of `front`; `ego` is always present.
- `--instruction`: text to save in the `task` field.
- `--record_fps`: default `25`.

### Cameras saved in the dataset

- save `ego` + `front/right`

### Useful checks

- validate `min_apples <= max_apples`
- error if `max_apples < 1`
- error if `apple_colors` is empty
- error if a requested color is not supported by the available assets

## `scene_picker`

Entry point for sampling scenes and saving them to a JSON, without teleop and
without requiring the leader connection on `/dev/ttyACM0`.

### Semantics

- very similar to `record_dataset` for scene, target colors, auxiliary camera
  and instruction.
- `--scene`: required, same preset list as `record_dataset`.
- `--apple_colors`: target colors allowed in the episode.
  Here it may also be empty, if only distractors are wanted.
- `--distractor_colors`: optional argument with one or more distractor colors.
- `--min_apples`
- `--max_apples`
  Passing either one enforces the range on the selected scene kind, whichever
  knob that scene's sampler reads. Passing neither keeps the scene's own
  apple-count sampling. A range the scene cannot satisfy (more
  apples than it has slots) is clamped **with an explicit warning**, never
  silently ignored.
- `--seed`: optional. Seeds the scene sampling so that the same seed and flags
  regenerate the same scenes; stored in the JSON metadata. Unset means a
  different scene set on every run.
- `--aux_cam front|right`: default `front`.
  `aux_cam=right` means: apply `scout_base_right` to the auxiliary camera, use it in
  the viewport and save it in place of `front`; `ego` is always present.
- `--instruction`: text associated with the scene.
- `--num_scenes`: number of scenes/configurations to save. Setting it also
  switches the picker to batch mode: every settled scene is saved without a
  keypress, so with `--headless` the run is unattended.
- `--output_json`: path of the JSON file to create, resolved from the working
  directory. It is not an output folder.
- `--overwrite`: default `false`.
  If the JSON exists:
  with `--overwrite`, overwrite.
  without `--overwrite`, an explicit error that the file already exists.
- `fps` is not needed.

### Runtime

- no teleop
- robot disconnected, still in home position
- no `/dev/ttyACM0` connection request
- keys:
  `S` saves the current configuration
  `R` changes/resamples the current configuration

### Saved JSON

- no `resume` for `scene_picker`
- the JSON must still save, for each scene, the metadata needed to interpret it
  correctly
- include at least:
  scene/task
  instruction
  camera used
  target colors
  distractor colors
  the relevant scene configuration
- this also supports scenes with `0` targets and only distractors, explicitly

### Useful checks

- validate `min_apples <= max_apples`
- error if `max_apples < 1`
- allow empty `apple_colors` only if `distractor_colors` is not empty
- error if both `apple_colors` and `distractor_colors` are empty
- error if a requested color is not supported by the available assets
- error if `output_json` already exists and `--overwrite` was not passed

## Minimal scene JSON schema

Minimal schema of the JSONs produced by `scene_picker` and consumed by
`eval_policy`.

### Root

- optional file metadata:
  source
  saved_at
  scene_count

### Per scene

- `scene` or `task`
  environment variant, `hedge_v1` or `hedge_v2`
- `instruction`
  text associated with the scene
- `aux_cam`
  `front` or `right`
- `apple_names`
  complete list of apples present in the scene
- `target_names`
  subset of `apple_names` that defines the targets
  may be empty for distractor-only scenes
- `pose_ranges`
  serialized spatial configuration of the scene
- `object_appearance`
  appearance/texture/color per object, when relevant
- useful metadata for inspection and traceability:
  target colors
  distractor colors
  optional `scene_label`

### Distractor-only semantics

- distractors are still apples present in `apple_names`
- a distractor-only scene is represented with:
  `apple_names` non-empty
  `target_names = []`
- the consumer must not infer targets from colors: the source of truth is always
  `target_names`

## `eval_policy`

Entry point for evaluating one or more checkpoints on one or more collections of
scenes already saved as JSON.

### Semantics

- no public arguments for:
  apple colors
  apple count
  cameras
  instruction
  scene configuration
- all of this must come from the scene JSONs
- primary inputs:
  one or more input checkpoints
  one or more scene JSON files
- output:
  a required folder where the minimal evaluation artifacts are saved
- `--num_repeats`:
  number of replays/evaluations per checkpoint
- `--episode_duration_s`:
  max duration of one episode (sim seconds)
- `--time_budget_s`:
  wall-clock cap for the whole run, measured from process start; checked
  between episodes: the run stops cleanly before the next episode, the CSV
  keeps every finished episode, and the exit reason is explicit
  (`run_exit_reason=time_budget`)
- `--resume`:
  re-read `episodes_simple.csv` and skip the (scene, repeat) episodes already
  recorded; their rows are kept and episode numbering continues.
  On an output directory that does not exist yet it starts the run instead of
  failing, so one `--time_budget_s --resume` command drives a long battery
  from the first invocation to the last
- `--tune NAME=VALUE`:
  frozen tuning constants live in `scripts/eval_tuning.py`; `--tune`
  overrides one per run, `--tune list` prints the table
- `--headless`
- `--trace`:
  per-event log (each detach, each apple entering the basket, each stall, the
  IK diagnostics). Off by default: a run prints its configuration, two lines
  per episode and the closing summary
- `--save_reset_screenshots`:
  optional reset screenshots
- `--detach_clip_frames N`:
  N frames either side of every target detach, both cameras, each named with its
  own contact tau, under `detach_clips/`. 0 (off) by default. The single-frame
  `held`/`lost` label reads tau one step after the apple left the stem and
  cannot separate a dropped grasp from a fruit knocked off while being missed
- basket screenshots always saved

### Seed and JSON

- the JSON contains the full scene configuration to reproduce, so
  reconstruction does not depend on the seed
- the seed may optionally be saved in the JSON as origin metadata, but must not
  be a required public argument of `eval_policy`
- rule:
  what was seen and saved in the JSON is what is reused in eval

### Behavior

- `--checkpoint` must be passable multiple times
- each `--checkpoint` value may be:
  the direct path to a single checkpoint
  or a `checkpoints` folder that contains several checkpoints
- if a single checkpoint is passed:
  evaluate only that one
- if a `checkpoints` folder is passed:
  expand and evaluate all checkpoints it contains
- evaluate the Cartesian product:
  all selected checkpoints against all selected scene JSONs
- output structure organized stably and readably by:
  policy/checkpoint
  scene file
  repeat
- the command is designed for reproducible comparisons between different
  policies on the same scenes

### Output

- primary file of interest:
  `episodes_simple.csv`
- one roll-up of the whole run, written at the output-folder level only:
  `summary.txt`: the delivery rate with its interval, complete episodes, how
  episodes ended and the episodes that did not deliver every target.
  Recomputable offline from the CSVs with
  `python -m piper_harvest_lab.eval_report`, so it is a convenience, never a
  source of truth
- no clutter of non-essential secondary files:
  no `review_index.csv`
  no `scenes_used.json`
  no `suite_manifest.json`
  no per-checkpoint summaries or manifests
- at most keep one minimal text file, at the output-folder level, listing which
  scene JSONs were used in the run
- always save the basket screenshots
- save the reset screenshots only if requested

### Useful checks

- error if no checkpoint is passed
- error if no scene JSON is passed
- error if the output path exists but is not a valid folder for the run
- error if a scene JSON does not contain the minimal fields needed for faithful
  reproduction

## `dagger_collect`

Entry point for collecting DAgger datasets with policy rollout and manual
intervention.

### Semantics

- same base as `record_dataset` for:
  `--output_dir`
  `--resume`
  `--scene`
  `--apple_colors`
  `--min_apples`
  `--max_apples`
  `--aux_cam`
  `--instruction`
  `--record_fps`
- additional argument:
  `--checkpoint`
  direct path to a specific checkpoint

### Runtime

- the session starts idle with the leader torque-free
- `S` starts policy inference and recording together; pressed during an episode
  it saves the episode and resets only the robot
- `Tab` cycles through:
  `policy -> align leader to sim pose -> teleop -> policy`
- during alignment the policy and recording are paused
- switching to manual intervention is allowed only when the leader has reached
  the simulated robot's pose within the configured tolerance
- in policy mode and teleop mode all frames are recorded in the same episode at
  25 FPS
- `C` discards the episode and resets only the robot
- `R` samples a new scene, but only when there is no active episode
- `Q` exits even when there is no active episode; if an episode is active it
  saves it before exiting
- there is no public `start_mode` argument

### Policy and dataset formats

- `--policy_format auto|joint|ee`, with automatic detection from the checkpoint
- `--dataset_format auto|joint|ee`; `auto` follows the policy format
- joint: 8D state and 7D action compatible with local Piper joint datasets
- EE: 8D Euler state and 7D action compatible with local Piper EE datasets
- extra DAgger metadata is opt-in via `--include_dagger_metadata`, so that the
  default schema stays directly compatible with standard local datasets

## `replay_dataset`

Entry point for reloading and reviewing a locally recorded dataset.

### Semantics

- must load only the local dataset
- primary argument:
  `--dataset_dir`
- episode selection:
  `--episode`
  index of the episode to review
- video-saving option
- infinite-replay option:
  when the episode ends, start over

### Behavior

- must not load apples, targets or other unnecessary task-specific logic
- must be as simple as possible:
  open dataset
  choose episode
  replay
  optionally save video
  optionally loop forever

## Extensions: failure-harvest for DAgger

Optional flags for the "find the scenes the policy gets wrong → collect DAgger
only on those" flow. Switched off, they leave the entry points unchanged.
Practical guide: the DAgger failure-harvest workflow in [usage.md](usage.md).

- `eval_policy --export_failed_scenes`: a scene is "failed" when the episode ends
  without every target in the basket (per-apple stall-timeout budget with
  soft-reset retries exhausted, or an apple lost). Writes
  `<results_dir>/failed_scenes.json` (canonical scene schema, one entry per
  unique scene, deduped across repeats) with an `eval_failure` block +
  `appearance_seed` for faithful replay.
- `dagger_collect --scenes_file J [--scenes_file K ...]`: replay of the exact
  scenes from a JSON (e.g. the `failed_scenes.json` above) instead of random
  sampling. `R` advances to the next scene; save/discard re-apply the same scene
  for more attempts; the scene's `instruction` is used as the prompt. Supports
  `hedge_v2` scenes.

## Autonomous collector

Entry point for collecting datasets without teleop:
`scripts/collect/auto_collect_curobo.py`. Practical guide:
[AUTOCOLLECT_GUIDE.md](../scripts/collect/AUTOCOLLECT_GUIDE.md).

### Semantics

- `--output_dir`: required; must not exist unless `--resume`.
- `--profile`: one collection profile, `autocollector`
  (`scripts/collect/collect_profiles.py`), also used when the flag is absent. Any
  other name is an error before boot.
- The profile fixes the values in `AUTOCOLLECTOR_TUNING` and the settings
  `min_apples=1`, `max_apples=5`, `acquire_center=false`,
  `retarget_mate_veto=true`, `ego_audit=true`, `bbox_meta=true`, `diag=true`.
  An explicit flag wins (`--no-diag`; `--min_apples 0 --max_apples 0` leaves the
  apple count to the scene).
- `--scene hedge_v1|hedge_v2`: default `hedge_v1`; each scene is a `SceneSpec` in
  `scripts/collect/collect_scenes.py`. A hedge scene changes no tuning value.
  `num_apples_weights`, `plane_patch_bank` and `hedge_branch` are read only on `hedge_v2`;
  on `hedge_v1` they produce a warning and are ignored.
- `--tune NAME=VALUE`: one value of `scripts/collect/collect_tuning.py`.
  Precedence: explicit `--tune` > profile >
  `--human_motion` overlay > table default. Unknown names, duplicates and invalid
  values fail before boot.
  `--tune list` prints the resolved table and exits.
- `--print_config`: validates the cheap inputs, `--output_dir` included, prints
  the resolved configuration as JSON and exits, without an Isaac app, a planner
  process or a dataset. The planner interpreter is not resolved in this mode.
- `--resume`: appends to the dataset; rejects a different recorded profile name,
  gripper calibration, FPS or feature schema. A matching name does not certify
  matching explicit overrides.
- Every run appends a record to `meta/collection_config.json`: profile, scene,
  profile values, explicit tunes, collection settings, resolved tuning, argv, git
  revision and dirty files, module hashes, arm-dynamics readback.

### Outputs

- the LeRobot dataset, with `meta/collection_config.json` and, on `hedge_v2`,
  `meta/gripper_mapping.json`
- `ego_audit/epNNNN.json` for every attempt and `failed_episodes/epNNNN.json` for
  every discarded one
- `retention_geometry/epNNNN.json`: fruit and basket geometry after the last
  executed frame; a diagnostic that changes no motion, random draw or keep decision
- exit status 2 when no episode was saved

### Useful checks

- `--num_episodes >= 1`; `--target_saved`, `--target_frames`, `--min_apples`,
  `--max_apples` and `--max_apples_per_scene` non-negative
- apple bounds, when set: `1 <= min <= max <= 5`
- `--tune num_apples_weights` excludes `--min_apples`/`--max_apples`
- control-rate tuning must give an exact integer decimation
- `basket_regular_deposit=true` (on in the profile) excludes `basket_visual_pitch=true`

## Offline helpers: calibrated sim/real merge

These commands live under `scripts/collect/`, outside the five simulator entry
points above. Their workflow and manifest are documented in
[usage.md](usage.md#merge-calibrated-simreal-datasets).

- `merge_sim_real.py --manifest JSON --out DIR [--workers N]`: both paths are
  required; workers defaults to 3 and must be positive. The destination must
  not exist or overlap a source. Inputs are finalized local LeRobot v3 datasets
  with 8-D state, 7-D action and explicit gripper/camera mappings.
- Source roots are resolved from the working directory and stored as absolute
  paths in the output manifest. Sources are never edited. Episode order is
  shuffled reproducibly while temporal order within an episode is retained.
- Explicit quarantines may exclude a whole source; if no episodes remain at
  all, fail before creating the output. Invalid video/data windows and unknown
  or contradictory gripper calibration also fail before output creation.
- Output `meta/info.json` is written after numeric data, metadata and video
  conversion finish; it is the completion marker for subsequent verification.
- `verify_sim_real_merge.py DIR [--samples N]` checks all numeric rows, metadata,
  source hashes and container windows. The default random image sample is 18
  episodes, supplemented by the first and last retained episode per source.
  It writes `meta/verification.json` only after all checks pass.
- Neither command starts Isaac, trains a policy or uploads data.
