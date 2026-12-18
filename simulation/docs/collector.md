# The collector

One entry point for every scene, with the same profile:

```bash
python -u scripts/collect/auto_collect_curobo.py --scene <scene> --output_dir <dir> \
  --num_episodes <attempts> --seed <seed> --startup_seed <seed> --target_frames <frames> \
  --headless > <dir>.log 2>&1
```

| Scene | What it is | Used for |
|---|---|---|
| `hedge_v1` (default) | the static hedge | the paper's datasets and the standard evaluation battery |
| `hedge_v2` | the same hedge, with materials, light and gripper close to the real cameras | collections and evaluations with the real look |

Rules:
- the profile is `autocollector`, the only one and the default; the scene changes no tuning value;
- precedence for each value: explicit `--tune` > profile > `--human_motion` > default. `--print_config` prints the
  resolved configuration without starting Isaac;
- a dataset of the paper takes no `--tune`;
- `--diag`, `--ego_audit`, `--bbox_meta` and `--retarget_mate_veto` are on in the profile; turn them
  off with `--no-...`;
- `--output_dir` must not exist; `--resume` appends episodes to a dataset of the same profile;
- parallel blocks with different seeds, then
  `scripts/collect/merge_collections.py <dir>/A <dir>/B --out <dir>/merged`;
- before training, raise the wrist std (`observation.state` and `action`, indices 3 and 5) to at least
  3.5509 and 1.9213 (state) and 3.5170 and 1.9333 (action): with smaller std the policy stalls.

```bash
python scripts/dataset/override_norm_stats.py <dir>/merged \
  --floor observation.state 3 3.550900936126709 --floor observation.state 5 1.9212987422943115 \
  --floor action 3 3.5169875621795654 --floor action 5 1.9333068132400513
```

`--wrist-floor` in place of the four `--floor` applies the script's built-in floors (equal to these
in float32), after checking in `meta/info.json` that indices 3 and 5 are `joint_4.pos` and `joint_6.pos`.

Options, files next to the dataset, resume and post-processing:
[`scripts/collect/AUTOCOLLECT_GUIDE.md`](../scripts/collect/AUTOCOLLECT_GUIDE.md).
