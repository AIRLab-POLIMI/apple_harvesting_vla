# Learning to Harvest · paper code

This branch holds the code behind the numbers of **Learning apple harvesting with vision-language-action policies: a
feasibility study**. For new experiments use the rewritten simulator on
[`main`](https://github.com/AIRLab-POLIMI/LearningToHarvest).

Alessandro Ferrario, Leonardo Gargani, Riccardo Andrea Izzo, Gianluca Bardaro, Matteo Matteucci  
AIRLab, Politecnico di Milano

[[Paper]](PAPER_LINK) [[Checkpoints]](#checkpoints) [[`main` branch]](https://github.com/AIRLab-POLIMI/LearningToHarvest)

<img src="media/setup.png" width="100%"/>

<p align="center"><img src="media/sim_harvest.webp" width="70%"/></p>

*Auto joint 44k clears a scene of the primary test set with this branch's code. 6× speed.*

<p align="center"><img src="media/results.png" width="60%"/></p>

*The three policy families deliver the same share of targets in the training scene and separate on trees they never
saw: the joint-space policies of paper Fig. 12 trained on teleoperated demonstrations.*

| Folder | What it holds |
|---|---|
| [`simulation/`](simulation) | The simulator of the paper in Isaac Lab: the lab hedge, the evaluation of LeRobot policies (synchronous, RTC and QP-RTC with sampled delays), the automatic collector of the paper's dataset, and in `examples/` the scene batteries and delay files of the paper. |
| [`lerobot/`](lerobot) | The LeRobot fork that drives the real PiPER arm. |

The orchard-row table (Tab. 4) was computed with the rewritten simulator: see [Orchard rows](#orchard-rows).

## Installation

Linux with an NVIDIA GPU. Tested on Ubuntu 24.04, RTX 5070 Ti (16 GB), driver 580; on our machine Isaac Sim 5.1 did
not start with driver 595.

```bash
git clone -b v1 --single-branch https://github.com/AIRLab-POLIMI/LearningToHarvest.git
cd LearningToHarvest/simulation
bash envs/setup_isaac_env.sh ~/envs/harvest-v1      # Isaac Sim 5.1, Isaac Lab 2.3, LeRobot 0.4.4, cuRobo; ~35 GB
export SIM=~/envs/harvest-v1/bin/python
```

The script clones Isaac Lab and cuRobo beside `simulation/` unless given other folders; [`simulation/docs/installation.md`](simulation/docs/installation.md)
lists the system packages it needs and what each step does. The paper's X-VLA checkpoints run in the same process as
the simulator. X-VLA checkpoints saved by LeRobot 0.6.1 or later run in a worker process: point
`PHL_REMOTE_POLICY_PYTHON` at the interpreter of such an environment.

Every command below runs from `simulation/`. `-B` keeps `__pycache__` out of the tree.

## Assets

The paper's runs used a boxwood hedge from TurboSquid and a basket from 3D Warehouse, which this repository may not
redistribute. This branch ships a hedge and a basket made for it from scratch, which the code reads as it read the
originals, so the code is the paper's; the textures of the Scout's parts are solid colours. With the new hedge and
basket the teleoperated joint-space SmolVLA delivers 554/609 targets on the primary test set over three passes,
against the paper's 561/609: the difference is within the 95 % bootstrap interval over the scenes.
[`simulation/NOTICE.md`](simulation/NOTICE.md) lists the files.

With a copy of the original files, this puts the paper's hedge, basket and Scout textures back, checked against their
sha256, and git returns to the shipped ones:

```bash
PAPER_USD=/path/to/original/assets/usd
scripts/paper_assets.sh $PAPER_USD
git checkout -- source/piper_harvest_lab/piper_harvest_lab/assets/usd
git clean -f source/piper_harvest_lab/piper_harvest_lab/assets/usd
```

## Checkpoints

Download a checkpoint at the revision the paper evaluated, and check its weights:

```bash
$(dirname $SIM)/hf download AIRLab-POLIMI/smolvla-piper-apples-sim --revision 290ce0ae17 --local-dir ckpt/teleop_joint_55k
sha256sum ckpt/teleop_joint_55k/model.safetensors        # 9ca3ce22...
```

| Paper name | Repository | Folder | Revision | Weights (sha256) |
|---|---|---|---|---|
| Auto joint 44k | [`AIRLab-POLIMI/smolvla-piper-apples-sim-planner`](https://huggingface.co/AIRLab-POLIMI/smolvla-piper-apples-sim-planner) | | `fb159b44ab` | `248e07e5` |
| Teleop EE 55k | [`AIRLab-POLIMI/smolvla-piper-apples-sim-ee`](https://huggingface.co/AIRLab-POLIMI/smolvla-piper-apples-sim-ee) | | `75ca526775` | `5a61fa95` |
| Teleop joint 55k | [`AIRLab-POLIMI/smolvla-piper-apples-sim`](https://huggingface.co/AIRLab-POLIMI/smolvla-piper-apples-sim) | | `290ce0ae17` | `9ca3ce22` |
| X-VLA front 384k | [`AIRLab-POLIMI/xvla-piper-apples-sim`](https://huggingface.co/AIRLab-POLIMI/xvla-piper-apples-sim) | `checkpoints/384000` | `b9f62aa7cc` | `f2d10843` |
| ACT joint 165k | [`AIRLab-POLIMI/act-piper-apples-sim`](https://huggingface.co/AIRLab-POLIMI/act-piper-apples-sim) | `checkpoints/165000` | `fc3ea6307a` | `f47fdc1f` |
| ACT EE 165k | [`Faless/harvest_apples_act_bs32_ee`](https://huggingface.co/Faless/harvest_apples_act_bs32_ee) | `checkpoints/165000` | `62a0847459` | `692cb019` |
| Sim+real 61.5k (real arm) | [`AIRLab-POLIMI/harvest_apples_smolvla_real`](https://huggingface.co/AIRLab-POLIMI/harvest_apples_smolvla_real) | | `0deda0632d` | `9c3a1693` |

For a checkpoint inside `checkpoints/<step>/`, download that folder with `--include "checkpoints/<step>/*"` and pass
`ckpt/<name>/checkpoints/<step>` to the evaluation. The checkpoints of Tab. A.1 and Tab. 7 are listed at the end of
this page.

## Reproduce the paper

Every simulated result of the lab scene is three passes of the same command, three separate processes; the paper's k/n
is their sum. The base command, for the primary test set of 60 scenes and 203 targets:

```bash
SCENES=examples/scenes/curated_60_battery.json
$SIM -B -u scripts/eval_policy.py --checkpoint $CKPT --scenes_file $SCENES \
    --output_dir results/<name>_r1 --num_repeats 1 --seed 42 --headless --no_capture_lost_detaches \
    --tune spawn_hold=true --tune stem_physics=eval
```

`results/<name>_r1/summary.txt` gives the delivered targets and the complete episodes as k/n, and lists the episodes
that missed a target; the per-episode rows are in the CSV below it. `--scenes_file` adds a battery each time it is
given: change `SCENES` rather than adding a second `--scenes_file`.

### Policy families (Tab. 3)

| Test set | Changes to the base | Auto joint 44k | Teleop EE 55k | Teleop joint 55k | X-VLA front | ACT joint | ACT EE |
|---|---|---:|---:|---:|---:|---:|---:|
| Primary, 609 targets | | 592 | 585 | 561 | 558 | 556 | 542 |
| Held-out, 609 | `SCENES=examples/scenes/paper/confirmation_60.json` | 567 | 554 | 561 | 534 | 546 | 544 |

### Robustness

| Paper item | Checkpoints | Changes to the base |
|---|---|---|
| Front camera moved (Fig. 11) | Auto joint 44k, Teleop EE 55k, Teleop joint 55k | `SCENES=examples/scenes/paper/camera_right_33.json`, `camera_right_67.json` or `camera_right.json`: a third, two thirds and all of the way to the upper mount |
| Distractors (Tab. 5) | Auto joint 44k, Teleop EE 55k, Teleop joint 55k, SmolVLA LIBERO initialization batch 80 65k, X-VLA front 384k, X-VLA wrist primary 640k, ACT joint 165k, Teleop EE frozen VLM 33k | `SCENES=examples/scenes/paper/<suite>.json --tune end_grace_s=60`, one pass per suite: `distractors_color_A`, `distractors_color_B`, `distractors_shape_F1`, `distractors_shape_F2` |
| Instructions (Tab. 6, D.1) | Teleop EE 55k (single instruction), Teleop EE 20 paraphrases 55k | `SCENES=examples/scenes/paper/language/<condition>.json --num_repeats 3`, one run per file; `canonical_no_period.json` is not in the paper |

### Delays on the arm (Tab. C.1, Fig. 8)

Tab. C.1 uses Auto joint 44k. The delays are drawn from the histogram measured on the arm at 30 Hz, or held constant
at 1, 6, 12 or 18 ticks:

```bash
RTC="--tune rtc_chunk_size=40 --tune rtc_prefix_attention_schedule=EXP --tune rtc_max_guidance_weight=10 \
     --tune rtc_runtime_blend_steps=0 --tune rtc_starvation_action=hold --tune rtc_block_timeout_s=30 \
     --tune rtc_execution_horizon=22 --tune rtc_queue_threshold=22"
QP="--tune qp_v_max_deg_s=80 --tune qp_lambda_a=80 --tune qp_lambda_j=80 --tune qp_rate_hz=30 \
    --tune qp_action_unit=pct --tune qp_strict_anchor=false"
... --inference_mode rtc $RTC --tune rtc_delay_file=examples/delays/real_30hz.json         # RTC
... --inference_mode qp_rtc $RTC $QP --tune rtc_delay_file=examples/delays/real_30hz.json  # QP-RTC: 568/609
... --tune sync_pause_file=examples/delays/real_30hz.json --tune sync_pause_obs=before      # synchronous, arm held
```

`examples/delays/constant_NN.json` gives the constant delays. `--rtc_dump_dir <folder>` saves every chunk, as Fig. 8
draws them.

### Orchard rows

Tab. 4 and the orchard rows of Fig. 12 were computed with the rewritten simulator. From a clone of `main`, with its
installation (its `$SIM` and `HARVEST_POLICY_PYTHON`):

```bash
B=harvest/assets/batteries/paper_simple_row/battery.json       # trellised row
for g in $(seq 1 12); do PYTHONPATH=. $SIM -B scripts/eval.py --checkpoint $CKPT --actions joint \
    --scenes $B --group $g --repeats 3 --out results/<name> --headless --enable_cameras; done
```

There `$CKPT` is the folder that holds `config.json`: `ckpt/<name>/checkpoints/<step>/pretrained_model` for a
checkpoint inside a subfolder. `--actions rpy` for the EE policy. For the dense row use
`harvest/assets/batteries/paper_dense_row/battery.json` and add `--slots 100`: every apple of its canopy can be
picked. The batteries name their files relative to `simulation/`, so run from there. The ground of the trellised
row ships at 1024 px instead of 4096: the wrist camera sees it only between the leaves, and the frames change by
less than 1/255 on average.

### Automatic collection (Tab. 1, Tab. 7)

The paper's automatic dataset is
[`AIRLab-POLIMI/piper-apples-sim-planner`](https://huggingface.co/datasets/AIRLab-POLIMI/piper-apples-sim-planner).
It was recorded by `scripts/collect/auto_collect_curobo.py --scene hedge_v1` with its default profile, in two blocks
with seeds `20260922` and `20270423` (each given as `--seed` and `--startup_seed`) merged in that order; the policies
train on its first 604 episodes (`meta/training_split.json` on the Hub). [`simulation/docs/collector.md`](simulation/docs/collector.md)
gives the commands.

### Real arm (Tab. 8)

[`lerobot/README.md`](lerobot/README.md) gives the hardware, the calibration and the rollout commands. The sessions
counted in Tab. 8 ran an earlier version of this fork, with the same identity RTC guidance but without the velocity
anchor at the QP-RTC chunk seams, and with the arm starting from [16.5, 4.5, 0, 0, −9, 0]° instead of 0°. The Sim.
column of Tab. 8 is the base command with Teleop joint 55k and Sim+real 61.5k.

## Not included

- The checkpoint of the Teleop EE variant without image augmentation (Tab. A.1).
- The checkpoints of the adaptive-approach and modified-approach collectors (Tab. 7), with their two datasets.
- The dataset of the collector with fixed-depth grasps and regular transport (Tab. 7); its checkpoints are listed below.
- The checkpoints of Fig. 7 and Tab. A.1(a) at the epochs not listed below.
- The mixed-fruit test of Tab. D.2.
- The scripts behind Fig. 13, Fig. B.1 and the numbers measured on the arm (Sec. 3.5, 3.6, App. C), which read the
  datasets and the robot's logs. Fig. 1–6, 9, 10 and 14 are photos, renders and frames of single episodes.

## Runs of the same command differ

SmolVLA computes partly in 16 bits, and the simulator is not deterministic across processes: two runs of one command
can end a few scenes differently. Compare delivery rates over a battery (k/n), not single scenes.

## Training

All policies were fine-tuned with `lerobot-train` from LeRobot. Each checkpoint's `train_config.json` on the Hub
records its flags. Teleop joint 55k and Auto joint 44k resumed from earlier checkpoints of their own runs, and Auto
joint 44k read a local copy of its dataset with the wrist floor below.

| Policy | Dataset | Initial weights | Steps · batch · chunk · lr | LeRobot |
|---|---|---|---|---|
| Auto joint 44k | `AIRLab-POLIMI/piper-apples-sim-planner`@998fab82 | `lerobot/smolvla_base` | 55k · 96 · 40 · 1e-4 | `b9cb121c` |
| Teleop EE 55k | `Faless/piper-apples-sim-teleop-ee`@v3.0 | `Faless/smolvla_base_adapted` | 55k · 96 · 40 · 1e-4 | `24017e96` |
| Teleop joint 55k | `AIRLab-POLIMI/piper-apples-sim-teleop` | `Faless/smolvla_base_adapted` | 55k · 96 · 43 · 1e-4 | main, commit not recorded |
| X-VLA front 384k | `AIRLab-POLIMI/piper-apples-sim-teleop` | `lerobot/xvla-base` | 640k · 8 · 43 · 1e-4 | 0.5.1 |
| ACT joint 165k | `AIRLab-POLIMI/piper-apples-sim-teleop`@21468a34 | — | 165k · 32 · 43 · 1e-5 | 0.4.4 |
| Sim+real 61.5k | `Faless/harvest_apples_with_agilex_piper_sim_plus_dagger`@v3.0 | `Faless/smolvla_base_adapted` | 61.5k · 96 · 40 · 1e-4 | main, commit not recorded |

`Faless/smolvla_base_adapted` holds the weights of `lerobot/smolvla_base` (paper, Tab. 2), with the config set to the
8-dimensional state, the 7-dimensional action and full fine-tuning.

The automatic-data policy trains on its dataset with the standard deviations of the two wrist joints (j4, j6), in
state and action, raised to a floor, so that the normalizer does not blow up their small motions. Run
`$SIM -B scripts/dataset/override_norm_stats.py <local dataset> --wrist-floor` right before `lerobot-train`: a merge
or a split recomputes the statistics and drops the floor.

<details>
<summary>Checkpoints of the paper and of related runs</summary>

Revision in brackets; `checkpoints/<step>` is the folder inside the repository. Labels follow the rows of the paper;
runs marked *no* are not in the paper.

| Weights (sha256) | Policy | Paper | Checkpoint on the Hub |
|---|---|---|---|
| `248e07e5` | Auto joint 44k (run 1) | yes | `AIRLab-POLIMI/smolvla-piper-apples-sim-planner` (fb159b44ab) or its `checkpoints/044000` (de40e05fa4) |
| `4ffa1146` | Auto joint 33k (run 1) | yes | `AIRLab-POLIMI/smolvla-piper-apples-sim-planner` `checkpoints/033000` (de40e05fa4) |
| `8dcc8c03` | Auto joint 55k (run 1) | yes | `AIRLab-POLIMI/smolvla-piper-apples-sim-planner` (de40e05fa4) |
| `725fed10` | Auto joint 33k, run 2 (seed 2000) | yes | `Faless/piper_apples_c03_std_polso_smolvla_base_bs96_seme2000` `checkpoints/033000` (7b7e3736df) |
| `afe5cec7` | Auto joint 44k, run 2 | yes | `Faless/piper_apples_c03_std_polso_smolvla_base_bs96_seme2000` (7b7e3736df) |
| `f9e97f72` | Auto joint 33k, run 3 (seed 1000) | yes | `Faless/piper_apples_c03_std_polso_smolvla_base_bs96_seme1000_rifatto` `checkpoints/033000` (2f6d02cab9) |
| `bf84c681` | Auto joint 44k, run 3 | yes | `Faless/piper_apples_c03_std_polso_smolvla_base_bs96_seme1000_rifatto` (2f6d02cab9) |
| `5a61fa95` | Teleop EE 55k | yes | `AIRLab-POLIMI/smolvla-piper-apples-sim-ee` (75ca526775) |
| `9ca3ce22` | Teleop joint 55k | yes | `AIRLab-POLIMI/smolvla-piper-apples-sim` (290ce0ae17) |
| `ee5887d0` | Teleop EE, seven-epoch schedule, 74.2k | yes | `Faless/harvest_apples_smolvla_v2_base_bs96_ee_7ep` (96e38caa29) |
| `0416c1e9` | Teleop EE, seven-epoch schedule, 63.6k | no | `Faless/harvest_apples_smolvla_v2_base_bs96_ee_7ep` `checkpoints/063600` (96e38caa29) |
| `901d18a3` | Teleop EE, frozen VLM, 33k | yes | `Faless/harvest_apples_smolvla_v2_action_expert_bs96_ee_5ep` `checkpoints/033000` (3bb2b00b48) |
| `457b4dd3` | Teleop EE, frozen VLM, 55k | yes | `Faless/harvest_apples_smolvla_v2_action_expert_bs96_ee_5ep` (3bb2b00b48) |
| `39ffcdcd` | Teleop EE, 20 instruction paraphrases, 55k | yes | `Faless/harvest_apples_smolvla_ee_lang` `checkpoints/055000` (3f27076109) |
| `9c3a1693` | Sim+real 61.5k | yes | `AIRLab-POLIMI/harvest_apples_smolvla_real` (0deda0632d) |
| `273b170c` | SmolVLA LIBERO initialization, batch 80, 65k | yes | `Faless/harvest_apples_smolvla_v2_local_bs80` (76258a0463) |
| `92778a75` | SmolVLA LIBERO initialization, batch 12, 340k | yes | `Faless/harvest_apples_smolvla_v2_local_bs12` `checkpoints/340000` (0920db934e) |
| `f2d10843` | X-VLA front primary, batch 8, 384k | yes | `AIRLab-POLIMI/xvla-piper-apples-sim` `checkpoints/384000` (b9f62aa7cc) |
| `f1d88d1b` | X-VLA wrist primary, batch 8, 640k | yes | `Faless/harvest_apples_xvla_v2` (dd8abf25cf) |
| `ed568646` | X-VLA wrist primary, batch 80, 65k | yes | `Faless/harvest_apples_xvla_v2_bs80_6ep_cs40` `checkpoints/065000` (03e247c47d) |
| `f47fdc1f` | ACT joint 165k | yes | `AIRLab-POLIMI/act-piper-apples-sim` `checkpoints/165000` (fc3ea6307a) |
| `59835dd6` | ACT joint 99k | yes | `AIRLab-POLIMI/act-piper-apples-sim` `checkpoints/099000` (fc3ea6307a) |
| `8e39913e` | ACT joint 132k | yes | `AIRLab-POLIMI/act-piper-apples-sim` `checkpoints/132000` (fc3ea6307a) |
| `692cb019` | ACT EE 165k | yes | `Faless/harvest_apples_act_bs32_ee` `checkpoints/165000` (62a0847459) |
| `01da5651` | ACT EE 66k | yes | `Faless/harvest_apples_act_bs32_ee` `checkpoints/066000` (62a0847459) |
| `8e394034` | ACT EE 99k | yes | `Faless/harvest_apples_act_bs32_ee` `checkpoints/099000` (62a0847459) |
| `76c44cbe` | ACT EE 132k | yes | `Faless/harvest_apples_act_bs32_ee` `checkpoints/132000` (62a0847459) |
| `02a7e1e4` | Fixed-depth automatic collection, EE, 55k (with `--tune ee_ref=true`) | yes | `Faless/harvest_apples_smolvla_curobo_eeref` `checkpoints/055000` (83950c1b37) |
| `f6751e40` | Collector: fixed approach depth, 33k | yes | `Faless/harvest_apples_smolvla_curobo_fin2` `checkpoints/033000` (6af1338db2) |
| `7bb459d0` | Collector: fixed approach depth, 44k | yes | `Faless/harvest_apples_smolvla_curobo_fin2` `checkpoints/044000` (6af1338db2) |
| `7c36b304` | Collector: fixed approach depth, 55k | yes | `Faless/harvest_apples_smolvla_curobo_fin2` (6af1338db2) |
| `4601dd3c` | Collector: adaptive approach, 33k | yes | not included |
| `e49b3480` | Collector: adaptive approach, 44k | yes | not included |
| `caa8f773` | Collector: adaptive approach, 55k | yes | not included |
| `56998578` | Collector: modified approach, 33k | yes | not included |
| `1249ab7d` | Collector: modified approach, 44k | yes | not included |
| `ba84dc4b` | Collector: modified approach, 55k | yes | not included |
| `9b20bb54` | Collector: regular deposit, pause at home, 33k | yes | `Faless/piper_apples_v7m_deposito_regolare_c03_smolvla_base_bs96` `checkpoints/033000` (360957698b) |
| `0d40c399` | Collector: regular deposit, pause at home, 44k | yes | `Faless/piper_apples_v7m_deposito_regolare_c03_smolvla_base_bs96` `checkpoints/044000` (360957698b) |
| `8c9478a5` | Collector: regular deposit, pause at home, 55k | yes | `Faless/piper_apples_v7m_deposito_regolare_c03_smolvla_base_bs96` (360957698b) |
| `f7732c90` | Collector: fixed-depth grasps, regular transport, 33k | yes | `Faless/piper_apples_giugno_bis_smolvla_base_bs96` `checkpoints/033000` (6d66148cab) |
| `316a12a1` | Collector: fixed-depth grasps, regular transport, 44k | yes | `Faless/piper_apples_giugno_bis_smolvla_base_bs96` `checkpoints/044000` (6d66148cab) |
| `41ddabb5` | Collector: fixed-depth grasps, regular transport, 55k | yes | `Faless/piper_apples_giugno_bis_smolvla_base_bs96` `checkpoints/055000` (6d66148cab) |
| `7392eb20` | Collector: fixed-depth grasps, modified transport, 33k | yes | `Faless/piper_apples_giugno_trasporto_v2_smolvla_base_bs96` `checkpoints/033000` (facee07a06) |
| `e3363689` | Collector: fixed-depth grasps, modified transport, 44k | yes | `Faless/piper_apples_giugno_trasporto_v2_smolvla_base_bs96` `checkpoints/044000` (facee07a06) |
| `ef2eb6b5` | Collector: fixed-depth grasps, modified transport, 55k | yes | `Faless/piper_apples_giugno_trasporto_v2_smolvla_base_bs96` (facee07a06) |
| `176ed225` | Diffusion Policy 220k | no | `Faless/harvest_apples_diffusion_bs24` `checkpoints/220000` (300c429a19) |
| `26d0535f` | Diffusion Policy 132k | no | `Faless/harvest_apples_diffusion_bs24` `checkpoints/132000` (300c429a19) |
| `58d338d1` | Diffusion Policy 176k | no | `Faless/harvest_apples_diffusion_bs24` `checkpoints/176000` (300c429a19) |
| `5a8df071` | Collector: fixed-depth grasps, modified transport, replaced wrist scales, 33k | no | `Faless/piper_apples_tv2_std_polso_smolvla_base_bs96` `checkpoints/033000` (3c79be90e4) |
| `3d9acf92` | Collector: third configuration, 33k | no | `Faless/piper_apples_expo_v6_smolvla_base_bs96` `checkpoints/033000` (63b5426117) |

</details>

## Citation

```bibtex
@article{ferrario2026harvest,
  title  = {Learning apple harvesting with vision-language-action policies: a feasibility study},
  author = {Ferrario, Alessandro and Gargani, Leonardo and Izzo, Riccardo Andrea and Bardaro, Gianluca and Matteucci, Matteo},
  year   = {2026}
}
```

## License

Apache-2.0, see [`LICENSE`](LICENSE). Apache-2.0 covers the code and the assets made for this repository; third-party
assets keep their own licenses, listed in [`simulation/NOTICE.md`](simulation/NOTICE.md) with the third-party code in
`simulation/`. The LeRobot fork in `lerobot/` keeps LeRobot's license and notices ([`lerobot/LICENSE`](lerobot/LICENSE),
[`lerobot/NOTICE.md`](lerobot/NOTICE.md)).
