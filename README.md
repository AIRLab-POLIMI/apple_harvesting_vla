# Learning to Harvest

Code for **Learning apple harvesting with vision-language-action policies: a feasibility study**.

Alessandro Ferrario, Leonardo Gargani, Riccardo Andrea Izzo, Gianluca Bardaro, Matteo Matteucci  
AIRLab, Politecnico di Milano

[[Paper]](PAPER_LINK) [[Models and datasets]](#models-and-datasets) [[Reproduce the paper: `v1` branch]](https://github.com/AIRLab-POLIMI/LearningToHarvest/tree/v1)

<img src="media/setup.png" width="100%"/>

<img src="media/real_harvest.webp" width="100%"/>

*SmolVLA picks five apples on the real arm with QP-RTC at 30 Hz. The policy was trained on simulated demonstrations and
retrained with one session of real rollouts. Front and wrist cameras, 5× speed.*

<p align="center"><img src="media/sim_harvest.webp" width="70%"/></p>

*SmolVLA trained on automatic demonstrations clears a scene of the lab hedge in simulation. 6× speed.*

An AgileX PiPER arm on a Scout base picks apples from a tree and drops them in a basket. A vision-language-action policy
reads a front camera, a wrist camera, the joint state and an instruction, and outputs chunks of joint commands. We train
SmolVLA, X-VLA and ACT on demonstrations collected in Isaac Sim, test them in the simulated lab and in two orchard rows
they have never seen, and run a joint-space SmolVLA policy on the real arm. The code runs Diffusion Policy too.

| Folder | What it holds |
|---|---|
| [`simulation/`](simulation) | The platform in Isaac Lab: the lab hedge and two orchard rows; a scripted expert that records LeRobot datasets; evaluation of LeRobot policies with synchronous, RTC and QP-RTC execution; domain randomization, DAgger and teleoperation. |
| [`lerobot/`](lerobot) | A fork of LeRobot for the real arm: PiPER driver, SO-101 leader, recording, rollout with QP-RTC, DAgger. See [`lerobot/README.md`](lerobot/README.md). |

This branch holds a rewrite of the paper's simulator: the same scenes, several environments per process, and a much
smaller code base. The code that produced the paper's numbers is on the
[`v1`](https://github.com/AIRLab-POLIMI/LearningToHarvest/tree/v1) branch; the orchard-row table was computed with this
branch.

<img src="media/scenes.png" width="100%"/>

*The three scenes, seen from the front camera: the lab hedge the policies are trained on, a trellised row and a dense
row of trees they never saw.*

## Installation

Linux with an NVIDIA GPU. Tested on Ubuntu 24.04 with an RTX 5070 Ti (16 GB) and driver 580; on our machine Isaac Sim
5.1 did not start with driver 595.

Isaac Sim 5.1 needs Python 3.11 and LeRobot 0.7.0 needs Python 3.12, so the code uses three environments. The simulator
never imports LeRobot: the policy and the dataset recorder run in a process of their own.

```bash
git clone --single-branch https://github.com/AIRLab-POLIMI/LearningToHarvest.git     # main only
cd LearningToHarvest/simulation

# Simulator: Isaac Sim 5.1.0 and Isaac Lab 2.3.0, Python 3.11
conda create -n harvest python=3.11 -y && conda activate harvest
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
# Isaac Lab pins flatdict 4.0.1, whose build needs setuptools < 81
pip install "setuptools<81" wheel && pip install --no-build-isolation flatdict==4.0.1
git clone -b v2.3.0 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab && ~/IsaacLab/isaaclab.sh --install
export SIM=$(which python)

# Policies and datasets: LeRobot 0.7.0, Python 3.12
conda create -n lerobot python=3.12 -y
conda run -n lerobot pip install "lerobot[smolvla,diffusion,dataset,viz]==0.7.0"
export HARVEST_POLICY_PYTHON=$(conda run -n lerobot which python)

# Orchard-row builder, only for the rows: Python 3.12
conda create -n rowbuild python=3.12 -y
conda run -n rowbuild pip install usd-core coal pin torch "scipy>=1.14" pillow
export BUILD=$(conda run -n rowbuild which python)
```

All 3D assets are in the repository: the robot, the hedge, the trees of the orchard rows and the paper's row
batteries. [`simulation/NOTICE.md`](simulation/NOTICE.md) lists where they come from.

The hedge and the basket are not those of the paper's runs, a boxwood hedge from TurboSquid and a basket from
3D Warehouse that this repository may not redistribute, but originals made for it: the code reads either. With a copy
of the paper's 72 original files, laid out as in the paper's original `usd` folder, the script checks them against the
paper's sha256 and copies them over the shipped ones, with the hedge renamed to this branch's `vendored/hedge/`; git
returns to the shipped ones:

```bash
scripts/paper_assets.sh /path/to/original/assets/usd                              # paper
git checkout -- harvest/assets/usd && git clean -f harvest/assets/usd             # shipped
```

Every command below runs from `simulation/`. The scripts that start Isaac take `--headless --enable_cameras`, and
`--help` lists their options. `-B` keeps `__pycache__` out of the tree.

## Quick start

Download a checkpoint of the paper and run it on the 60 scenes of the lab hedge, 8 arms at a time:

```bash
HF=$(dirname $HARVEST_POLICY_PYTHON)/hf      # the Hub's CLI, from the LeRobot environment
$HF download AIRLab-POLIMI/smolvla-piper-apples-sim --local-dir checkpoints/smolvla_joint
PYTHONPATH=. $SIM -B scripts/eval.py --checkpoint checkpoints/smolvla_joint --actions joint \
    --out results/smolvla_joint --num_envs 8 --headless --enable_cameras
```

The screen gets one line per episode and the totals; `results/smolvla_joint/summary.txt` keeps them.

## Guide

[`simulation/README.md`](simulation/README.md) shows how to:
- [collect a dataset](simulation/README.md#collect-a-dataset) with the scripted expert, check it and upload it;
- [evaluate a policy](simulation/README.md#evaluate-a-policy) with synchronous, RTC or QP-RTC execution;
- [build orchard rows](simulation/README.md#orchard-rows), collect on them and evaluate on unseen trees;
- run [DAgger](simulation/README.md#dagger) and [teleoperation](simulation/README.md#teleoperation) with an SO-101
  leader;
- [train](simulation/README.md#train) with LeRobot, and [check the installation](simulation/README.md#check-the-installation).

## Real robot

The policies run on the real PiPER through the LeRobot fork in [`lerobot/`](lerobot): hardware, calibration,
teleoperation, recording and rollout with QP-RTC are in [`lerobot/README.md`](lerobot/README.md).

## Models and datasets

All on the Hugging Face Hub. The checkpoints load with LeRobot 0.7.0.

| Policy | Trained on | Checkpoint |
|---|---|---|
| SmolVLA, joints | teleoperated demonstrations | [`AIRLab-POLIMI/smolvla-piper-apples-sim`](https://huggingface.co/AIRLab-POLIMI/smolvla-piper-apples-sim) |
| SmolVLA, hand pose | teleoperated demonstrations | [`AIRLab-POLIMI/smolvla-piper-apples-sim-ee`](https://huggingface.co/AIRLab-POLIMI/smolvla-piper-apples-sim-ee) |
| SmolVLA, joints | automatic demonstrations | [`AIRLab-POLIMI/smolvla-piper-apples-sim-planner`](https://huggingface.co/AIRLab-POLIMI/smolvla-piper-apples-sim-planner) |
| SmolVLA, joints | simulated and real demonstrations | [`AIRLab-POLIMI/harvest_apples_smolvla_real`](https://huggingface.co/AIRLab-POLIMI/harvest_apples_smolvla_real) |
| X-VLA, joints | teleoperated demonstrations | [`AIRLab-POLIMI/xvla-piper-apples-sim`](https://huggingface.co/AIRLab-POLIMI/xvla-piper-apples-sim) (`checkpoints/384000`) |
| ACT, joints | teleoperated demonstrations | [`AIRLab-POLIMI/act-piper-apples-sim`](https://huggingface.co/AIRLab-POLIMI/act-piper-apples-sim) (`checkpoints/165000`) |
| Diffusion Policy, joints | teleoperated demonstrations | [`Faless/harvest_apples_diffusion_bs24`](https://huggingface.co/Faless/harvest_apples_diffusion_bs24) (`checkpoints/220000`) |

For a checkpoint in `checkpoints/<step>`, pass `<local dir>/checkpoints/<step>/pretrained_model` to `eval.py`.

| Dataset | Content |
|---|---|
| [`AIRLab-POLIMI/piper-apples-sim-teleop`](https://huggingface.co/datasets/AIRLab-POLIMI/piper-apples-sim-teleop) | teleoperated demonstrations in simulation, joint actions |
| [`Faless/piper-apples-sim-teleop-ee`](https://huggingface.co/datasets/Faless/piper-apples-sim-teleop-ee) | the same demonstrations, hand-pose actions |
| [`AIRLab-POLIMI/piper-apples-sim-planner`](https://huggingface.co/datasets/AIRLab-POLIMI/piper-apples-sim-planner) | automatic demonstrations from the paper's motion-planner collector |
| [`AIRLab-POLIMI/piper-apples-real-corrections`](https://huggingface.co/datasets/AIRLab-POLIMI/piper-apples-real-corrections) | the first session on the real arm: 53 episodes run by the policy trained in simulation, with the operator's corrections marked by `intervention` |
| [`Faless/harvest_apples_with_agilex_piper_sim_plus_dagger`](https://huggingface.co/datasets/Faless/harvest_apples_with_agilex_piper_sim_plus_dagger) | simulated demonstrations and the first real session with its corrections |
| [`AIRLab-POLIMI/piper-apples-orchard-teleop`](https://huggingface.co/datasets/AIRLab-POLIMI/piper-apples-orchard-teleop) | 70 teleoperated episodes in a real apple orchard, the arm on a fixed frame, with a third camera between the fingers |

The complete list, with the revision of every checkpoint the paper evaluates, is in the `v1` branch.

## Reproduce the paper

Check out the [`v1`](https://github.com/AIRLab-POLIMI/LearningToHarvest/tree/v1) branch: its README gives the command,
the checkpoint and the settings behind the paper's results, and lists what is not included.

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
assets keep their own licenses, listed in [`simulation/NOTICE.md`](simulation/NOTICE.md). The LeRobot fork in `lerobot/`
keeps LeRobot's license and notices ([`lerobot/LICENSE`](lerobot/LICENSE), [`lerobot/NOTICE.md`](lerobot/NOTICE.md)).
