# LeRobot for the AgileX PiPER

A modified copy of [LeRobot](https://github.com/huggingface/lerobot), upstream commit `49755a3`
(development version 0.5.2), that runs SmolVLA apple-harvesting policies on a real AgileX PiPER arm.
The changed files are listed in [NOTICE.md](NOTICE.md); the original LeRobot README is
[README_LEROBOT.md](README_LEROBOT.md).

**These commands move a real arm. The PiPER has no brakes: it falls when it loses power.
Ctrl+C is not an emergency stop: keep the physical stop within reach.**

Run every command from this folder.

## What the fork adds

- `piper_full` robot: joint control of the PiPER over CAN, a slow move to home at start and end,
  and checks that stop the arm when it does not accept commands or its feedback goes stale.
- `piper_ee`: inverse kinematics for policies that predict the gripper pose. `piper_full` runs
  these policies too, through the QP engines below.
- `qp_rtc` and `qp_sync` inference engines: asynchronous (Real-Time Chunking) or synchronous
  inference, with every action chunk smoothed by a quadratic program (QP-RTC).
- Golden tickets: a fixed initial noise for the flow-matching action head
  (`--inference.golden_ticket`).
- `so101_leader_7dof` and `so_leader_piper` teleoperators: SO-ARM leaders with 7 and 6 motors.
- `lerobot-replay` moves slowly to the first recorded pose before it replays an episode.
- `dagger_cycle` rollout strategy, to record human corrections during a policy run.
- Per-tick and per-chunk logs of a run, and the scripts in `tools/`.

## Hardware

- AgileX PiPER with gripper and a USB-CAN adapter.
- Two Intel RealSense cameras: `camera1` on the **wrist**, `camera2` **external**.
- NVIDIA GPU (the runs used an RTX 3050 Laptop GPU).
- For teleoperation and DAgger: an SO-ARM leader with 7 motors (6 motors also work for
  teleoperation).

## Installation

Ubuntu 24.04 and Python 3.12, with the versions of the robot PC.

```bash
conda create -n lerobot2 python=3.12 -y
conda activate lerobot2
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e '.[core_scripts,smolvla,piper,intelrealsense,feetech,chunk-smoother]'
pip install 'pin==3.8.0'   # Pinocchio, for policies that predict the gripper pose
```

## Cameras

```bash
cp cameras.example.sh cameras.sh   # once; git ignores cameras.sh
lerobot-find-cameras realsense     # prints the serial numbers
```

Put the two serial numbers in `cameras.sh`, then `source cameras.sh` in every new shell: it sets
`$CAMERAS`. `camera1` is the wrist camera and `camera2` the external one: the policies look for
these names.

## CAN interface

At every power-on:

```bash
bash "$(python -c 'import piper_sdk, os; print(os.path.dirname(piper_sdk.__file__))')/can_activate.sh" can0 1000000
python tools/piper_home.py --check
```

The second command only reads: if it prints the arm pose, everything is connected.

## Leader calibration

The PiPER needs no calibration: its joint limits come from the firmware. The leader does. First give
each motor its ID, once, with only that motor connected to the board (`joint_1` to `joint_6` are
IDs 1 to 6, the gripper is 7):

```bash
python tools/leader7_set_id.py --id 1   # then 2, ..., 7
lerobot-calibrate --teleop.type=so101_leader_7dof --teleop.port=/dev/ttyACM0 --teleop.id=leader_7dof
```

The calibration goes to
`~/.cache/huggingface/lerobot/calibration/teleoperators/so101_leader_7dof/leader_7dof.json`.
A 6-motor leader takes its IDs with `lerobot-setup-motors --teleop.type=so101_leader --teleop.port=/dev/ttyACM0`,
then calibrates with `--teleop.type=so_leader_piper --teleop.id=so_classic`.

## Rollout with QP-RTC

These are the settings of the QP-RTC runs at 30 Hz. The arm moves to home by itself at the start
and at the end. Ctrl+C stops the run.

```bash
lerobot-rollout \
  --strategy.type=base \
  --policy.path=AIRLab-POLIMI/harvest_apples_smolvla_real \
  --device=cuda \
  --robot.type=piper_full \
  --robot.id=my_piper \
  --robot.cameras="$CAMERAS" \
  --robot.speed_percent=100 \
  --task="Pick the red apples one by one and place them into the green basket" \
  --fps=30 \
  --duration=0 \
  --inference.type=qp_rtc \
  --inference.ee_mode=false \
  --inference.golden_ticket=golden_tickets/harvest_apples_smolvla_real/ticket_00002.pt \
  --inference.dump_dir=outputs/rollout_$(date +%H%M%S) \
  --inference.queue_threshold=19 \
  --inference.rtc.execution_horizon=19 \
  --inference.rtc.prefix_attention_schedule=EXP \
  --inference.lambda_a=80 \
  --inference.lambda_j=80 \
  --inference.v_max_deg_s=80 \
  --display_data=false
```

| Flag | Meaning |
|---|---|
| `--inference.type` | `qp_rtc`: the next chunk is computed while the arm moves; `qp_sync`: the arm pauses at the end of each chunk |
| `--inference.queue_threshold` | start the next inference when this many actions are left |
| `--inference.rtc.*` | how the new chunk is guided to agree with the actions still queued |
| `--inference.lambda_a`, `lambda_j` | QP weights on acceleration and jerk |
| `--inference.v_max_deg_s` | joint speed cap; `55` is slower and smoother |
| `--inference.golden_ticket` | fixed initial noise; leave it out to sample fresh noise |
| `--inference.dump_dir` | saves every chunk and a per-tick log, read by `tools/analyze_ticks.py` |
| `--robot.speed_percent` | speed cap of the arm firmware, in % of its maximum (default 50) |

`AIRLab-POLIMI/harvest_apples_smolvla_real` is on the Hugging Face Hub and commands the joints. A
policy that predicts the gripper pose runs with `--inference.ee_mode=true` (it needs Pinocchio).
Local checkpoints can go in `checkpoints/`, which git ignores: `--policy.path=checkpoints/<name>`.

`--robot.gripper_action_gain` multiplies the gripper opening sent to the arm, not the observation,
up to `--robot.gripper_action_max_mm` (100 mm). The default 1.0 leaves it unchanged. Raise it for a
policy whose gripper does not open enough: with 1.41 a full opening of 70 mm becomes about 99 mm.

Each folder of `golden_tickets/` holds the fixed initial noise of the policy with the same name:
`harvest_apples_smolvla_real/ticket_00002.pt` for the policy above, `smolvla-piper-apples-sim/` and
`smolvla-piper-apples-sim-ee/` for the simulation policies `AIRLab-POLIMI/smolvla-piper-apples-sim`
and `AIRLab-POLIMI/smolvla-piper-apples-sim-ee`.

Without internet, run `export HF_HUB_OFFLINE=1` first; the policy must have been downloaded once.
Close Rerun while a policy runs: it makes the arm move in jerks.

## Replay

The arm repeats the actions of a recorded episode. It does not look at the cameras: put the
objects back where they were.

```bash
lerobot-replay \
  --robot.type=piper_full \
  --robot.id=my_piper \
  --dataset.repo_id=local/replay \
  --dataset.root=/path/to/dataset \
  --dataset.episode=0 \
  --play_sounds=false
```

- `--dataset.root` is the folder with `meta`, `data` and `videos`; episodes count from 0.
- The arm goes to home, then slowly to the first recorded pose (`--approach_speed`, in action
  units per second, default 10), then replays at the recording speed.
- Only joint datasets: with a gripper-pose dataset it stops before moving.
- Add the `--robot.gripper_action_gain` the dataset was recorded with.

## Teleoperation and recording

Put the leader at its home pose **before** starting: the PiPER goes straight to the leader pose.

```bash
lerobot-teleoperate \
  --robot.type=piper_full \
  --robot.id=my_piper \
  --robot.cameras="$CAMERAS" \
  --teleop.type=so101_leader_7dof \
  --teleop.port=/dev/ttyACM0 \
  --teleop.id=leader_7dof \
  --display_data=true
```

To record a dataset:

```bash
lerobot-record \
  --robot.type=piper_full \
  --robot.id=my_piper \
  --robot.cameras="$CAMERAS" \
  --teleop.type=so101_leader_7dof \
  --teleop.port=/dev/ttyACM0 \
  --teleop.id=leader_7dof \
  --dataset.repo_id=local/apples \
  --dataset.root=outputs/apples_$(date +%Y%m%d_%H%M%S) \
  --dataset.single_task="Pick the red apples one by one and place them into the green basket" \
  --dataset.fps=30 \
  --dataset.num_episodes=20 \
  --dataset.episode_time_s=120 \
  --dataset.reset_time_s=30 \
  --dataset.push_to_hub=false \
  --dataset.camera_encoder.vcodec=h264 \
  --display_data=true
```

**→** ends the episode, **←** records it again, **Esc** saves and quits. Ctrl+C loses the episode
in progress.

## DAgger

The policy drives the arm; the operator takes over with the 7-motor leader when it goes wrong. The
policy frames (`intervention=False`) and the corrections (`intervention=True`) go into the same
episode.

```bash
export HF_USER=<your Hugging Face user name>
bash dagger_harvest_cycle.sh                                      # qp_sync, 25 fps
bash dagger_harvest_qprtc.sh --dataset.repo_id=$HF_USER/rollout_<name>    # qp_rtc, 30 fps, saves the chunks
```

| Key | Effect |
|---|---|
| `s` | start the policy; while recording, save the episode and go home (slow homing) |
| space | policy → pause (the leader moves to the PiPER pose) → correction (teleoperation) → policy |
| `c` | discard the episode and go home |
| `q` or Esc | end the session: saved episodes are kept, the one in progress is dropped |

Both scripts need `$CAMERAS`, use `conda run -n lerobot2` (change it with `CONDA_ENV`), and pass
any extra flag to `lerobot-rollout`, for example `--resume=true` to add episodes to a dataset. Dataset
names must start with `rollout_`.

## Tools

| Command | What it does |
|---|---|
| `python tools/piper_home.py [--check]` | shows the arm state; without `--check`, moves it slowly to home after a confirmation |
| `python tools/piper_follower.py [--check]` | finds out if the arm is in leader mode and sets it back to follower |
| `python tools/analyze_ticks.py outputs/<dir>` | loop rate, pauses, inference times and CAN feedback age of a run |
| `python tools/leader7_set_id.py --id 7` | gives the ID to one new leader motor, connected alone |
| `python tools/leader7_calibrate_motor.py --motor gripper` | recalibrates one leader motor |
| `python tools/leader7_scale_joint.py --joint joint_4 [--write]` | computes the leader range that makes one joint move 1:1 in degrees with the PiPER; `--write` applies it |
| `bash measure_vmax.sh 40` | policy run without teleoperation at a given speed cap, saving the dataset and the chunks; needs `$CAMERAS` and `$HF_USER`, and closes Rerun (`pkill -x rerun`) |

| Problem | What to do |
|---|---|
| The arm ignores commands (leader mode) | `python tools/piper_follower.py --check`; if confirmed, **support the arm** and run it without `--check` |
| `no CAN traffic` | the arm is off, the cable is out, or the CAN interface must be activated again |
| `emergency stop` | **support the arm before the reset**: the reset cuts power |
| Jerky motion | close Rerun (`pkill -x rerun`); keep the laptop on its charger and cool |
| Policy not found offline | run it once with internet |

## Safety

- Keep the workspace clear and the physical emergency stop within reach.
- `piper_full` refuses to start, without sending any motion command, if the arm is in leader, teach
  or emergency-stop mode, has not reached its last target, or sends no CAN feedback.
- A run stops with an error, and sends nothing more to the arm, on joint feedback older than
  `--robot.feedback_timeout_s` (1 s), on an action that is not finite (NaN or inf), and when the
  drivers switch off (protection, fault, power). The drivers are switched on only at start-up: if
  they are off, support the arm.
- A stopped run ends as after Ctrl+C: the arm homes slowly from where it is. Stopping never switches
  the motors off.
- Homing, at the start, at the end and after each DAgger episode, peaks at
  `--robot.home_speed_deg_s` (15°/s). It stops on contact, stale feedback or Ctrl+C; the arm then
  holds its pose with the motors on and is not homed again until the next start.
- In `lerobot-rollout` the first Ctrl+C stops the homing at start-up, or ends the run and starts the
  final homing; a second Ctrl+C stops that homing.
- `piper_ee` has neither the homing nor the stale-feedback stop. On the arm, run gripper-pose
  policies with `piper_full` and `--inference.ee_mode=true`.

## Tests without hardware

```bash
pip install -e '.[test,dataset,piper,chunk-smoother]'
python -m pytest tests/robots/test_piper_full_safety.py tests/robots/test_piper_ee_pipeline.py \
  tests/test_qp_ee_engine.py tests/test_rollout.py tests/test_rtc_chunk_dump.py \
  tests/policies/test_qp_smoother.py tests/robots/test_dagger_cycle_return_home.py
```

The gripper-pose tests are skipped without Pinocchio.

## License

Apache 2.0, like LeRobot: see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
