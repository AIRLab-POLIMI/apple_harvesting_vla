# Notice

This folder is a modified copy of [LeRobot](https://github.com/huggingface/lerobot) (development version 0.5.2),
Copyright 2024 The Hugging Face team, licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).
It is not an official Hugging Face project.

The closest upstream revision is commit `49755a3d9e7d43ae93092de8324e75348955afab` (8 June 2026).
The lists below come from comparing the two trees.

The PiPER URDF and meshes in `src/lerobot/robots/piper_ee/piper/` describe an AgileX Robotics product.

## Modified upstream files

Each modified file that has a license header says so in the line after it.

- `README.md`: replaced by the guide to this fork; the upstream README is `README_LEROBOT.md`, unchanged.
- `.gitattributes`: no Git LFS filters. The files under `tests/artifacts/` that upstream keeps in
  Git LFS are LFS pointer files here.
- `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`: a first line that sends issues about the PiPER code to
  `AIRLab-POLIMI/LearningToHarvest`.
- `.gitignore`
- `pyproject.toml`
- `src/lerobot/configs/policies.py`
- `src/lerobot/configs/video.py`
- `src/lerobot/policies/pi05/configuration_pi05.py`
- `src/lerobot/policies/pi0/configuration_pi0.py`
- `src/lerobot/policies/pi0_fast/configuration_pi0_fast.py`
- `src/lerobot/policies/rtc/action_queue.py`
- `src/lerobot/robots/robot.py`
- `src/lerobot/robots/utils.py`
- `src/lerobot/rollout/configs.py`
- `src/lerobot/rollout/context.py`
- `src/lerobot/rollout/inference/base.py`
- `src/lerobot/rollout/inference/factory.py`
- `src/lerobot/rollout/inference/rtc.py`
- `src/lerobot/rollout/__init__.py`
- `src/lerobot/rollout/robot_wrapper.py`
- `src/lerobot/rollout/strategies/core.py`
- `src/lerobot/rollout/strategies/factory.py`
- `src/lerobot/rollout/strategies/__init__.py`
- `src/lerobot/scripts/lerobot_calibrate.py`
- `src/lerobot/scripts/lerobot_find_joint_limits.py`
- `src/lerobot/scripts/lerobot_record.py`
- `src/lerobot/scripts/lerobot_replay.py`
- `src/lerobot/scripts/lerobot_rollout.py`
- `src/lerobot/scripts/lerobot_setup_motors.py`
- `src/lerobot/scripts/lerobot_teleoperate.py`
- `src/lerobot/teleoperators/so_leader/config_so_leader.py`
- `src/lerobot/teleoperators/so_leader/__init__.py`
- `src/lerobot/teleoperators/utils.py`
- `src/lerobot/utils/action_interpolator.py`
- `uv.lock`

## Added files

The files written for this fork have no header: like the rest of this folder they are under the
Apache License 2.0 in `LICENSE`. The ones adapted from upstream files (`so101_follower_7dof/`,
`so101_leader_7dof/`, `so_leader_piper.py`, `dagger_cycle.py`, `lerobot_record_dagger.py`) keep the
upstream header with the line that marks them as modified.

- `cameras.example.sh`
- `dagger_harvest_cycle.sh`
- `dagger_harvest_qprtc.sh`
- `golden_tickets/harvest_apples_smolvla_real/ticket_00002.metadata.json`
- `golden_tickets/harvest_apples_smolvla_real/ticket_00002.pt`
- `golden_tickets/smolvla-piper-apples-sim/ticket_00049.pt`
- `golden_tickets/smolvla-piper-apples-sim-ee/ticket_00011.pt`
- `measure_vmax.sh`
- `src/lerobot/policies/chunk_smoother/anchor.py`
- `src/lerobot/policies/chunk_smoother/__init__.py`
- `src/lerobot/policies/chunk_smoother/qp_smoother.py`
- `src/lerobot/robots/piper_ee/config_piper_ee.py`
- `src/lerobot/robots/piper_ee/ee_action_projector.py`
- `src/lerobot/robots/piper_ee/ee_chunk_smoother.py`
- `src/lerobot/robots/piper_ee/__init__.py`
- `src/lerobot/robots/piper_ee/piper_ee_ik.py`
- `src/lerobot/robots/piper_ee/piper_ee.py`
- `src/lerobot/robots/piper_ee/piper/piper.urdf`
- `src/lerobot/robots/piper_ee/piper/meshes/*.STL`
- `src/lerobot/robots/piper_full/cam3_autoexposure.py`
- `src/lerobot/robots/piper_full/config_piper_full.py`
- `src/lerobot/robots/piper_full/__init__.py`
- `src/lerobot/robots/piper_full/piper_full.py`
- `src/lerobot/robots/piper_full/piper_full_sdk.py`
- `src/lerobot/robots/so101_follower_7dof/config_so101_follower_7dof.py`
- `src/lerobot/robots/so101_follower_7dof/__init__.py`
- `src/lerobot/robots/so101_follower_7dof/so101_follower_7dof.py`
- `src/lerobot/rollout/inference/chunk_dump.py`
- `src/lerobot/rollout/inference/qp_rtc.py`
- `src/lerobot/rollout/inference/qp_sync.py`
- `src/lerobot/rollout/strategies/dagger_cycle.py`
- `src/lerobot/rollout/tick_log.py`
- `src/lerobot/scripts/lerobot_record_dagger.py`
- `src/lerobot/teleoperators/so101_leader_7dof/config_so101_leader_7dof.py`
- `src/lerobot/teleoperators/so101_leader_7dof/__init__.py`
- `src/lerobot/teleoperators/so101_leader_7dof/so101_leader_7dof.py`
- `src/lerobot/teleoperators/so_leader/so_leader_piper.py`
- `tests/policies/test_qp_smoother.py`
- `tests/robots/test_dagger_cycle_return_home.py`
- `tests/robots/test_piper_ee_pipeline.py`
- `tests/robots/test_piper_full_safety.py`
- `tests/test_qp_ee_engine.py`
- `tests/test_rtc_chunk_dump.py`
- `tools/analyze_ticks.py`
- `tools/leader7_calibrate_motor.py`
- `tools/leader7_scale_joint.py`
- `tools/leader7_set_id.py`
- `tools/piper_follower.py`
- `tools/piper_home.py`
- `NOTICE.md`
- `README_LEROBOT.md` (the upstream `README.md`, unchanged)

## Removed upstream files

- `AGENTS.md`
- `AGENT_GUIDE.md`
- `AI_POLICY.md`
- `CLAUDE.md` (a link to `AGENTS.md`)
- `.github/`
- The documentation links into `docs/source/`: the `README.md` of 14
  policies in `src/lerobot/policies/`, and the `.md`/`.mdx` files in `src/lerobot/robots/` and
  `src/lerobot/teleoperators/so_leader/`.
