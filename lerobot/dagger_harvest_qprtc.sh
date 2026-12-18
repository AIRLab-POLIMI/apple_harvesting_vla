#!/usr/bin/env bash
# DAgger cycle with the qp_rtc engine at 30 fps, without live display, recording what is needed
# to compare the chunks with the executed motion:
#   * the dataset (pass --dataset.repo_id=...): the action actually sent and the measured state,
#     every tick;
#   * --inference.dump_dir: every chunk raw, before and after the smoother, with timestamp, delay
#     and queue index (align it to the dataset by timestamp).
#
# Same keys as dagger_harvest_cycle.sh (s / space / s or c / ESC); they work without the display.
# Differences from that script:
#   inference.type             qp_rtc instead of qp_sync
#   robot.speed_percent        100 (default 50)
#   lambda_a, lambda_j, v_max  80, 80, 80 deg/s (defaults 40, 20, 80)
#   queue_threshold, rtc.execution_horizon 19, rtc.prefix_attention_schedule EXP
#
# Pass --dataset.repo_id=... and, for a fixed initial noise, --inference.golden_ticket=...
# Add --resume=true to append to an existing dataset.
set -euo pipefail
: "${CAMERAS:?set CAMERAS first, run: source cameras.sh}"

conda run -n "${CONDA_ENV:-lerobot2}" --no-capture-output python -u -m lerobot.scripts.lerobot_rollout \
  --robot.type=piper_full \
  --robot.can_channel=can0 \
  --robot.id=my_piper \
  --robot.speed_percent=100 \
  --robot.cameras="$CAMERAS" \
  --teleop.type=so101_leader_7dof \
  --teleop.port=/dev/ttyACM0 \
  --teleop.id=leader_7dof \
  --policy.path=AIRLab-POLIMI/harvest_apples_smolvla_real \
  --strategy.type=dagger_cycle \
  --inference.type=qp_rtc \
  --inference.ee_mode=false \
  --inference.dump_dir=outputs/qp_rtc_measure_dump_30hz \
  --inference.queue_threshold=19 \
  --inference.rtc.execution_horizon=19 \
  --inference.rtc.prefix_attention_schedule=EXP \
  --inference.lambda_a=80 \
  --inference.lambda_j=80 \
  --inference.v_max_deg_s=80 \
  --dataset.single_task="Pick the red apples one by one and place them into the green basket" \
  --dataset.num_episodes=50 \
  --dataset.fps=30 \
  --dataset.push_to_hub=false \
  --fps=30 \
  --device=cuda \
  --display_data=false \
  "$@"
