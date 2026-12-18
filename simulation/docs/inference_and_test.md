# Inference

Inference means running a trained policy. Here it always happens inside the
simulator: the real arm runs through the LeRobot fork in `lerobot/`, beside
`simulation/`.

The single entry point is `eval_policy.py`. There is no "inference only" script:
running a policy and evaluating it are the same thing, because every episode
produces an outcome row anyway.

```bash
env -u PYTHONPATH -u LD_LIBRARY_PATH <isaac-env>/bin/python \
  scripts/eval_policy.py \
    --checkpoint /path/to/checkpoint \
    --scenes_file examples/scenes/curated_60_battery.json \
    --output_dir results/first_eval \
    --num_repeats 1 \
    --headless
```

`--checkpoint` accepts either the directory that contains the checkpoint or
`pretrained_model` itself.

**Rules:**

- **Outcomes are not reproducible across processes.** The same command run again
  flips the outcome of individual scenes. `--seed` pins the
  scene's appearance and the inference, not the physics underneath.
- **Compare outcomes, never durations.** Durations vary between identical runs:
  a policy that looks faster is noise.
- **Use repeats.** Three passes over the 60 scenes is the standard here. A
  single pass can invert a ranking.

## Long runs, in pieces

`--time_budget_s` breaks a long battery up: each invocation runs for the given
time and stops **between episodes**, and `--resume` picks up from the CSV
without redoing what is done.

```bash
--time_budget_s 900 --resume
```

## Real-time chunking (QP-RTC)

The policy emits chunks of actions executed open-loop. On real hardware the next
chunk arrives late, and the layer in `scripts/qp_rtc/` covers that gap. In
simulation the delay is simulated rather than measured:

```bash
--tune rtc_simulated_delay_ticks=7      # 7 ticks ~ 230 ms at 30 Hz
```

The other knobs (`rtc_chunk_size`, `rtc_execution_horizon`,
`rtc_queue_threshold`, `rtc_prefix_attention_schedule`, ...) are listed by
`--tune list`, given with the required flags.

**Rule:** the smoother's settings can move the result as much as a change of
checkpoint. Report them with the number, always.

---

## See also

- [usage.md](usage.md): every flag of every entry point
- [scenes.md](scenes.md): the scenes and the ready-made batteries
