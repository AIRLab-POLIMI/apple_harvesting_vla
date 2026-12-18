"""Policy process: loads a LeRobot checkpoint and answers requests for action chunks.

It runs under the Python of an environment with LeRobot 0.7 or later, not the simulator's (see `harvest.worker`).

Each environment has its own flow-matching noise stream, seeded when its episode begins, so the noise of an
environment never depends on the other environments in the batch. Its actions still do, through rounding: the
SmolVLA VLM computes in 16 bits, so a different batch shifts an action slightly.
"""
import json

from harvest.worker import receive, run, send

NOISE_WIDTH = {     # width of the initial noise of a chunk; policies not listed here take no noise
    "smolvla": lambda policy: policy.config.max_action_dim,
    "xvla": lambda policy: policy.model.dim_action,
}
SERVED = ("smolvla", "xvla", "act", "diffusion")
SEEDS = 2**31 - 1


def one_at_a_time(policy, seen: dict, generators: list):
    """Chunks (E, chunk, action) of a diffusion policy. Its sampler draws from the global torch stream at every step,
    so each environment runs alone, with that stream seeded from the environment's own generator."""
    import torch

    chunks = []
    for row, generator in enumerate(generators):
        with torch.random.fork_rng():
            torch.manual_seed(int(torch.randint(SEEDS, (1,), generator=generator, device=generator.device)))
            alone = {key: value[row:row + 1] if isinstance(value, (torch.Tensor, list)) else value
                     for key, value in seen.items()}
            chunks.append(policy.predict_action_chunk(alone))
    return torch.cat(chunks)


def serve(sock, checkpoint: str, device: str, chunk_size: int | None = None, rtc_horizon: int | None = None,
          noise_file: str | None = None):
    """Serve `checkpoint`. `chunk_size`: rows per chunk, if different from the checkpoint's. `rtc_horizon`: enables
    real-time chunking guidance, for requests that include the rows the next chunk must continue. `noise_file`: a
    tensor (1, chunk, width) used as the initial noise of every chunk in every environment, instead of fresh noise."""
    import lerobot
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    config = PreTrainedConfig.from_pretrained(checkpoint)
    assert config.type in SERVED, f"this process serves {', '.join(SERVED)} checkpoints, not {config.type!r}"
    config.device = device
    policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config).eval().to(device)
    if chunk_size:      # set after the policy is built, so the learned layers are kept and only the chunks get shorter
        config.chunk_size = chunk_size
        config.n_action_steps = min(config.n_action_steps, chunk_size)     # the SmolVLA config allows no more
    rows = getattr(config, "chunk_size", config.n_action_steps)     # rows per chunk returned by this policy
    if rtc_horizon:
        assert hasattr(policy, "init_rtc_processor"), \
            f"LeRobot has no real-time chunking for {config.type}: use --mode sync"
        config.rtc_config = RTCConfig(execution_horizon=rtc_horizon, prefix_attention_schedule="EXP", max_guidance_weight=10.0)
        policy.init_rtc_processor()
    before, after = make_pre_post_processors(
        config, pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}})
    send(sock, {"ok": True, "type": config.type, "chunk_size": rows, "n_action_steps": config.n_action_steps,
                "history": getattr(config, "n_obs_steps", 1), "lerobot": lerobot.__version__,
                "inputs": {name: list(feature.shape) for name, feature in config.input_features.items()}})
    width = NOISE_WIDTH[config.type](policy) if config.type in NOISE_WIDTH else None
    fixed = None if noise_file is None else torch.load(noise_file).to(device=device, dtype=torch.float32)
    assert fixed is None or fixed.shape == (1, rows, width), "the noise file does not fit this checkpoint"
    noise_of = {}       # environment -> noise generator of its episode
    while True:
        header, arrays = receive(sock)
        if header["cmd"] == "close":
            return send(sock, {"ok": True})
        if header["cmd"] == "begin":
            for env, seed in zip(header["envs"], header["seeds"]):
                noise_of[env] = torch.Generator(device).manual_seed(seed)
            send(sock, {"ok": True})
            continue
        assert header["cmd"] == "chunk", f"unknown request {header['cmd']!r}"
        given = {}         # policy inputs besides the observation
        if "prefix" in arrays:      # (E, horizon, action): rows each arm executes while this chunk is computed
            given = {"prev_chunk_left_over": torch.from_numpy(arrays.pop("prefix").copy()).to(device),
                      "inference_delay": header["delay"], "execution_horizon": rtc_horizon}
        batch = {name: torch.from_numpy(array.copy()) for name, array in arrays.items()}
        batch["task"] = header["task"]
        if fixed is not None:
            given["noise"] = fixed.expand(len(header["envs"]), -1, -1).clone()
        elif width:     # the same draw the policy would make, but from each environment's own stream
            given["noise"] = torch.cat([torch.normal(mean=0.0, std=1.0, size=(1, rows, width),
                                                      generator=noise_of[env], dtype=torch.float32, device=device)
                                         for env in header["envs"]])
        policy.reset()      # no state between requests: each chunk depends only on the observation sent with it
        with torch.no_grad():       # not inference_mode: the RTC guidance computes gradients inside
            written = (one_at_a_time(policy, before(batch), [noise_of[env] for env in header["envs"]])
                       if config.type == "diffusion" else
                       policy.predict_action_chunk(before(batch), **given))     # (E, chunk, action), normalized
            raw = written.float().cpu().numpy()
            actions = after(written)
        send(sock, {"ok": True}, {"actions": actions.float().cpu().numpy(), "raw": raw})


if __name__ == "__main__":
    run(lambda sock, checkpoint, device, options: serve(sock, checkpoint, device, **json.loads(options)))
