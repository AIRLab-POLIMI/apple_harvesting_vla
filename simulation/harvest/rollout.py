"""Run many episodes on the environments of one simulation, each at its own pace.

An episode is a generator: it yields the request for its environment at the next control step, and returns its result
when it ends. The environments step together, so the episodes advance in parallel one step at a time, and an
environment whose episode ended starts the next one. This follows the data generation scheme of Isaac Lab Mimic (one
coroutine per environment, one shared `env.step`), with generators instead of asyncio queues.
"""
from harvest import screen


def run(episodes, num_envs: int, step, alive=lambda: True):
    """Run `episodes` in `num_envs` environments; yield each result as its episode ends. A free environment takes the
    next episode, whichever it is.

    `episodes` is an iterable of functions `start(env_id)` that return an episode generator. `step(wanted)` advances
    every environment by one control step: `wanted` maps each busy environment to its episode's request. Once Ctrl+C
    or SIGTERM has requested a stop (`screen.run`), or `alive()` is false because Isaac's window was closed, the run
    ends before its next step with a KeyboardInterrupt: every episode is then between two steps, and its saved data
    is complete.
    """
    shared = iter(episodes)
    return pinned([shared] * num_envs, step, alive)


def pinned(queues: list, step, alive=lambda: True):
    """As `run`, but environment i takes its episodes only from queues[i]: in the orchard row each environment holds
    its own unit. An environment with an empty queue idles."""
    waiting, running = [iter(queue) for queue in queues], {}
    while True:
        for env_id, queue in enumerate(waiting):
            if env_id not in running and (start := next(queue, None)) is not None:
                running[env_id] = start(env_id)
        if not running:
            return
        wanted = {}
        for env_id, episode in list(running.items()):
            try:
                wanted[env_id] = next(episode)
            except StopIteration as ended:
                del running[env_id]
                yield ended.value
        if wanted:
            if screen.stop_asked or not alive():
                raise KeyboardInterrupt("asked to stop" if screen.stop_asked else "Isaac's window was closed")
            step(wanted)
