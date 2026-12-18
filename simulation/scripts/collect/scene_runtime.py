"""What a scene does around a collector run, beyond the data of its SceneSpec.

collector_runtime.run asks the run's SceneRuntime, in this order: the environment cfg once it
is parsed, how to make the Gym environment, the class of the dataset recorder, the planner
client class and its environment, the SceneServices once the environment exists, and how to
run each episode. The base class is the hedge's: every hook leaves the collector as it is.
Isaac-free.
"""
from __future__ import annotations

from scene_services import SceneServices


class UnitStopped(RuntimeError):
    """A check of the scene stopped the run before its episode, with nothing left half-built:
    a collector session goes on with the next unit."""


class SceneRuntime:
    """The scene's hooks into collector_runtime.run; the defaults change nothing."""

    def configure_env(self, env_cfg, episode):
        """The environment cfg the run builds the scene from (episode: collector_episode)."""
        return env_cfg

    def make_env(self, make, task_id, env_cfg):
        """Create the Gym environment with make (gym.make)."""
        return make(task_id, cfg=env_cfg)

    def recorder_class(self, recorder):
        """The dataset recorder class to instantiate in place of recorder."""
        return recorder

    def planner_class(self, client):
        """The planner client class to instantiate in place of client."""
        return client

    def planner_environment(self) -> dict:
        """Environment variables the planner server reads at its start."""
        return {}

    def planner_obstacle_count(self):
        """The scene's own planner boxes, when known before the environment exists (a collector
        session then starts the planner server early); None: known only from the services."""
        return None

    def services(self, env, episode) -> SceneServices:
        """What the scene gives every episode, once the environment exists."""
        return SceneServices()

    def run_episode(self, body, rig, ep, saved, total):
        """Run one attempt; body is collector_episode.run_episode."""
        return body(rig, ep, saved, total)
