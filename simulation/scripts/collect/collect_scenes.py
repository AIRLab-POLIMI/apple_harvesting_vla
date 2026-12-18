"""The scenes the collector runs on (--scene), declared as data.

Each SceneSpec names the Isaac task and the few things that differ between scenes: the
layout module that samples the apples, the basket's release offset, and which layout options
the scene reads. A scene may also name its runtime and the planner's obstacles and robot
configuration; the two hedges use the defaults. Isaac-free, so the command line imports it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import os
from pathlib import Path

from piper_harvest_lab.task_presets import TASK_PRESETS

ENV_PACKAGE = "piper_harvest_lab.tasks.manager_based.apple_picking"
REPO = Path(__file__).resolve().parents[2]


@dataclasses.dataclass(frozen=True)
class SceneSpec:
    """One hedge scene.

    task: key of piper_harvest_lab.task_presets.TASK_PRESETS, the Gym environment.
    layout_module: module of ENV_PACKAGE whose SPECIAL_CONFIG_PROB attribute
        (special_config_prob_attr) is the share of special layouts.
    basket_forward_offset_m: release point shift along world +X from the basket centre.
    branches: the Gym task has the hedge_v2 branch slots, switched by --tune hedge_branch
        (V2_HEDGE_BRANCH); without own_obstacles a branch hangs above each apple where there is
        room and is published to the planner as an obstacle.
    patch_bank: the backdrop reads --tune plane_patch_bank.
    apple_count_weights: the layout reads --num_apples_weights.
    renderer_profile: --tune v1_renderer_config applies its renderer profile.
    runtime: "module:Class" (under scripts/collect) of the scene's SceneRuntime, built with the
        run's CollectorLaunch; None = scene_runtime.SceneRuntime, which changes nothing.
    own_obstacles: the scene has obstacles of its own for the planner (its runtime gives them in
        SceneServices.planner_obstacles), published always and in place of the branches;
        --tune hedge_branch is then inert.
    planner_config: the cuRobo robot configuration (YAML) the planner loads, relative to the
        repository; None = the planner's default (curobo_server.DEFAULT_CFG, or
        $CUROBO_PIPER_CFG). The server copies it into cuRobo's robot-config tree under its
        basename: a file of the scene's own keeps its runs apart from the hedge's.
    """

    name: str
    task: str
    layout_module: str
    special_config_prob_attr: str
    basket_forward_offset_m: float
    branches: bool
    patch_bank: bool
    apple_count_weights: bool
    renderer_profile: bool
    runtime: str | None = None
    own_obstacles: bool = False
    planner_config: str | None = None

    @property
    def gym_id(self) -> str:
        return TASK_PRESETS[self.task]["gym_id"]

    def inert_options(self) -> tuple[str, ...]:
        """Layout options this scene does not read."""
        return tuple(name for name, read in (("num_apples_weights", self.apple_count_weights),
                                             ("plane_patch_bank", self.patch_bank),
                                             ("hedge_branch", self.branches and not self.own_obstacles))
                     if not read)

    def planner_config_path(self) -> str | None:
        """The planner's robot configuration in this checkout, or None: the planner's default."""
        return None if self.planner_config is None else str(REPO / self.planner_config)


SCENES = {
    "hedge_v1": SceneSpec(
        name="hedge_v1", task="hedge_v1",
        layout_module="apple_picking_v1_env_cfg", special_config_prob_attr="V1_SPECIAL_CONFIG_PROB",
        basket_forward_offset_m=0.0, branches=False, patch_bank=False, apple_count_weights=False,
        renderer_profile=True),
    "hedge_v2": SceneSpec(
        name="hedge_v2", task="hedge_v2",
        layout_module="apple_picking_v2_env_cfg", special_config_prob_attr="V2_SPECIAL_CONFIG_PROB",
        basket_forward_offset_m=0.02, branches=True, patch_bank=True, apple_count_weights=True,
        renderer_profile=False),
}
DEFAULT_SCENE = "hedge_v1"


def spec(name: str) -> SceneSpec:
    if name not in SCENES:
        raise ValueError(f"unknown scene: {name!r}; choose one of {sorted(SCENES)}")
    return SCENES[name]


def check_planner_config(scene: SceneSpec, given: str | None) -> None:
    """Raise ValueError when the planner configuration the scene declares is missing, or when an
    explicit CUROBO_PIPER_CFG (given, a path from the current directory) is no file with the same
    sha256. Unset or empty, or on a scene that declares none, it stands; the planner of a scene
    that declares one loads the scene's file in any case."""
    declared = scene.planner_config_path()
    if declared is None:
        return
    if not os.path.isfile(declared):
        raise ValueError(f"the planner configuration of --scene {scene.name} is missing: {declared}")
    if given and not (os.path.isfile(given) and _sha256(given) == _sha256(declared)):
        raise ValueError(f"CUROBO_PIPER_CFG={given} is not the planner configuration of --scene "
                         f"{scene.name} ({scene.planner_config}, compared by sha256): unset it, "
                         "the scene gives it to the planner")


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_runtime(scene: SceneSpec, config):
    """The scene's SceneRuntime for one run (config: the CollectorLaunch)."""
    if scene.runtime is None:
        from scene_runtime import SceneRuntime
        return SceneRuntime()
    module, _, name = scene.runtime.partition(":")
    return getattr(importlib.import_module(module), name)(config)

