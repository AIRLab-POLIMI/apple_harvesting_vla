"""The DAgger cycle returns home through the robot's own homing when it has one."""

from types import SimpleNamespace

import pytest

from lerobot.rollout.configs import DAggerCycleStrategyConfig
from lerobot.rollout.strategies.dagger_cycle import DAggerCycleStrategy


class _Robot:
    def __init__(self, fail=False):
        self.fail = fail
        self.homed = 0
        self.sent = []

    def go_home(self):
        self.homed += 1
        if self.fail:
            raise RuntimeError("Piper homing: a joint lags 20.0 deg behind the command")


def _ctx(robot):
    wrapper = SimpleNamespace(
        inner=robot,
        get_observation=lambda: {"joint_1.pos": 50.0},
        send_action=robot.sent.append,
    )
    return SimpleNamespace(
        hardware=SimpleNamespace(robot_wrapper=wrapper, initial_position={"joint_1.pos": 0.0}),
        runtime=SimpleNamespace(cfg=SimpleNamespace(play_sounds=False)),
    )


def test_return_home_uses_the_robot_homing():
    robot = _Robot()
    DAggerCycleStrategy(DAggerCycleStrategyConfig())._return_home(_ctx(robot))
    assert robot.homed == 1
    assert robot.sent == []


def test_stopped_return_home_ends_the_session():
    robot = _Robot(fail=True)
    with pytest.raises(RuntimeError, match="lags"):
        DAggerCycleStrategy(DAggerCycleStrategyConfig())._return_home(_ctx(robot))
    assert robot.sent == []
