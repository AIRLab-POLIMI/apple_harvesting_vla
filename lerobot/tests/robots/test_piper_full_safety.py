"""Hardware-free tests for the Piper start-up, feedback and homing checks."""

import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("piper_sdk")

from lerobot.robots.piper_full import piper_full_sdk as sdk_mod  # noqa: E402
from lerobot.robots.piper_full.config_piper_full import PiperFullConfig  # noqa: E402
from lerobot.robots.piper_full.piper_full import PiperFull  # noqa: E402


class FakeArm:
    """Minimal C_PiperInterface_V2: perfect tracking unless ``stuck``."""

    def __init__(self, ctrl=0, arm=0, motion=0, silent=False, joints=(0, 0, 0, 0, 0, 0)):
        self.ctrl, self.arm, self.motion, self.silent = ctrl, arm, motion, silent
        self.q = [j * 1000 for j in joints]
        self.stuck = False
        self.enabled = True
        self.sent = []

    def _stamp(self):
        return 0.0 if self.silent else time.time()

    def ConnectPort(self):  # noqa: N802
        pass

    def GetArmStatus(self):  # noqa: N802
        st = SimpleNamespace(ctrl_mode=self.ctrl, arm_status=self.arm, motion_status=self.motion)
        return SimpleNamespace(time_stamp=self._stamp(), arm_status=st)

    def GetArmJointMsgs(self):  # noqa: N802
        js = SimpleNamespace(**{f"joint_{i + 1}": v for i, v in enumerate(self.q)})
        return SimpleNamespace(time_stamp=self._stamp(), joint_state=js)

    def GetArmGripperMsgs(self):  # noqa: N802
        return SimpleNamespace(gripper_state=SimpleNamespace(grippers_angle=0, grippers_effort=0))

    def GetArmEnableStatus(self):  # noqa: N802
        return [self.enabled] * 6

    def GetAllMotorAngleLimitMaxSpd(self):  # noqa: N802
        return None

    def EnableArm(self, *a):  # noqa: N802
        self.sent.append("enable")
        self.enabled = True

    def MotionCtrl_2(self, *a):  # noqa: N802
        self.sent.append("mode")

    def JointCtrl(self, *q):  # noqa: N802
        self.sent.append("joint")
        if not self.stuck:
            self.q = list(q)

    def GripperCtrl(self, *a):  # noqa: N802
        self.sent.append("gripper")


@pytest.fixture
def make_robot(monkeypatch):
    def make(arm, ids=frozenset(), **cfg):
        monkeypatch.setattr(sdk_mod, "C_PiperInterface_V2", lambda channel: arm)
        monkeypatch.setattr(sdk_mod, "can_ids_on_bus", lambda *a, **k: set(ids))
        monkeypatch.setattr(sdk_mod, "_CONNECTED_CHANNELS", set())
        return PiperFull(PiperFullConfig(id="test", **cfg))

    return make


@pytest.mark.parametrize(
    ("arm", "ids", "match"),
    [
        (FakeArm(ctrl=6), (), "leader mode"),
        (FakeArm(ctrl=2), (), "teach mode"),
        (FakeArm(arm=1), (), "emergency stop"),
        (FakeArm(motion=1), (), "last target"),
        (FakeArm(silent=True), (0x3A1, 0x3A5, 0x251), "may be in leader mode"),
        (FakeArm(silent=True), (), "no CAN traffic"),
    ],
)
def test_connect_refuses_without_sending_commands(make_robot, arm, ids, match):
    with pytest.raises(RuntimeError, match=match):
        make_robot(arm, ids).connect()
    assert arm.sent == []


def test_connect_homes_and_reads(make_robot):
    arm = FakeArm(joints=(2, 0, 0, 0, 0, 0))
    robot = make_robot(arm, home_speed_deg_s=40)
    robot.connect()
    assert max(abs(v) for v in arm.q) < 10
    assert "joint_1.pos" in robot.get_observation()


@pytest.mark.parametrize(
    ("attr", "value", "match"), [("silent", True, "feedback"), ("ctrl", 6, "leader mode")]
)
def test_observation_raises_when_arm_stops_responding(make_robot, attr, value, match):
    arm = FakeArm()
    robot = make_robot(arm)
    robot.connect()
    robot.get_observation()
    setattr(arm, attr, value)
    with pytest.raises(RuntimeError, match=match):
        robot.get_observation()


def test_homing_stopped_by_contact_is_not_retried_at_disconnect(make_robot):
    arm = FakeArm()
    robot = make_robot(arm)
    robot.connect()
    arm.q, arm.stuck = [60_000, 0, 0, 0, 0, 0], True
    with pytest.raises(RuntimeError, match="lags"):
        robot.go_home()
    sent = len(arm.sent)
    robot.disconnect()
    assert len(arm.sent) == sent


def test_replay_approach_starts_from_the_current_pose(make_robot):
    from lerobot.scripts.lerobot_replay import _approach

    arm = FakeArm()
    robot = make_robot(arm)
    robot.connect()
    commands = []
    send = arm.JointCtrl
    arm.JointCtrl = lambda *q: (commands.append(q), send(*q))
    obs = robot.get_observation()
    target = {k: obs[k] for k in robot.action_features} | {"joint_1.pos": 10.0}
    _approach(robot, target, speed=10.0)
    first_joint = [abs(q[0]) / 1000 for q in commands]
    assert first_joint[0] < 0.5
    assert first_joint[-1] == pytest.approx(15.0, abs=0.01)  # 10% of 150 degrees
    assert max(abs(b - a) for a, b in zip(first_joint, first_joint[1:], strict=False)) < 1.5


def _action(**overrides):
    return {**{f"joint_{i}.pos": 0.0 for i in range(1, 7)}, "gripper.pos": 10.0, **overrides}


@pytest.mark.parametrize(
    ("use_degrees", "overrides"),
    [
        (False, {"joint_2.pos": float("nan")}),
        (False, {"gripper.pos": float("nan")}),
        (True, {"joint_1.pos": float("inf")}),
    ],
)
def test_non_finite_action_is_not_sent(make_robot, use_degrees, overrides):
    arm = FakeArm()
    robot = make_robot(arm, use_degrees=use_degrees)
    robot.connect()
    sent = len(arm.sent)
    with pytest.raises(ValueError, match="not finite"):
        robot.send_action(_action(**overrides))
    assert arm.sent[sent:] == []


def test_drivers_disabled_during_a_run_are_not_re_enabled(make_robot):
    arm = FakeArm()
    robot = make_robot(arm)
    robot.connect()
    robot.send_action(_action())
    arm.enabled = False
    robot._sdk._last_enable_check_s = 0.0  # let the next command read the driver status
    sent = len(arm.sent)
    with pytest.raises(RuntimeError, match="drivers are disabled"):
        robot.send_action(_action())
    assert arm.sent[sent:] == []


def test_stop_request_stops_the_homing_at_connect(make_robot):
    arm = FakeArm(joints=(60, 0, 0, 0, 0, 0))
    robot = make_robot(arm, home_speed_deg_s=40)
    robot.stop_event = threading.Event()
    threading.Timer(0.3, robot.stop_event.set).start()
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="stop requested"):
        robot.connect()
    assert time.monotonic() - start < 1.0
    assert arm.q[0] / 1000 > 40  # held well before home


def test_stop_request_made_before_the_homing_does_not_stop_it(make_robot):
    arm = FakeArm(joints=(2, 0, 0, 0, 0, 0))
    robot = make_robot(arm, home_speed_deg_s=40)
    robot.stop_event = threading.Event()
    robot.stop_event.set()  # the first Ctrl+C ended the run; the final homing still runs
    robot.connect()
    assert max(abs(v) for v in arm.q) < 10


def test_stopped_homing_is_not_retried_by_a_later_go_home(make_robot):
    arm = FakeArm()
    robot = make_robot(arm)
    robot.connect()
    arm.q, arm.stuck = [60_000, 0, 0, 0, 0, 0], True
    with pytest.raises(RuntimeError, match="lags"):
        robot.go_home()
    sent = len(arm.sent)
    with pytest.raises(RuntimeError, match="stopped earlier"):
        robot.go_home()
    assert arm.sent[sent:] == []


def test_non_finite_ee_action_is_not_sent(monkeypatch):
    pytest.importorskip("pinocchio")
    from lerobot.robots.piper_ee.config_piper_ee import PiperEEConfig
    from lerobot.robots.piper_ee.piper_ee import PiperEE

    arm = FakeArm()
    monkeypatch.setattr(sdk_mod, "C_PiperInterface_V2", lambda channel: arm)
    monkeypatch.setattr(sdk_mod, "_CONNECTED_CHANNELS", set())
    robot = PiperEE(PiperEEConfig(id="test"))
    robot.connect()
    action = {"ee.x": 0.2, "ee.y": 0.0, "ee.z": float("nan"), "ee.roll": 0.0, "ee.pitch": 0.0, "ee.yaw": 0.0}
    sent = len(arm.sent)
    with pytest.raises(ValueError, match="not finite"):
        robot.send_action({**action, "gripper.pos": 10.0})
    assert arm.sent[sent:] == []


def _teardown(robot):
    from lerobot.rollout.configs import DAggerCycleStrategyConfig
    from lerobot.rollout.strategies.dagger_cycle import DAggerCycleStrategy

    hw = SimpleNamespace(robot_wrapper=SimpleNamespace(inner=robot), teleop=None, initial_position=None)
    DAggerCycleStrategy(DAggerCycleStrategyConfig())._teardown_hardware(hw)


def test_run_stopped_by_a_non_finite_action_ends_with_the_slow_homing(make_robot):
    arm = FakeArm()
    robot = make_robot(arm, home_speed_deg_s=40)
    robot.connect()
    arm.q = [5_000, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="not finite"):
        robot.send_action(_action(**{"joint_2.pos": float("nan")}))
    _teardown(robot)
    assert max(abs(v) for v in arm.q) < 1_500
    assert arm.sent.count("enable") == 1  # once, at connect


def test_run_stopped_by_disabled_drivers_does_not_enable_them(make_robot):
    arm = FakeArm()
    robot = make_robot(arm)
    robot.connect()
    arm.enabled = False
    arm.q = [0, 30_000, 0, 0, 0, 0]  # the unpowered arm sagged
    robot._sdk._last_enable_check_s = 0.0
    with pytest.raises(RuntimeError, match="drivers are disabled"):
        robot.send_action(_action())
    _teardown(robot)
    assert arm.sent.count("enable") == 1
    assert not arm.enabled
