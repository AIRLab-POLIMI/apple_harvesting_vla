"""Environment view read by the scripted expert (see `harvest.collect.expert`), and conversion of expert steps to
joint targets: used by the collection (`scripts/collect.py`) and by expert-driven evaluations (`scripts/eval.py`).

A view reads a simulation `sim` with: env, robot, apples (the scene's RigidObjectCollection), stager, obs (the last
observation), scores (N, K) (prominence of each apple slot in each wrist image, `vision.prominence`) and delivered
(N, K) (apples that entered the basket since the episode started).
"""
import numpy as np
import torch

from harvest import joints, policy_io, scenes
from harvest.collect import expert
from harvest.env import mdp
from harvest.row import scenes as rows


def command(step: expert.Step, device) -> torch.Tensor:
    """Eight joint targets of an expert step: the arm joints, and each finger at the commanded opening fraction."""
    finger = step.gripper / 100 * joints.GRIPPER_OPEN_M
    return torch.cat([step.arm.to(device), torch.tensor([finger, -finger], device=device)])


def arm_frame(sim, env_id: int) -> tuple[torch.Tensor, np.ndarray]:
    """Arm root position in the world (3,), and the centre of the top of the basket cavity (3,) relative to it."""
    base = sim.robot.data.root_link_pos_w[env_id].cpu()
    to_basket, low, high = mdp.basket(f"{sim.env.scene.env_prim_paths[env_id]}/{mdp.BASKET}")
    top = torch.tensor([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[2]])       # in the basket frame
    return base, ((top - to_basket[3, :3]) @ to_basket[:3, :3].inverse() - base).numpy()


class View:
    """Expert view of one hedge environment, in the arm base frame."""

    def __init__(self, sim, env_id: int, scene: scenes.Scene):
        self.c, self.env_id, self.scene = sim, env_id, scene
        self.radius = {name: scenes.APPLE_RADIUS_M * apple.scale
                       for name, apple in zip(scene.apples, scene.setup.apples)}
        self.base, self.basket_top = arm_frame(sim, env_id)
        self.targets, self.idle_s = set(scene.targets), scene.spec["idle_s"]
        self.label, self.columns = scene.spec["layout"], {"layout": scene.spec["layout"], "apples": len(scene.apples)}
        if "target" in scene.spec:      # a mixed-fruit scene (`mixed`): the requested variety and its target count
            self.columns |= {"target": scene.spec["target"], "targets": len(scene.targets)}

    def slot(self, name: str) -> int:
        return scenes.SLOT_NAMES.index(name)

    def names(self, mask: torch.Tensor) -> set[str]:
        """Apples of the scene whose slot is true in `mask` (5,)."""
        return {scenes.SLOT_NAMES[slot] for slot in mask.nonzero().flatten().tolist()} & set(self.scene.apples)

    def joints(self) -> torch.Tensor:
        return self.c.obs["joints"][self.env_id, :6].cpu()

    def tree(self) -> dict:
        roots = (self.c.apples.data.object_link_pos_w[self.env_id].cpu() - self.base).numpy()       # (5, 3)
        return {name: (roots[scenes.SLOT_NAMES.index(name)], self.radius[name])
                for name in self.scene.apples if name not in self.detached()}

    def detached(self) -> set[str]:
        return self.names(self.c.obs["apples"]["detached"][self.env_id])

    def in_basket(self) -> set[str]:
        return self.names(self.c.delivered[self.env_id])

    def tau(self) -> float:
        return policy_io.gripper_tau(self.c.obs["apples"]["finger_force"][self.env_id]).item()

    def held(self, tip: np.ndarray, within_m: float) -> bool:
        """Whether a detached apple not in the basket has its body within `within_m` of the fingertips `tip` (3,), in
        the arm base frame: an apple in the hand, not one that fell elsewhere."""
        bodies = self.bodies()
        return any(np.linalg.norm(bodies[self.slot(name)] - tip) <= within_m
                   for name in self.detached() - self.in_basket())

    def bodies(self) -> np.ndarray:
        """(K, 3) position of each slot's apple in the arm base frame: on the hedge, its root (the origin of its
        frame), as used by the basket check (`mdp.in_basket`)."""
        return (self.c.apples.data.object_link_pos_w[self.env_id].cpu() - self.base).numpy()

    def wrist(self) -> dict[str, float]:
        return dict(zip(scenes.SLOT_NAMES, self.c.scores[self.env_id].tolist()))

    def plan(self, name: str) -> None:
        return None         # no obstacles on the hedge: the expert plans its own path

    def drop(self, name: str):
        """Break the apple's stem (the clumsy expert's drop)."""
        mdp.stems_of(self.c.env).drop(self.env_id, self.slot(name))


class RowView(View):
    """Expert view of one row environment: the hanging apples of its unit, with roots computed from their current
    poses as `grasp` expects them (`rows.roots`), and the plan of each."""

    def __init__(self, sim, env_id: int, scene: rows.Scene):
        self.c, self.env_id, self.scene = sim, env_id, scene
        self.unit = sim.stager.units[env_id]
        self.slots = [apple.name for apple in self.unit.apples]         # apple name of each slot of the unit
        self.hanging = set(scene.apples)
        table = rows.table([self.unit])
        self.centre, self.radius = table.centre[0, :len(self.slots)], table.radius[0, :len(self.slots)]
        self.base, self.basket_top = arm_frame(sim, env_id)
        self.targets, self.idle_s = set(scene.targets), scene.idle_s
        self.label = self.unit.name
        self.columns = {"unit": self.unit.name, "apples": len(scene.targets), "sky": scene.world.sky}

    def slot(self, name: str) -> int:
        return self.slots.index(name)

    def names(self, mask: torch.Tensor) -> set[str]:
        """Hanging apples whose slot is true in `mask` (K,)."""
        return {self.slots[k] for k in mask.nonzero().flatten().tolist() if k < len(self.slots)} & self.hanging

    def tree(self) -> dict:
        data, k = self.c.apples.data, len(self.slots)
        frame = data.object_link_pos_w[self.env_id, :k].cpu(), data.object_link_quat_w[self.env_id, :k].cpu()
        roots = (rows.roots(*frame, self.centre, self.radius) - self.base).numpy()             # (k, 3)
        gone = self.detached()
        return {name: (roots[i], float(self.radius[i])) for i, name in enumerate(self.slots)
                if name in self.hanging and name not in gone}

    def bodies(self) -> np.ndarray:
        """(k, 3) centre of each slot's apple in the arm base frame, as used by the basket check: the frame origin of
        a Fuji apple is below its body and off to one side."""
        data, k = self.c.apples.data, len(self.slots)
        frame = data.object_link_pos_w[self.env_id, :k].cpu(), data.object_link_quat_w[self.env_id, :k].cpu()
        return (rows.centres(*frame, self.centre) - self.base).numpy()

    def wrist(self) -> dict[str, float]:
        scores = self.c.scores[self.env_id].tolist()
        return {name: scores[i] for i, name in enumerate(self.slots) if name in self.hanging}

    def plan(self, name: str) -> rows.Plan | None:
        return self.unit.apples[self.slot(name)].plan
