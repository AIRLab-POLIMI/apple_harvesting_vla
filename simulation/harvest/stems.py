"""How an apple hangs on its stem, and when the stem breaks. Plain torch, so the rule can be tested without Isaac.

The stem is a D6 joint between the world and the apple, with a spring on every axis. It breaks when its attachment
point (the socket) drops more than 6 mm along world z below its position after settling: the drop times
`test_stiffness` is compared with `break_force`. Pulling the apple down breaks the stem, and so does rotating the
apple until the socket dips that far; lifting it, pushing it sideways or twisting it about the stem does not. This
module also defines when an apple counts as in the basket: the tested point of the apple (`Slots.counted`) and the
basket cavity.
"""
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch

SAG_STEPS = 30                              # control steps a staged apple sags onto its stem before the rule starts
SOCKET_M = (-0.0098134, 0.0103362, 0.1023365)  # socket prim of apple0.usda in the apple frame, at scale 1
APPLE_CM = 0.01             # apple0.usda is in centimetres: a body-frame unit is this times the scale, in metres
# Basket cavity: the bounding box of the meshes of this prim in the robot USD (under piper_camera), inset by
# BASKET_INSET_M (`harvest.env.mdp.in_basket`); also used by the CPU row planner (`harvest.row.clearance`)
BASKET_PRIM = "scouAIRLab/scout_v2/base_link/my_adds/BUCKET"
BASKET_INSET_M = ((0.008, 0.008, 0.0), (0.008, 0.008, 0.020))     # walls, floor; rim


@dataclass(frozen=True)
class Stem:
    along_stiffness: float          # N/m, spring along the stem (world z when the apple hangs upright)
    along_damping: float            # N·s/m
    along_travel_m: float           # spring travel limit in either direction
    side_stiffness: float           # the same, across the stem
    side_damping: float
    side_travel_m: float
    # Rotational springs hold the apple in its staged orientation. USD gives them per degree: 1 N·m/deg is 57 N·m/rad.
    turn_stiffness: float = 1.0     # N·m/deg
    turn_damping: float = 0.5       # N·m·s/deg
    turn_limit_deg: float = 90.0
    test_stiffness: float = 5000.0  # N/m: factor the break rule applies to the socket drop; not a joint spring
    break_force: float = 30.0       # N: 30 N at 5000 N/m is a 6 mm drop
    socket_up_m: float = 0.005      # the stem holds the apple this far above its socket prim, at any scale


STEMS = {   # collection and evaluation stems: a pull of about 30 N and about 6 N breaks them
    "collection": Stem(along_stiffness=5000.0, along_damping=100.0, along_travel_m=0.010,
                       side_stiffness=5000.0, side_damping=100.0, side_travel_m=0.010),
    "eval": Stem(along_stiffness=1000.0, along_damping=20.0, along_travel_m=0.025,
                 side_stiffness=250.0, side_damping=7.0, side_travel_m=0.035),
}
STEMS["orchard"] = replace(STEMS["eval"], socket_up_m=0.004)    # orchard stems hold the apple 1 mm lower


def rotate(quat: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors v (..., 3) by unit quaternions (..., 4) in wxyz order."""
    w, xyz = quat[..., :1], quat[..., 1:]
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def socket(scale: torch.Tensor, up_m: float) -> torch.Tensor:
    """Attachment point (..., 3) in metres, in the apple frame, of a stem `up_m` above the socket prim, for apples of
    this scale (...)."""
    up = torch.tensor([0.0, 0.0, up_m], dtype=scale.dtype, device=scale.device)
    return scale[..., None] * torch.tensor(SOCKET_M, dtype=scale.dtype, device=scale.device) + up


def socket_world(pos: torch.Tensor, quat: torch.Tensor, scale: torch.Tensor, up_m: float) -> torch.Tensor:
    """The socket (..., 3) of apples whose root (the lower pole) is at pos (..., 3) with orientation quat (..., 4)."""
    return pos + rotate(quat, socket(scale, up_m))


class Slots(NamedTuple):
    """Apple data needed by the stems and the basket check, for every slot of every environment."""
    scale: torch.Tensor     # (N, K) apple scale: the socket is `socket(scale, up_m)` on both hedge and row
    unit_m: torch.Tensor    # (N, K) metres per unit of the body frame, in which joint positions on the body are given
    counted: torch.Tensor   # (N, K, 3) m: point of the apple, in its own frame, that must be inside the basket


def hedge_slots(scale: torch.Tensor) -> Slots:
    """Hedge apples: apple0.usda, scaled on the prim above its body; the body is modelled in centimetres and counts in
    the basket by its root (the lower pole)."""
    return Slots(scale, APPLE_CM * scale, torch.zeros(*scale.shape, 3, dtype=scale.dtype, device=scale.device))


def row_slots(scale: torch.Tensor, centre: torch.Tensor) -> Slots:
    """Row apples (`harvest.row.unit`): the body frame is in metres, the scale applies only to its meshes, and the
    apple counts in the basket by its body centre (the origin lies under the body, so for an apple resting on the
    basket floor it is below the cavity)."""
    return Slots(scale, torch.ones_like(scale), centre)


def pull(socket_w: torch.Tensor, anchor_w: torch.Tensor, armed: torch.Tensor, stem: Stem) -> torch.Tensor:
    """Force (...) in N computed by the break rule for stems whose socket is at socket_w (..., 3) and hung at
    anchor_w; zero where the stem is not armed. The stem breaks where it exceeds `stem.break_force`."""
    drop = (anchor_w[..., 2] - socket_w[..., 2]).clamp(min=0)
    return torch.where(armed, stem.test_stiffness * drop, torch.zeros_like(drop))
