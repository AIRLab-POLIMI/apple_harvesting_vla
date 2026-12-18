"""Apple visibility in a camera image: the bounding box of each apple, its prominence, and the dominant apple.

Everything comes from the simulator's segmentation image, which gives the apple at each pixel. The wrist camera
decides the collector's target: the arm first goes for an apple visible in the wrist image, and switches target when
another apple becomes dominant in the image, so a policy can infer the target from the image.
"""
from dataclasses import dataclass

import torch

HALF_DIAGONAL = 0.707       # of a unit image: the largest distance of a box centre from the image centre


@dataclass(frozen=True)
class Wrist:
    min_pixels: int = 30        # an apple with fewer pixels than this is not seen
    min_score: float = 0.003    # nor is one with a prominence below this
    margin: float = 1.1         # another apple replaces the target when its prominence is this many times higher,
    stable_frames: int = 2      # for this many consecutive frames
    max_switches: int = 4       # target switches allowed per pick


def boxes(apple_at: torch.Tensor, slots: int, wrist: Wrist = Wrist()) -> torch.Tensor:
    """Bounding box of each apple in each image: (N, K, 5) rows of [seen, x0, y0, x1, y1], coordinates from 0 to 1.

    `apple_at` (N, H, W) holds the apple slot at each pixel, from 1 to K for the K `slots`, and 0 where there is none.
    An apple with fewer than `wrist.min_pixels` pixels gets a row of zeros.
    """
    n, height, width = apple_at.shape
    mask = apple_at[:, None] == torch.arange(1, slots + 1, device=apple_at.device)[None, :, None, None]   # (N, K, H, W)
    seen = mask.sum(dim=(-1, -2)) >= wrist.min_pixels                                                    # (N, K)
    rows, columns = mask.any(dim=-1).int(), mask.any(dim=-2).int()                                        # (N, K, H), (N, K, W)
    first = lambda line: line.argmax(dim=-1)                    # first pixel of the apple along an axis,
    last = lambda line: line.shape[-1] - 1 - line.flip(-1).argmax(dim=-1)       # and the last
    box = torch.stack([seen, first(columns) / width, first(rows) / height, last(columns) / width, last(rows) / height],
                      dim=-1).float()
    return box * seen[..., None]


def prominence(box: torch.Tensor) -> torch.Tensor:
    """Prominence of each apple (..., K): box area, weighted 1 at the image centre down to 0.5 at the corners."""
    seen, x0, y0, x1, y1 = box.unbind(-1)
    off_centre = torch.hypot((x0 + x1) / 2 - 0.5, (y0 + y1) / 2 - 0.5) / HALF_DIAGONAL
    return seen * (x1 - x0).clamp(min=0) * (y1 - y0).clamp(min=0) * (1 - off_centre.clamp(max=1) / 2)


def dominant(scores: torch.Tensor, pickable: torch.Tensor, wrist: Wrist = Wrist()) -> int | None:
    """Slot of the most prominent apple among `pickable` (K,), given the prominence `scores` (K,); None if no apple
    reaches `wrist.min_score`."""
    best = int(torch.where(pickable, scores, -1.0).argmax())
    return best if pickable[best] and scores[best] >= wrist.min_score else None


def rival(scores: torch.Tensor, target: int, pickable: torch.Tensor, wrist: Wrist = Wrist()) -> int | None:
    """Apple slot that should replace the target, judged from one image, or None.

    `scores` (K,) is the prominence of every apple, `pickable` (K,) marks those still on the tree. The result is the
    dominant apple, if it is not the target and beats it by the margin; a target that is not visible loses to any
    visible apple.
    """
    best = dominant(scores, pickable, wrist)
    if best is None or best == target:
        return None
    if scores[target] >= wrist.min_score and scores[best] < wrist.margin * scores[target]:
        return None
    return best
