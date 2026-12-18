"""What a scene gives the episode besides its Isaac environment.

A SceneServices is built once per process, after the environment exists, and handed to
run_episode in CollectorRig.scene; the module helpers that need it receive it as an argument.
Every field defaults to the hedge behaviour: with SceneServices() the episode runs exactly the
plain collector. Isaac-free, so it imports without Isaac.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Sequence


@dataclasses.dataclass(frozen=True)
class GraspCandidates:
    """Grasp candidates prepared for the scene, probed in order while planning a pick.

    families(env, name): candidate rows (azimuth, elevation, roll[, depth]), preferred first;
        an empty sequence means the fruit has none.
    centre(env, name): the fruit's body centre in world coordinates, the point the candidates aim at.
    tug_rung(env, name, candidate): (depth m, pitch deg) of the tug checked for that candidate, or None.
    rotation_offer(env, name, candidate): the twist offered for that candidate with
        --tune detach_mode=rotation (see grasp_families.draw_rotation), or None.
    rotation_sizes: (deciles_deg, (min_deg, max_deg)) the twist size is drawn from; None keeps
        grasp_families' own distribution.
    """

    families: Callable[[Any, str], Sequence[tuple]]
    centre: Callable[[Any, str], Any]
    tug_rung: Callable[[Any, str, tuple], tuple | None] | None = None
    rotation_offer: Callable[[Any, str, tuple], tuple | None] | None = None
    rotation_sizes: tuple | None = None


@dataclasses.dataclass(frozen=True)
class SceneServices:
    """Scene-provided inputs of the episode; the defaults are the hedge's.

    pickable: the fruit that may become a target; None = every fruit. The others still count
        for safety, ordering geometry and the audit.
    fruit_centre(env, name): world body centre of a fruit; None = the fruit root plus its
        pivot-to-centre height, read from physics.
    grasp: prepared grasp candidates; None = the profile's own grasp planning.
    line_validator: checks a planned joint path against the planner world, callable
        (path, tag) -> reason or None, optionally with minimum(q) -> (gap, obstacle),
        margin and step_rad; None = no check beyond cuRobo's.
    basket_forward_offset_m: the release point's shift along world +X; None = the one the scene
        declares (collect_scenes).
    order(env, items): re-ranks the pick order computed by the collector, a list of
        (name, root_robot, radius); None = that order as is.
    retarget_veto: when set, every wrist retarget away from the planned target is refused and
        logged with this label.
    segmentation_index: drop-in replacement of collector_vision.segmentation_ids_for_substrings
        for the apple boxes; with readonly_query_scope() it caches one metadata object per call.
    fruit_scale(name): spawn scale of a fruit, or None to read it from the prim.
    ego_camera: the wrist camera the optics judge the framing with (ego_optics.EgoCamera);
        None = the robot asset's camera_ego.
    planner_obstacles: the scene's own boxes for the planner world, rows {name, pos (world m),
        dims (m), enabled}, published always, in place of the hedge_v2 branches; None = the
        branch slots of the environment, while they are on (collect_scenes branches and
        --tune hedge_branch).
    """

    pickable: frozenset | None = None
    fruit_centre: Callable[[Any, str], Any] | None = None
    grasp: GraspCandidates | None = None
    line_validator: Any = None
    basket_forward_offset_m: float | None = None
    order: Callable[[Any, list], list] | None = None
    retarget_veto: str | None = None
    segmentation_index: Any = None
    fruit_scale: Callable[[str], float | None] | None = None
    ego_camera: Any = None
    planner_obstacles: tuple | None = None
