"""Pick-order planner based on a constraint DAG and visibility score.

The module uses only NumPy and the standard library. The collector calls it
through ``plan_pick_order`` when ``dag_pick_order`` is enabled.

Frame convention (matches the collector): robot at the origin, positions in the
robot frame, +x forward, z up. R = hypot(x, y) is the radial depth from the base
(top-down distance, ignoring height); theta = atan2(y, x) is the azimuth.

--------------------------------------------------------------------------
Selection model
--------------------------------------------------------------------------
Two hard constraints determine which apples are safe to pick; a score ranks
only the currently valid candidates:

  1. APPROACH-BLOCKING -- never reach past/through a radially-nearer apple.
  2. TUG-STACK          -- pick a vertically-stacked pair bottom-up, but only
                            if the pair is actually vertically dominant
                            (dz > dxy), not just "one happens to be lower."

Pairs that fail the tug-alignment gate have no tug edge; their order follows
the approach constraint and the front/visibility score.

Touching cluster-mates at nearly the same depth
do not approach-block each other, provided the nearer one's body clears the
reach ray (only the safety margins overlap). Grasping beside a touching
neighbour is exactly what the collector's gap-thread/guard machinery handles:
entering a tight cluster laterally rather than through its middle member.
The edge is kept when the front apple's body sits on the ray
(perp <= its radius) or the depth gap is a real reach-past (> cluster_mate_depth_m).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

import collision_geom


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass(eq=False)
class Apple:
    """One apple, robot frame. `eq=False` keeps identity-based equality/hash so
    Apple instances can sit in a `deferred` set/frozenset (a numpy `pos` field
    would break the auto-generated dataclass `__eq__`, which compares field
    tuples with `==` -- numpy array `==` returns an array, not a bool)."""

    name: str
    pos: np.ndarray                    # (3,) robot frame, metres
    radius: float                      # metres
    ego_vis: float | None = None       # 0..1 visible fraction in wrist cam (None = unknown)
    prominence: float | None = None    # front-cam bbox area*centrality (None = geometric proxy)

    def __post_init__(self) -> None:
        self.pos = np.asarray(self.pos, dtype=np.float64)


@dataclass
class PickDecision:
    name: str
    reasons: list[str] = field(default_factory=list)   # e.g. ["tug_stack_above_of:apple_1", ...]
    flags: set[str] = field(default_factory=set)        # e.g. {"top_down_fallback"}


# Set by the collector from --tune order_front_metric; None means "use the cfg field".
# A module-level override avoids threading a cfg through every call site, and the
# dataclass default cannot be mutated after class creation (__init__ bakes it in).
_FRONT_METRIC_OVERRIDE = None
_MATE_THREAD_OVERRIDE = None   # set by the collector from --tune order_mate_thread_check
_TUG_SWEEP_OVERRIDE = None     # set by the collector from --tune order_tug_sweep_check
_RADIAL_TOL_OVERRIDE = None    # set by the collector from --tune order_radial_tol_m; None = use cfg


@dataclass(frozen=True)
class PickOrderConfig:
    """All thresholds in metres (angles in radians internally). Every field is
    overridable via `plan_pick_order(..., cfg=PickOrderConfig(...))`.

    ``depth_eps`` and ``approach_vertical_guard`` prevent false blocking edges
    and unsatisfiable cycles in collector coordinates."""

    # Share the corridor margin as the minimum meaningful depth separation;
    # smaller values are inside apple-position sensing noise.
    depth_eps: float = 0.02
    corridor_margin: float = 0.02
    z_eps: float = 0.015
    below_r: float = 0.07
    tug_reach: float = 0.12       # Apples farther below are outside the pull path.
    tug_dominance: float = 1.0    # TUG edge needs dz > tug_dominance*dxy (vertically aligned,
                                   # not side-by-side). The front metric (front_metric)
                                   # selects which aligned member goes first.
    lower_behind_m: float = 0.012  # Not read by any rule here; accepted for callers that set it.
    tug_sweep_check: bool = False  # Ask the two oracles before reversing a stack pair.
                                   # The upper-first edge is justified by one claim --
                                   # that reaching the lower one means passing the
                                   # gripper through the upper one -- and that claim is
                                   # never tested; the rule reads depth and stops there.
                                   # It can be false: the open fingers may thread past the
                                   # upper apple, while pulling the upper down rakes the
                                   # lower. With the check on, the reversal stands only
                                   # when the lower really cannot be threaded to and the
                                   # upper's own descent is clear.
    front_metric: str = "radial"   # Which member of a vertical stack counts as "in front":
                                   # "radial" = horizontal distance from the robot base, i.e.
                                   # along the direction the arm actually travels; "camera" =
                                   # distance to home_cam. Radial is the default because the
                                   # gripper reaches along the radius, so a deeper apple is
                                   # reached through a shallower one regardless of which sits
                                   # higher.
    home_cam: tuple = (0.195, 0.018, 0.207)   # home ego viewpoint (wrist cam at the fixed
                                   # home pose). With front_metric "camera" the stack rule
                                   # compares each pair member's distance to this point:
                                   # when one apple occludes another, the one that reads as
                                   # in front from this viewpoint is picked first: not just
                                   # how far above/below the pair is, but also how far back
                                   # each member sits. Deterministic: the home pose is fixed.
    cam_front_margin_m: float = 0.02   # upper-first only when the upper is clearly nearer
                                   # than the lower, by the front metric, by more than this.
    vis_min: float = 0.5
    band_m: float = 0.07          # used only by _score_components' band diagnostic; the
                                   # score uses no quantized bands (see depth_tol).
    mate_thread_check: bool = False     # Gate the cluster-mate approach relax on a real
                                   # thread. The relax drops the edge when perp > rad[j],
                                   # which only says an infinitesimal centre ray misses the
                                   # mate's body -- a zero-width gripper. With this on, the
                                   # open two-finger solid is asked instead, rolled and
                                   # shifted the way the collector rescues a blocked
                                   # corridor; if even that cannot thread past the mate, the
                                   # relax is unjustified and the edge stands.
    radial_tol_m: float | None = None   # Radial frontier. None = the score alone
                                   # chooses among DAG-eligible candidates). A number keeps only
                                   # the candidates within this many metres of the shallowest
                                   # eligible one and lets the existing score choose inside that
                                   # shell; 0.0 is strict shallowest-first. A shell anchored to
                                   # the current shallowest candidate, not a fixed grid: quantized
                                   # bands (see band_m) flip pairs on which side of an arbitrary
                                   # boundary they land, a relative frontier never does.
                                   #
                                   # Applies from the second pick onward only. Applied to the
                                   # opening it reproduces the score-level depth term depth_tol
                                   # describes below, and it overrides the hand-annotated opening
                                   # at every tolerance when the depth gap is large, so "only
                                   # separates genuinely different depths" does not rescue it.
    depth_tol: float = 0.05       # not read by the score: the score contains no depth term.
                                   # A score-level front-first rule makes the radially-nearer back
                                   # trio win over the natural centre-low opening apple; "front
                                   # first" is an occlusion statement, i.e. the approach-blocking
                                   # constraint.
    home_gaze: tuple = (0.55, 0.0, 0.25)   # where the wrist naturally "looks" from the home
                                   # pose: the first pick prefers apples near this point (a
                                   # deterministic ego-faithful opening that follows what the
                                   # ego camera sees, without the rendering-nondeterministic
                                   # live vis flags).
    isolation_m: float = 0.18     # anti-isolation: an apple farther than this from every
                                   # other apple gets a sweep penalty so the opening never
                                   # jumps to a stranded outlier first.
    isolation_penalty: float = 0.15
    approach_vertical_guard: bool = True   # see the vertical-pair guard note in
                                   # blocking_edges below.
    cluster_mate_gap_m: float = 0.025   # touching cluster-mates = skin gap below this
                                   # (3D dist < r_i + r_j + gap). Used by both the
                                   # approach-relax (see the module docstring above) and the
                                   # opening middleness penalty below.
    cluster_mate_depth_m: float = 0.045  # approach-relax cap: a touching mate more than
                                   # this much radially deeper is a genuine reach-past
                                   # (keep the edge); within it, it's "beside".
    middle_is_hard: bool = True   # Treat middleness as an exclusion rather than a penalty:
                                   # never reach between two touching apples while a
                                   # free-sided candidate is available. False makes it a
                                   # soft penalty instead, which the home-gaze distance
                                   # outweighs on touching lines.
    middle_penalty: float = 0.05  # Opening only (enter a cluster laterally, never from the
                                   # middle): sweep penalty for a candidate with touching
                                   # mates on both lateral sides.


DEFAULT_CFG = PickOrderConfig()


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #

def _radial(pos: np.ndarray) -> float:
    """R = hypot(x, y): top-down radial depth from the robot base."""
    return float(np.hypot(pos[0], pos[1]))


def _theta(pos: np.ndarray) -> float:
    return float(np.arctan2(pos[1], pos[0]))


def _score_components(a: Apple, cfg: PickOrderConfig) -> tuple[bool, float, int, float]:
    """(ego_visible, prominence, depth_band, straight-line distance)."""
    R = _radial(a.pos)
    ego_visible = True if a.ego_vis is None else (float(a.ego_vis) >= cfg.vis_min)
    if a.prominence is not None:
        prom = float(a.prominence)
    else:
        # Apparent-size proxy: bigger and/or nearer apples look bigger to a
        # camera. Visually decodable (unlike a privileged hardocc/cluster flag).
        prom = (a.radius ** 2) / max(R, 1e-6) ** 2
    band = round(R / cfg.band_m)
    dist = float(np.linalg.norm(a.pos))
    return ego_visible, prom, band, dist


def nearest_skin_gap(a: Apple, live: Sequence[Apple]) -> float:
    """Signed distance to the closest remaining skin; infinity for a lone fruit."""
    return min((float(np.linalg.norm(a.pos - b.pos)) - a.radius - b.radius
                for b in live if b.name != a.name), default=float("inf"))


def finger_clearance_deficit(a: Apple, live: Sequence[Apple]) -> float:
    """Extra separation needed to fit the open fingers beside the target (metres).

    Uses the measured aperture, not a score weight or a scene-count constant.
    Removing the nearest neighbour changes this term immediately. Once there
    is room for the fingers, additional empty space earns no preference.
    """
    overhang = max(0.0, collision_geom.FINGER_OPEN_HALF_APERTURE_M - a.radius)
    return max(0.0, overhang - nearest_skin_gap(a, live))


def _score_key(a: Apple, cfg: PickOrderConfig, last_pick_pos=None, centroid=None,
               r_min=None, _iso_min_dist=None, _is_middle=False, live=()):
    """(not visible, sweep, -prom, dist, name).

    `sweep` is the group-continuity tiebreak: among equally-visible apples,
    stay near the apple just picked, or (for the first pick) start near the
    home gaze, penalizing stranded outliers (isolation) and cluster-middle
    members (`_is_middle`: enter a cluster laterally, never from the middle).

    It is not wrist travel, despite reading like it. The collector returns the
    arm home before selecting each subsequent target (see "Select the next
    target at home" in collector_episode.py), so the wrist never travels from
    one apple to the next: every reach starts from the same home pose. What
    this term actually encodes is the order a person walks through a group in
    the annotated sessions: justify it by that, not by motion cost, and do not
    read its magnitude as distance saved."""
    ego_visible, prom, band, dist = _score_components(a, cfg)
    if last_pick_pos is not None:
        # continuity: nearest to the apple just picked
        sweep = float(np.linalg.norm(a.pos - np.asarray(last_pick_pos, dtype=np.float64)))
    else:
        # First pick: nearest to the home gaze (deterministic ego-faithful opening),
        # with an anti-isolation penalty so a stranded outlier never opens the episode.
        sweep = float(np.linalg.norm(a.pos - np.asarray(cfg.home_gaze, dtype=np.float64)))
        if _iso_min_dist is not None and _iso_min_dist > cfg.isolation_m:
            sweep += cfg.isolation_penalty
        if _is_middle:
            sweep += cfg.middle_penalty
    return (not ego_visible, sweep + finger_clearance_deficit(a, live), -prom, dist, a.name)


# --------------------------------------------------------------------------- #
# Constraint DAG
# --------------------------------------------------------------------------- #

def blocking_edges(apples: Sequence[Apple], cfg: PickOrderConfig = DEFAULT_CFG) -> dict:
    """Pairwise hard constraints among `apples`. Pure function of position +
    radius: edges do not depend on pick history, so this can be called on any
    subset (the full scene, or whatever remains after some picks) and gives
    the restriction of the "true" full-scene DAG to that subset.

    Returns {"approach": [(j, i), ...], "tug": [(j, i), ...]} where (j, i)
    means "j must be picked before i", referenced by `.name`.
    """
    names = [a.name for a in apples]
    pos = {a.name: a.pos for a in apples}
    rad = {a.name: float(a.radius) for a in apples}
    R = {n: _radial(pos[n]) for n in names}
    TH = {n: _theta(pos[n]) for n in names}

    approach: list[tuple[str, str]] = []
    tug: list[tuple[str, str]] = []
    tug_upper_first: list[tuple[str, str]] = []   # subset of `tug`: the reversed edges
    for j in names:
        for i in names:
            if i == j:
                continue
            pj, pi = pos[j], pos[i]
            dxy = float(np.hypot(pi[0] - pj[0], pi[1] - pj[1]))
            dz = float(pi[2] - pj[2])   # signed: > 0 means i sits above j

            # --- Rule 1: APPROACH-BLOCKING ------------------------------------
            # j (nearer) blocks i (farther) if j sits inside i's approach
            # corridor: never reach past/through a nearer apple. Hard
            # constraint, not a sort key.
            if R[j] < R[i] - cfg.depth_eps:
                perp = R[j] * abs(np.sin(TH[j] - TH[i]))
                if perp < rad[i] + rad[j] + cfg.corridor_margin:
                    # Guard: a pair whose offset is dominated by height rather
                    # than lateral distance reads as "one apple above the
                    # other", i.e. a stack -- not a lateral reach conflict.
                    # The tug rule below is authoritative for that geometry;
                    # without this guard a jittery vertical column can pick up
                    # a spurious approach edge in the "wrong" direction purely
                    # from sub-cm xy noise.
                    vertical_pair = abs(dz) > dxy
                    # Cluster-mate relax (see the exception in the module
                    # docstring above): a touching mate at nearly the same depth
                    # whose body clears the ray (perp > rad[j]: only margins
                    # overlap) is "beside", not "in front" -- grasping next to
                    # it is the gap-thread's job, so it must not force the
                    # cluster to open middle-first.
                    d3 = float(np.linalg.norm(pi - pj))
                    cluster_mate = (
                        d3 < rad[i] + rad[j] + cfg.cluster_mate_gap_m
                        and (R[i] - R[j]) < cfg.cluster_mate_depth_m
                        and perp > rad[j]
                    )
                    if cluster_mate and (
                            _MATE_THREAD_OVERRIDE
                            if _MATE_THREAD_OVERRIDE is not None
                            else cfg.mate_thread_check):
                        # `perp > rad[j]` clears only a zero-width ray. Ask the real
                        # open fingers, rolled and shifted as the collector rescues a
                        # blocked corridor: no thread means the relax cannot be
                        # justified and the approach edge stands.
                        if collision_geom.best_thread_margin(
                                [(pos[j], rad[j])], pos[i], TH[i]) <= 0.0:
                            cluster_mate = False
                    if not (cfg.approach_vertical_guard and vertical_pair) \
                            and not cluster_mate:
                        approach.append((j, i))

            # --- Rule 2: TUG-STACK ---------------------------------------------
            # j (below) blocks i (above), so the lower one is picked first, when
            # the pair is vertically aligned (dz > tug_dominance*dxy, within
            # below_r/tug_reach).
            # The member that is clearly in front goes first: by base-radial
            # distance (front_metric "radial", the default) or by distance to the
            # home camera ("camera", where the one that reads as in front from
            # that viewpoint is picked).
            if (dz > cfg.z_eps and dxy < cfg.below_r
                    and dz > cfg.tug_dominance * dxy and dz < cfg.tug_reach):
                if (_FRONT_METRIC_OVERRIDE or cfg.front_metric) == "radial":
                    # The arm approaches every apple radially from its base, so the
                    # occlusion that matters is along that ray, not along a line of
                    # sight. A lower apple sitting behind the upper one's centre is
                    # reached by passing the gripper through where the upper one is,
                    # which knocks it off -- so the upper goes first even though it
                    # is the higher of the pair. Camera depth gets this case wrong:
                    # home_cam sits low (z=0.207), so a lower-but-deeper apple reads
                    # as nearer simply because it is closer in height, and the rule
                    # then picks the one the gripper has to reach past.
                    d_low = float(np.hypot(pj[0], pj[1]))
                    d_up = float(np.hypot(pi[0], pi[1]))
                else:
                    cam = np.asarray(cfg.home_cam, dtype=np.float64)
                    d_low = float(np.linalg.norm(pj - cam))
                    d_up = float(np.linalg.norm(pi - cam))
                _reverse = d_up < d_low - cfg.cam_front_margin_m
                if _reverse and (_TUG_SWEEP_OVERRIDE
                                 if _TUG_SWEEP_OVERRIDE is not None
                                 else cfg.tug_sweep_check):
                    # Measure both halves of the claim instead of inferring them.
                    _reach_lower = collision_geom.best_thread_margin(
                        [(pos[i], rad[i])], pos[j], TH[j])
                    _pull_upper = collision_geom.tug_sweep_gap(
                        pos[i], rad[i], [(pos[j], rad[j])])
                    if _reach_lower > 0.0 or _pull_upper < 0.0:
                        # Either the lower is reachable past the upper (so the reversal
                        # has no premise), or taking the upper first drags it through the
                        # lower (so the reversal is worse than what it replaces).
                        _reverse = False
                if _reverse:
                    # Upper clearly in front by the front metric -> the front
                    # upper goes first as a hard preference (a reversed edge,
                    # not merely a free pair: without it, sweep-continuity
                    # picks the closer lower apple first instead).
                    tug.append((i, j))          # upper-first
                    tug_upper_first.append((i, j))
                else:
                    tug.append((j, i))          # lower-first

    return {"approach": approach, "tug": tug, "tug_upper_first": tug_upper_first}


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #

def plan_pick_order(
    apples: Sequence[Apple],
    deferred: frozenset = frozenset(),
    cfg: PickOrderConfig = DEFAULT_CFG,
    last_pick_pos=None,
) -> list[PickDecision]:
    """Full pick order: repeatedly take the best legal candidate, remove it,
    repeat -- consistent under the collector's real usage (re-sort after every
    pick), because `blocking_edges` is a pure function of geometry: calling
    this again on whatever remains after N picks reproduces picks N+1..end.

    `deferred` may contain `Apple` instances or plain name strings (a
    reachability probe naturally holds the Apple it tested).
    """
    apples = list(apples)
    if not apples:
        return []
    by_name = {a.name: a for a in apples}
    deferred_names = {d.name if isinstance(d, Apple) else d for d in deferred}
    # Coverage-defer: an apple the ego cam can not see well
    # (practically fully occluded) must never force bottom-up order onto the visible
    # uppers above it: its outgoing tug edges are bypassed exactly like a
    # probe-deferred bottom (the uppers get top_down_fallback -> short backward
    # tug). Its own safety constraints (approach edges) are untouched, and the
    # score already ranks it last via `not ego_visible`.
    low_vis_names = {
        a.name for a in apples
        if a.ego_vis is not None and float(a.ego_vis) < cfg.vis_min
    }

    edges = blocking_edges(apples, cfg)
    approach_set = set(edges["approach"])
    tug_set = set(edges["tug"])
    # Only plain lower-first edges are bypassable by the covered/deferred-bottom
    # logic; the reversed upper-first edges are hard preferences (bypassing one
    # would send the arm to the behind-lower through a covered front apple).
    plain_tug_set = tug_set - set(edges.get("tug_upper_first", ()))

    # incoming[i]   = every j with a (j, i) edge of either type (complete set;
    #                 used both for live blocking and for the audit reasons).
    # tug_outgoing[j] = every i with a (j, i) TUG edge (j is the stack bottom).
    incoming: dict[str, set[str]] = {n: set() for n in by_name}
    tug_outgoing: dict[str, set[str]] = {n: set() for n in by_name}
    for j, i in approach_set:
        incoming[i].add(j)
    for j, i in tug_set:
        incoming[i].add(j)
        if (j, i) in plain_tug_set:
            tug_outgoing[j].add(i)   # bypassable (deferred/covered bottom) edges only

    unpicked = set(by_name.keys())
    decisions: list[PickDecision] = []
    cur_last = None if last_pick_pos is None else np.asarray(last_pick_pos, dtype=np.float64)

    while unpicked:
        # A deferred apple that is the still-live bottom of a tug relationship
        # has its outgoing tug edges ignored: the upper(s) become pickable
        # (top-down fallback) rather than waiting forever on an apple whose
        # reachability probe already failed.
        ignored_sources = {
            j for j in unpicked
            if (j in deferred_names or j in low_vis_names) and (tug_outgoing[j] & unpicked)
        }

        fallback_marked: set[str] = set()
        residual: dict[str, set[str]] = {}
        for n in unpicked:
            blockers = set()
            for j in incoming[n]:
                if j not in unpicked:
                    continue  # already picked -> satisfied
                if j in ignored_sources and (j, n) in plain_tug_set and (j, n) not in approach_set:
                    fallback_marked.add(n)
                    continue  # bypassed deferred-bottom tug edge
                blockers.add(j)
            residual[n] = blockers

        zero_incoming = [n for n in unpicked if not residual[n]]
        cycle_broken = False
        if zero_incoming:
            pool = zero_incoming
        else:
            # Unsatisfiable DAG on this unpicked set (should be rare):
            # break it by fewest live incoming edges.
            min_deg = min(len(residual[n]) for n in unpicked)
            pool = [n for n in unpicked if len(residual[n]) == min_deg]
            cycle_broken = True

        # Deferred apples are candidates only if nothing else qualifies.
        non_deferred = [n for n in pool if n not in deferred_names]
        pool = non_deferred if non_deferred else pool

        # Radial frontier (see cfg.radial_tol_m). Among the candidates the DAG
        # already allows, prefer the shallower: the arm approaches radially and the
        # planner carries no fruit obstacles, so a reach past a nearer apple relies
        # entirely on the collector-side rescues (clear-side shift, gap-thread roll)
        # rather than on any hard constraint.
        #
        # Never applied to the opening. The opening is the one pick a human
        # annotated directly, and a depth-ordered opening breaks it: on some annotated
        # scenes it takes the radially nearer back trio instead of the centre-low
        # apple the annotation chose, at every tolerance, and on others it enters a
        # touching trio from the middle because the pool filter runs before the middleness penalty can see
        # the candidates.
        #
        # Visibility gates first: an apple the ego cannot see must not be promoted
        # merely for being shallow.
        _tol = _RADIAL_TOL_OVERRIDE if _RADIAL_TOL_OVERRIDE is not None else cfg.radial_tol_m
        if _tol is not None and cur_last is not None and len(pool) > 1:
            _vis = [n for n in pool
                    if by_name[n].ego_vis is None
                    or float(by_name[n].ego_vis) >= cfg.vis_min]
            _gated = _vis if _vis else pool
            _r0 = min(_radial(by_name[n].pos) for n in _gated)
            _front = [n for n in _gated
                      if _radial(by_name[n].pos) <= _r0 + float(_tol) + 1e-9]
            if _front:
                pool = _front

        _r_min = min(_radial(by_name[n].pos) for n in pool)
        _iso, _mid = {}, set()
        if cur_last is None and len(by_name) > 1:
            # anti-isolation input for the opening: distance to the nearest other apple
            _iso = {n: min(float(np.linalg.norm(by_name[n].pos - by_name[m].pos))
                           for m in by_name if m != n) for n in pool}
        if len(unpicked) > 1:
            # Middleness: a candidate with touching mates on both lateral sides of its
            # own radial ray is hemmed in: the gripper has to enter between two fruit
            # instead of from a free side. Evaluated at every pick and against the
            # apples still on the tree, because a picked mate no longer flanks anything:
            # eat a touching line from one end and every later candidate is an end.
            #
            # The exception needs no code. A middle apple protruding far enough to clear
            # its mates approach-blocks them by the same geometry (they sit deeper inside
            # its corridor, past the cluster-mate relax cap), so the DAG leaves it as the
            # only candidate and the exclusion below has nothing to fall back to, which
            # matches the intended picking rule: start from a side apple, unless the
            # middle one protrudes enough to leave no other choice.
            for n in pool:
                pn = by_name[n].pos
                th = _theta(pn)
                t_hat = np.array([-np.sin(th), np.cos(th)])
                side_pos = side_neg = False
                for m in unpicked:
                    if m == n:
                        continue
                    am = by_name[m]
                    d3 = float(np.linalg.norm(am.pos - pn))
                    if d3 >= by_name[n].radius + am.radius + cfg.cluster_mate_gap_m:
                        continue
                    d_lat = float(np.dot((am.pos - pn)[:2], t_hat))
                    if d_lat > 0.015:
                        side_pos = True
                    elif d_lat < -0.015:
                        side_neg = True
                if side_pos and side_neg:
                    _mid.add(n)
            if cfg.middle_is_hard:
                # A preference is not enough: on a touching line the middle candidate
                # can sit nearest the home gaze, and the 50 mm penalty cannot overcome
                # that, so the arm would open between two fruit. Reaching between two
                # touching apples is not a matter of taste, so it is an exclusion, but
                # only when a free-sided candidate actually remains.
                _free = [n for n in pool if n not in _mid]
                if _free:
                    pool = _free
        live = [by_name[n] for n in unpicked]
        chosen = min(pool, key=lambda n: _score_key(by_name[n], cfg, cur_last, None,
                                                    _r_min, _iso.get(n), n in _mid, live))

        reasons = []
        for j in sorted(incoming[chosen]):
            if (j, chosen) in tug_set:
                reasons.append(f"tug_stack_above_of:{j}")
            if (j, chosen) in approach_set:
                reasons.append(f"approach_blocked_by:{j}")
        ego_visible, prom, band, _dist = _score_components(by_name[chosen], cfg)
        reasons.append(f"score:vis={int(ego_visible)},prom={prom:.3f},band={band}")
        reasons.append(f"live_skin_gap_m:{nearest_skin_gap(by_name[chosen], live):.4f},"
                       f"finger_deficit_m:{finger_clearance_deficit(by_name[chosen], live):.4f}")

        flags = set()
        if chosen in fallback_marked:
            flags.add("top_down_fallback")
        if cycle_broken:
            flags.add("cycle_broken")

        decisions.append(PickDecision(chosen, reasons, flags))
        unpicked.discard(chosen)
        cur_last = by_name[chosen].pos   # sweep continuity: the next pick is scored from here

    return decisions
