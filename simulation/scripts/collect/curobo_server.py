#!/usr/bin/env python
"""cuRobo planning server -- runs as a subprocess of the Isaac env (warp 1.15.0).

Line-delimited JSON over stdin/stdout so the Isaac collector can request plans
without sharing a Python process. Sharing the process is what breaks: inside a
live Isaac process the bundled Warp 1.8.2 from isaacsim/extscache/ shadows pip's
warp-lang 1.15.0 and its wp.func() has no `module=` keyword. Here, in a fresh
child of that same interpreter, warp 1.15.0 resolves from site-packages
normally -- so one conda env is enough, two processes are not optional.
The server owns every delicate conversion so the client stays trivial:
  - explicit sim<->URDF joint map (CUROBO_JMAP: "identity" | "arm_signs"),
  - clamp the start just inside the URDF limits,
  - TCP<->link6 (the config tool frame is link6; offset 0.13503 along tool +Z),
  - densify so max |dq| per step <= max_step_rad,
  - request_id echo so a late/stale response is never mistaken for a fresh one.

stdout carries only JSON (all cuRobo/warp/torch noise -> stderr).

Commands:
  {"cmd":"plan","id":N,"q_sim":[6],"goal_tcp_pos_robot":[3],
   "goal_tcp_quat_wxyz_robot":[4],"max_step_rad":0.04,"timeout_s":5.0}
  {"cmd":"fk","id":N,"q_sim":[6]}      -> TCP under both joint maps (precision test)
  {"cmd":"set_obstacles","id":N,"reset":bool,
   "obstacles":[{"name":str,"pos":[3],"enabled":bool,
                 "dim":float | "dims":[3]}]}  -> axis-aligned
   cube or box. The collector publishes the static basket cube and the scene's
   boxes (the branch above each hedge_v2 apple, or the obstacles a scene declares);
   fruit is never an obstacle (cuRobo cannot push an apple aside).
  {"cmd":"shutdown"}
Every response echoes "id".
"""
import os
import sys

# keep stdout pristine for JSON
_JSON = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
sys.stdout = sys.stderr

import json
import shutil
import time
import numpy as np

ARM = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
TCP_OFFSET = np.array([0.0, 0.0, 0.13503])
LOWER = np.array([-2.618, 0.0, -2.967, -1.7453, -1.2217, -3.1416])
UPPER = np.array([2.618, 3.1416, 0.0, 1.7453, 1.2217, 3.1416])
CLAMP_EPS = 0.02
# sim<->URDF per-joint signs. ARM_SIGNS from piper_harvest_lab.joint_mapping.
# All sign-flipped joints (1,4,6) have symmetric limits, so limits are unchanged
# either way and the URDF clamp above is valid for both maps.
JMAPS = {"identity": np.array([1., 1., 1., 1., 1., 1.]),
         "arm_signs": np.array([-1., 1., 1., -1., 1., -1.])}
JMODE = os.environ.get("CUROBO_JMAP", "identity")
# Repo-local robot-config assets live next to this file; the vendored URDF is the
# single source of truth for the arm model (the YAMLs carry a repo-relative
# urdf_path resolved against ASSETS_DIR -- see _resolve_urdf_path).
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "curobo_assets")
VENDORED_URDF = os.path.join(ASSETS_DIR, "urdf", "piper_no_gripper_description.urdf")
DEFAULT_CFG = os.path.join(ASSETS_DIR, "piper_link6.yml")


def _resolve_urdf_path(urdf_path):
    """Resolve a robot-config ``urdf_path`` to an absolute file on disk.

    Preference: (1) an absolute path that exists; (2) a path relative to the
    repo ``curobo_assets/`` dir; (3) the vendored URDF matched by basename. This
    lets the shipped YAMLs carry a repo-relative ``urdf/piper_no_gripper_description.urdf``
    and keeps working whether the YAML is read from ``curobo_assets/`` or copied
    into a cuRobo ``content/configs/robot`` install -- the server always resolves
    against its own ``__file__``, so an absolute path that does not exist on this
    machine also falls through to the vendored URDF."""
    if urdf_path and os.path.isabs(urdf_path) and os.path.exists(urdf_path):
        return urdf_path
    if urdf_path:
        cand = os.path.normpath(os.path.join(ASSETS_DIR, urdf_path))
        if os.path.exists(cand):
            return cand
        by_name = os.path.join(ASSETS_DIR, "urdf", os.path.basename(urdf_path))
        if os.path.exists(by_name):
            return by_name
    return VENDORED_URDF


def _emit(obj):
    _JSON.write(json.dumps(obj) + "\n"); _JSON.flush()


def _R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _densify(P, max_step):
    if len(P) < 2:
        return P
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        d = float(np.max(np.abs(b - a)))
        n = max(1, int(np.ceil(d / max(max_step, 1e-6))))
        for k in range(1, n + 1):
            out.append(a + (b - a) * (k / n))
    return np.asarray(out, dtype=np.float64)


def _qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def _axis_angle(axis, ang):
    axis = np.asarray(axis, dtype=float); n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axis / n; h = 0.5 * ang
    return np.array([np.cos(h), axis[0]*np.sin(h), axis[1]*np.sin(h), axis[2]*np.sin(h)])


def _sample_quats(q_nom, n):
    """Candidate gripper orientations around q_nom (wxyz): base-frame pitch/yaw
    spread + tool-Z roll. Each is paired (by the caller) with its own consistent
    p_link6 so the TCP stays on the drop point whichever cuRobo picks."""
    q_nom = np.asarray(q_nom, dtype=float)
    cands = [q_nom]
    # pitch 90 => gripper points straight down (needed to lower the apple into a
    # low/side basket); wide yaw to swing toward the basket; a couple of rolls.
    pitches = [0.0, 45.0, 90.0, 60.0, -45.0]
    yaws = [0.0, -45.0, 45.0, -90.0, 90.0, 180.0]
    rolls = [0.0, 90.0]
    for pitch in pitches:
        for yaw in yaws:
            pre = _qmul(_axis_angle([0, 0, 1], np.radians(yaw)), _axis_angle([0, 1, 0], np.radians(pitch)))
            for roll in rolls:
                q = _qmul(_qmul(pre, q_nom), _axis_angle([0, 0, 1], np.radians(roll)))
                cands.append(q / (np.linalg.norm(q) + 1e-12))
                if len(cands) >= n:
                    return np.asarray(cands[:n])
    return np.asarray(cands[:n])


def _resolve_cfg():
    """Materialise the in-project robot config into cuRobo's robot-config dir and
    return its basename for create().

    The shipped YAML carries a repo-relative ``urdf_path``
    (``urdf/piper_no_gripper_description.urdf``); before cuRobo sees it this
    loads the YAML, rewrites ``urdf_path`` to the absolute vendored URDF (via
    :func:`_resolve_urdf_path`), and writes the patched copy into cuRobo's config
    tree so ``MotionPlannerCfg.create(robot=<basename>)`` finds an absolute,
    on-disk URDF regardless of cwd. ``CUROBO_PIPER_CFG`` may be an absolute path, a
    basename resolvable against ``curobo_assets/``, or (fallback) a name already
    installed in cuRobo's own tree."""
    import yaml
    from curobo._src.util_file import get_robot_configs_path, join_path
    cfg = os.environ.get("CUROBO_PIPER_CFG", DEFAULT_CFG)
    # allow a bare basename (e.g. "piper_link6.yml") to resolve against ASSETS_DIR
    if not os.path.isabs(cfg) and not os.path.exists(cfg):
        cand = os.path.join(ASSETS_DIR, cfg)
        if os.path.exists(cand):
            cfg = cand
    if not (os.path.isabs(cfg) and os.path.exists(cfg)):
        # not in ASSETS_DIR -> assume it names a config already in cuRobo's tree
        return cfg
    dst = join_path(get_robot_configs_path(), os.path.basename(cfg))
    # Written whole (a file of this process, then renamed over dst): another server starting at
    # the same time (a second collector, a session's next unit) reads the old file or the new
    # one, never a half-written one.
    tmp = f"{dst}.{os.getpid()}.tmp"
    try:
        with open(cfg) as f:
            data = yaml.safe_load(f)
        kin = (data or {}).get("robot_cfg", {}).get("kinematics", {})
        if isinstance(kin, dict):
            kin["urdf_path"] = _resolve_urdf_path(kin.get("urdf_path"))
        with open(tmp, "w") as f:
            yaml.safe_dump(data, f)
        os.replace(tmp, dst)
    except Exception:
        # Best-effort raw copy, valid only when urdf_path is already absolute.
        try:
            shutil.copy(cfg, tmp)
            os.replace(tmp, dst)
        except Exception:
            pass
    return os.path.basename(cfg)


def main():
    import torch
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from curobo.types import GoalToolPose, JointState, Pose
    from curobo.scene import Scene, Cuboid

    dev = "cuda"
    t0 = time.perf_counter()
    robot_name = _resolve_cfg()
    pos_tol = float(os.environ.get("CUROBO_POS_TOL", "0.005"))
    ori_tol = float(os.environ.get("CUROBO_ORI_TOL", "0.20"))
    max_goalset = int(os.environ.get("CUROBO_MAX_GOALSET", "36"))
    obs_n = int(os.environ.get("CUROBO_OBS_N", "0"))   # world-collision cuboid slots (basket, scene boxes)
    # IK/TrajOpt seed counts. The plan-time sim freeze is not recorded (env.step
    # doesn't tick during a plan -> no frames), so the defaults favour reliability
    # (64/8) over throughput. Tune via env if batch generation wall-clock matters.
    ik_seeds = int(os.environ.get("CUROBO_IK_SEEDS", "64"))
    trajopt_seeds = int(os.environ.get("CUROBO_TRAJOPT_SEEDS", "8"))
    create_kw = dict(
        robot=robot_name, self_collision_check=False,
        num_ik_seeds=ik_seeds, num_trajopt_seeds=trajopt_seeds,
        position_tolerance=pos_tol, orientation_tolerance=ori_tol,
        max_goalset=max_goalset,
    )
    if obs_n > 0:                                       # fixed cuboid slots (basket, scene boxes)
        create_kw["collision_cache"] = {"cuboid": obs_n}
    cfg = MotionPlannerCfg.create(**create_kw)
    planner = MotionPlanner(cfg)
    planner.warmup(enable_graph=False, num_warmup_iterations=4)

    # World-only collision: self_collision_check=False does not actually remove the
    # self_collision constraint from the IK/TrajOpt feasibility rollouts in this
    # cuRobo build, and Piper's coarse hand-authored spheres spuriously self-collide
    # -> every config is flagged infeasible -> plan_failed for all goals (IK solves
    # the pose exactly, but success = converged and feasible). The arm must collide
    # with the world obstacles only, never itself, so self-collision is disabled on
    # every rollout instance. (Set CUROBO_KEEP_SELF_COLLISION=1 to keep it on.)
    # get_all_rollout_instances() does not return the metrics/interpolated
    # rollouts (solver_core.py returns only metrics+auxiliary+optimizer; the
    # trajopt override delegates the same). The TrajOpt *interpolated_rollout*
    # (core.additional_metrics_rollouts["interpolated_rollout"]) keeps its own
    # self_collision constraint -> gates interpolated_feasible -> success=0 even
    # when the pose converges, so core.metrics_rollout and
    # core.additional_metrics_rollouts are reached too. Dedup by id() to avoid double counting.
    sc_off = 0
    if os.environ.get("CUROBO_KEEP_SELF_COLLISION", "0") != "1":
        _seen = set()

        def _kill_sc(_r):
            nonlocal sc_off
            if _r is None or id(_r) in _seen:
                return
            _seen.add(id(_r))
            try:
                if "self_collision" in _r.get_cost_component_names():
                    _r.disable_cost_component("self_collision"); sc_off += 1
            except Exception:
                pass

        for _solver in (getattr(planner, "ik_solver", None),
                        getattr(planner, "trajopt_solver", None),
                        getattr(planner, "graph_planner", None)):
            if _solver is None:
                continue
            if hasattr(_solver, "get_all_rollout_instances"):
                for _r in _solver.get_all_rollout_instances():
                    _kill_sc(_r)
            _core = getattr(_solver, "core", _solver)
            _kill_sc(getattr(_core, "metrics_rollout", None))
            for _r in getattr(_core, "additional_metrics_rollouts", {}).values():
                _kill_sc(_r)

    jn = list(planner.joint_names)
    tf = planner.tool_frames[0]
    if tf != "link6":
        _emit({"ready": False, "error": f"server supports link6 tool frame only, got {tf!r} "
               f"(a tool_tcp/pre-offset config would double-apply the TCP offset)"})
        return

    # ---- world-collision (the static basket cube and the scene boxes, never fruit) ----
    # _chk is None unless built with collision_cache (obs_n>0). update_world loads
    # the named slots once per scene; thereafter pose/enable are mutated in place
    # (fixed cache size -> CUDA-graph safe). Disabled slots are parked far away too.
    _chk = getattr(planner, "scene_collision_checker", None)
    _dcfg = getattr(planner, "tensor_args", None)
    PARK = (100.0, 100.0, -100.0)
    _obs_loaded = {"v": False}
    _obs_names = set()   # wire names present in the last reset load

    def _mk_pose(xyz):
        lst = [float(xyz[0]), float(xyz[1]), float(xyz[2])] + [1.0, 0.0, 0.0, 0.0]
        return Pose.from_list(lst, _dcfg) if _dcfg is not None else Pose.from_list(lst)

    def fk_tcp(q_urdf):
        js = JointState.from_position(
            torch.tensor(q_urdf, device=dev, dtype=torch.float32).unsqueeze(0), joint_names=jn)
        lp = planner.kinematics.compute_kinematics(js).tool_poses.get_link_pose(tf)
        pos = lp.position.reshape(3).detach().cpu().numpy()
        quat = lp.quaternion.reshape(4).detach().cpu().numpy()
        return pos + _R(quat) @ TCP_OFFSET, quat

    def to_urdf(q_sim, mode):
        # request gives q_sim in joint1..6 order; reorder to planner order + sign-map
        name_to_q = dict(zip(ARM, np.asarray(q_sim, dtype=float) * JMAPS[mode]))
        return np.array([name_to_q[j] for j in jn], dtype=np.float64)

    def to_sim(q_urdf, mode):
        name_to_q = dict(zip(jn, np.asarray(q_urdf, dtype=float)))
        return np.array([name_to_q[j] for j in ARM]) * JMAPS[mode]  # ±1 -> self-inverse

    _emit({"ready": True, "robot": robot_name, "joints": jn, "tool": tf,
           "jmode": JMODE, "pos_tol": pos_tol, "ori_tol": ori_tol,
           "obs_n": obs_n, "world_collision": _chk is not None, "self_collision_off": sc_off,
           "obs_shapes": ["cuboid"],
           "ik_seeds": ik_seeds, "trajopt_seeds": trajopt_seeds,
           "build_s": round(time.perf_counter() - t0, 2)})

    def handle_fk(req):
        q_sim = np.asarray(req["q_sim"], dtype=float)
        out = {"ok": True, "status": "fk"}
        for m in JMAPS:
            p, qq = fk_tcp(to_urdf(q_sim, m))
            out[m] = {"pos": p.tolist(), "quat": qq.tolist()}
        return out

    # Wrist-neutral gross-motion planning (PRE_APPROACH and the other flagged legs).
    # Level radial poses admit multiple wrist branches, and unconstrained
    # trajopt can select or pass through a twisted branch. Two mechanisms share
    # the same root:
    #   1. The level radial pose admits several wrist IK branches (at j5~0 the
    #      z-y-z wrist is gimbal-degenerate: only j4+j6 is constrained). IK
    #      ranks converged branches by pose error + 0.001*distance-to-start,
    #      so when the start j1 is far from the goal azimuth the top-8 handed
    #      to trajopt is the twisted family (j1 stays, wrist does the yaw).
    #   2. TrajOpt seeds are straight start->branch lines with a terminal-only
    #      pose cost: a twisted-branch seed either wins outright (twisted
    #      endpoint) or has its endpoint dragged back to the neutral branch,
    #      leaving the mid-path swing-and-unwind.
    # Remedy (only for requests flagged wrist_neutral): solve IK, rank all its
    # seed solutions by |j4|+|j6|, require the best to be truly neutral
    # (<= WRIST_NEUTRAL_MAX; else this attempt fails so the collector's
    # tilt/standoff ladder advances to a rung that admits a neutral wrist),
    # then hand trajopt all its seeds as that one config -- every seed is the
    # same straight line into the neutral branch, so no twisted seed exists to
    # win or detour toward. A post-check fails the attempt if the optimized
    # path still overshoots the wrist outside the start/end envelope. The
    # collector runs the whole ladder wrist_neutral first, then once more
    # plain, so picks that genuinely need a twisted wrist stay reachable.
    WRIST_NEUTRAL_MAX = float(os.environ.get("CUROBO_WRIST_NEUTRAL_MAX", "0.6"))
    WRIST_SWING_MAX = float(os.environ.get("CUROBO_WRIST_SWING_MAX", "0.35"))
    # Endpoint branch change (rad) tolerated on j4 / j6 when the request carries
    # wrist_same_branch. 0.35 rad (20 deg) separates healthy cuRobo RETREAT plans,
    # which move j4 by a few degrees, from twisted ones, which move it by 30+ deg.
    WRIST_BRANCH_MAX = float(os.environ.get("CUROBO_WRIST_BRANCH_MAX", "0.35"))
    # Hard cap on the j4/j6 excursion (max - min along the plan, rad, the larger of the
    # two; see _wrist_excursion_46) of every request that carries wrist_excursion_max > 0.
    # Neither of the two tests above can see the case that fills the dataset with
    # wrist motion: WRIST_NEUTRAL_MAX gates the |j4|+|j6| of
    # the goal IK, and only on non-soft requests (see reason="wrist_contorted" in
    # _plan_neutral_wrist); WRIST_SWING_MAX gates the overshoot beyond the [start, end]
    # envelope (see reason="wrist_swing" in handle_plan) -- a plan that turns j4 by
    # 83 deg monotonically over two legs (e.g. one leg 0 -> +1.45 rad with a soft wrist
    # request, the next turning it back) passes both. The cap measures the excursion
    # itself; a plan over it is replanned once on the start's wrist branch and fails
    # (reason=wrist_excursion) if that does not fit either. j4 and j6 stay free below
    # the cap.
    _widx46 = [jn.index("joint4"), jn.index("joint6")]

    def _neutral_templates(az_goal):
        """Neutral-wrist IK seed templates: j1 at the goal azimuth, j4=j6=0,
        j2/j3/j5 spanning the reach envelope. The LM seed polish converges
        these into the neutral branch whenever the pose admits one -- needed
        because from a far-j1 start all 64 default seeds can funnel into the
        wrist-twisted family and the neutral branch is never even found."""
        rows = []
        for j2 in (0.5, 0.9, 1.3, 1.7):
            for j3 in (-0.4, -0.9, -1.4, -1.9, -2.4):
                for j5 in (-0.8, 0.0, 0.8):
                    rows.append([az_goal, j2, j3, 0.0, j5, 0.0])
        t_ = torch.tensor(rows, device=dev, dtype=torch.float32)
        # reorder columns joint1..6 -> jn order (identity for this config)
        cols = [ARM.index(j) for j in jn]
        return t_[:, cols].view(1, len(rows), len(jn))

    def _ik_solutions(goal, q_start, seed_config=None):
        n_ik = int(planner.ik_solver.config.num_seeds)
        ik = planner.ik_solver.solve_pose(
            goal, current_state=q_start, seed_config=seed_config, return_seeds=n_ik)
        if ik is None or ik.success is None:
            return None
        ok_mask = ik.success.view(-1)
        if int(ok_mask.sum().item()) == 0:
            return None
        return ik.solution.view(-1, len(jn))[ok_mask]          # (n_ok, dof) URDF

    def _plan_neutral_wrist(goal, q_start, az_goal, soft=False, same_branch=False):
        """Returns (result, reason): result None + reason when the attempt must
        fail (no neutral branch / trajopt failed) -- the caller must not fall
        back to plan_pose for these, or the twisted plan would be executed.

        soft=True (CLEAR-SIDE + BASKET legs): still rank IK by |j4|+|j6| and seed
        trajopt with the least-twisted branch (no gratuitous j4/j6 null-space
        split from cuRobo), but do not hard-reject when the score exceeds
        WRIST_NEUTRAL_MAX -- a deliberately off-radial approach (or the extended
        side-basket reach) legitimately needs a modest wrist offset (the base yaw
        carries the azimuth). Fails only on genuine IK/trajopt failure."""
        n_tr = int(planner.trajopt_solver.config.num_seeds)

        def _best(sols):
            if same_branch:
                # Keep only the goal solutions on the start's wrist branch. The
                # collector pins j6 to its start value after planning, so a goal on
                # another branch is executed with an orientation nobody planned; and
                # _wrist_overshoot below cannot see a monotonic branch change at all.
                dq46 = (sols[:, _widx46] - q_start.position.view(1, -1)[:, _widx46]).abs().max(dim=-1).values
                keep = dq46 <= WRIST_BRANCH_MAX
                if not bool(keep.any()):
                    return None, float("inf")
                sols = sols[keep]
            wrist = sols[:, _widx46].abs().sum(dim=-1)         # |j4| + |j6|
            travel = (sols - q_start.position.view(1, -1)).abs().max(dim=-1).values
            i = torch.argmin(wrist + 0.05 * travel)
            return sols[i], float(wrist[i].item())

        sols = _ik_solutions(goal, q_start)
        best, score = _best(sols) if sols is not None else (None, float("inf"))
        sols2 = None
        if score > WRIST_NEUTRAL_MAX:
            # default seeds all funneled into the twisted family (or IK failed):
            # retry seeded with explicit neutral-wrist templates at the goal azimuth
            sols2 = _ik_solutions(goal, q_start, seed_config=_neutral_templates(az_goal))
            if sols2 is not None:
                best2, score2 = _best(sols2)
                if score2 < score:
                    best, score = best2, score2
        if best is None:
            if same_branch and (sols is not None or sols2 is not None):
                return None, "wrist_branch"      # IK exists, but only on another branch
            return None, "ik_failed"
        if not soft and score > WRIST_NEUTRAL_MAX:
            return None, "wrist_contorted"       # pose needs a twisted wrist here
        seed = best.view(1, 1, -1).repeat(1, n_tr, 1).contiguous()
        res = planner.trajopt_solver.solve_pose(
            goal, q_start, seed_config=seed, use_implicit_goal=True,
            finetune_attempts=1, finetune_dt_scale=0.55)
        if res is None or res.success is None or not bool(res.success.any()):
            return None, "trajopt_failed"
        return res, None

    def _plan_positions(res):
        P = res.get_interpolated_plan().position
        while P.dim() > 2:
            P = P[0]
        return P.detach().cpu().numpy().astype(np.float64)          # (T,6) jn order, URDF

    def _wrist_excursion_46(P_urdf):
        """(max - min) of j4 and of j6 along the plan (rad). Both, because at j5 ~ 0 the two
        counter-rotate for free, so a cap on j4 alone would only move the excursion
        onto j6 -- and the collector pins j6 on the retreat, which turns that trade
        into a real roll of the gripper."""
        return tuple(float(P_urdf[:, j].max() - P_urdf[:, j].min()) for j in _widx46)

    def _wrist_excursion(P_urdf):
        """The larger of the two excursions: the quantity the cap is written on."""
        return max(_wrist_excursion_46(P_urdf))

    def _wrist_branch_change(P_urdf):
        """|end - start| of j4 / j6 (rad): a monotonic branch change the overshoot
        test is blind to."""
        return max(float(abs(P_urdf[-1, j] - P_urdf[0, j])) for j in _widx46)

    def _wrist_overshoot(P_urdf):
        """Max excursion of j4/j6 beyond their [start, end] envelope (rad)."""
        ov = 0.0
        for j in _widx46:
            v = P_urdf[:, j]
            lo, hi = min(v[0], v[-1]), max(v[0], v[-1])
            ov = max(ov, float(np.max(v - hi)), float(np.max(lo - v)))
        return ov

    def handle_plan(req):
        t = time.perf_counter()
        q_sim = np.asarray(req["q_sim"], dtype=float)
        p_tcp = np.asarray(req["goal_tcp_pos_robot"], dtype=float)
        q_tcp = np.asarray(req["goal_tcp_quat_wxyz_robot"], dtype=float)
        q_tcp = q_tcp / (np.linalg.norm(q_tcp) + 1e-12)
        max_step = float(req.get("max_step_rad", 0.04))

        q_clamped = np.clip(q_sim, LOWER + CLAMP_EPS, UPPER - CLAMP_EPS)
        q_start_urdf = to_urdf(q_clamped, JMODE)
        q_start = JointState.from_position(
            torch.tensor(q_start_urdf, device=dev, dtype=torch.float32).unsqueeze(0), joint_names=jn)

        # ori_mode: "tight" = the single given orientation; "free" = a goalset of
        # sampled orientations, each with its own consistent p_link6 so the TCP
        # stays on p_tcp whichever cuRobo selects (no offset drift from big ori_tol).
        ori_mode = req.get("ori_mode", "tight")
        explicit = req.get("goal_quats")
        if explicit:                                   # caller-supplied candidates (e.g. pitch sweep)
            quats = np.asarray(explicit, dtype=float)
            quats = quats / (np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12)
        elif ori_mode == "free":
            quats = _sample_quats(q_tcp, int(req.get("ori_samples", 16)))
        else:
            quats = q_tcp.reshape(1, 4)
        pls = np.stack([p_tcp - _R(q) @ TCP_OFFSET for q in quats], axis=0)   # per-candidate link6 pos
        N = len(quats)
        gp = torch.tensor(pls, device=dev, dtype=torch.float32).reshape(1, 1, 1, N, 3)
        gq = torch.tensor(quats, device=dev, dtype=torch.float32).reshape(1, 1, 1, N, 4)
        goal = GoalToolPose(tool_frames=[tf], position=gp, quaternion=gq)

        fk_s_pos, _ = fk_tcp(q_start_urdf)
        res = None
        neutral_used = False
        wrist_neutral = bool(req.get("wrist_neutral", False))
        wrist_neutral_soft = bool(req.get("wrist_neutral_soft", False))
        wrist_same_branch = bool(req.get("wrist_same_branch", False))
        if wrist_neutral or wrist_neutral_soft:
            try:
                if wrist_neutral_soft:
                    # CLEAR-SIDE: seed j1 along the tool's approach azimuth (link6 +Z),
                    # not the goal-position azimuth, so a near-neutral wrist can aim the
                    # tool (the off-radial offset is realized by the base yaw, not a
                    # j4/j6 split).
                    _adir = _R(q_tcp) @ np.array([0.0, 0.0, 1.0])
                    _az_goal = float(np.arctan2(_adir[1], _adir[0]))
                else:
                    _az_goal = float(np.arctan2(p_tcp[1], p_tcp[0]))
                res, nw_reason = _plan_neutral_wrist(
                    goal, q_start, _az_goal, soft=wrist_neutral_soft,
                    same_branch=wrist_same_branch)
            except Exception as e:      # server-bug safety net only
                print(f"[wrist_neutral] fell back to plan_pose: "
                      f"{type(e).__name__}: {e}", file=sys.stderr)
                res, nw_reason = None, "exception"
                wrist_neutral = False   # behave like a plain request
                wrist_neutral_soft = False
            neutral_used = res is not None
            if res is None and (wrist_neutral or wrist_neutral_soft):
                # deliberate failure: no neutral-wrist plan at this rung; the
                # collector's ladder advances (and re-runs plain if all fail).
                return {"ok": False, "status": "plan_failed", "reason": nw_reason,
                        "wrist_neutral": False, "n_goalset": int(N),
                        "fk_start_tcp_pos": fk_s_pos.tolist(), "goal_tcp_pos": p_tcp.tolist(),
                        "q_start_clamped": q_clamped.tolist(),
                        "plan_s": round(time.perf_counter() - t, 3)}
        if res is None:
            try:
                res = planner.plan_pose(goal, q_start, max_attempts=4)
            except TypeError:
                res = planner.plan_pose(goal, q_start)
        ok = (res is not None) and (res.success is not None) and bool(res.success.any())
        if not ok:
            reason = "res_None" if res is None else getattr(res, "status", None)
            try:
                succ = None if (res is None or res.success is None) else res.success.detach().cpu().numpy().tolist()
            except Exception:
                succ = "err"
            return {"ok": False, "status": "plan_failed", "reason": reason, "success": succ,
                    "n_goalset": int(N),
                    "fk_start_tcp_pos": fk_s_pos.tolist(), "goal_tcp_pos": p_tcp.tolist(),
                    "q_start_clamped": q_clamped.tolist(), "plan_s": round(time.perf_counter() - t, 3)}
        P_urdf = _plan_positions(res)                                # (T,6) jn order, URDF
        if neutral_used:
            ov = _wrist_overshoot(P_urdf)
            if ov > WRIST_SWING_MAX:
                # optimizer re-introduced a mid-path wrist swing: fail the rung
                return {"ok": False, "status": "plan_failed", "reason": "wrist_swing",
                        "wrist_overshoot": round(ov, 3), "wrist_neutral": False,
                        "n_goalset": int(N),
                        "fk_start_tcp_pos": fk_s_pos.tolist(), "goal_tcp_pos": p_tcp.tolist(),
                        "q_start_clamped": q_clamped.tolist(),
                        "plan_s": round(time.perf_counter() - t, 3)}
        if wrist_same_branch:
            bc = _wrist_branch_change(P_urdf)
            if bc > WRIST_BRANCH_MAX:
                # the optimizer moved the endpoint onto another wrist branch (or the
                # plain pass had no seed filter): fail the rung rather than hand the
                # collector a plan its j6 pin would execute with a rolled wrist
                return {"ok": False, "status": "plan_failed", "reason": "wrist_branch",
                        "wrist_branch_change": round(bc, 3), "wrist_neutral": False,
                        "n_goalset": int(N),
                        "fk_start_tcp_pos": fk_s_pos.tolist(), "goal_tcp_pos": p_tcp.tolist(),
                        "q_start_clamped": q_clamped.tolist(),
                        "plan_s": round(time.perf_counter() - t, 3)}
        cap = float(req.get("wrist_excursion_max", 0.0) or 0.0)
        if cap > 0.0:
            exc = _wrist_excursion(P_urdf)
            if exc > cap and not neutral_used:
                # one replan on the start's wrist branch with straight seed lines
                try:
                    res2, _why2 = _plan_neutral_wrist(
                        goal, q_start, float(np.arctan2(p_tcp[1], p_tcp[0])),
                        soft=True, same_branch=True)
                except Exception:
                    res2 = None
                if res2 is not None:
                    P2 = _plan_positions(res2)
                    if _wrist_excursion(P2) <= cap and _wrist_overshoot(P2) <= WRIST_SWING_MAX:
                        P_urdf, res, neutral_used = P2, res2, True
                        exc = _wrist_excursion(P2)
            if exc > cap:
                _e4, _e6 = _wrist_excursion_46(P_urdf)
                return {"ok": False, "status": "plan_failed", "reason": "wrist_excursion",
                        "wrist_excursion": round(exc, 3),
                        "wrist_excursion_j4": round(_e4, 3), "wrist_excursion_j6": round(_e6, 3),
                        "wrist_neutral": False,
                        "n_goalset": int(N),
                        "fk_start_tcp_pos": fk_s_pos.tolist(), "goal_tcp_pos": p_tcp.tolist(),
                        "q_start_clamped": q_clamped.tolist(),
                        "plan_s": round(time.perf_counter() - t, 3)}
        Pd_urdf = _densify(P_urdf, max_step)
        # map each waypoint back to sim convention + joint1..6 order
        Pd_sim = np.stack([to_sim(w, JMODE) for w in Pd_urdf], axis=0)
        mstep = float(np.max(np.abs(np.diff(Pd_sim, axis=0)))) if len(Pd_sim) > 1 else 0.0
        fk_e_pos, _ = fk_tcp(Pd_urdf[-1])
        return {"ok": True, "status": "ok", "joint_names": ARM, "jmode": JMODE,
                "trajectory": Pd_sim.tolist(), "n_waypoints": int(len(Pd_sim)),
                "max_step_rad": mstep, "fk_start_tcp_pos": fk_s_pos.tolist(),
                "fk_end_tcp_pos": fk_e_pos.tolist(), "goal_tcp_pos": p_tcp.tolist(),
                "q_start_clamped": q_clamped.tolist(), "wrist_neutral": neutral_used,
                "plan_s": round(time.perf_counter() - t, 3)}

    def _dims_of(o):
        """Box side lengths: "dims":[3] if given, else the cube "dim"."""
        if o.get("dims") is not None:
            d = [float(v) for v in o["dims"]]
            if len(d) != 3:
                raise ValueError(f'obstacle {o.get("name")!r}: "dims" needs 3 values, got {len(d)}')
            return d
        d = float(o["dim"])
        return [d, d, d]

    def handle_set_obstacles(req):
        """Publish the planner's obstacle cubes (base_link frame). reset=True (or
        the first call) (re)loads the named slots via update_world; otherwise pose
        and enable are mutated in place. Each obstacle is an axis-aligned cube:
        {name, pos:[3], dim:float, enabled:bool}, or {..., dims:[3]} for a box
        that is not a cube. A disabled slot is both enable=False and parked far
        away (belt+braces).

        Fruit obstacles are omitted because cuRobo cannot model contact-rich
        displacement, so a neighbour cuboid can turn a reachable pick into a
        planning failure. What is published: the static basket cube, and -- on
        hedge_v2 with the branch above the apple switched on -- one elongated
        box per branch. The branch is the opposite case to the fruit: it is
        rigid and immovable, so the arm really must plan around it, and
        publishing it is what keeps every pick under a branch from failing.
        Dimensions are fixed at the reset load; afterwards only pose and enable
        change, so a box slot must keep the same dims for the whole run."""
        if _chk is None:
            return {"ok": False, "status": "no_collision_checker",
                    "hint": "rebuild server with CUROBO_OBS_N>0"}
        obs = req.get("obstacles", []) or []
        reset = bool(req.get("reset", False))
        if reset or not _obs_loaded["v"]:
            cubes = []
            _obs_names.clear()
            for o in obs:
                en = bool(o.get("enabled", True))
                pos = [float(x) for x in o["pos"]] if en else list(PARK)
                name = str(o["name"])
                _obs_names.add(name)
                cubes.append(Cuboid(name=name, pose=pos + [1.0, 0.0, 0.0, 0.0],
                                    dims=_dims_of(o)))
            planner.update_world(Scene(cuboid=cubes))
            _obs_loaded["v"] = True
            for o in obs:                                  # apply disable flags post-load
                if not bool(o.get("enabled", True)):
                    _chk.data.cuboids.set_enabled(str(o["name"]), False)
            return {"ok": True, "status": "obstacles_loaded",
                    "n": len(cubes), "cuboids": len(cubes),
                    "names": sorted(_obs_names)}
        for o in obs:                                      # in-place (CUDA-graph safe)
            en = bool(o.get("enabled", True))
            pos = [float(x) for x in o["pos"]] if en else list(PARK)
            name = str(o["name"])
            if name not in _obs_names:                    # load/update mismatch, loud
                raise KeyError(f"obstacle {name!r} was not in the last reset load")
            _chk.data.cuboids.update_pose(name, w_obj_pose=_mk_pose(pos))
            _chk.data.cuboids.set_enabled(name, en)
        return {"ok": True, "status": "obstacles_updated", "n": len(obs)}

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            _emit({"ok": False, "status": "bad_json", "msg": str(e)})
            continue
        rid = req.get("id")
        cmd = req.get("cmd", "plan")
        if cmd == "shutdown":
            _emit({"ok": True, "status": "shutdown", "id": rid}); break
        try:
            if cmd == "fk":
                resp = handle_fk(req)
            elif cmd == "set_obstacles":
                resp = handle_set_obstacles(req)
            else:
                resp = handle_plan(req)
        except Exception as e:
            import traceback
            resp = {"ok": False, "status": "exception", "msg": f"{type(e).__name__}: {e}",
                    "trace": traceback.format_exc()[-600:]}
        resp["id"] = rid
        _emit(resp)


if __name__ == "__main__":
    main()
