"""Experimental, sampled sphere/frustum corridor. No geometric safety constants.

Plane normals come from the camera intrinsics (ego_optics). The reserve must be
supplied by measured optical error quantiles. The reference path (the profile's own
approach legs for the same pick) supplies the optical support in distance-to-fruit
coordinates, never percentage of path length.
"""
from dataclasses import dataclass
import numpy as np
import ego_optics as EO


def load_calibration(path):
    from pathlib import Path
    import hashlib
    import json
    raw = Path(path).read_bytes()
    value = json.loads(raw)
    if value.get('schema') != 1 or not 0 < value.get('quantile', 0) < 1:
        raise ValueError('expected schema=1 and a declared quantile in (0, 1)')
    for name, size, positive in [('optical_reserve_m', 4, False), ('wrist_range_rad', 2, True)]:
        x = np.asarray(value.get(name), dtype=float)
        if (x.shape != (size,) or not np.isfinite(x).all()
                or np.any(x <= 0 if positive else x < 0)):
            raise ValueError(f'invalid {name}')
    if not value.get('source'):
        raise ValueError('calibration source required')
    value['sha256'] = hashlib.sha256(raw).hexdigest()
    return value


def _optics(optics):
    """The wrist camera of the corridor: ego_optics.ASSET_CAMERA unless one is given."""
    return EO.ASSET_CAMERA if optics is None else optics


def planes(tips, rotations, centre, radius, optics=None):
    """Signed sphere clearance to left/right/top/bottom planes, metres."""
    o = _optics(optics)
    tips, rotations = np.asarray(tips), np.asarray(rotations)
    lens = tips + np.einsum('nij,j->ni', rotations, o.lens_m - EO.TCP_M)
    # ego_optics.R_LENS carries a horizontal reflection (determinant -1), harmless for
    # its framing score, which is mirror invariant. Bbox residuals need the physical
    # right/down/forward basis (determinant +1) in collector robot coordinates.
    camera_rotation = rotations @ EO.lens_rotation(image_right_sign=1.0, axis=o.lens_axis)
    camera = np.einsum('nji,nj->ni', camera_rotation, np.asarray(centre) - lens)
    normals = np.array([[o.fx, 0, EO.CX], [-o.fx, 0, EO.WIDTH - EO.CX],
                        [0, o.fy, EO.CY], [0, -o.fy, EO.HEIGHT - EO.CY]], dtype=float)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return camera @ normals.T - radius, camera


def sphere_box(camera, radius, optics=None):
    """Exact projected sphere extrema in pixels; valid when depth > radius."""
    o = _optics(optics)
    camera = np.asarray(camera)
    z = camera[:, 2]
    result = []
    for axis, focal, principal in [(0, o.fx, EO.CX), (1, o.fy, EO.CY)]:
        c = camera[:, axis]
        radical = np.sqrt(np.maximum(c*c + z*z - radius*radius, 0.))
        denominator = z*z - radius*radius
        result.extend([principal + focal * (c*z - radius*radical) / denominator,
                       principal + focal * (c*z + radius*radical) / denominator])
    return np.array(result).T[:, [0, 2, 1, 3]]


def sphere_visible(camera, radius, optics=None):
    """Exact sphere/cone intersection, including image corners.

    Intersecting each half-space separately is insufficient at a corner. The
    closest point of the rectangular cone is interior, on one face, on one of
    its four edge rays, or at its apex; enumerate those active sets.
    """
    o = _optics(optics)
    camera = np.asarray(camera)
    normals = np.array([[o.fx, 0, EO.CX], [-o.fx, 0, EO.WIDTH - EO.CX],
                        [0, o.fy, EO.CY], [0, -o.fy, EO.HEIGHT - EO.CY]], float)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    signed = camera @ normals.T
    best = np.linalg.norm(camera, axis=1)
    best[np.all(signed >= 0., axis=1)] = 0.
    for j, normal in enumerate(normals):
        projection = camera - signed[:, j, None] * normal
        valid = np.all(projection @ normals.T >= -1e-12, axis=1)
        best[valid] = np.minimum(best[valid], np.abs(signed[valid, j]))
    for u in [0., EO.WIDTH]:
        for v in [0., EO.HEIGHT]:
            ray = np.array([(u - EO.CX)/o.fx, (v - EO.CY)/o.fy, 1.])
            ray /= np.linalg.norm(ray)
            projection = np.maximum(camera @ ray, 0.)[:, None] * ray
            best = np.minimum(best, np.linalg.norm(camera - projection, axis=1))
    return (best < radius) & (camera[:, 2] > 0.)


def _strict_profile(distance, values):
    """Conservative union at repeated distances: greatest optical obligation."""
    order = np.argsort(distance)
    d, v = np.asarray(distance)[order], np.asarray(values)[order]
    unique, first = np.unique(d, return_index=True)
    return unique, np.maximum.reduceat(v, first, axis=0)


@dataclass
class Corridor:
    distance: np.ndarray
    required: np.ndarray
    centre: np.ndarray
    radial: np.ndarray
    radius: float
    reserve: np.ndarray
    optics: object = None

    @classmethod
    def from_reference(cls, tips, rotations, centre, radial, radius, reserve, optics=None):
        reserve = np.broadcast_to(np.asarray(reserve, dtype=float), (4,)).copy()
        if not np.all(np.isfinite(reserve)) or np.any(reserve < 0):
            raise ValueError('four finite nonnegative measured reserves required')
        o = _optics(optics)
        clearance, camera = planes(tips, rotations, centre, radius, optics)
        d = (np.asarray(centre) - tips) @ radial
        whole = np.all(clearance >= 0., axis=1) & (camera[:, 2] > radius)
        # Near closure even a perfectly centred sphere cannot carry the reserve.
        # The inscribed cone is determined by the four planes, not by a hand
        # chosen near/far distance. Keep partial support there, as specified.
        half_angle_sin = min(EO.CX / np.hypot(o.fx, EO.CX),
                             (EO.WIDTH - EO.CX) / np.hypot(o.fx, EO.WIDTH - EO.CX),
                             EO.CY / np.hypot(o.fy, EO.CY),
                             (EO.HEIGHT - EO.CY) / np.hypot(o.fy, EO.HEIGHT - EO.CY))
        possible = np.linalg.norm(camera, axis=1) * half_angle_sin - radius >= np.max(reserve)
        partial = sphere_visible(camera, radius, optics)
        required = np.full_like(clearance, -np.inf)
        if partial.any():
            # Once acquired, retain partial support down to the reference end,
            # including where the reference lost the fruit; do not silently close the window.
            first = np.flatnonzero(partial)[0]
            required[first:] = -2 * radius
        required[whole & possible] = reserve
        distance, required = _strict_profile(d, required)
        return cls(distance, required, np.asarray(centre), np.asarray(radial),
                   float(radius), reserve, optics)

    def evaluate(self, tips, rotations, *, endpoint_tolerance_m=0.):
        clearance, camera = planes(tips, rotations, self.centre, self.radius, self.optics)
        d = (self.centre - tips) @ self.radial
        # A path may revisit a distance: use its worst clearance, never hide a
        # violating visit by sorting/averaging nonmonotonic progress.
        cd, neg = _strict_profile(d, -clearance)
        cv = -neg
        relevant = np.isfinite(self.required).any(axis=1)
        if not relevant.any():
            return dict(ok=False, reason='reference_has_no_optical_support')
        rd = self.distance[relevant]
        missing = max(float(cd[0] - rd[0]), float(rd[-1] - cd[-1]), 0.)
        if missing > endpoint_tolerance_m + 1e-9:
            return dict(ok=False, reason='candidate_does_not_cover_reference_distance',
                        uncovered_distance_mm=missing*1000)
        # Evaluate both paths' knots. On full-fruit reference samples the robust
        # constraint is literal: no tolerance on a negative optical clearance.
        grid = np.unique(np.r_[rd, cd[(cd >= rd[0]) & (cd <= rd[-1])]])
        actual = np.column_stack([np.interp(grid, cd, cv[:, j]) for j in range(4)])
        required = np.column_stack([
            np.interp(grid, rd, self.required[relevant, j]) for j in range(4)])
        slack = actual - required
        support = (d >= rd[0]) & (d <= rd[-1])
        okay = bool(np.all(slack >= 0.) and np.all(sphere_visible(camera[support], self.radius, self.optics)))
        return dict(ok=okay, reason='ok' if okay else 'optical_corridor_infeasible',
                    minimum_slack_mm=float(np.min(slack) * 1000),
                    full_reference_samples=int(np.sum(np.all(self.required >= 0., axis=1))),
                    support_far_mm=float(rd[-1] * 1000), support_near_mm=float(rd[0] * 1000))


def shortest_feasible(candidates):
    """Return an admissible minimum-length candidate, or explicit impossibility."""
    feasible = [c for c in candidates if c['corridor']['ok'] and c['wrist_gate']]
    if not feasible:
        return None, 'no_feasible_optical_and_wrist_candidate'
    return min(feasible, key=lambda c: c['length_m']), 'ok'


def shape(tips, grasp):
    tips = np.asarray(tips)
    k = int(np.argmax(tips[:, 2]))
    return dict(apex_above_grasp_mm=float((tips[k, 2] - grasp[2]) * 1000),
                apex_radius_mm=float(np.linalg.norm(tips[k, :2]) * 1000),
                apex_height_mm=float(tips[k, 2] * 1000),
                length_m=float(np.linalg.norm(np.diff(tips, axis=0), axis=1).sum()))


def search(home, grasp, radial, entry_m, reference, fk, solve, calibration, centre,
           radius, reach_bound_m, optics=None):
    """Shortest feasible sampled curve; never return a violating fallback.

    Scan control lifts 10 mm apart (the spacing of single_arc.least_lift) in
    increasing geometric length; refine the first feasible rung to 1 mm. The ceiling
    is a necessary reach bound (reach_bound_m), not single_arc.MAX_LIFT_M.
    Failure is a numerical search rejection, not a proof that arbitrary
    curves/other orientation schedules cannot work.
    """
    from single_arc import controls, bezier, sample_approach
    from constrained_wrist_ik import POSITION_TOL_M
    poses = [fk(q) for q in reference]
    tips, rotations = np.array([p for p, _ in poses]), np.array([r for _, r in poses])
    corridor = Corridor.from_reference(tips, rotations, centre, radial, radius,
                                       calibration['optical_reserve_m'], optics)
    # The first joint pose is an exact, shared boundary condition. An optical
    # violation there cannot be repaired by another lift or another IK branch.
    start_d = float((np.asarray(centre) - tips[0]) @ radial)
    start_clearance, _ = planes(tips[:1], rotations[:1], centre, radius, optics)
    start_required = np.array([np.interp(start_d, corridor.distance, corridor.required[:, j])
                               for j in range(4)])
    if np.any(start_clearance[0] < start_required):
        return None, 'fixed_start_violates_robust_corridor', dict(
            satisfied=False, mode='shortest_optical_corridor', candidates=[],
            reference_shape=shape(tips, grasp),
            fixed_start_slack_mm=((start_clearance[0] - start_required) * 1000).tolist())
    # At u=1/3, lift sensitivity is maximal (B1/2+B2 = 40/81).
    test = bezier(controls(home, grasp, radial, 0., entry_m), [1/3])[0]
    zmax = np.sqrt(max(0., reach_bound_m**2 - float(test[:2] @ test[:2])))
    upper = max(0., (zmax - test[2]) / (40/81))
    lifts = np.r_[np.arange(0., upper, .01), upper]
    geometry = []
    for lift in lifts:
        positions, _ = sample_approach(home, grasp, radial, lift, entry_m)
        geometry.append((float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()), float(lift)))
    rows = []
    kept = None

    def check(lift):
        nonlocal kept
        result, why = solve(lift)
        row = dict(lift_mm=lift*1000, ik_ok=result is not None, reason=why)
        if result is not None:
            path, entry_i = result
            poses = [fk(q) for q in path]
            p, r = np.array([p for p, _ in poses]), np.array([r for _, r in poses])
            row.update(shape(p, grasp), corridor=corridor.evaluate(p, r, endpoint_tolerance_m=POSITION_TOL_M),
                       wrist_range_rad=np.ptp(path[:, [3, 5]], axis=0).tolist(),
                       wrist_gate=bool(np.all(np.ptp(path[:, [3, 5]], axis=0)
                                              <= calibration['wrist_range_rad'])))
            if row['corridor']['ok'] and row['wrist_gate']:
                if kept is None or row['length_m'] < kept[2]['length_m']:
                    kept = (path, entry_i, row)
        rows.append(row)
        return result is not None and row['corridor']['ok'] and row['wrist_gate']

    for _, lift in sorted(geometry):
        if check(lift):
            lo, hi = max(0., lift - .01), lift
            while hi - lo > .001:
                mid = (lo + hi) / 2
                if check(mid):
                    hi = mid
                else:
                    lo = mid
            break
    report = dict(satisfied=kept is not None, mode='shortest_optical_corridor',
                  reference_shape=shape(tips, grasp), search_upper_lift_mm=upper*1000,
                  reference_source='same_seed_v7_approach_legs', candidates=rows)
    if kept is None:
        return None, 'no_feasible_corridor_candidate_on_search_grid', report
    report.update(selected=kept[2])
    return kept[:2], 'shortest_optical_corridor', report
