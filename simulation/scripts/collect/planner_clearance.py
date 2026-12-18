"""Read-only CPU sphere/AABB validation of Cartesian IK lines.

Uses the same URDF and spheres as the planner. Checks interpolated joint poses
against static obstacles; compliant fruit remain physical, rather than rigid
planner obstacles. Failure triggers the cuRobo fallback.
"""
from pathlib import Path
import numpy as np
import pinocchio as pin
import yaml


class PlannerClearance:
    def __init__(self, urdf, config, obstacles, base, margin=0.001, step_rad=0.01):
        self.model = pin.buildModelFromUrdf(str(urdf))
        self.data = self.model.createData()
        kin = yaml.safe_load(Path(config).read_text())['robot_cfg']['kinematics']
        assert kin.get('collision_sphere_buffer', 0.) == 0.
        self.spheres = [(self.model.getFrameId(link), np.asarray(s['center']), float(s['radius']))
                        for link, rows in kin['collision_spheres'].items() for s in rows]
        obs = [o for o in obstacles if o.get('enabled', True)]
        self.centers = np.asarray([o['pos'] for o in obs], dtype=float).reshape(-1, 3)
        self.half = np.asarray([o['dims'] for o in obs], dtype=float).reshape(-1, 3) / 2
        self.names = [o['name'] for o in obs]
        self.base = np.asarray(base)
        self.margin = float(margin)
        self.step_rad = float(step_rad)

    def minimum(self, q):
        if not self.names:
            return float('inf'), None
        pin.framesForwardKinematics(self.model, self.data, np.asarray(q, dtype=float))
        best = (float('inf'), None)
        for fid, local, radius in self.spheres:
            xf = self.data.oMf[fid]
            center = xf.translation + xf.rotation @ local + self.base
            gaps = np.linalg.norm(np.maximum(np.abs(center - self.centers) - self.half, 0), axis=1) - radius
            j = int(gaps.argmin())
            if gaps[j] < best[0]:
                best = float(gaps[j]), self.names[j]
        return best

    def __call__(self, path, tag):
        points = np.asarray(path, dtype=float)
        if points.ndim != 2 or points.shape[1] != 6 or not np.isfinite(points).all():
            return f'{tag}: invalid joint path'
        if not len(points):
            return f'{tag}: empty joint path'
        samples = [points[0]]
        for a, b in zip(points[:-1], points[1:]):
            n = max(1, int(np.ceil(np.max(np.abs(b-a)) / self.step_rad)))
            samples.extend(a + (b-a)*k/n for k in range(1, n+1))
        for q in samples:
            gap, obstacle = self.minimum(q)
            if gap < self.margin:
                return f'{tag}: gap={gap*1000:.2f}mm < {self.margin*1000:.2f}mm obstacle={obstacle}'
        return None
