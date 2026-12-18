"""Opt-in transport geometry (--natural_approach); orientation reference and retimer stay put.

This module draws a spatial quintic, not a minimum-jerk time law. Its final
three controls lie on the grasp line with equal spacing: the join is
C2 in space and has a nonzero tangent. No control rises above the endpoint
height range. The cuRobo plan of the leg supplies the wrist orientation
reference and endpoint; only its Cartesian transport path is replaced.

collector_cli blocks recording with this candidate; it can only be inspected.
The C2 property concerns the ideal Cartesian curve; it does not certify the
joint-space join to the final grasp line.
"""
from __future__ import annotations

import math
import time
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SAMPLE_M = .002
HANDLE_M = .010
ANCHOR_TRIGGER_RAD = .12
# One leader point is 1 degree on j4 and 1.8 degrees on j6.
# This is a transport-only check, not a check of the full pick.
WRIST_RANGE_RAD = np.deg2rad([14.513870, 7.937782 * 1.8])


def controls(start, end, tangent):
    start, end, tangent = (np.asarray(v, dtype=float) for v in (start, end, tangent))
    length = float(np.linalg.norm(end-start))
    norm = float(np.linalg.norm(tangent))
    if length < 1e-6 or norm < 1e-9 or not all(np.all(np.isfinite(v)) for v in (start,end,tangent)):
        raise ValueError('natural_short_or_invalid_transport')
    tangent = tangent/norm
    # The grasp line is expected horizontal; reject a tilted line instead of
    # quietly altering its orientation or its height.
    if abs(tangent[2]) > 1e-6:
        raise ValueError('natural_requires_horizontal_final_line')
    handle = min(HANDLE_M, length/10)
    return np.array([start, start+(end-start)/5, start+2*(end-start)/5,
                     end-2*handle*tangent, end-handle*tangent, end])


def sample(start, end, tangent, spacing=SAMPLE_M):
    c=controls(start,end,tangent)
    length=float(np.sum(np.linalg.norm(np.diff(c,axis=0),axis=1)))
    t=np.linspace(0.,1.,max(65,int(np.ceil(length/spacing))*4+1))
    b=np.array([math.comb(5,j)*(1-t)**(5-j)*t**j for j in range(6)]).T@c
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(b,axis=0),axis=1))]
    u=np.linspace(0.,s[-1],max(2,int(np.ceil(s[-1]/spacing))+1))
    p=np.column_stack([np.interp(u,s,b[:,j]) for j in range(3)])
    p[0],p[-1]=np.asarray(start),np.asarray(end)
    return p,u/u[-1]


def plan(reference, end, tangent, fk, pose_solver, *, anchor_trigger=ANCHOR_TRIGGER_RAD):
    """Return (path or None, audit). `pose_solver(p,R,seed,anchor)` is bounded IK.

    Reference orientations are interpolated against normalized Cartesian travel
    of the unchanged cuRobo plan. They are absolute rotations, not accumulated aim
    increments. A failed candidate is never returned as a partly modified path.
    """
    started=time.monotonic();ref=np.asarray(reference,dtype=float)
    audit=dict(mode='fallback',reason='natural_invalid_reference',ik_calls=0,
               orientation_reference='profile planner, normalized TCP arclength',anchor_at=None)
    if ref.ndim!=2 or ref.shape[1]!=6 or len(ref)<2:return None,audit
    poses=[fk(q) for q in ref]
    ref_p=np.asarray([p for p,_ in poses]);rot=np.asarray([r for _,r in poses])
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(ref_p,axis=0),axis=1))]
    keep=np.r_[True,np.diff(s)>1e-10]
    # Include the exact final orientation even on a duplicated final position.
    rot=rot[keep];s=s[keep];rot[-1]=poses[-1][1]
    if len(s)<2 or s[-1]<1e-6:return None,audit
    try:p,u=sample(ref_p[0],end,tangent)
    except ValueError as exc:
        audit['reason']=str(exc);return None,audit
    wanted=Slerp(s/s[-1],Rotation.from_matrix(rot))(u).as_matrix()
    q=ref[0].copy();path=[q.copy()];anchor=None;aim_errors=[];max_tip=0.
    for i in range(1,len(p)):
        if anchor is None and abs(float(q[4]))<anchor_trigger:
            anchor=q.copy();audit['anchor_at']=i
        candidate,why=pose_solver(p[i],wanted[i],q,anchor)
        audit['ik_calls']+=1
        if candidate is None:
            audit['reason']=f'{why} at waypoint {i}/{len(p)-1}';break
        actual,r=fk(candidate)
        perr=float(np.linalg.norm(actual-p[i]))
        rerr=float(np.linalg.norm(Rotation.from_matrix(wanted[i]@r.T).as_rotvec()))
        if perr>2e-4 or rerr>.05:
            audit['reason']=f'natural_pose residual={perr*1000:.6f}mm/{np.rad2deg(rerr):.6f}deg';break
        if np.max(np.abs(candidate-q))>.15:
            audit['reason']=f'natural_branch_jump waypoint={i}';break
        path.append(candidate.copy());q=candidate
        max_tip=max(max_tip,perr);aim_errors.append(np.rad2deg(rerr))
    else:
        result=np.asarray(path)
        wrist=np.ptp(result[:,[3,5]],axis=0)
        if np.any(wrist>WRIST_RANGE_RAD+1e-8):
            audit['reason']=f'natural_wrist_range points={np.rad2deg(wrist)/[1.,1.8]}'
        else:
            audit.update(mode='natural',reason='ok',waypoints=len(path),
                         max_tip_error_mm=max_tip*1000,
                         aim_error_deg=dict(median=float(np.median(aim_errors)),p95=float(np.percentile(aim_errors,95)),max=float(max(aim_errors))),
                         wrist_range_points=(np.rad2deg(wrist)/[1.,1.8]).tolist(),
                         planning_seconds=time.monotonic()-started)
            return result,audit
    audit['planning_seconds']=time.monotonic()-started
    return None,audit
