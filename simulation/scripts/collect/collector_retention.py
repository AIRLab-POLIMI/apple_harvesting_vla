"""Passive end-of-attempt fruit geometry diagnostics, independent of success.

USD supplies body-local geometry and scale, not the live fruit pose. PhysX
root position/quaternion supply the live pose. This module never steps the
environment, mutates poses, consumes randomness or changes containment rules.
The reconstructed centre is the mesh AABB centre, not the centre of mass.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def rotate_wxyz(quaternion, vector):
    q = np.asarray(quaternion, dtype=float)
    v = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(q))
    if q.shape != (4,) or v.shape != (3,) or not np.isfinite(q).all() or norm < 1e-8:
        raise ValueError('invalid fruit pose')
    q = q / norm
    t = 2 * np.cross(q[1:], v)
    return v + q[0] * t + np.cross(q[1:], t)


def signed_margin(point, bounds):
    return {axis: float(min(point[i]-bounds[axis][0],bounds[axis][1]-point[i]))
            for i,axis in enumerate('xyz')}


def body_geometry(stage, body_path):
    """Calibrate geometry relative to the *rigid body*, including spawn scale.

    Transform mesh vertices into the body's native frame, then apply its world
    scale once. Avoid aligned USD world bounds: rotating an already aligned
    bounding box back can inflate the local extent. Reject sheared/mirrored
    transforms instead of inventing a body frame.
    """
    from pxr import Usd, UsdGeom
    body=stage.GetPrimAtPath(body_path)
    if not body.IsValid():
        raise ValueError(f'body prim absent: {body_path}')
    xf=UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(body)
    linear=np.asarray(xf,dtype=float)[:3,:3]
    scale=np.linalg.norm(linear,axis=1)
    if np.any(scale < 1e-12) or np.linalg.det(linear) <= 0:
        raise ValueError('degenerate or mirrored body scale')
    rotation=linear/scale[:,None]
    if not np.allclose(rotation@rotation.T,np.eye(3),atol=1e-6):
        raise ValueError('sheared body geometry is not supported by this diagnostic')
    inverse=xf.GetInverse()
    lo=np.full(3,np.inf); hi=np.full(3,-np.inf); meshes=0
    cache=UsdGeom.XformCache(Usd.TimeCode.Default())
    for prim in Usd.PrimRange(body):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        points=UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if points is None or len(points)==0:
            continue
        vertices=np.asarray(points,dtype=float)
        local=np.asarray(cache.GetLocalToWorldTransform(prim)*inverse,dtype=float)
        native=vertices@local[:3,:3]+local[3,:3]
        metric=native*scale
        lo=np.minimum(lo,metric.min(axis=0));hi=np.maximum(hi,metric.max(axis=0))
        meshes+=1
    if not meshes or not np.isfinite([lo,hi]).all():
        raise ValueError('no finite fruit mesh vertices')
    return dict(body_prim_path=str(body_path),usd_body_scale_to_world=scale.tolist(),
        body_local_min_m=lo.tolist(),body_local_max_m=hi.tolist(),
        mesh_aabb_center_body_m=((lo+hi)/2).tolist(),
        mesh_aabb_half_extents_m=((hi-lo)/2).tolist(),
        mesh_count=meshes,center_definition='USD mesh-vertex AABB centre in scaled rigid-body local frame')


def snapshot(base_cfg, names, nominal_geometry, bucket_names):
    from pxr import Gf, Usd, UsdGeom
    from piper_harvest_lab import apple_utils
    stage=base_cfg.get_current_stage()
    if stage is None:
        raise ValueError('no USD stage')
    bucket=stage.GetPrimAtPath(apple_utils.BUCKET_PRIM_PATH)
    if not bucket.IsValid():
        raise ValueError('no bucket prim')
    bounds=apple_utils._derive_bucket_inner_bounds_local(base_cfg)
    transform=UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(bucket)
    inverse=transform.GetInverse()
    constraints={c.apple_name:c for c in base_cfg._d6_constraints}
    output=dict(schema_version=1,bucket_prim_path=apple_utils.BUCKET_PRIM_PATH,
        bucket_local_to_world_gf_row_matrix=np.asarray(transform,dtype=float).tolist(),
        bucket_inner_bounds_local_m=bounds, counted_bucket_names=sorted(bucket_names),
        score_semantics='Diagnostic only. Mesh-centre containment is not a replacement success criterion.',
        apples=[])
    for name in names:
        entry=dict(name=name,nominal_geometry=nominal_geometry[name],in_bucket_counted=name in bucket_names)
        try:
            c=constraints[name]
            pos=c.apple.data.root_pos_w[0].detach().cpu().numpy().astype(float)
            quat=c.apple.data.root_quat_w[0].detach().cpu().numpy().astype(float)
            body_path=str(c.apple.root_physx_view.prim_paths[0])
            declared=getattr(c,'apple_body_prim_path',None)
            entry.update(attached=bool(c.attached),root_world_m=pos.tolist(),
                root_quaternion_wxyz=quat.tolist(),constraint_body_path=declared,
                physics_body_path=body_path)
            if declared and body_path!=str(declared):
                raise ValueError('constraint and PhysX rigid-body paths differ')
            geometry=body_geometry(stage,body_path)
            centre=pos+rotate_wxyz(quat,geometry['mesh_aabb_center_body_m'])
            local_root=np.asarray(inverse.Transform(Gf.Vec3d(*pos)),dtype=float)
            local_center=np.asarray(inverse.Transform(Gf.Vec3d(*centre)),dtype=float)
            entry.update(geometry=geometry,mesh_aabb_center_world_m=centre.tolist(),
                root_bucket_local_m=local_root.tolist(),mesh_aabb_center_bucket_local_m=local_center.tolist(),
                root_signed_inside_margin_m=signed_margin(local_root,bounds),
                mesh_center_signed_inside_margin_m=signed_margin(local_center,bounds))
        except Exception as exc:
            entry['diagnostic_error']=f'{type(exc).__name__}: {exc}'
        output['apples'].append(entry)
    return output


def write_snapshot(output_dir, episode, frame, base_cfg, names, nominal_geometry, bucket_names):
    """Diagnostic failures are logged, and never affect collection acceptance."""
    path=Path(output_dir)/'retention_geometry'/f'ep{episode:04d}.json'
    try:
        data=snapshot(base_cfg,names,nominal_geometry,bucket_names)
        data.update(episode=int(episode),last_recorded_frame=int(frame))
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x') as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write('\n')
        errors=sum('diagnostic_error' in a for a in data['apples'])
        print(f'[EP {episode}] RETENTION_GEOMETRY apples={len(names)} errors={errors} path={path}')
    except Exception as exc:
        print(f'[EP {episode}] RETENTION_GEOMETRY unavailable: {type(exc).__name__}: {exc}')
