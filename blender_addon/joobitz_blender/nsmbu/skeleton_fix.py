"""Pure-Python Skeleton Axis Fixer — replaces manual `fix_skeleton.py` automatically inside Blender!"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class SkeletonFixOptions:
    straighten_legs: bool = False
    pelvis_height: Optional[float] = None
    lift_y: float = 0.0
    gimbal_nudge_deg: float = 0.0


def euler_xyz_to_mat3(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def mat3_to_euler_xyz(R: np.ndarray) -> List[float]:
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-6:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        rz = 0.0
    return [rx, ry, rz]


def bone_local_mat4(bone) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    rx, ry, rz = bone.rotation_euler()
    R = euler_xyz_to_mat3(rx, ry, rz)
    S = np.diag([float(bone.scale[0]), float(bone.scale[1]), float(bone.scale[2])])
    M[:3, :3] = R @ S
    M[:3, 3] = [float(bone.translation[0]), float(bone.translation[1]), float(bone.translation[2])]
    return M


def compute_world_mats(bones: list) -> List[np.ndarray]:
    n = len(bones)
    world: List[Optional[np.ndarray]] = [None] * n

    def resolve(i: int) -> np.ndarray:
        if world[i] is not None:
            return world[i]
        b = bones[i]
        loc = bone_local_mat4(b)
        if b.parent is not None and 0 <= b.parent < n and b.parent != i:
            w = resolve(b.parent) @ loc
        else:
            w = loc
        world[i] = w
        return w

    for idx in range(n):
        resolve(idx)
    return world  # type: ignore


def recompute_inverse_bind(skeleton) -> None:
    world = compute_world_mats(skeleton.bones)
    for i, b in enumerate(skeleton.bones):
        inv = np.linalg.inv(world[i])
        b.inverse_bind = [
            [float(inv[0, 0]), float(inv[0, 1]), float(inv[0, 2]), float(inv[0, 3])],
            [float(inv[1, 0]), float(inv[1, 1]), float(inv[1, 2]), float(inv[1, 3])],
            [float(inv[2, 0]), float(inv[2, 1]), float(inv[2, 2]), float(inv[2, 3])],
            [0.0, 0.0, 0.0, 1.0],
        ]


def fix_model_skeleton(model, ref_skeleton, opts: SkeletonFixOptions) -> Dict[str, int]:
    """Aligns every matching bone's local axes to `ref_skeleton` while preserving custom world positions."""
    ref_world = compute_world_mats(ref_skeleton.bones)
    ref_rot_by_name: Dict[str, np.ndarray] = {}
    for i, rb in enumerate(ref_skeleton.bones):
        R = ref_world[i][:3, :3].copy()
        # Orthonormalize
        u, _, vt = np.linalg.svd(R)
        R = u @ vt
        if np.linalg.det(R) < 0:
            u[:, -1] *= -1
            R = u @ vt
        ref_rot_by_name[rb.name] = R

    cur_world = compute_world_mats(model.skeleton.bones)
    n = len(model.skeleton.bones)

    # Optionally lift entire model (bones + vertices) vertically
    if abs(opts.lift_y) > 1e-6:
        for i in range(n):
            cur_world[i][1, 3] += opts.lift_y
        for vb in model.vertex_buffers:
            p_attr = vb.attr("_p0")
            if p_attr is not None:
                p_attr.values[:, 1] += opts.lift_y

    # Optionally override pelvis (skl_root) Y height
    if opts.pelvis_height is not None:
        for i, b in enumerate(model.skeleton.bones):
            if b.name == "skl_root":
                cur_world[i][1, 3] = opts.pelvis_height

    # Optional leg straightening along bone X axis (without moving mesh)
    if opts.straighten_legs:
        by_name = {b.name: i for i, b in enumerate(model.skeleton.bones)}
        for chain in (("leg_l1", "leg_l2", "ankle_l1"), ("leg_r1", "leg_r2", "ankle_r1")):
            if all(k in by_name for k in chain):
                i0, i1, i2 = by_name[chain[0]], by_name[chain[1]], by_name[chain[2]]
                p0 = cur_world[i0][:3, 3]
                p1 = cur_world[i1][:3, 3]
                p2 = cur_world[i2][:3, 3]
                d1 = float(np.linalg.norm(p1 - p0))
                d2 = float(np.linalg.norm(p2 - p1))
                cur_world[i1][:3, 3] = p0 + np.array([0.0, -d1, 0.0])
                cur_world[i2][:3, 3] = p0 + np.array([0.0, -(d1 + d2), 0.0])

    # Build target world transforms: reference rotation + custom world position!
    aligned = 0
    new_world: List[np.ndarray] = [np.eye(4, dtype=np.float64) for _ in range(n)]
    for i, b in enumerate(model.skeleton.bones):
        pos = cur_world[i][:3, 3].copy()
        if b.name in ref_rot_by_name:
            R = ref_rot_by_name[b.name].copy()
            aligned += 1
        elif b.parent is not None and 0 <= b.parent < i:
            R = new_world[b.parent][:3, :3].copy()
        else:
            R = cur_world[i][:3, :3].copy()
        if opts.gimbal_nudge_deg > 1e-5 and abs(abs(R[2, 0]) - 1.0) < 0.02:
            ang = math.radians(opts.gimbal_nudge_deg)
            R = R @ euler_xyz_to_mat3(0.0, ang, 0.0)
        W = np.eye(4, dtype=np.float64)
        W[:3, :3] = R
        W[:3, 3] = pos
        new_world[i] = W

    # Recover local TRS from target world transforms
    for i, b in enumerate(model.skeleton.bones):
        if b.parent is not None and 0 <= b.parent < n and b.parent != i:
            loc = np.linalg.inv(new_world[b.parent]) @ new_world[i]
        else:
            loc = new_world[i]
        b.translation = [float(loc[0, 3]), float(loc[1, 3]), float(loc[2, 3])]
        b.rotation = ("Euler", mat3_to_euler_xyz(loc[:3, :3]))
        b.scale = [1.0, 1.0, 1.0]

    recompute_inverse_bind(model.skeleton)
    return {"bones_aligned": aligned, "total_bones": n}
