//! Native Rust skeleton axis alignment & coordinate-system fixer (replaces `fix_skeleton.py`!).
//!
//! Aligns a custom character's skeleton local bone axes to a vanilla NSMBU DX reference
//! skeleton (e.g. Peach, Mario, Luigi, Toad, Toadette) while keeping every joint's custom
//! world position and proportions, optionally straightening bent legs, adjusting pelvis
//! height / model lift, nudging gimbal-lock-prone bones, inserting missing `*_all_root`,
//! and recomputing exact inverse bind matrices & smooth/rigid matrix palettes.

use super::{Bone, BoneRotation, Model, Skeleton, anim::compute_rest_world_matrices};
use glam::{EulerRot, Mat3, Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkeletonFixOptions {
    /// Convert vertices, normals, and bones from Blender Z-up to NSMBU DX Y-up.
    pub convert_z_up_to_y_up: bool,
    /// Tilt gimbal-lock-prone bones (|pitch| ~ 90 deg) by this many degrees (0.0 = off).
    pub gimbal_nudge_deg: f32,
    /// Straighten leg chains (`leg_l1->leg_l2->ankle_l1` and `leg_r1->leg_r2->ankle_r1`)
    /// along each leg bone's X axis without touching mesh vertices.
    pub straighten_legs: bool,
    /// Optional target Y height for `skl_root` (e.g. 6.64 for Toad slot) without moving other joints.
    pub pelvis_height: Option<f32>,
    /// Raise the entire rig (all bones + all mesh positions) by this Y offset.
    pub lift_y: f32,
    /// Insert the reference's top root bone (e.g. `peach_all_root` / `mario_all_root`) above `skl_root` if missing.
    pub insert_top_root: bool,
}

impl Default for SkeletonFixOptions {
    fn default() -> Self {
        Self {
            convert_z_up_to_y_up: false,
            gimbal_nudge_deg: 0.0,
            straighten_legs: false,
            pelvis_height: None,
            lift_y: 0.0,
            insert_top_root: true,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SkeletonFixReport {
    pub bones_aligned: usize,
    pub custom_bones_inherited: Vec<String>,
    pub nudged_bones: Vec<String>,
    pub inserted_top_root: Option<String>,
    pub legs_straightened: bool,
}

/// Aligns `model`'s skeleton to `reference`'s local bone axes while preserving `model`'s proportions.
pub fn fix_model_skeleton(
    model: &mut Model,
    reference: &Skeleton,
    opts: &SkeletonFixOptions,
) -> SkeletonFixReport {
    let mut report = SkeletonFixReport::default();

    // Z-up -> Y-up basis matrix: (x, y, z) -> (x, z, -y)
    let c_mat = if opts.convert_z_up_to_y_up {
        Mat3::from_cols(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
    } else {
        Mat3::IDENTITY
    };

    // 1. Reference world rotations
    let ref_world_mats = compute_rest_world_matrices(reference);
    let mut ref_world_rot: HashMap<String, Mat3> = HashMap::new();
    for (i, b) in reference.bones.iter().enumerate() {
        let (_, r, _) = ref_world_mats[i].to_scale_rotation_translation();
        ref_world_rot.insert(b.name.clone(), Mat3::from_quat(r));
    }
    let ref_top = reference
        .bones
        .first()
        .map(|b| b.name.clone())
        .filter(|n| n != "skl_root");

    // 2. Character current world positions (converted to Y-up if requested)
    let old_world = compute_rest_world_matrices(&model.skeleton);
    let mut pos: HashMap<String, Vec3> = HashMap::new();
    let mut parent_name: HashMap<String, Option<String>> = HashMap::new();
    for (i, b) in model.skeleton.bones.iter().enumerate() {
        let p = old_world[i].w_axis.truncate();
        pos.insert(b.name.clone(), c_mat * p);
        parent_name.insert(
            b.name.clone(),
            b.parent
                .and_then(|pi| model.skeleton.bones.get(pi))
                .map(|pb| pb.name.clone()),
        );
    }

    // 3. Optionally convert mesh positions & normals from Z-up to Y-up and apply lift_y
    if opts.convert_z_up_to_y_up || opts.lift_y.abs() > 1e-6 {
        for vb in &mut model.vertex_buffers {
            for attr in &mut vb.attributes {
                if attr.name.starts_with("_p") {
                    for v in &mut attr.values {
                        let p = c_mat * Vec3::new(v[0], v[1], v[2]) + Vec3::new(0.0, opts.lift_y, 0.0);
                        v[0] = p.x;
                        v[1] = p.y;
                        v[2] = p.z;
                    }
                } else if attr.name.starts_with("_n")
                    || attr.name.starts_with("_t")
                    || attr.name.starts_with("_b")
                {
                    if opts.convert_z_up_to_y_up {
                        for v in &mut attr.values {
                            let n = (c_mat * Vec3::new(v[0], v[1], v[2])).normalize_or_zero();
                            v[0] = n.x;
                            v[1] = n.y;
                            v[2] = n.z;
                        }
                    }
                }
            }
        }
    }

    // 4. Compute new world orientations matching reference local rotations
    let rad = opts.gimbal_nudge_deg.to_radians();
    let nudge_rot = if rad.abs() > 1e-6 {
        Mat3::from_rotation_x(rad) * Mat3::from_rotation_y(rad) * Mat3::from_rotation_z(rad)
    } else {
        Mat3::IDENTITY
    };

    let ref_rot_of = |start: Option<&str>| -> Mat3 {
        let mut cur = start;
        while let Some(nm) = cur {
            if let Some(&r) = ref_world_rot.get(nm) {
                return r;
            }
            cur = parent_name.get(nm).and_then(|o| o.as_deref());
        }
        Mat3::IDENTITY
    };

    let mut new_rot: HashMap<String, Mat3> = HashMap::new();
    // Process in topological order (parents before children)
    let order = topological_order(&model.skeleton);
    for &idx in &order {
        let bone = &model.skeleton.bones[idx];
        let p_name = bone
            .parent
            .and_then(|pi| model.skeleton.bones.get(pi))
            .map(|pb| pb.name.as_str());
        let p_rot = p_name
            .and_then(|pn| new_rot.get(pn).copied())
            .unwrap_or(Mat3::IDENTITY);

        if let Some(&ref_r) = ref_world_rot.get(&bone.name) {
            let ref_parent_r = ref_rot_of(p_name);
            let mut local_r = ref_parent_r.transpose() * ref_r;
            // Gimbal lock check: |R[2][0]| ~ 1 or |R[0][2]| ~ 1
            let r20 = local_r.x_axis.z.abs();
            let r02 = local_r.z_axis.x.abs();
            if opts.gimbal_nudge_deg.abs() > 1e-6
                && ((r20 - 1.0).abs() < 1e-4 || (r02 - 1.0).abs() < 1e-4)
            {
                local_r = local_r * nudge_rot;
                report.nudged_bones.push(bone.name.clone());
            }
            new_rot.insert(bone.name.clone(), p_rot * local_r);
            report.bones_aligned += 1;
        } else {
            // Custom bone not in reference: inherit parent's axes (local identity rotation)
            new_rot.insert(bone.name.clone(), p_rot);
            report.custom_bones_inherited.push(bone.name.clone());
        }
    }

    // 5. Optional leg straightening along bone X axis
    if opts.straighten_legs {
        for side in ['l', 'r'] {
            let hip = format!("leg_{side}1");
            let knee = format!("leg_{side}2");
            let ankle = format!("ankle_{side}1");
            if let (Some(&h), Some(&k), Some(&a), Some(&r_hip)) = (
                pos.get(&hip),
                pos.get(&knee),
                pos.get(&ankle),
                new_rot.get(&hip),
            ) {
                let x_axis = r_hip.x_axis;
                if x_axis.y.abs() > 1e-5 {
                    let s_knee = (k.y - h.y) / x_axis.y;
                    let s_ank = (a.y - h.y) / x_axis.y;
                    pos.insert(knee, h + x_axis * s_knee);
                    pos.insert(ankle, h + x_axis * s_ank);
                    report.legs_straightened = true;
                }
            }
        }
    }

    // 6. Optional lift & pelvis height
    if opts.lift_y.abs() > 1e-6 {
        for p in pos.values_mut() {
            p.y += opts.lift_y;
        }
    }
    if let Some(py) = opts.pelvis_height {
        if let Some(p) = pos.get_mut("skl_root") {
            p.y = py;
        }
    }

    // 7. Recompute local TRS for every bone (stored as EulerXYZ radians, exact NSMBU DX convention)
    let mut new_world: HashMap<String, Mat4> = HashMap::new();
    for b in &model.skeleton.bones {
        let r = new_rot.get(&b.name).copied().unwrap_or(Mat3::IDENTITY);
        let p = pos.get(&b.name).copied().unwrap_or(Vec3::ZERO);
        let w = Mat4::from_mat3(r) * Mat4::IDENTITY;
        let w = Mat4::from_cols(
            w.x_axis,
            w.y_axis,
            w.z_axis,
            p.extend(1.0),
        );
        new_world.insert(b.name.clone(), w);
    }

    for i in 0..model.skeleton.bones.len() {
        let name = model.skeleton.bones[i].name.clone();
        let w = new_world[&name];
        let pw = model.skeleton.bones[i]
            .parent
            .and_then(|pi| model.skeleton.bones.get(pi))
            .map(|pb| new_world[&pb.name])
            .unwrap_or(Mat4::IDENTITY);
        let local = pw.inverse() * w;
        let (s, q, t) = local.to_scale_rotation_translation();
        let (rz, ry, rx) = q.to_euler(EulerRot::ZYX);
        let b = &mut model.skeleton.bones[i];
        b.translation = t.to_array();
        b.rotation = BoneRotation::Euler([rx, ry, rz]);
        b.scale = [
            if (s.x - 1.0).abs() < 1e-4 { 1.0 } else { s.x },
            if (s.y - 1.0).abs() < 1e-4 { 1.0 } else { s.y },
            if (s.z - 1.0).abs() < 1e-4 { 1.0 } else { s.z },
        ];
        b.flags = (b.flags & !(0b0111 << 12)) | (1 << 12); // EulerXYZ
    }

    // 8. Optionally wrap root in reference's `*_all_root` if missing
    if opts.insert_top_root {
        if let Some(ref top_name) = ref_top {
            let has_top = model
                .skeleton
                .bones
                .first()
                .map(|b| b.name == *top_name || b.name.ends_with("_all_root"))
                .unwrap_or(false);
            if !has_top && !model.skeleton.bones.is_empty() {
                let mut root_bone = Bone::new(top_name.clone(), None);
                root_bone.visible = true;
                // Shift all parent indices +1 and attach old roots to 0
                for b in &mut model.skeleton.bones {
                    b.parent = match b.parent {
                        Some(p) => Some(p + 1),
                        None => Some(0),
                    };
                }
                model.skeleton.bones.insert(0, root_bone);
                // Shift shape bone references & palettes +1
                for idx in &mut model.skeleton.smooth_bones {
                    *idx += 1;
                }
                for idx in &mut model.skeleton.rigid_bones {
                    *idx += 1;
                }
                for shp in &mut model.shapes {
                    shp.bone_index += 1;
                }
                report.inserted_top_root = Some(top_name.clone());
            }
        }
    }

    // 9. Recompute exact inverse bind matrices for all smooth bones
    recompute_inverse_bind_matrices(&mut model.skeleton);

    report
}

/// Recomputes row-major 4x4 `inverse_bind` matrices for every bone from its current rest world pose
/// and rebuilds `smooth_bones` / `rigid_bones` indices consistently.
pub fn recompute_inverse_bind_matrices(skeleton: &mut Skeleton) {
    let world = compute_rest_world_matrices(skeleton);
    for (i, b) in skeleton.bones.iter_mut().enumerate() {
        let inv = world[i].inverse();
        let cols = inv.to_cols_array_2d();
        // Convert column-major Mat4 to row-major 4x4 stored in BFRES
        let row_major = [
            [cols[0][0], cols[1][0], cols[2][0], cols[3][0]],
            [cols[0][1], cols[1][1], cols[2][1], cols[3][1]],
            [cols[0][2], cols[1][2], cols[2][2], cols[3][2]],
            [0.0, 0.0, 0.0, 1.0],
        ];
        b.inverse_bind = Some(row_major);
    }

    // Ensure every bone's smooth/rigid index matches the palette arrays.
    for b in &mut skeleton.bones {
        b.smooth_matrix_index = -1;
        b.rigid_matrix_index = -1;
    }
    if skeleton.smooth_bones.is_empty() && !skeleton.bones.is_empty() {
        skeleton.smooth_bones = (0..skeleton.bones.len() as u16).collect();
    }
    for (pi, &bi) in skeleton.smooth_bones.iter().enumerate() {
        if let Some(b) = skeleton.bones.get_mut(bi as usize) {
            b.smooth_matrix_index = pi as i16;
        }
    }
    let smooth_len = skeleton.smooth_bones.len() as i16;
    for (ri, &bi) in skeleton.rigid_bones.iter().enumerate() {
        if let Some(b) = skeleton.bones.get_mut(bi as usize) {
            b.rigid_matrix_index = smooth_len + ri as i16;
        }
    }
}

fn topological_order(skeleton: &Skeleton) -> Vec<usize> {
    let n = skeleton.bones.len();
    let mut visited = vec![false; n];
    let mut out = Vec::with_capacity(n);

    fn visit(i: usize, skel: &Skeleton, visited: &mut [bool], out: &mut Vec<usize>) {
        if visited[i] {
            return;
        }
        visited[i] = true;
        if let Some(p) = skel.bones[i].parent {
            if p < skel.bones.len() && p != i {
                visit(p, skel, visited, out);
            }
        }
        out.push(i);
    }

    for i in 0..n {
        visit(i, skeleton, &mut visited, &mut out);
    }
    out
}
