//! Animation sampling for FSKA (Skeletal), FMAA (Material/TexPattern/Visibility), and FVIS (Bone Visibility).

use super::{
    AnimCurve, BoneAnim, BoneRotation, BoneVisAnim, CurveInterpolation, CurveWrap, MaterialAnim,
    RotationMode, ScaleMode, SkeletalAnim, Skeleton,
};
use glam::{EulerRot, Mat4, Quat, Vec3};
use std::collections::HashMap;

/// Evaluates an `AnimCurve` at `frame`.
pub fn eval_curve(curve: &AnimCurve, frame: f32) -> f32 {
    if curve.frames.is_empty() || curve.keys.is_empty() {
        return 0.0;
    }
    if curve.frames.len() == 1 {
        return curve.keys[0][0];
    }

    let first = curve.frames[0];
    let last = *curve.frames.last().unwrap();
    let span = (last - first).max(1e-6);

    let f = if frame < first {
        match curve.pre_wrap {
            CurveWrap::Clamp => return curve.keys[0][0],
            CurveWrap::Repeat => first + (frame - first).rem_euclid(span),
            CurveWrap::Mirror => {
                let period = 2.0 * span;
                let p = (frame - first).rem_euclid(period);
                if p <= span {
                    first + p
                } else {
                    last - (p - span)
                }
            }
        }
    } else if frame >= last {
        match curve.post_wrap {
            CurveWrap::Clamp => return curve.keys.last().unwrap()[0],
            CurveWrap::Repeat => first + (frame - first).rem_euclid(span),
            CurveWrap::Mirror => {
                let period = 2.0 * span;
                let p = (frame - first).rem_euclid(period);
                if p <= span {
                    first + p
                } else {
                    last - (p - span)
                }
            }
        }
    } else {
        frame
    };

    // Binary search for segment `frames[i] <= f < frames[i+1]`
    let idx = match curve
        .frames
        .binary_search_by(|a| a.partial_cmp(&f).unwrap_or(std::cmp::Ordering::Less))
    {
        Ok(i) => i.min(curve.frames.len() - 1),
        Err(i) => i.saturating_sub(1),
    };

    let k = curve.keys[idx];
    if idx + 1 >= curve.frames.len() {
        return k[0];
    }
    let f0 = curve.frames[idx];
    let f1 = curve.frames[idx + 1];
    let dt = (f1 - f0).max(1e-6);
    let t = ((f - f0) / dt).clamp(0.0, 1.0);

    match curve.interpolation {
        CurveInterpolation::Hermite => {
            // BFRES stores cubic polynomial coefficients: c0 + c1*t + c2*t^2 + c3*t^3
            k[0] + t * (k[1] + t * (k[2] + t * k[3]))
        }
        CurveInterpolation::Linear => k[0] + k[1] * t,
        CurveInterpolation::StepInt | CurveInterpolation::StepBool => k[0],
    }
}

/// Converts a keyframe list `(frame, value)` into a linear `AnimCurve`.
pub fn make_linear_curve(target_offset: u32, keyframes: &[(f32, f32)]) -> AnimCurve {
    let mut frames = Vec::with_capacity(keyframes.len());
    let mut keys = Vec::with_capacity(keyframes.len());
    for i in 0..keyframes.len() {
        let (f, v) = keyframes[i];
        let delta = if i + 1 < keyframes.len() {
            keyframes[i + 1].1 - v
        } else {
            0.0
        };
        frames.push(f);
        keys.push([v, delta, 0.0, 0.0]);
    }
    AnimCurve {
        target_offset,
        interpolation: CurveInterpolation::Linear,
        pre_wrap: CurveWrap::Clamp,
        post_wrap: CurveWrap::Clamp,
        start_frame: frames.first().copied().unwrap_or(0.0),
        end_frame: frames.last().copied().unwrap_or(0.0),
        delta: 0.0,
        frames,
        keys,
    }
}

/// Converts a boolean keyframe list `(frame, visible)` into a `StepBool` `AnimCurve`.
pub fn make_step_bool_curve(target_offset: u32, keyframes: &[(f32, bool)]) -> AnimCurve {
    let mut frames = Vec::with_capacity(keyframes.len());
    let mut keys = Vec::with_capacity(keyframes.len());
    for &(f, v) in keyframes {
        frames.push(f);
        keys.push([if v { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0]);
    }
    AnimCurve {
        target_offset,
        interpolation: CurveInterpolation::StepBool,
        pre_wrap: CurveWrap::Clamp,
        post_wrap: CurveWrap::Clamp,
        start_frame: frames.first().copied().unwrap_or(0.0),
        end_frame: frames.last().copied().unwrap_or(0.0),
        delta: 0.0,
        frames,
        keys,
    }
}

/// Converts a bone's rest-pose local TRS to a `Mat4` (extrinsic XYZ = `Rz * Ry * Rx`).
pub fn bone_local_matrix(translation: [f32; 3], rotation: BoneRotation, scale: [f32; 3]) -> Mat4 {
    let q = match rotation {
        BoneRotation::Euler([x, y, z]) => Quat::from_euler(EulerRot::ZYX, z, y, x),
        BoneRotation::Quaternion([x, y, z, w]) => {
            let raw = Quat::from_xyzw(x, y, z, w);
            if raw.length_squared() > 1e-12 {
                raw.normalize()
            } else {
                Quat::IDENTITY
            }
        }
    };
    Mat4::from_scale_rotation_translation(Vec3::from(scale), q, Vec3::from(translation))
}

/// Computes world matrices for every bone in `skeleton` at rest pose.
pub fn compute_rest_world_matrices(skeleton: &Skeleton) -> Vec<Mat4> {
    let n = skeleton.bones.len();
    let mut world = vec![Mat4::IDENTITY; n];
    let mut done = vec![false; n];

    fn resolve(i: usize, skel: &Skeleton, world: &mut [Mat4], done: &mut [bool]) -> Mat4 {
        if done[i] {
            return world[i];
        }
        let b = &skel.bones[i];
        let local = bone_local_matrix(b.translation, b.rotation, b.scale);
        let w = match b.parent {
            Some(p) if p < skel.bones.len() && p != i => {
                resolve(p, skel, world, done) * local
            }
            _ => local,
        };
        world[i] = w;
        done[i] = true;
        w
    }

    for i in 0..n {
        resolve(i, skeleton, &mut world, &mut done);
    }
    world
}

/// Evaluates a `SkeletalAnim` on `skeleton` at `frame` and returns world matrices for every bone.
pub fn evaluate_skeletal_anim(
    skeleton: &Skeleton,
    anim: &SkeletalAnim,
    frame: f32,
) -> Vec<Mat4> {
    let f = if anim.looping && anim.frame_count > 0 {
        frame.rem_euclid(anim.frame_count as f32)
    } else {
        frame.clamp(0.0, anim.frame_count as f32)
    };

    let by_name: HashMap<&str, &BoneAnim> = anim
        .bones
        .iter()
        .map(|b| (b.name.as_str(), b))
        .collect();

    let n = skeleton.bones.len();
    let mut locals = Vec::with_capacity(n);
    let mut scales = Vec::with_capacity(n);
    let mut ssc_flags = Vec::with_capacity(n);

    for bone in &skeleton.bones {
        let mut s = bone.scale;
        let mut t = bone.translation;
        let mut r = match bone.rotation {
            BoneRotation::Euler([x, y, z]) => [x, y, z, 0.0],
            BoneRotation::Quaternion(q) => q,
        };
        let mut rot_mode = match bone.rotation {
            BoneRotation::Euler(_) => RotationMode::Euler,
            BoneRotation::Quaternion(_) => RotationMode::Quaternion,
        };
        let mut ssc = false;

        if let Some(ba) = by_name.get(bone.name.as_str()) {
            rot_mode = anim.rotation_mode;
            ssc = ba.segment_scale_compensate || anim.scale_mode == ScaleMode::Maya;
            if let Some(bs) = ba.base.scale {
                s = bs;
            }
            if let Some(bt) = ba.base.translation {
                t = bt;
            }
            if let Some(br) = ba.base.rotation {
                r = br;
            }
            for c in &ba.curves {
                let v = eval_curve(c, f);
                match c.target_offset {
                    0x04 => s[0] = v,
                    0x08 => s[1] = v,
                    0x0C => s[2] = v,
                    0x10 => t[0] = v,
                    0x14 => t[1] = v,
                    0x18 => t[2] = v,
                    0x20 => r[0] = v,
                    0x24 => r[1] = v,
                    0x28 => r[2] = v,
                    0x2C => r[3] = v,
                    _ => {}
                }
            }
        }

        let br = match rot_mode {
            RotationMode::Euler => BoneRotation::Euler([r[0], r[1], r[2]]),
            RotationMode::Quaternion => BoneRotation::Quaternion(r),
        };
        locals.push((t, br, s));
        scales.push(Vec3::from(s));
        ssc_flags.push(ssc);
    }

    let mut world = vec![Mat4::IDENTITY; n];
    let mut done = vec![false; n];

    fn resolve(
        i: usize,
        skel: &Skeleton,
        locals: &[([f32; 3], BoneRotation, [f32; 3])],
        scales: &[Vec3],
        ssc_flags: &[bool],
        world: &mut [Mat4],
        done: &mut [bool],
    ) -> Mat4 {
        if done[i] {
            return world[i];
        }
        let (t, r, s) = locals[i];
        let local = bone_local_matrix(t, r, s);
        let w = match skel.bones[i].parent {
            Some(p) if p < skel.bones.len() && p != i => {
                let pw = resolve(p, skel, locals, scales, ssc_flags, world, done);
                if ssc_flags[i] {
                    let ps = scales[p];
                    let inv_ps = Vec3::new(
                        if ps.x.abs() > 1e-6 { 1.0 / ps.x } else { 1.0 },
                        if ps.y.abs() > 1e-6 { 1.0 / ps.y } else { 1.0 },
                        if ps.z.abs() > 1e-6 { 1.0 / ps.z } else { 1.0 },
                    );
                    pw * Mat4::from_scale(inv_ps) * local
                } else {
                    pw * local
                }
            }
            _ => local,
        };
        world[i] = w;
        done[i] = true;
        w
    }

    for i in 0..n {
        resolve(i, skeleton, &locals, &scales, &ssc_flags, &mut world, &mut done);
    }
    world
}

/// Evaluates GPU skinning palette matrices (`smooth_bones` followed by `rigid_bones`).
pub fn build_skinning_palette(skeleton: &Skeleton, world_matrices: &[Mat4]) -> Vec<Mat4> {
    let rest_world = compute_rest_world_matrices(skeleton);
    let mut palette = Vec::with_capacity(skeleton.smooth_bones.len() + skeleton.rigid_bones.len());
    for &b_idx in &skeleton.smooth_bones {
        let bi = b_idx as usize;
        if let Some(&w) = world_matrices.get(bi) {
            let inv_bind = skeleton
                .bones
                .get(bi)
                .and_then(|b| b.inverse_bind)
                .map(|m| {
                    // Row-major 4x4 stored in BFRES -> column-major glam::Mat4
                    Mat4::from_cols_array_2d(&[
                        [m[0][0], m[1][0], m[2][0], m[3][0]],
                        [m[0][1], m[1][1], m[2][1], m[3][1]],
                        [m[0][2], m[1][2], m[2][2], m[3][2]],
                        [m[0][3], m[1][3], m[2][3], m[3][3]],
                    ])
                })
                .unwrap_or_else(|| rest_world.get(bi).copied().unwrap_or(Mat4::IDENTITY).inverse());
            palette.push(w * inv_bind);
        } else {
            palette.push(Mat4::IDENTITY);
        }
    }
    for &b_idx in &skeleton.rigid_bones {
        let bi = b_idx as usize;
        palette.push(world_matrices.get(bi).copied().unwrap_or(Mat4::IDENTITY));
    }
    palette
}

/// Result of evaluating an FMAA material animation at a frame.
#[derive(Debug, Default, Clone)]
pub struct MaterialAnimEval {
    /// `(material_name, sampler_name) -> texture_name`
    pub texture_overrides: HashMap<(String, String), String>,
    /// `material_name -> visible`
    pub material_visibility: HashMap<String, bool>,
}

pub fn evaluate_material_anim(anim: &MaterialAnim, frame: f32) -> MaterialAnimEval {
    let f = if anim.looping && anim.frame_count > 0 {
        frame.rem_euclid(anim.frame_count as f32)
    } else {
        frame.clamp(0.0, anim.frame_count as f32)
    };
    let mut out = MaterialAnimEval::default();
    for entry in &anim.entries {
        for tp in &entry.tex_patterns {
            let tex_idx = if let Some(ref c) = tp.curve {
                eval_curve(c, f).round().max(0.0) as usize
            } else if let Some(ci) = tp.constant_tex_index {
                ci as usize
            } else {
                continue;
            };
            if let Some(tname) = anim.texture_names.get(tex_idx) {
                out.texture_overrides.insert(
                    (entry.material_name.clone(), tp.sampler_name.clone()),
                    tname.clone(),
                );
            }
        }
        if let Some(ref vc) = entry.visibility_curve {
            out.material_visibility
                .insert(entry.material_name.clone(), eval_curve(vc, f) >= 0.5);
        } else if let Some(vb) = entry.visibility_base {
            out.material_visibility
                .insert(entry.material_name.clone(), vb);
        }
    }
    out
}

/// Evaluates an FVIS (`FBNV`) bone visibility animation at `frame`.
/// Returns `bone_name -> visible`.
pub fn evaluate_bone_vis_anim(anim: &BoneVisAnim, frame: f32) -> HashMap<String, bool> {
    let f = if anim.looping && anim.frame_count > 0 {
        frame.rem_euclid(anim.frame_count as f32)
    } else {
        frame.clamp(0.0, anim.frame_count as f32)
    };
    let mut vis: HashMap<String, bool> = anim
        .bone_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), anim.base_values.get(i).copied().unwrap_or(true)))
        .collect();
    for c in &anim.curves {
        let idx = c.target_offset as usize;
        if let Some(name) = anim.bone_names.get(idx) {
            vis.insert(name.clone(), eval_curve(c, f) >= 0.5);
        }
    }
    vis
}
