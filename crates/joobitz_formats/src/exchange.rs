//! High-precision JSON exchange format (`.jbtz`) between Joobitz Blender Add-on and Joobitz CLI/Studio.
//!
//! Preserves exact split normals / Mark Sharp, skin count (0..=4), vertex weights, custom materials,
//! shader options/params/render infos, skeletal animations, material/texture-pattern animations (FMAA),
//! and bone/mesh visibility animations (FBVS) with ZERO Collada `.dae` or Source `.smd` loss!

use crate::bfres::*;
use crate::bfres::anim::make_linear_curve;
use crate::bfres::skeleton_fix::recompute_inverse_bind_matrices;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExchangeScene {
    pub version: u32,
    pub models: Vec<ExchangeModel>,
    pub skeletal_anims: Vec<ExchangeSkeletalAnim>,
    pub material_anims: Vec<MaterialAnim>,
    pub bone_vis_anims: Vec<BoneVisAnim>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExchangeModel {
    pub name: String,
    pub bones: Vec<ExchangeBone>,
    pub materials: Vec<Material>,
    pub meshes: Vec<ExchangeMesh>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExchangeBone {
    pub name: String,
    pub parent: Option<usize>,
    pub translation: [f32; 3],
    pub rotation_euler: [f32; 3],
    pub scale: [f32; 3],
    pub visible: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExchangeMesh {
    pub name: String,
    pub material_index: usize,
    pub bone_index: usize,
    pub skin_count: u8,
    /// Per-vertex positions in Y-up NSMBU space.
    pub positions: Vec<[f32; 3]>,
    /// Per-vertex split normals (preserves Mark Sharp 100%!).
    pub normals: Vec<[f32; 3]>,
    pub tangents: Option<Vec<[f32; 4]>>,
    pub uvs: Vec<Vec<[f32; 2]>>,
    pub colors: Option<Vec<[f32; 4]>>,
    /// Up to 4 bone indices (indices into `ExchangeModel::bones`) per vertex.
    pub bone_indices: Option<Vec<[u16; 4]>>,
    /// Up to 4 normalized weights per vertex.
    pub bone_weights: Option<Vec<[f32; 4]>>,
    /// Triangle index list.
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExchangeSkeletalAnim {
    pub name: String,
    pub frame_count: u32,
    pub looping: bool,
    pub bones: Vec<ExchangeBoneTrack>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExchangeBoneTrack {
    pub name: String,
    pub segment_scale_compensate: bool,
    /// Keyframes `(frame, [x, y, z])` in Y-up NSMBU space, Euler XYZ radians.
    pub translations: Vec<(f32, [f32; 3])>,
    pub rotations_euler: Vec<(f32, [f32; 3])>,
    pub scales: Vec<(f32, [f32; 3])>,
}

impl ExchangeScene {
    pub fn from_bfres(bfres: &BfresFile) -> Self {
        let models = bfres.models.iter().map(ExchangeModel::from_bfres_model).collect();
        let skeletal_anims = bfres
            .skeletal_anims
            .iter()
            .map(ExchangeSkeletalAnim::from_bfres_anim)
            .collect();
        Self {
            version: 1,
            models,
            skeletal_anims,
            material_anims: bfres.material_anims.clone(),
            bone_vis_anims: bfres.bone_vis_anims.clone(),
        }
    }

    pub fn into_bfres_models(&self, template: Option<&BfresFile>) -> Vec<Model> {
        self.models
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let tmpl_model = template.and_then(|t| {
                    t.models
                        .iter()
                        .find(|tm| tm.name == m.name)
                        .or_else(|| t.models.get(i))
                });
                m.to_bfres_model(tmpl_model)
            })
            .collect()
    }

    pub fn into_bfres_skeletal_anims(&self) -> Vec<SkeletalAnim> {
        self.skeletal_anims
            .iter()
            .map(ExchangeSkeletalAnim::to_bfres_anim)
            .collect()
    }
}

impl ExchangeModel {
    pub fn from_bfres_model(model: &Model) -> Self {
        let bones = model
            .skeleton
            .bones
            .iter()
            .map(|b| {
                let euler = match b.rotation {
                    BoneRotation::Euler(e) => e,
                    BoneRotation::Quaternion([x, y, z, w]) => {
                        let raw = glam::Quat::from_xyzw(x, y, z, w);
                        let q = if raw.length_squared() > 1e-12 {
                            raw.normalize()
                        } else {
                            glam::Quat::IDENTITY
                        };
                        let (rz, ry, rx) = q.to_euler(glam::EulerRot::ZYX);
                        [
                            if rx.is_finite() { rx } else { 0.0 },
                            if ry.is_finite() { ry } else { 0.0 },
                            if rz.is_finite() { rz } else { 0.0 },
                        ]
                    }
                };
                ExchangeBone {
                    name: b.name.clone(),
                    parent: b.parent,
                    translation: b.translation,
                    rotation_euler: euler,
                    scale: b.scale,
                    visible: b.visible,
                }
            })
            .collect();

        // Build matrix palette -> bone index lookup and rest-pose world matrices
        let rest_world = crate::bfres::anim::compute_rest_world_matrices(&model.skeleton);
        let smooth_count = model.skeleton.smooth_bones.len();
        let mut palette_to_bone: Vec<u16> = model.skeleton.smooth_bones.clone();
        palette_to_bone.extend_from_slice(&model.skeleton.rigid_bones);

        let mut meshes = Vec::with_capacity(model.shapes.len());
        for shape in &model.shapes {
            let Some(vb) = model.vertex_buffers.get(shape.vertex_buffer_index) else {
                continue;
            };
            let vc = vb.vertex_count as usize;
            let mut positions: Vec<[f32; 3]> = vb
                .attr("_p0")
                .map(|a| a.values.iter().map(|v| [v[0], v[1], v[2]]).collect())
                .unwrap_or_else(|| vec![[0.0; 3]; vc]);
            let mut normals: Vec<[f32; 3]> = vb
                .attr("_n0")
                .map(|a| a.values.iter().map(|v| [v[0], v[1], v[2]]).collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; vc]);
            let tangents = vb.attr("_t0").map(|a| a.values.clone());
            let mut uvs = Vec::new();
            for ch in 0..4 {
                if let Some(a) = vb.attr(&format!("_u{ch}")) {
                    uvs.push(a.values.iter().map(|v| [v[0], v[1]]).collect());
                }
            }
            let colors = vb.attr("_c0").map(|a| a.values.clone());

            let (bone_indices, bone_weights) = if shape.skin_count > 0 {
                if let Some(i_attr) = vb.attr("_i0") {
                    let w_attr = vb.attr("_w0");
                    let mut bis = Vec::with_capacity(vc);
                    let mut bws = Vec::with_capacity(vc);
                    for vi in 0..vc {
                        let raw_i = i_attr.values.get(vi).copied().unwrap_or([0.0; 4]);
                        let raw_w = w_attr
                            .and_then(|a| a.values.get(vi).copied())
                            .unwrap_or([1.0, 0.0, 0.0, 0.0]);
                        let mut out_i = [0u16; 4];
                        let mut out_w = [0.0f32; 4];
                        for c in 0..(shape.skin_count as usize).min(4) {
                            let pal = raw_i[c].round().max(0.0) as usize;
                            out_i[c] = palette_to_bone.get(pal).copied().unwrap_or(0);
                            out_w[c] = if shape.skin_count == 1 {
                                if c == 0 { 1.0 } else { 0.0 }
                            } else {
                                raw_w[c]
                            };
                        }
                        // Rigid skinning (skin_count == 1 referencing a rigid palette entry):
                        // BFRES stores vertices in bone-local space; convert to model space for Blender!
                        if shape.skin_count == 1 {
                            let pal = raw_i[0].round().max(0.0) as usize;
                            if pal >= smooth_count {
                                let bi = out_i[0] as usize;
                                if let Some(&wm) = rest_world.get(bi) {
                                    let p = wm.transform_point3(glam::Vec3::from(positions[vi]));
                                    positions[vi] = p.to_array();
                                    let n = wm.transform_vector3(glam::Vec3::from(normals[vi]));
                                    normals[vi] = if n.length_squared() > 1e-12 {
                                        n.normalize().to_array()
                                    } else {
                                        [0.0, 1.0, 0.0]
                                    };
                                }
                            }
                        }
                        bis.push(out_i);
                        bws.push(out_w);
                    }
                    (Some(bis), Some(bws))
                } else {
                    (None, None)
                }
            } else {
                // skin_count == 0: vertices are local to shape.bone_index -> convert to model space!
                if let Some(&wm) = rest_world.get(shape.bone_index) {
                    for vi in 0..vc {
                        positions[vi] = wm.transform_point3(glam::Vec3::from(positions[vi])).to_array();
                        let n = wm.transform_vector3(glam::Vec3::from(normals[vi]));
                        normals[vi] = if n.length_squared() > 1e-12 {
                            n.normalize().to_array()
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                    }
                }
                (None, None)
            };

            let indices = shape
                .lods
                .first()
                .map(|l| triangulate_lod(l))
                .unwrap_or_default();

            meshes.push(ExchangeMesh {
                name: shape.name.clone(),
                material_index: shape.material_index,
                bone_index: shape.bone_index,
                skin_count: shape.skin_count,
                positions,
                normals,
                tangents,
                uvs,
                colors,
                bone_indices,
                bone_weights,
                indices,
            });
        }

        Self {
            name: model.name.clone(),
            bones,
            materials: model.materials.clone(),
            meshes,
        }
    }

    pub fn to_bfres_model(&self, template: Option<&Model>) -> Model {
        let mut skeleton = Skeleton {
            bones: self
                .bones
                .iter()
                .map(|eb| {
                    let mut b = Bone::new(eb.name.clone(), eb.parent);
                    b.translation = eb.translation;
                    b.rotation = BoneRotation::Euler(eb.rotation_euler);
                    b.scale = eb.scale;
                    b.visible = eb.visible;
                    b
                })
                .collect(),
            smooth_bones: (0..self.bones.len() as u16).collect(),
            rigid_bones: Vec::new(),
            flags: template.map(|t| t.skeleton.flags).unwrap_or(0x1200),
        };
        recompute_inverse_bind_matrices(&mut skeleton);

        // Ensure materials exist; if an incoming material lacks a ShaderAssign, inherit from template!
        let template_mat = template.and_then(|t| t.materials.first());
        let mut materials = if self.materials.is_empty() {
            template.map(|t| t.materials.clone()).unwrap_or_default()
        } else {
            self.materials.clone()
        };
        for m in &mut materials {
            if m.shader_assign.is_none() {
                if let Some(tm) = template
                    .and_then(|t| t.materials.iter().find(|x| x.name == m.name))
                    .or(template_mat)
                {
                    m.shader_assign = tm.shader_assign.clone();
                    if m.render_infos.is_empty() {
                        m.render_infos = tm.render_infos.clone();
                    }
                    if m.params.is_empty() {
                        m.params = tm.params.clone();
                    }
                    if m.samplers.is_empty() {
                        m.samplers = tm.samplers.clone();
                    }
                }
            }
        }

        let mut vertex_buffers = Vec::with_capacity(self.meshes.len());
        let mut shapes = Vec::with_capacity(self.meshes.len());

        let rest_world = crate::bfres::anim::compute_rest_world_matrices(&skeleton);

        for (mi, mesh) in self.meshes.iter().enumerate() {
            let vc = mesh.positions.len();
            let sc = mesh.skin_count.min(4);
            let inv_bone = if sc == 0 {
                rest_world
                    .get(mesh.bone_index)
                    .copied()
                    .unwrap_or(glam::Mat4::IDENTITY)
                    .inverse()
            } else {
                glam::Mat4::IDENTITY
            };
            let mut attrs = Vec::new();
            attrs.push(VertexAttribute {
                name: "_p0".to_string(),
                format: SwitchAttribFormat::R32G32B32Float,
                values: mesh
                    .positions
                    .iter()
                    .map(|p| {
                        let v = inv_bone.transform_point3(glam::Vec3::from(*p));
                        [v.x, v.y, v.z, 1.0]
                    })
                    .collect(),
            });
            attrs.push(VertexAttribute {
                name: "_n0".to_string(),
                format: SwitchAttribFormat::R10G10B10A2Snorm,
                values: mesh
                    .normals
                    .iter()
                    .map(|n| {
                        let v = inv_bone.transform_vector3(glam::Vec3::from(*n));
                        let vn = if v.length_squared() > 1e-12 {
                            v.normalize()
                        } else {
                            glam::Vec3::Y
                        };
                        [vn.x, vn.y, vn.z, 0.0]
                    })
                    .collect(),
            });
            if let Some(ref tangs) = mesh.tangents {
                attrs.push(VertexAttribute {
                    name: "_t0".to_string(),
                    format: SwitchAttribFormat::R8G8B8A8Snorm,
                    values: tangs.clone(),
                });
            }
            for (u_idx, uv) in mesh.uvs.iter().enumerate() {
                attrs.push(VertexAttribute {
                    name: format!("_u{u_idx}"),
                    format: SwitchAttribFormat::R32G32Float,
                    values: uv.iter().map(|t| [t[0], t[1], 0.0, 0.0]).collect(),
                });
            }
            if let Some(ref cols) = mesh.colors {
                attrs.push(VertexAttribute {
                    name: "_c0".to_string(),
                    format: SwitchAttribFormat::R8G8B8A8Unorm,
                    values: cols.clone(),
                });
            }

            let mut used_bones: Vec<u16> = Vec::new();
            if sc > 0 {
                if let Some(ref bis) = mesh.bone_indices {
                    let mut i_vals = Vec::with_capacity(vc);
                    let mut w_vals = Vec::with_capacity(vc);
                    for vi in 0..vc {
                        let bi = bis.get(vi).copied().unwrap_or([0; 4]);
                        let mut bw = mesh
                            .bone_weights
                            .as_ref()
                            .and_then(|w| w.get(vi).copied())
                            .unwrap_or([1.0, 0.0, 0.0, 0.0]);
                        // Normalize active weights 0..sc
                        let mut sum = 0.0f32;
                        for c in 0..4 {
                            if c >= sc as usize {
                                bw[c] = 0.0;
                            } else {
                                bw[c] = bw[c].max(0.0);
                                sum += bw[c];
                            }
                        }
                        if sum > 1e-6 {
                            for c in 0..sc as usize {
                                bw[c] /= sum;
                            }
                        } else {
                            bw[0] = 1.0;
                        }
                        let mut pal_i = [0.0f32; 4];
                        for c in 0..sc as usize {
                            let b_idx = bi[c].min(skeleton.bones.len().saturating_sub(1) as u16);
                            pal_i[c] = b_idx as f32;
                            if !used_bones.contains(&b_idx) {
                                used_bones.push(b_idx);
                            }
                        }
                        i_vals.push(pal_i);
                        w_vals.push(bw);
                    }
                    attrs.push(VertexAttribute {
                        name: "_i0".to_string(),
                        format: SwitchAttribFormat::default_for("_i0", sc),
                        values: i_vals,
                    });
                    if sc > 1 {
                        attrs.push(VertexAttribute {
                            name: "_w0".to_string(),
                            format: SwitchAttribFormat::default_for("_w0", sc),
                            values: w_vals,
                        });
                    }
                }
            }
            used_bones.sort_unstable();

            vertex_buffers.push(VertexBuffer {
                vertex_count: vc as u32,
                skin_count: sc,
                attributes: attrs,
            });

            shapes.push(Shape {
                name: mesh.name.clone(),
                material_index: mesh.material_index.min(materials.len().saturating_sub(1)),
                bone_index: mesh.bone_index.min(skeleton.bones.len().saturating_sub(1)),
                vertex_buffer_index: mi,
                skin_count: sc,
                skin_bone_indices: used_bones,
                lods: vec![LodMesh {
                    indices: mesh.indices.clone(),
                    primitive: PrimitiveType::Triangles,
                }],
            });
        }

        Model {
            name: self.name.clone(),
            skeleton,
            vertex_buffers,
            shapes,
            materials,
        }
    }
}

impl ExchangeSkeletalAnim {
    pub fn from_bfres_anim(anim: &SkeletalAnim) -> Self {
        let mut bones = Vec::with_capacity(anim.bones.len());
        let fc = anim.frame_count.max(1);
        for ba in &anim.bones {
            // Sample every integer frame so Blender gets exact, clean motion regardless of Hermite/Quantized encoding!
            let mut translations = Vec::new();
            let mut rotations_euler = Vec::new();
            let mut scales = Vec::new();

            let has_t = ba.base.translation.is_some()
                || ba.curves.iter().any(|c| matches!(c.target_offset, 0x10 | 0x14 | 0x18));
            let has_r = ba.base.rotation.is_some()
                || ba.curves.iter().any(|c| matches!(c.target_offset, 0x20 | 0x24 | 0x28 | 0x2C));
            let has_s = ba.base.scale.is_some()
                || ba.curves.iter().any(|c| matches!(c.target_offset, 0x04 | 0x08 | 0x0C));

            for f in 0..=fc {
                let ff = f as f32;
                if has_t {
                    let mut t = ba.base.translation.unwrap_or([0.0; 3]);
                    for c in &ba.curves {
                        match c.target_offset {
                            0x10 => t[0] = anim::eval_curve(c, ff),
                            0x14 => t[1] = anim::eval_curve(c, ff),
                            0x18 => t[2] = anim::eval_curve(c, ff),
                            _ => {}
                        }
                    }
                    translations.push((ff, t));
                }
                if has_r {
                    let mut r = ba.base.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]);
                    for c in &ba.curves {
                        match c.target_offset {
                            0x20 => r[0] = anim::eval_curve(c, ff),
                            0x24 => r[1] = anim::eval_curve(c, ff),
                            0x28 => r[2] = anim::eval_curve(c, ff),
                            0x2C => r[3] = anim::eval_curve(c, ff),
                            _ => {}
                        }
                    }
                    let euler = match anim.rotation_mode {
                        RotationMode::Euler => [r[0], r[1], r[2]],
                        RotationMode::Quaternion => {
                            let raw = glam::Quat::from_xyzw(r[0], r[1], r[2], r[3]);
                            let q = if raw.length_squared() > 1e-12 {
                                raw.normalize()
                            } else {
                                glam::Quat::IDENTITY
                            };
                            let (rz, ry, rx) = q.to_euler(glam::EulerRot::ZYX);
                            [
                                if rx.is_finite() { rx } else { 0.0 },
                                if ry.is_finite() { ry } else { 0.0 },
                                if rz.is_finite() { rz } else { 0.0 },
                            ]
                        }
                    };
                    rotations_euler.push((ff, euler));
                }
                if has_s {
                    let mut s = ba.base.scale.unwrap_or([1.0; 3]);
                    for c in &ba.curves {
                        match c.target_offset {
                            0x04 => s[0] = anim::eval_curve(c, ff),
                            0x08 => s[1] = anim::eval_curve(c, ff),
                            0x0C => s[2] = anim::eval_curve(c, ff),
                            _ => {}
                        }
                    }
                    scales.push((ff, s));
                }
            }

            bones.push(ExchangeBoneTrack {
                name: ba.name.clone(),
                segment_scale_compensate: ba.segment_scale_compensate,
                translations,
                rotations_euler,
                scales,
            });
        }
        Self {
            name: anim.name.clone(),
            frame_count: anim.frame_count,
            looping: anim.looping,
            bones,
        }
    }

    pub fn to_bfres_anim(&self) -> SkeletalAnim {
        let mut bones = Vec::with_capacity(self.bones.len());
        for bt in &self.bones {
            let mut curves = Vec::new();
            let base = BoneBase {
                scale: bt.scales.first().map(|&(_, s)| s),
                rotation: bt.rotations_euler.first().map(|&(_, r)| [r[0], r[1], r[2], 0.0]),
                translation: bt.translations.first().map(|&(_, t)| t),
            };
            let push_vec3_curves = |samples: &[(f32, [f32; 3])], offsets: [u32; 3], curves: &mut Vec<AnimCurve>| {
                if samples.len() <= 1 {
                    return;
                }
                for axis in 0..3 {
                    let first = samples[0].1[axis];
                    let varies = samples.iter().any(|(_, v)| (v[axis] - first).abs() > 1e-5);
                    if varies {
                        let kfs: Vec<(f32, f32)> = samples.iter().map(|&(f, v)| (f, v[axis])).collect();
                        curves.push(make_linear_curve(offsets[axis], &kfs));
                    }
                }
            };
            push_vec3_curves(&bt.scales, [0x04, 0x08, 0x0C], &mut curves);
            push_vec3_curves(&bt.translations, [0x10, 0x14, 0x18], &mut curves);
            push_vec3_curves(&bt.rotations_euler, [0x20, 0x24, 0x28], &mut curves);

            bones.push(BoneAnim {
                name: bt.name.clone(),
                base,
                segment_scale_compensate: bt.segment_scale_compensate,
                curves,
            });
        }
        SkeletalAnim {
            name: self.name.clone(),
            frame_count: self.frame_count,
            looping: self.looping,
            baked: false,
            rotation_mode: RotationMode::Euler,
            scale_mode: ScaleMode::Maya,
            bones,
        }
    }
}

pub fn triangulate_lod(lod: &LodMesh) -> Vec<u32> {
    match lod.primitive {
        PrimitiveType::Triangles => lod.indices.clone(),
        PrimitiveType::TriangleStrip => {
            let mut out = Vec::new();
            for i in 2..lod.indices.len() {
                let (a, b, c) = (lod.indices[i - 2], lod.indices[i - 1], lod.indices[i]);
                if a == u32::MAX || b == u32::MAX || c == u32::MAX || a == b || b == c || a == c {
                    continue;
                }
                if i % 2 == 0 {
                    out.extend_from_slice(&[a, b, c]);
                } else {
                    out.extend_from_slice(&[b, a, c]);
                }
            }
            out
        }
        PrimitiveType::Other(_) => lod.indices.clone(),
    }
}
