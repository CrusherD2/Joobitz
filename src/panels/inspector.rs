//! Right-hand Inspector panels for Shapes (with editable Skin Count!), Wii_UBER Materials & Shaders,
//! Skeleton Bones, Embedded BNTX Textures, FSKA/FMAA/FBVS Animations, and BFSHA Shader Archives.

use crate::theme::{self, tokens};
use egui::{Color32, RichText};
use joobitz_formats::bfres::{
    BoneRotation, BoneVisAnim, CurveInterpolation, Material, MaterialAnim, ParamValue,
    RenderInfo, RenderInfoValue, RotationMode, ScaleMode, SkeletalAnim, WrapMode,
    anim::make_step_bool_curve,
};
use joobitz_formats::bfsha::BfshaFile;
use joobitz_formats::bntx::{BntxFile, BntxFormat, BntxTexture};
use joobitz_formats::NsmbuPackage;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InspectorTarget {
    None,
    Shape(usize),
    Material(usize),
    Bone(usize),
    Texture(usize),
    SkeletalAnim(usize),
    MaterialAnim(usize),
    BoneVisAnim(usize),
    BfshaModel(usize),
}

pub struct InspectorActions {
    pub dirty: bool,
    pub reupload_model: bool,
    pub reupload_textures: bool,
    pub open_skeleton_fixer: bool,
    pub status: Option<String>,
}

impl Default for InspectorActions {
    fn default() -> Self {
        Self {
            dirty: false,
            reupload_model: false,
            reupload_textures: false,
            open_skeleton_fixer: false,
            status: None,
        }
    }
}

pub fn show_shape_inspector(
    ui: &mut egui::Ui,
    pkg: &mut NsmbuPackage,
    model_idx: usize,
    shape_idx: usize,
    act: &mut InspectorActions,
) {
    let Some(model) = pkg.bfres.models.get_mut(model_idx) else { return };
    let Some(shape) = model.shapes.get(shape_idx).cloned() else { return };

    theme::section_heading(ui, &format!("Shape: {}", shape.name));

    let mut name = shape.name.clone();
    ui.horizontal(|ui| {
        ui.label("Name:");
        if ui.text_edit_singleline(&mut name).changed() {
            model.shapes[shape_idx].name = name;
            act.dirty = true;
        }
    });

    // Material assignment dropdown
    let mat_names: Vec<String> = model.materials.iter().map(|m| m.name.clone()).collect();
    let mut cur_mat = shape.material_index.min(mat_names.len().saturating_sub(1));
    ui.horizontal(|ui| {
        ui.label("Material:");
        egui::ComboBox::from_id_salt("shape_mat_combo")
            .selected_text(mat_names.get(cur_mat).map(|s| s.as_str()).unwrap_or("<none>"))
            .show_ui(ui, |ui| {
                for (i, mn) in mat_names.iter().enumerate() {
                    if ui.selectable_value(&mut cur_mat, i, mn).changed() {
                        model.shapes[shape_idx].material_index = cur_mat;
                        act.dirty = true;
                        act.reupload_model = true;
                    }
                }
            });
    });

    // Bone attachment dropdown
    let bone_names: Vec<String> = model.skeleton.bones.iter().map(|b| b.name.clone()).collect();
    let mut cur_bone = shape.bone_index.min(bone_names.len().saturating_sub(1));
    ui.horizontal(|ui| {
        ui.label("Attach Bone:");
        egui::ComboBox::from_id_salt("shape_bone_combo")
            .selected_text(bone_names.get(cur_bone).map(|s| s.as_str()).unwrap_or("<none>"))
            .show_ui(ui, |ui| {
                for (i, bn) in bone_names.iter().enumerate() {
                    if ui.selectable_value(&mut cur_bone, i, bn).changed() {
                        model.shapes[shape_idx].bone_index = cur_bone;
                        act.dirty = true;
                        act.reupload_model = true;
                    }
                }
            });
    });

    // EDITABLE SKIN COUNT (0..=4) — Solves Switch-Toolbox's skin_count=1 lock!
    ui.add_space(6.0);
    theme::section_heading(ui, "Skinning & Vertex Limit");
    let mut sc = shape.skin_count as i32;
    ui.horizontal(|ui| {
        ui.label("Skin Count (max weights/vert):");
        if ui.add(egui::DragValue::new(&mut sc).range(0..=4)).changed() {
            let new_sc = sc.clamp(0, 4) as u8;
            model.shapes[shape_idx].skin_count = new_sc;
            let vbi = model.shapes[shape_idx].vertex_buffer_index;
            if let Some(vb) = model.vertex_buffers.get_mut(vbi) {
                vb.set_skin_count(new_sc);
            }
            act.dirty = true;
            act.reupload_model = true;
            act.status = Some(format!("Updated '{}' Skin Count -> {new_sc}", model.shapes[shape_idx].name));
        }
    });

    // Check compatibility with BFSHA `gsys_weight`
    if let (Some(bfsha), Some(mat)) = (&pkg.bfsha, model.materials.get(shape.material_index)) {
        if let Some(sa) = &mat.shader_assign {
            if let Some(sm) = bfsha.find_model(&sa.model) {
                let supported = sm.supported_skin_counts();
                let ok = supported.contains(&model.shapes[shape_idx].skin_count);
                let col = if ok { tokens::SUCCESS } else { tokens::WARNING };
                ui.label(
                    RichText::new(format!(
                        "Shader '{}' supports gsys_weight: {:?}",
                        sm.name, supported
                    ))
                    .small()
                    .color(col),
                );
            }
        }
    }

    // Geometry summary
    if let Some(vb) = model.vertex_buffers.get(shape.vertex_buffer_index) {
        ui.add_space(6.0);
        theme::section_heading(ui, "Vertex Buffer & LODs");
        ui.label(format!("Vertices: {}", vb.vertex_count));
        ui.label(format!("LOD Levels: {}", shape.lods.len()));
        if let Some(lod0) = shape.lods.first() {
            ui.label(format!("LOD 0 Indices: {} ({:?})", lod0.indices.len(), lod0.primitive));
        }
        ui.label(format!("Skin Bone Palette Entries: {}", shape.skin_bone_indices.len()));
        ui.add_space(4.0);
        ui.label(RichText::new("Attributes:").small().color(tokens::MUTED));
        for a in &vb.attributes {
            ui.label(RichText::new(format!("  {}  ({:?})", a.name, a.format)).monospace().size(11.5));
        }
    }
}

pub fn show_material_inspector(
    ui: &mut egui::Ui,
    pkg: &mut NsmbuPackage,
    model_idx: usize,
    mat_idx: usize,
    tex_thumbs: &std::collections::HashMap<String, egui::TextureHandle>,
    new_opt_key: &mut String,
    new_opt_val: &mut String,
    act: &mut InspectorActions,
) {
    let tex_names: Vec<String> = pkg
        .bfres
        .bntx
        .as_ref()
        .map(|b| b.textures.iter().map(|t| t.name.clone()).collect())
        .unwrap_or_default();
    let bfsha_models: Vec<String> = pkg
        .bfsha
        .as_ref()
        .map(|s| s.shader_models.iter().map(|m| m.name.clone()).collect())
        .unwrap_or_default();
    let bfsha_clone = pkg.bfsha.clone();

    let Some(model) = pkg.bfres.models.get_mut(model_idx) else { return };
    if mat_idx >= model.materials.len() {
        return;
    }

    // Material Actions Row (Add / Duplicate / Delete!)
    ui.horizontal(|ui| {
        if ui.button("+ Duplicate Material").clicked() {
            let new_name = format!("{}_copy", model.materials[mat_idx].name);
            let dup = model.materials[mat_idx].duplicate_as(new_name.clone());
            model.materials.push(dup);
            act.dirty = true;
            act.status = Some(format!("Added material '{new_name}'"));
        }
        if model.materials.len() > 1 && ui.button("Delete").clicked() {
            let removed = model.materials.remove(mat_idx).name;
            for s in &mut model.shapes {
                if s.material_index == mat_idx {
                    s.material_index = 0;
                } else if s.material_index > mat_idx {
                    s.material_index -= 1;
                }
            }
            act.dirty = true;
            act.reupload_model = true;
            act.status = Some(format!("Deleted material '{removed}'"));
            return;
        }
    });

    let mat = &mut model.materials[mat_idx];
    theme::section_heading(ui, &format!("Material: {}", mat.name));

    ui.horizontal(|ui| {
        ui.label("Name:");
        if ui.text_edit_singleline(&mut mat.name).changed() {
            act.dirty = true;
        }
        if ui.checkbox(&mut mat.visible, "Visible").changed() {
            act.dirty = true;
        }
    });

    // One-Click NSMBU DX Render State / Alpha Presets!
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label("Alpha Preset:");
        if ui.button("Opaque").clicked() {
            mat.apply_opaque_preset();
            act.dirty = true;
            act.status = Some(format!("Set '{}' to Opaque", mat.name));
        }
        if ui.button("Alpha Mask (Eyelash)").clicked() {
            mat.apply_alpha_mask_preset(0.5);
            act.dirty = true;
            act.status = Some(format!("Set '{}' to Alpha Mask (gequal 0.5)", mat.name));
        }
        if ui.button("Translucent").clicked() {
            mat.apply_translucent_preset();
            act.dirty = true;
            act.status = Some(format!("Set '{}' to Translucent", mat.name));
        }
    });

    // ---- Shader Assign & Options (EDITABLE!) ----
    ui.add_space(6.0);
    theme::section_heading(ui, "Wii_UBER Shader Assign & Options");
    if let Some(ref mut sa) = mat.shader_assign {
        ui.horizontal(|ui| {
            ui.label("Archive:");
            if ui.text_edit_singleline(&mut sa.archive).changed() {
                act.dirty = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Shader Model:");
            if !bfsha_models.is_empty() {
                egui::ComboBox::from_id_salt("mat_shader_model_combo")
                    .selected_text(&sa.model)
                    .show_ui(ui, |ui| {
                        for sm in &bfsha_models {
                            if ui.selectable_value(&mut sa.model, sm.clone(), sm).changed() {
                                act.dirty = true;
                            }
                        }
                    });
            } else if ui.text_edit_singleline(&mut sa.model).changed() {
                act.dirty = true;
            }
        });

        let active_sm = bfsha_clone
            .as_ref()
            .and_then(|b| b.find_model(&sa.model));

        egui::CollapsingHeader::new(format!("Shader Options ({})", sa.options.len()))
            .default_open(true)
            .show(ui, |ui| {
                let mut remove_idx = None;
                for (oi, (k, v)) in sa.options.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(k.as_str()).monospace().size(11.5));
                        // If BFSHA knows valid choices for this option, render a dropdown!
                        let choices = active_sm.and_then(|sm| {
                            sm.static_options
                                .iter()
                                .chain(sm.dynamic_options.iter())
                                .find(|o| o.name == *k)
                                .map(|o| &o.choices)
                        });
                        if let Some(ch) = choices {
                            if !ch.is_empty() {
                                egui::ComboBox::from_id_salt(("sh_opt", oi))
                                    .selected_text(v.as_str())
                                    .show_ui(ui, |ui| {
                                        for c in ch {
                                            if ui.selectable_value(v, c.clone(), c).changed() {
                                                act.dirty = true;
                                            }
                                        }
                                    });
                            } else if ui.text_edit_singleline(v).changed() {
                                act.dirty = true;
                            }
                        } else if ui.text_edit_singleline(v).changed() {
                            act.dirty = true;
                        }
                        if ui.small_button("x").clicked() {
                            remove_idx = Some(oi);
                        }
                    });
                }
                if let Some(ri) = remove_idx {
                    sa.options.remove(ri);
                    act.dirty = true;
                }
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(new_opt_key).hint_text("option key").desired_width(120.0));
                    ui.add(egui::TextEdit::singleline(new_opt_val).hint_text("value").desired_width(60.0));
                    if ui.small_button("+ Add").clicked() && !new_opt_key.is_empty() {
                        sa.set_option(new_opt_key.clone(), new_opt_val.clone());
                        new_opt_key.clear();
                        new_opt_val.clear();
                        act.dirty = true;
                    }
                });
            });
    }

    // ---- Texture Samplers ----
    ui.add_space(4.0);
    egui::CollapsingHeader::new(format!("Texture Samplers ({})", mat.samplers.len()))
        .default_open(true)
        .show(ui, |ui| {
            let n = mat.samplers.len().max(mat.texture_refs.len());
            for i in 0..n {
                ui.group(|ui| {
                    let sname = mat
                        .samplers
                        .get(i)
                        .map(|s| s.name.clone())
                        .unwrap_or_else(|| "_a?".into());
                    if i >= mat.texture_refs.len() {
                        mat.texture_refs.resize(i + 1, String::new());
                    }
                    let cur_tex_name = mat.texture_refs[i].clone();
                    ui.horizontal(|ui| {
                        // Show decoded texture thumbnail right next to the sampler slot (_a0, _a1, _a2, ...)
                        let thumb_sz = egui::Vec2::splat(40.0);
                        if let Some(th) = tex_thumbs.get(&cur_tex_name) {
                            ui.add(
                                egui::Image::new(th)
                                    .fit_to_exact_size(thumb_sz)
                                    .corner_radius(egui::CornerRadius::same(4)),
                            )
                            .on_hover_text(&cur_tex_name);
                        } else {
                            let (r, _) = ui.allocate_exact_size(thumb_sz, egui::Sense::hover());
                            ui.painter().rect_filled(r, 4.0, tokens::BASE);
                            ui.painter().rect_stroke(
                                r,
                                4.0,
                                egui::Stroke::new(1.0, tokens::LINE),
                                egui::StrokeKind::Inside,
                            );
                        }

                        ui.vertical(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(sname).strong().color(tokens::ACCENT));
                                let tref = &mut mat.texture_refs[i];
                                egui::ComboBox::from_id_salt(("tex_ref_combo", i))
                                    .selected_text(if tref.is_empty() { "<none>" } else { tref.as_str() })
                                    .show_ui(ui, |ui| {
                                        for tn in &tex_names {
                                            if ui.selectable_value(tref, tn.clone(), tn).changed() {
                                                act.dirty = true;
                                            }
                                        }
                                    });
                            });
                            if let Some(samp) = mat.samplers.get_mut(i) {
                                ui.horizontal(|ui| {
                                    ui.label("Wrap:");
                                    for (lbl, w) in [("U", &mut samp.wrap_u), ("V", &mut samp.wrap_v)] {
                                        egui::ComboBox::from_id_salt(("wrap", i, lbl))
                                            .width(72.0)
                                            .selected_text(format!("{w:?}"))
                                            .show_ui(ui, |ui| {
                                                for opt in [
                                                    WrapMode::Repeat,
                                                    WrapMode::Mirror,
                                                    WrapMode::Clamp,
                                                    WrapMode::Border,
                                                ] {
                                                    if ui.selectable_value(w, opt, format!("{opt:?}")).changed() {
                                                        act.dirty = true;
                                                    }
                                                }
                                            });
                                    }
                                    if ui.checkbox(&mut samp.filter_linear, "Linear").changed() {
                                        act.dirty = true;
                                    }
                                });
                            }
                        });
                    });
                });
            }
        });

    // ---- Shader Parameters (Live Colors, Sliders, TexSRT!) ----
    ui.add_space(4.0);
    egui::CollapsingHeader::new(format!("Shader Parameters ({})", mat.params.len()))
        .default_open(true)
        .show(ui, |ui| {
            for p in &mut mat.params {
                let is_color = p.name.contains("color") || p.name.contains("Color");
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&p.name).monospace().size(11.5));
                    match &mut p.value {
                        ParamValue::Float(v) => {
                            if is_color && v.len() == 4 {
                                let mut rgba = [v[0], v[1], v[2], v[3]];
                                if ui.color_edit_button_rgba_unmultiplied(&mut rgba).changed() {
                                    v.copy_from_slice(&rgba);
                                    act.dirty = true;
                                }
                            } else if is_color && v.len() == 3 {
                                let mut rgb = [v[0], v[1], v[2]];
                                if ui.color_edit_button_rgb(&mut rgb).changed() {
                                    v.copy_from_slice(&rgb);
                                    act.dirty = true;
                                }
                            } else {
                                for x in v.iter_mut().take(4) {
                                    if ui.add(egui::DragValue::new(x).speed(0.02)).changed() {
                                        act.dirty = true;
                                    }
                                }
                            }
                        }
                        ParamValue::Int(v) => {
                            for x in v.iter_mut().take(4) {
                                if ui.add(egui::DragValue::new(x)).changed() {
                                    act.dirty = true;
                                }
                            }
                        }
                        ParamValue::UInt(v) => {
                            for x in v.iter_mut().take(4) {
                                if ui.add(egui::DragValue::new(x)).changed() {
                                    act.dirty = true;
                                }
                            }
                        }
                        ParamValue::Bool(v) => {
                            for x in v.iter_mut() {
                                if ui.checkbox(x, "").changed() {
                                    act.dirty = true;
                                }
                            }
                        }
                        ParamValue::TexSrt { values, .. }
                        | ParamValue::TexSrtEx { values, .. } => {
                            ui.label("S:");
                            if ui.add(egui::DragValue::new(&mut values[0]).speed(0.02)).changed() {
                                act.dirty = true;
                            }
                            if ui.add(egui::DragValue::new(&mut values[1]).speed(0.02)).changed() {
                                act.dirty = true;
                            }
                            ui.label("T:");
                            if ui.add(egui::DragValue::new(&mut values[3]).speed(0.02)).changed() {
                                act.dirty = true;
                            }
                            if ui.add(egui::DragValue::new(&mut values[4]).speed(0.02)).changed() {
                                act.dirty = true;
                            }
                        }
                        ParamValue::Srt2d(a) => {
                            for x in a.iter_mut() {
                                if ui.add(egui::DragValue::new(x).speed(0.02)).changed() {
                                    act.dirty = true;
                                }
                            }
                        }
                        ParamValue::Srt3d(a) => {
                            ui.label(format!("Srt3d({:.2},{:.2},{:.2})", a[0], a[1], a[2]));
                        }
                    }
                });
            }
        });

    // ---- Render Infos ----
    ui.add_space(4.0);
    egui::CollapsingHeader::new(format!("Render Infos ({})", mat.render_infos.len()))
        .default_open(false)
        .show(ui, |ui| {
            for ri in &mut mat.render_infos {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&ri.name).monospace().size(11.5));
                    match &mut ri.value {
                        RenderInfoValue::Int(v) => {
                            for x in v.iter_mut() {
                                if ui.add(egui::DragValue::new(x)).changed() {
                                    act.dirty = true;
                                }
                            }
                        }
                        RenderInfoValue::Float(v) => {
                            for x in v.iter_mut() {
                                if ui.add(egui::DragValue::new(x).speed(0.05)).changed() {
                                    act.dirty = true;
                                }
                            }
                        }
                        RenderInfoValue::String(v) => {
                            for s in v.iter_mut() {
                                if ui.text_edit_singleline(s).changed() {
                                    act.dirty = true;
                                }
                            }
                        }
                    }
                });
            }
            if ui.small_button("+ Add RenderInfo (gsys_alpha_test_value)").clicked() {
                mat.render_infos.push(RenderInfo {
                    name: "gsys_alpha_test_value".into(),
                    value: RenderInfoValue::Float(vec![0.5]),
                });
                act.dirty = true;
            }
        });
}

pub fn show_bone_inspector(
    ui: &mut egui::Ui,
    pkg: &mut NsmbuPackage,
    model_idx: usize,
    bone_idx: usize,
    act: &mut InspectorActions,
) {
    let Some(model) = pkg.bfres.models.get_mut(model_idx) else { return };
    let parent_name = model
        .skeleton
        .bones
        .get(bone_idx)
        .and_then(|b| b.parent)
        .and_then(|pi| model.skeleton.bones.get(pi))
        .map(|pb| pb.name.clone())
        .unwrap_or_else(|| "<Root>".into());
    let Some(bone) = model.skeleton.bones.get_mut(bone_idx) else { return };

    theme::section_heading(ui, &format!("Bone: {}", bone.name));
    ui.horizontal(|ui| {
        ui.label("Name:");
        if ui.text_edit_singleline(&mut bone.name).changed() {
            act.dirty = true;
        }
        if ui.checkbox(&mut bone.visible, "Visible").changed() {
            act.dirty = true;
        }
    });
    ui.label(RichText::new(format!("Parent: {parent_name}")).color(tokens::MUTED));
    ui.label(
        RichText::new(format!(
            "Smooth Palette Index: {}  ·  Rigid Index: {}",
            bone.smooth_matrix_index, bone.rigid_matrix_index
        ))
        .small()
        .color(tokens::MUTED),
    );

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label("Position:");
        for c in 0..3 {
            if ui.add(egui::DragValue::new(&mut bone.translation[c]).speed(0.05)).changed() {
                act.dirty = true;
            }
        }
    });
    match &mut bone.rotation {
        BoneRotation::Euler(e) => {
            ui.horizontal(|ui| {
                ui.label("Rot (deg):");
                for c in 0..3 {
                    let mut deg = e[c].to_degrees();
                    if ui.add(egui::DragValue::new(&mut deg).speed(0.5)).changed() {
                        e[c] = deg.to_radians();
                        act.dirty = true;
                    }
                }
            });
        }
        BoneRotation::Quaternion(q) => {
            ui.horizontal(|ui| {
                ui.label("Quat:");
                for c in 0..4 {
                    if ui.add(egui::DragValue::new(&mut q[c]).speed(0.01)).changed() {
                        act.dirty = true;
                    }
                }
            });
        }
    }
    ui.horizontal(|ui| {
        ui.label("Scale:");
        for c in 0..3 {
            if ui.add(egui::DragValue::new(&mut bone.scale[c]).speed(0.02)).changed() {
                act.dirty = true;
            }
        }
    });

    ui.add_space(10.0);
    if ui.button("Open Skeleton Axis Fixer (Align to Vanilla Slot)...").clicked() {
        act.open_skeleton_fixer = true;
    }
}

pub fn show_texture_inspector(
    ui: &mut egui::Ui,
    bntx: &mut BntxFile,
    tex_idx: usize,
    preview_handle: Option<&egui::TextureHandle>,
    act: &mut InspectorActions,
) {
    if tex_idx >= bntx.textures.len() {
        return;
    }
    let tex = &mut bntx.textures[tex_idx];
    theme::section_heading(ui, &format!("Texture: {}", tex.name));

    ui.horizontal(|ui| {
        ui.label("Name:");
        if ui.text_edit_singleline(&mut tex.name).changed() {
            act.dirty = true;
            act.reupload_textures = true;
        }
    });
    ui.label(
        RichText::new(format!(
            "{} x {}  ·  {} mip(s)  ·  {}",
            tex.width,
            tex.height,
            tex.mip_count,
            tex.format.label()
        ))
        .color(tokens::MUTED),
    );

    // Format converter dropdown!
    let mut cur_fmt = tex.format;
    ui.horizontal(|ui| {
        ui.label("Switch Format:");
        egui::ComboBox::from_id_salt("bntx_fmt_combo")
            .selected_text(cur_fmt.label())
            .show_ui(ui, |ui| {
                for &f in BntxFormat::EDITABLE_FORMATS {
                    if ui.selectable_value(&mut cur_fmt, f, f.label()).changed() {
                        if let Ok(rgba) = tex.decode_rgba8() {
                            if let Ok(reenc) = BntxTexture::from_rgba8(tex.name.clone(), &rgba, cur_fmt, tex.mip_count > 1) {
                                *tex = reenc;
                                act.dirty = true;
                                act.reupload_textures = true;
                                act.status = Some(format!("Converted '{}' -> {}", tex.name, cur_fmt.label()));
                            }
                        }
                    }
                }
            });
    });

    let mut do_delete = false;
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        if ui.button("Replace Image...").clicked() {
            if let Some(p) = rfd::FileDialog::new()
                .add_filter("Images", &["png", "jpg", "jpeg", "tga", "bmp", "webp"])
                .pick_file()
            {
                if let Ok(bytes) = std::fs::read(&p) {
                    match BntxTexture::from_image_bytes(tex.name.clone(), &bytes, tex.format, true) {
                        Ok(new_t) => {
                            *tex = new_t;
                            act.dirty = true;
                            act.reupload_textures = true;
                            act.status = Some(format!("Replaced texture '{}'", tex.name));
                        }
                        Err(e) => act.status = Some(format!("Replace failed: {e:#}")),
                    }
                }
            }
        }
        if ui.button("Export PNG...").clicked() {
            if let Some(p) = rfd::FileDialog::new()
                .set_file_name(format!("{}.png", tex.name))
                .add_filter("PNG Image", &["png"])
                .save_file()
            {
                match tex.decode_rgba8().and_then(|img| Ok(img.save(&p)?)) {
                    Ok(_) => act.status = Some(format!("Exported PNG -> {}", p.display())),
                    Err(e) => act.status = Some(format!("Export failed: {e:#}")),
                }
            }
        }
        if ui.button("Delete").clicked() {
            do_delete = true;
        }
    });
    if do_delete {
        let rm = bntx.textures.remove(tex_idx).name;
        act.dirty = true;
        act.reupload_textures = true;
        act.status = Some(format!("Deleted texture '{rm}'"));
        return;
    }

    ui.horizontal(|ui| {
        if ui.small_button("Resize 0.5x").clicked() && tex.width >= 8 && tex.height >= 8 {
            if let Ok(r) = tex.resized(tex.width / 2, tex.height / 2) {
                *tex = r;
                act.dirty = true;
                act.reupload_textures = true;
            }
        }
        if ui.small_button("Resize 2x").clicked() && tex.width <= 1024 && tex.height <= 1024 {
            if let Ok(r) = tex.resized(tex.width * 2, tex.height * 2) {
                *tex = r;
                act.dirty = true;
                act.reupload_textures = true;
            }
        }
    });

    if let Some(handle) = preview_handle {
        ui.add_space(8.0);
        let avail = ui.available_width().clamp(120.0, 320.0);
        let sz = handle.size_vec2();
        let aspect = (sz.y / sz.x.max(1.0)).clamp(0.25, 4.0);
        ui.image((handle.id(), egui::vec2(avail, (avail * aspect).min(320.0))));
    }
}

pub fn show_skeletal_anim_inspector(
    ui: &mut egui::Ui,
    anim: &mut SkeletalAnim,
    act: &mut InspectorActions,
) {
    theme::section_heading(ui, &format!("Skeletal Anim (FSKA): {}", anim.name));
    ui.horizontal(|ui| {
        ui.label("Name:");
        if ui.text_edit_singleline(&mut anim.name).changed() {
            act.dirty = true;
        }
    });
    ui.horizontal(|ui| {
        ui.label("Frame Count:");
        let mut fc = anim.frame_count as i32;
        if ui.add(egui::DragValue::new(&mut fc).range(1..=100000)).changed() {
            anim.frame_count = fc.max(1) as u32;
            act.dirty = true;
        }
        if ui.checkbox(&mut anim.looping, "Loop").changed() {
            act.dirty = true;
        }
    });
    ui.horizontal(|ui| {
        ui.label("Rotation:");
        egui::ComboBox::from_id_salt("ska_rot_mode")
            .selected_text(format!("{:?}", anim.rotation_mode))
            .show_ui(ui, |ui| {
                for m in [RotationMode::Euler, RotationMode::Quaternion] {
                    if ui.selectable_value(&mut anim.rotation_mode, m, format!("{m:?}")).changed() {
                        act.dirty = true;
                    }
                }
            });
        ui.label("Scale:");
        egui::ComboBox::from_id_salt("ska_scale_mode")
            .selected_text(format!("{:?}", anim.scale_mode))
            .show_ui(ui, |ui| {
                for m in [ScaleMode::Maya, ScaleMode::Standard, ScaleMode::Softimage, ScaleMode::None] {
                    if ui.selectable_value(&mut anim.scale_mode, m, format!("{m:?}")).changed() {
                        act.dirty = true;
                    }
                }
            });
    });
    ui.label(
        RichText::new(format!(
            "Animated Bones: {}  ·  Total Curves: {}",
            anim.bones.len(),
            anim.bones.iter().map(|b| b.curves.len()).sum::<usize>()
        ))
        .small()
        .color(tokens::MUTED),
    );
}

pub fn show_material_anim_inspector(
    ui: &mut egui::Ui,
    anim: &mut MaterialAnim,
    current_frame: f32,
    act: &mut InspectorActions,
) {
    theme::section_heading(ui, &format!("Material Anim (FMAA): {}", anim.name));
    ui.horizontal(|ui| {
        ui.label("Name:");
        if ui.text_edit_singleline(&mut anim.name).changed() {
            act.dirty = true;
        }
    });
    ui.horizontal(|ui| {
        ui.label("Frame Count:");
        let mut fc = anim.frame_count as i32;
        if ui.add(egui::DragValue::new(&mut fc).range(1..=100000)).changed() {
            anim.frame_count = fc.max(1) as u32;
            act.dirty = true;
        }
        if ui.checkbox(&mut anim.looping, "Loop").changed() {
            act.dirty = true;
        }
    });
    ui.label(RichText::new(format!("Kind: {:?} · Textures: {}", anim.kind, anim.texture_names.len())).small().color(tokens::MUTED));

    for entry in &mut anim.entries {
        ui.group(|ui| {
            ui.label(RichText::new(&entry.material_name).strong());
            if !entry.tex_patterns.is_empty() {
                for tp in &entry.tex_patterns {
                    ui.label(RichText::new(format!("  TexPattern sampler '{}' ({} keys)", tp.sampler_name, tp.curve.as_ref().map(|c| c.frames.len()).unwrap_or(0))).small());
                }
            }
            ui.horizontal(|ui| {
                ui.label(format!("Vis @ frame {:.0}:", current_frame));
                if ui.small_button("Key Visible").clicked() {
                    insert_bool_key(&mut entry.visibility_curve, current_frame.round(), true);
                    entry.visibility_base.get_or_insert(true);
                    act.dirty = true;
                }
                if ui.small_button("Key Hidden").clicked() {
                    insert_bool_key(&mut entry.visibility_curve, current_frame.round(), false);
                    entry.visibility_base.get_or_insert(true);
                    act.dirty = true;
                }
            });
        });
    }
}

pub fn show_bone_vis_inspector(
    ui: &mut egui::Ui,
    anim: &mut BoneVisAnim,
    current_frame: f32,
    act: &mut InspectorActions,
) {
    theme::section_heading(ui, &format!("Bone Vis Anim (FBVS): {}", anim.name));
    ui.horizontal(|ui| {
        ui.label("Name:");
        if ui.text_edit_singleline(&mut anim.name).changed() {
            act.dirty = true;
        }
    });
    ui.horizontal(|ui| {
        ui.label("Frame Count:");
        let mut fc = anim.frame_count as i32;
        if ui.add(egui::DragValue::new(&mut fc).range(1..=100000)).changed() {
            anim.frame_count = fc.max(1) as u32;
            act.dirty = true;
        }
        if ui.checkbox(&mut anim.looping, "Loop").changed() {
            act.dirty = true;
        }
    });

    ui.add_space(4.0);
    let mut pending_key: Option<(u32, bool)> = None;
    for (idx, bname) in anim.bone_names.iter().enumerate() {
        ui.horizontal(|ui| {
            ui.label(RichText::new(bname).monospace().size(12.0));
            if ui.small_button("Show @ frame").clicked() {
                pending_key = Some((idx as u32, true));
            }
            if ui.small_button("Hide @ frame").clicked() {
                pending_key = Some((idx as u32, false));
            }
        });
    }
    if let Some((idx, vis)) = pending_key {
        set_bone_vis_key(anim, idx, current_frame.round(), vis);
        act.dirty = true;
    }
}

pub fn show_bfsha_inspector(ui: &mut egui::Ui, bfsha: &BfshaFile, model_idx: usize) {
    let Some(sm) = bfsha.shader_models.get(model_idx) else { return };
    theme::section_heading(ui, &format!("BFSHA Shader Model: {}", sm.name));
    ui.label(
        RichText::new(format!(
            "Archive: {} v{}.{}.{}  ·  Programs: {}",
            bfsha.name, bfsha.version.0, bfsha.version.1, bfsha.version.2, sm.program_count
        ))
        .small()
        .color(tokens::MUTED),
    );
    ui.label(
        RichText::new(format!("Supported gsys_weight (Skin Count): {:?}", sm.supported_skin_counts()))
            .color(tokens::SUCCESS),
    );
    let (has_at, has_rs) = sm.supports_alpha_modes();
    ui.label(format!(
        "Alpha Test Option: {}  ·  RenderState Option: {}",
        if has_at { "Yes" } else { "No" },
        if has_rs { "Yes" } else { "No" }
    ));

    egui::CollapsingHeader::new(format!("Static Options ({})", sm.static_options.len()))
        .default_open(true)
        .show(ui, |ui| {
            for o in &sm.static_options {
                ui.label(RichText::new(format!("{} = {:?}", o.name, o.choices)).monospace().size(11.5));
            }
        });
    egui::CollapsingHeader::new(format!("Dynamic Options ({})", sm.dynamic_options.len()))
        .default_open(true)
        .show(ui, |ui| {
            for o in &sm.dynamic_options {
                ui.label(RichText::new(format!("{} = {:?}", o.name, o.choices)).monospace().size(11.5));
            }
        });
    egui::CollapsingHeader::new(format!("Samplers ({})", sm.samplers.len()))
        .show(ui, |ui| {
            for s in &sm.samplers {
                ui.label(RichText::new(s).monospace().size(11.5));
            }
        });
    egui::CollapsingHeader::new(format!("Uniform Blocks ({})", sm.uniform_blocks.len()))
        .show(ui, |ui| {
            for ub in &sm.uniform_blocks {
                egui::CollapsingHeader::new(format!("{} ({} bytes, {} uniforms)", ub.name, ub.size, ub.uniforms.len()))
                    .show(ui, |ui| {
                        for u in &ub.uniforms {
                            ui.label(RichText::new(format!("+0x{:03X}  {}", u.offset, u.name)).monospace().size(11.0));
                        }
                    });
            }
        });
}

fn insert_bool_key(curve: &mut Option<joobitz_formats::bfres::AnimCurve>, frame: f32, visible: bool) {
    let val = if visible { 1.0 } else { 0.0 };
    if let Some(c) = curve {
        if let Some(pos) = c.frames.iter().position(|&f| (f - frame).abs() < 0.01) {
            c.keys[pos][0] = val;
        } else {
            let idx = c.frames.iter().position(|&f| f > frame).unwrap_or(c.frames.len());
            c.frames.insert(idx, frame);
            c.keys.insert(idx, [val, 0.0, 0.0, 0.0]);
        }
        c.start_frame = c.frames.first().copied().unwrap_or(0.0);
        c.end_frame = c.frames.last().copied().unwrap_or(0.0);
        c.interpolation = CurveInterpolation::StepBool;
    } else {
        *curve = Some(make_step_bool_curve(0, &[(frame, visible)]));
    }
}

fn set_bone_vis_key(anim: &mut BoneVisAnim, target_idx: u32, frame: f32, visible: bool) {
    let val = if visible { 1.0 } else { 0.0 };
    if let Some(c) = anim.curves.iter_mut().find(|c| c.target_offset == target_idx) {
        if let Some(pos) = c.frames.iter().position(|&f| (f - frame).abs() < 0.01) {
            c.keys[pos][0] = val;
        } else {
            let idx = c.frames.iter().position(|&f| f > frame).unwrap_or(c.frames.len());
            c.frames.insert(idx, frame);
            c.keys.insert(idx, [val, 0.0, 0.0, 0.0]);
        }
        c.start_frame = c.frames.first().copied().unwrap_or(0.0);
        c.end_frame = c.frames.last().copied().unwrap_or(0.0);
    } else {
        anim.curves.push(make_step_bool_curve(target_idx, &[(frame, visible)]));
    }
}

#[allow(dead_code)]
fn _unused(_: Color32, _: &Material) {}
