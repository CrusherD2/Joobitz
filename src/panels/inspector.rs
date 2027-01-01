//! What the properties panel shows for each kind of thing. The panel itself shows its name.

use crate::theme::{self, tokens};
use egui::RichText;
use joobitz_formats::bfres::{
    BoneRotation, BoneVisAnim, CurveInterpolation, MaterialAnim, ParamValue,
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

impl InspectorTarget {
    /// Whether it is a part of one of the file's models.
    pub fn is_in_model(&self) -> bool {
        matches!(self, Self::Shape(_) | Self::Material(_) | Self::Bone(_))
    }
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

    act.dirty |= name_row(ui, &mut model.shapes[shape_idx].name);

    let mat_names: Vec<String> = model.materials.iter().map(|m| m.name.clone()).collect();
    if let Some(i) = pick_row(ui, 1, "Material", shape.material_index, &mat_names) {
        model.shapes[shape_idx].material_index = i;
        act.dirty = true;
        act.reupload_model = true;
    }
    let bone_names: Vec<String> = model.skeleton.bones.iter().map(|b| b.name.clone()).collect();
    if let Some(i) = pick_row(ui, 2, "Attached to", shape.bone_index, &bone_names) {
        model.shapes[shape_idx].bone_index = i;
        act.dirty = true;
        act.reupload_model = true;
    }

    theme::section_heading(ui, "Skinning");
    let mut skin_count = [shape.skin_count];
    if field_row(ui, 0, "Skin count", |ui| {
        ui.add_sized(value_size(ui), egui::DragValue::new(&mut skin_count[0]).range(0..=4))
            .on_hover_text("The most bones that can move one vertex")
            .changed()
    }) {
        let [new_sc] = skin_count;
        model.shapes[shape_idx].skin_count = new_sc;
        let vbi = model.shapes[shape_idx].vertex_buffer_index;
        if let Some(vb) = model.vertex_buffers.get_mut(vbi) {
            vb.set_skin_count(new_sc);
        }
        act.dirty = true;
        act.reupload_model = true;
        act.status = Some(format!("The skin count of {} is now {new_sc}", model.shapes[shape_idx].name));
    }

    // Check compatibility with BFSHA `gsys_weight`
    if let (Some(bfsha), Some(mat)) = (&pkg.bfsha, model.materials.get(shape.material_index)) {
        if let Some(sa) = &mat.shader_assign {
            if let Some(sm) = bfsha.find_model(&sa.model) {
                let supported = sm.supported_skin_counts();
                let ok = supported.contains(&model.shapes[shape_idx].skin_count);
                let col = if ok { tokens::success() } else { tokens::warning() };
                let supported: Vec<String> = supported.iter().map(|n| n.to_string()).collect();
                ui.label(
                    RichText::new(format!("Its shader works with {}.", supported.join(", "))).size(13.5).color(col),
                );
            }
        }
    }

    // Geometry summary
    if let Some(vb) = model.vertex_buffers.get(shape.vertex_buffer_index) {
        theme::section_heading(ui, "Geometry");
        text_row(ui, 0, "Vertices", vb.vertex_count);
        text_row(ui, 1, "Levels of detail", shape.lods.len());
        if let Some(lod) = shape.lods.first() {
            text_row(ui, 2, "Indices", format!("{} ({:?})", lod.indices.len(), lod.primitive));
        }
        text_row(ui, 3, "Bones used", shape.skin_bone_indices.len());
        theme::section_heading(ui, "Vertex attributes");
        for (i, a) in vb.attributes.iter().enumerate() {
            text_row(ui, i, &a.name, format!("{:?}", a.format));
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

    let mat = &mut model.materials[mat_idx];
    act.dirty |= name_row(ui, &mut mat.name);
    act.dirty |= check_row(ui, 1, "Visible", &mut mat.visible);
    ui.add_space(6.0);
    let current = match mat.render_info_str("gsys_render_state_mode") {
        Some("mask") => 1,
        Some("translucent") => 2,
        _ => 0,
    };
    ui.horizontal(|ui| {
        ui.add_space(4.0);
        ui.spacing_mut().item_spacing.x = 6.0;
        for (i, (name, hint)) in [
            ("Opaque", "Solid everywhere"),
            ("Cutout", "Every pixel is either solid or gone, as on eyelashes"),
            ("See-through", "Blends with what is behind it"),
        ]
        .into_iter()
        .enumerate()
        {
            if theme::toggle(ui, &mut (i == current), name).on_hover_text(hint).clicked() {
                match i {
                    0 => mat.apply_opaque_preset(),
                    1 => mat.apply_alpha_mask_preset(0.5),
                    _ => mat.apply_translucent_preset(),
                }
                act.dirty = true;
                act.status = Some(format!("{} is now {}", mat.name, name.to_lowercase()));
            }
        }
    });
    ui.add_space(4.0);

    // ---- Shader Assign & Options (EDITABLE!) ----
    theme::section_heading(ui, "Shader");
    if let Some(ref mut sa) = mat.shader_assign {
        act.dirty |= edit_row(ui, 0, "Archive", &mut sa.archive);
        if bfsha_models.is_empty() {
            act.dirty |= edit_row(ui, 1, "Shader", &mut sa.model);
        } else {
            let now = bfsha_models.iter().position(|m| *m == sa.model);
            if let Some(i) = pick_row(ui, 1, "Shader", now.unwrap_or(usize::MAX), &bfsha_models) {
                sa.model = bfsha_models[i].clone();
                act.dirty = true;
            }
        }

        let active_sm = bfsha_clone
            .as_ref()
            .and_then(|b| b.find_model(&sa.model));

        theme::group(ui, format!("Shader options ({})", sa.options.len()), true, |ui| {
                let mut remove_idx = None;
                for (oi, (k, v)) in sa.options.iter_mut().enumerate() {
                    // The BFSHA lists the values an option can have.
                    let choices = active_sm.and_then(|sm| {
                        sm.static_options
                            .iter()
                            .chain(sm.dynamic_options.iter())
                            .find(|o| o.name == *k)
                            .map(|o| &o.choices)
                            .filter(|c| !c.is_empty())
                    });
                    act.dirty |= field_row(ui, oi, k, |ui| {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("x").on_hover_text("Remove this option").clicked() {
                                remove_idx = Some(oi);
                            }
                            let width = ui.available_width();
                            let Some(choices) = choices else {
                                return ui.add(egui::TextEdit::singleline(v).desired_width(width)).changed();
                            };
                            let mut changed = false;
                            egui::ComboBox::from_id_salt(("sh_opt", oi))
                                .width(width)
                                .selected_text(v.as_str())
                                .show_ui(ui, |ui| {
                                    for c in choices {
                                        changed |= ui.selectable_value(v, c.clone(), c).changed();
                                    }
                                });
                            changed
                        })
                        .inner
                    });
                }
                if let Some(ri) = remove_idx {
                    sa.options.remove(ri);
                    act.dirty = true;
                }
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(new_opt_key).hint_text("New option").desired_width(150.0));
                    ui.add(egui::TextEdit::singleline(new_opt_val).hint_text("Value").desired_width(70.0));
                    if ui.button("Add").clicked() && !new_opt_key.is_empty() {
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
    theme::group(ui, format!("Textures ({})", mat.samplers.len()), true, |ui| {
            let n = mat.samplers.len().max(mat.texture_refs.len());
            for i in 0..n {
                if i >= mat.texture_refs.len() {
                    mat.texture_refs.resize(i + 1, String::new());
                }
                let slot = mat.samplers.get(i).map_or("_a?", |s| s.name.as_str()).to_owned();
                let texture = &mut mat.texture_refs[i];
                ui.horizontal(|ui| {
                    let (rect, response) = ui.allocate_exact_size(egui::Vec2::splat(56.0), egui::Sense::hover());
                    let thumb = tex_thumbs.get(texture);
                    theme::thumbnail(ui.painter(), rect.shrink(1.0), thumb.map(egui::TextureHandle::id));
                    if thumb.is_some() {
                        response.on_hover_text(texture.as_str());
                    }
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(&slot).font(theme::bold(14.5)));
                            egui::ComboBox::from_id_salt(("tex_ref_combo", i))
                                .width(ui.available_width())
                                .truncate()
                                .selected_text(if texture.is_empty() { "None" } else { texture.as_str() })
                                .show_ui(ui, |ui| {
                                    for name in &tex_names {
                                        act.dirty |= ui.selectable_value(texture, name.clone(), name).changed();
                                    }
                                });
                        });
                        let Some(sampler) = mat.samplers.get_mut(i) else { return };
                        ui.horizontal(|ui| {
                            let width = (ui.available_width() - 90.0) * 0.5 - 6.0;
                            for (axis, wrap) in [("U", &mut sampler.wrap_u), ("V", &mut sampler.wrap_v)] {
                                egui::ComboBox::from_id_salt(("wrap", i, axis))
                                    .width(width)
                                    .truncate()
                                    .selected_text(format!("{axis} {wrap:?}"))
                                    .show_ui(ui, |ui| {
                                        for mode in
                                            [WrapMode::Repeat, WrapMode::Mirror, WrapMode::Clamp, WrapMode::Border]
                                        {
                                            act.dirty |=
                                                ui.selectable_value(wrap, mode, format!("{mode:?}")).changed();
                                        }
                                    })
                                    .response
                                    .on_hover_text("What shows past the edge of the texture");
                            }
                            act.dirty |= ui
                                .checkbox(&mut sampler.filter_linear, "Smooth")
                                .on_hover_text("Blend between pixels")
                                .changed();
                        });
                    });
                });
                ui.add_space(5.0);
            }
        });

    // ---- Shader Parameters (Live Colors, Sliders, TexSRT!) ----
    ui.add_space(4.0);
    theme::group(ui, format!("Shader values ({})", mat.params.len()), true, |ui| {
            for (i, p) in mat.params.iter_mut().enumerate() {
                if param_rows(ui, i, &p.name, &mut p.value) {
                    act.dirty = true;
                }
            }
        });

    // ---- Render Infos ----
    ui.add_space(4.0);
    theme::group(ui, format!("Render infos ({})", mat.render_infos.len()), false, |ui| {
            for (i, ri) in mat.render_infos.iter_mut().enumerate() {
                act.dirty |= field_row(ui, i, &ri.name, |ui| match &mut ri.value {
                    RenderInfoValue::Int(v) => number_cells(ui, v, 1.0),
                    RenderInfoValue::Float(v) => number_cells(ui, v, 0.05),
                    RenderInfoValue::String(v) => {
                        let mut changed = false;
                        let width = cell_width(ui, v.len().max(1));
                        for s in v.iter_mut() {
                            changed |= ui.add(egui::TextEdit::singleline(s).desired_width(width)).changed();
                        }
                        changed
                    }
                });
            }
            if ui.button("Add gsys_alpha_test_value").clicked() {
                mat.render_infos.push(RenderInfo {
                    name: "gsys_alpha_test_value".into(),
                    value: RenderInfoValue::Float(vec![0.5]),
                });
                act.dirty = true;
            }
        });

    ui.add_space(10.0);
    ui.horizontal(|ui| {
        ui.add_space(4.0);
        if theme::button(ui, "Duplicate").clicked() {
            let name = format!("{}_copy", model.materials[mat_idx].name);
            let copy = model.materials[mat_idx].duplicate_as(name.clone());
            model.materials.push(copy);
            act.dirty = true;
            act.status = Some(format!("Added {name}"));
        }
        if theme::button_enabled(ui, model.materials.len() > 1, "Delete").clicked() {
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
            act.status = Some(format!("Deleted {removed}"));
        }
    });
    ui.add_space(8.0);
}

pub fn show_bone_inspector(
    ui: &mut egui::Ui,
    pkg: &mut NsmbuPackage,
    model_idx: usize,
    bone_idx: usize,
    can_fix_skeleton: bool,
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

    act.dirty |= name_row(ui, &mut bone.name);
    text_row(ui, 1, "Parent", parent_name);
    act.dirty |= check_row(ui, 0, "Visible", &mut bone.visible);

    theme::section_heading(ui, "Rest pose");
    act.dirty |= field_row(ui, 0, "Position", |ui| number_cells(ui, &mut bone.translation[..3], 0.05));
    act.dirty |= match &mut bone.rotation {
        BoneRotation::Euler(angles) => field_row(ui, 1, "Rotation", |ui| {
            let mut degrees = [0, 1, 2].map(|i| angles[i].to_degrees());
            let before = degrees;
            let changed = number_cells(ui, &mut degrees, 0.5);
            for i in 0..3 {
                if degrees[i] != before[i] {
                    angles[i] = degrees[i].to_radians();
                }
            }
            changed
        }),
        BoneRotation::Quaternion(q) => field_row(ui, 1, "Rotation", |ui| number_cells(ui, &mut q[..4], 0.01)),
    };
    act.dirty |= field_row(ui, 2, "Scale", |ui| number_cells(ui, &mut bone.scale[..3], 0.02));

    theme::section_heading(ui, "Skinning");
    text_row(ui, 0, "Smooth index", bone.smooth_matrix_index);
    text_row(ui, 1, "Rigid index", bone.rigid_matrix_index);

    ui.add_space(10.0);
    if can_fix_skeleton && theme::button(ui, "Fix Skeleton Axes...").clicked() {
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
    if let Some(handle) = preview_handle {
        let size = handle.size_vec2();
        let (area, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 230.0), egui::Sense::hover());
        let area = area.shrink2(egui::vec2(4.0, 2.0));
        ui.painter().rect_filled(area, theme::RADIUS, egui::Color32::from_rgb(0x62, 0x68, 0x7A));
        let room = area.shrink(6.0).size();
        let fitted = size * (room.x / size.x.max(1.0)).min(room.y / size.y.max(1.0));
        egui::Image::new(handle).paint_at(ui, egui::Rect::from_center_size(area.center(), fitted));
        let line = egui::Stroke::new(2.5, tokens::line());
        ui.painter().rect_stroke(area, theme::RADIUS, line, egui::StrokeKind::Inside);
        ui.add_space(6.0);
    }

    if name_row(ui, &mut tex.name) {
        act.dirty = true;
        act.reupload_textures = true;
    }
    text_row(ui, 1, "Size", format!("{} x {}", tex.width, tex.height));
    text_row(ui, 0, "Mipmaps", tex.mip_count);
    let formats = BntxFormat::EDITABLE_FORMATS;
    let labels: Vec<String> = formats.iter().map(|f| f.label().to_string()).collect();
    let now = formats.iter().position(|&f| f == tex.format);
    let picked = field_row(ui, 1, "Format", |ui| {
        let current = tex.format.label().to_string();
        combo(ui, "Format", now.unwrap_or(usize::MAX), &current, &labels)
    });
    if let Some(i) = picked {
        let converted = tex
            .decode_rgba8()
            .and_then(|rgba| BntxTexture::from_rgba8(tex.name.clone(), &rgba, formats[i], tex.mip_count > 1));
        match converted {
            Ok(new) => {
                *tex = new;
                act.dirty = true;
                act.reupload_textures = true;
                act.status = Some(format!("{} is now {}", tex.name, labels[i]));
            }
            Err(e) => act.status = Some(format!("Couldn't convert {}: {e:#}", tex.name)),
        }
    }

    let mut do_delete = false;
    ui.add_space(10.0);
    ui.horizontal(|ui| {
        ui.add_space(4.0);
        if theme::button(ui, "Replace...").clicked() {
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
        if theme::button(ui, "Export PNG...").clicked() {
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
        if theme::button(ui, "Delete").clicked() {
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

    ui.add_space(5.0);
    ui.horizontal(|ui| {
        ui.add_space(4.0);
        if theme::button(ui, "Half Size").clicked() && tex.width >= 8 && tex.height >= 8 {
            if let Ok(r) = tex.resized(tex.width / 2, tex.height / 2) {
                *tex = r;
                act.dirty = true;
                act.reupload_textures = true;
            }
        }
        if theme::button(ui, "Double Size").clicked() && tex.width <= 1024 && tex.height <= 1024 {
            if let Ok(r) = tex.resized(tex.width * 2, tex.height * 2) {
                *tex = r;
                act.dirty = true;
                act.reupload_textures = true;
            }
        }
    });
}

pub fn show_skeletal_anim_inspector(
    ui: &mut egui::Ui,
    anim: &mut SkeletalAnim,
    act: &mut InspectorActions,
) {
    anim_rows(ui, &mut anim.name, &mut anim.frame_count, &mut anim.looping, act);
    let rotations = [RotationMode::Euler, RotationMode::Quaternion];
    let now = rotations.iter().position(|&m| m == anim.rotation_mode).unwrap_or(0);
    if let Some(i) = pick_row(ui, 3, "Rotations", now, &rotations.map(|m| format!("{m:?}"))) {
        anim.rotation_mode = rotations[i];
        act.dirty = true;
    }
    let scales = [ScaleMode::Maya, ScaleMode::Standard, ScaleMode::Softimage, ScaleMode::None];
    let now = scales.iter().position(|&m| m == anim.scale_mode).unwrap_or(0);
    if let Some(i) = pick_row(ui, 4, "Scaling", now, &scales.map(|m| format!("{m:?}"))) {
        anim.scale_mode = scales[i];
        act.dirty = true;
    }
    theme::section_heading(ui, &format!("Moves {} bones", anim.bones.len()));
    for (i, bone) in anim.bones.iter().enumerate() {
        let keys: usize = bone.curves.iter().map(|c| c.frames.len()).sum();
        text_row(ui, i, &bone.name, if keys == 1 { "1 key".into() } else { format!("{keys} keys") });
    }
}

pub fn show_material_anim_inspector(
    ui: &mut egui::Ui,
    anim: &mut MaterialAnim,
    current_frame: f32,
    act: &mut InspectorActions,
) {
    anim_rows(ui, &mut anim.name, &mut anim.frame_count, &mut anim.looping, act);
    text_row(ui, 3, "Changes", format!("{:?}", anim.kind));
    if !anim.texture_names.is_empty() {
        text_row(ui, 4, "Textures", anim.texture_names.len());
    }
    for entry in &mut anim.entries {
        theme::section_heading(ui, &entry.material_name);
        for (i, pattern) in entry.tex_patterns.iter().enumerate() {
            let keys = pattern.curve.as_ref().map_or(0, |c| c.frames.len());
            text_row(ui, i, &format!("Texture {}", pattern.sampler_name), format!("{keys} keys"));
        }
        if let Some(visible) = key_row(ui, entry.tex_patterns.len(), "Visibility", current_frame) {
            insert_bool_key(&mut entry.visibility_curve, current_frame.round(), visible);
            entry.visibility_base.get_or_insert(true);
            act.dirty = true;
        }
    }
}

pub fn show_bone_vis_inspector(
    ui: &mut egui::Ui,
    anim: &mut BoneVisAnim,
    current_frame: f32,
    act: &mut InspectorActions,
) {
    anim_rows(ui, &mut anim.name, &mut anim.frame_count, &mut anim.looping, act);
    theme::section_heading(ui, "Bones");
    let mut pending_key: Option<(u32, bool)> = None;
    for (i, bone) in anim.bone_names.iter().enumerate() {
        if let Some(visible) = key_row(ui, i, bone, current_frame) {
            pending_key = Some((i as u32, visible));
        }
    }
    if let Some((idx, vis)) = pending_key {
        set_bone_vis_key(anim, idx, current_frame.round(), vis);
        act.dirty = true;
    }
}

pub fn show_bfsha_inspector(ui: &mut egui::Ui, bfsha: &BfshaFile, model_idx: usize) {
    let Some(sm) = bfsha.shader_models.get(model_idx) else { return };
    let (major, minor, patch) = (bfsha.version.0, bfsha.version.1, bfsha.version.2);
    text_row(ui, 0, "Archive", &bfsha.name);
    text_row(ui, 1, "Version", format!("{major}.{minor}.{patch}"));
    text_row(ui, 2, "Programs", sm.program_count);
    let counts: Vec<String> = sm.supported_skin_counts().iter().map(|n| n.to_string()).collect();
    text_row(ui, 3, "Skin counts", counts.join(", "));
    let (cutout, render_state) = sm.supports_alpha_modes();
    let yes = |b| if b { "Yes" } else { "No" };
    text_row(ui, 4, "Alpha test", yes(cutout));
    text_row(ui, 5, "Render states", yes(render_state));

    theme::group(ui, format!("Static options ({})", sm.static_options.len()), true, |ui| {
        for (i, o) in sm.static_options.iter().enumerate() {
            text_row(ui, i, &o.name, o.choices.join(", "));
        }
    });
    theme::group(ui, format!("Dynamic options ({})", sm.dynamic_options.len()), true, |ui| {
        for (i, o) in sm.dynamic_options.iter().enumerate() {
            text_row(ui, i, &o.name, o.choices.join(", "));
        }
    });
    theme::group(ui, format!("Samplers ({})", sm.samplers.len()), false, |ui| {
        for (i, sampler) in sm.samplers.iter().enumerate() {
            text_row(ui, i, sampler, "");
        }
    });
    theme::group(ui, format!("Uniform blocks ({})", sm.uniform_blocks.len()), false, |ui| {
        for block in &sm.uniform_blocks {
            theme::group(ui, format!("{} ({} bytes)", block.name, block.size), false, |ui| {
                for (i, uniform) in block.uniforms.iter().enumerate() {
                    text_row(ui, i, &uniform.name, format!("0x{:03X}", uniform.offset));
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

// ---------------------------------------------------------------------------------------------
// Aligned rows
// ---------------------------------------------------------------------------------------------

/// Number of value columns, so values of different sizes line up.
const COLUMNS: usize = 4;

/// A row with its name in a fixed column and its value in the rest.
fn field_row<R>(ui: &mut egui::Ui, index: usize, name: &str, value: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let height = ui.spacing().interact_size.y;
    let width = ui.available_width();
    let row = egui::Rect::from_min_size(ui.cursor().min, egui::vec2(width, height));
    if index % 2 == 1 {
        ui.painter().rect_filled(row.expand2(egui::vec2(2.0, 1.0)), theme::RADIUS, tokens::stripe());
    }
    ui.spacing_mut().item_spacing.y = 3.0;
    ui.allocate_ui_with_layout(row.size(), egui::Layout::left_to_right(egui::Align::Center), |ui| {
        let name_width = (width * 0.42).clamp(100.0, 220.0);
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(name_width, height), egui::Sense::hover());
        let label = egui::Label::new(RichText::new(name)).truncate().selectable(false);
        let room = rect.with_min_x(rect.left() + 6.0);
        ui.new_child(
            egui::UiBuilder::new().max_rect(room).layout(egui::Layout::left_to_right(egui::Align::Center)),
        )
        .add(label);
        if !name.is_empty() {
            response.on_hover_text(name);
        }
        value(ui)
    })
    .inner
}

/// Width of one of `count` cells that fill the row.
fn cell_width(ui: &egui::Ui, count: usize) -> f32 {
    let gaps = ui.spacing().item_spacing.x * (count - 1) as f32;
    ((ui.available_width() - gaps) / count as f32).max(20.0)
}

/// Up to `COLUMNS` numbers in the value columns. Returns whether one changed.
fn number_cells<N: egui::emath::Numeric>(ui: &mut egui::Ui, values: &mut [N], speed: f64) -> bool {
    ui.spacing_mut().item_spacing.x = 4.0;
    // Without room above and below, so a cell is no taller than its row.
    ui.spacing_mut().button_padding = egui::vec2(2.0, 0.0);
    let size = egui::vec2(cell_width(ui, COLUMNS), ui.spacing().interact_size.y);
    let mut changed = false;
    for value in values {
        changed |= ui.add_sized(size, egui::DragValue::new(value).speed(speed).max_decimals(3)).changed();
    }
    changed
}

/// The rows of a shader parameter. Returns whether it changed.
fn param_rows(ui: &mut egui::Ui, index: usize, name: &str, value: &mut ParamValue) -> bool {
    /// Rows of `per_row` numbers, with the name on the first.
    fn number_rows<N: egui::emath::Numeric>(
        ui: &mut egui::Ui,
        index: usize,
        name: &str,
        values: &mut [N],
        per_row: usize,
        speed: f64,
    ) -> bool {
        let mut changed = false;
        for (r, row) in values.chunks_mut(per_row).enumerate() {
            let name = if r == 0 { name } else { "" };
            changed |= field_row(ui, index, name, |ui| number_cells(ui, row, speed));
        }
        changed
    }
    let mut parts = |rows: &mut [(&str, &mut [f32])]| {
        let mut changed = false;
        field_row(ui, index, name, |_| ());
        for (part, values) in rows {
            changed |= field_row(ui, index, &format!("    {part}"), |ui| number_cells(ui, values, 0.02));
        }
        changed
    };
    match value {
        ParamValue::Float(v) if name.to_lowercase().contains("color") && matches!(v.len(), 3 | 4) => {
            field_row(ui, index, name, |ui| {
                ui.spacing_mut().interact_size.x = cell_width(ui, COLUMNS);
                if let Ok(rgba) = <&mut [f32; 4]>::try_from(v.as_mut_slice()) {
                    ui.color_edit_button_rgba_unmultiplied(rgba).changed()
                } else if let Ok(rgb) = <&mut [f32; 3]>::try_from(v.as_mut_slice()) {
                    ui.color_edit_button_rgb(rgb).changed()
                } else {
                    false
                }
            })
        }
        ParamValue::Float(v) => {
            // 2x2 matrices and up are laid out by row.
            let per_row = match v.len() {
                6 | 9 => 3,
                _ => COLUMNS,
            };
            number_rows(ui, index, name, v, per_row, 0.02)
        }
        ParamValue::Int(v) => number_rows(ui, index, name, v, COLUMNS, 0.1),
        ParamValue::UInt(v) => number_rows(ui, index, name, v, COLUMNS, 0.1),
        ParamValue::Bool(v) => field_row(ui, index, name, |ui| {
            let mut changed = false;
            for x in v.iter_mut() {
                changed |= ui.checkbox(x, "").changed();
            }
            changed
        }),
        ParamValue::TexSrt { values, .. } | ParamValue::TexSrtEx { values, .. } => {
            let (scale, rest) = values.split_at_mut(2);
            let (rotation, translation) = rest.split_at_mut(1);
            parts(&mut [("Scale", scale), ("Rotation", rotation), ("Translation", &mut translation[..2])])
        }
        ParamValue::Srt2d(a) => {
            let (scale, rest) = a.split_at_mut(2);
            let (rotation, translation) = rest.split_at_mut(1);
            parts(&mut [("Scale", scale), ("Rotation", rotation), ("Translation", &mut translation[..2])])
        }
        ParamValue::Srt3d(a) => {
            let (scale, rest) = a.split_at_mut(3);
            let (rotation, translation) = rest.split_at_mut(3);
            parts(&mut [("Scale", scale), ("Rotation", rotation), ("Translation", &mut translation[..3])])
        }
    }
}

/// The size of a single number, as wide as two of the columns.
fn value_size(ui: &egui::Ui) -> egui::Vec2 {
    egui::vec2(cell_width(ui, 2), ui.spacing().interact_size.y)
}

fn edit_row(ui: &mut egui::Ui, index: usize, name: &str, value: &mut String) -> bool {
    field_row(ui, index, name, |ui| {
        ui.add(egui::TextEdit::singleline(value).desired_width(ui.available_width()).align(egui::Align2::LEFT_CENTER)).changed()
    })
}

fn name_row(ui: &mut egui::Ui, value: &mut String) -> bool {
    edit_row(ui, 0, "Name", value)
}

fn check_row(ui: &mut egui::Ui, index: usize, name: &str, value: &mut bool) -> bool {
    field_row(ui, index, name, |ui| ui.checkbox(value, "").changed())
}

/// A value that can't be edited.
fn text_row(ui: &mut egui::Ui, index: usize, name: &str, value: impl ToString) {
    let value = value.to_string();
    field_row(ui, index, name, |ui| {
        ui.add(egui::Label::new(RichText::new(&value).color(tokens::muted())).truncate());
    });
}

/// Picks one of `names`. Returns it when another one was picked.
fn pick_row(ui: &mut egui::Ui, index: usize, name: &str, now: usize, names: &[String]) -> Option<usize> {
    let current = names.get(now).map_or("None", String::as_str);
    field_row(ui, index, name, |ui| combo(ui, name, now, current, names))
}

fn combo(ui: &mut egui::Ui, id: &str, now: usize, current: &str, names: &[String]) -> Option<usize> {
    let mut picked = None;
    egui::ComboBox::from_id_salt(id).width(ui.available_width()).truncate().selected_text(current).show_ui(ui, |ui| {
        for (i, name) in names.iter().enumerate() {
            if ui.selectable_label(i == now, name).clicked() && i != now {
                picked = Some(i);
            }
        }
    });
    picked
}

/// What all animations have.
fn anim_rows(
    ui: &mut egui::Ui,
    name: &mut String,
    frame_count: &mut u32,
    looping: &mut bool,
    act: &mut InspectorActions,
) {
    act.dirty |= name_row(ui, name);
    act.dirty |= field_row(ui, 1, "Frames", |ui| {
        ui.add_sized(value_size(ui), egui::DragValue::new(frame_count).range(1..=100_000)).changed()
    });
    act.dirty |= check_row(ui, 2, "Loops", looping);
}

/// Buttons that set a visibility key at the current frame. Returns what to set it to.
fn key_row(ui: &mut egui::Ui, index: usize, name: &str, frame: f32) -> Option<bool> {
    field_row(ui, index, name, |ui| {
        let mut key = None;
        for (label, visible) in [("Show", true), ("Hide", false)] {
            let hint = format!("From frame {frame:.0} on");
            if ui.button(label).on_hover_text(hint).clicked() {
                key = Some(visible);
            }
        }
        key
    })
}
