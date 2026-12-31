//! Main Joobitz Studio application shell — SSBH Studio aesthetic (rail + collapsible outliner
//! + live 3D Wii_UBER wgpu viewport + collapsible inspector + bottom timeline + native Sound Studio).

use crate::audio_player::AudioPlayer;
use crate::icons;
use crate::panels::inspector::{self, InspectorActions, InspectorTarget};
use crate::panels::sound_studio::SoundStudioState;
use crate::theme::{self, tokens};
use eframe::egui_wgpu;
use egui::{Color32, ColorImage, RichText, Sense, TextureHandle, Vec2};
use joobitz_formats::bfres::skeleton_fix::{SkeletonFixOptions, fix_model_skeleton};
use joobitz_formats::bfres::{BoneVisAnim, MaterialAnim, MaterialAnimEntry, MaterialAnimKind};
use joobitz_formats::bfsha::BfshaFile;
use joobitz_formats::bntx::{BntxFile, BntxFormat, BntxTexture};
use joobitz_formats::NsmbuPackage;
use joobitz_render::{OrbitCamera, RenderOptions, ShadingMode, ViewportRenderer};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceTab {
    Model,
    Materials,
    Textures,
    Animations,
    Shaders,
    Sound,
}

impl WorkspaceTab {
    const ALL: &'static [(WorkspaceTab, &'static str)] = &[
        (WorkspaceTab::Model, "Models & Shapes"),
        (WorkspaceTab::Materials, "Materials & Shaders"),
        (WorkspaceTab::Textures, "Textures (BNTX)"),
        (WorkspaceTab::Animations, "Animations (FSKA / FMAA / FBVS)"),
        (WorkspaceTab::Shaders, "Wii_UBER Shader Archive (BFSHA)"),
        (WorkspaceTab::Sound, "Sound Studio (BFSAR)"),
    ];
}

pub struct JoobitzApp {
    tab: WorkspaceTab,
    // Primary open model (or combined) package
    model_path: Option<PathBuf>,
    model_pkg: Option<NsmbuPackage>,
    model_dirty: bool,
    selected_model_idx: usize,

    // Attached external animation package (can be loaded BEFORE or AFTER the model in ANY order!)
    anim_path: Option<PathBuf>,
    anim_pkg: Option<NsmbuPackage>,
    anim_dirty: bool,

    // Active playback selection
    active_ska: Option<(bool, usize)>, // (from_anim_pkg, index)
    active_fmaa: Option<(bool, usize)>,
    active_fbvs: Option<(bool, usize)>,
    anim_frame: f32,
    anim_playing: bool,
    anim_fps: f32,
    last_frame_time: Option<std::time::Instant>,

    // Selection & UI panels
    selected_target: InspectorTarget,
    left_panel_open: bool,
    right_panel_open: bool,
    new_opt_key: String,
    new_opt_val: String,

    // 3D wgpu viewport
    renderer: ViewportRenderer,
    viewport_tex_id: Option<egui::TextureId>,
    viewport_format: wgpu::TextureFormat,
    camera: OrbitCamera,
    shading: ShadingMode,
    show_grid: bool,
    show_skeleton: bool,
    show_wireframe: bool,
    attach_head: bool,
    needs_gpu_model_upload: bool,
    needs_gpu_tex_upload: bool,

    // Texture preview handle in inspector, cached BNTX thumbnails, & app logo texture
    tex_preview_cache: Option<(usize, TextureHandle)>,
    tex_thumbs: HashMap<String, TextureHandle>,
    tex_thumbs_dirty: bool,
    logo_tex: Option<TextureHandle>,

    // Per-tab search filters & persisted recent files
    tex_filter: String,
    anim_filter: String,
    recent_files: Vec<PathBuf>,

    // Skeleton Fixer modal
    show_skeleton_fixer: bool,
    ref_skel_path: Option<PathBuf>,
    skel_fix_opts: SkeletonFixOptions,

    // Native Sound Studio
    sound_studio: SoundStudioState,
    audio_player: AudioPlayer,

    status: String,
}

impl JoobitzApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_file: Option<PathBuf>) -> Self {
        theme::apply(&cc.egui_ctx);
        let rs = cc.wgpu_render_state.as_ref().expect("wgpu render state required");
        let viewport_format = wgpu::TextureFormat::Rgba8Unorm;
        let renderer = ViewportRenderer::new(&rs.device, &rs.queue, viewport_format);

        let logo_tex = image::load_from_memory(crate::LOGO_PNG_BYTES)
            .ok()
            .map(|img| {
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                let color_img =
                    ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
                cc.egui_ctx
                    .load_texture("joobitz_logo", color_img, egui::TextureOptions::LINEAR)
            });

        let mut app = Self {
            tab: WorkspaceTab::Model,
            model_path: None,
            model_pkg: None,
            model_dirty: false,
            selected_model_idx: 0,
            anim_path: None,
            anim_pkg: None,
            anim_dirty: false,
            active_ska: None,
            active_fmaa: None,
            active_fbvs: None,
            anim_frame: 0.0,
            anim_playing: false,
            anim_fps: 60.0,
            last_frame_time: None,
            selected_target: InspectorTarget::None,
            left_panel_open: true,
            right_panel_open: true,
            new_opt_key: String::new(),
            new_opt_val: String::new(),
            renderer,
            viewport_tex_id: None,
            viewport_format,
            camera: OrbitCamera::default(),
            shading: ShadingMode::WiiUber,
            show_grid: true,
            show_skeleton: false,
            show_wireframe: false,
            attach_head: true,
            needs_gpu_model_upload: false,
            needs_gpu_tex_upload: false,
            tex_preview_cache: None,
            tex_thumbs: HashMap::new(),
            tex_thumbs_dirty: false,
            logo_tex,
            tex_filter: String::new(),
            anim_filter: String::new(),
            recent_files: load_recent_files(),
            show_skeleton_fixer: false,
            ref_skel_path: None,
            skel_fix_opts: SkeletonFixOptions::default(),
            sound_studio: SoundStudioState::default(),
            audio_player: AudioPlayer::default(),
            status: "Ready — Open any NSMBU Deluxe .Nin_NX_NVN.szs, .bfres, or Sound.bfsar (Ctrl+O)".into(),
        };

        if let Some(path) = initial_file {
            app.open_any_file(&path);
        }
        app
    }

    pub fn open_any_file(&mut self, path: &Path) {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        if ext == "bfsar" {
            self.sound_studio.open_file(path);
            self.tab = WorkspaceTab::Sound;
            self.status = self.sound_studio.status_msg.clone();
            self.push_recent_file(path);
            return;
        }
        match NsmbuPackage::open_file(path) {
            Ok(pkg) => {
                self.push_recent_file(path);
                // Smart detection: if the file has animations and NO models, attach it as the active Animation package!
                // (Works whether you open Model first OR Animation first — completely fixes Switch-Toolbox's bug!)
                if pkg.bfres.models.is_empty()
                    && (!pkg.bfres.skeletal_anims.is_empty()
                        || !pkg.bfres.material_anims.is_empty()
                        || !pkg.bfres.bone_vis_anims.is_empty())
                {
                    let ska_cnt = pkg.bfres.skeletal_anims.len();
                    self.anim_pkg = Some(pkg);
                    self.anim_path = Some(path.to_path_buf());
                    self.anim_dirty = false;
                    if ska_cnt > 0 {
                        self.active_ska = Some((true, 0));
                        self.anim_frame = 0.0;
                    }
                    self.status = format!(
                        "Loaded animations from {} ({ska_cnt} skeletal anims)",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                } else {
                    let mcnt = pkg.bfres.models.len();
                    let tcnt = pkg.bfres.bntx.as_ref().map(|b| b.textures.len()).unwrap_or(0);
                    self.model_pkg = Some(pkg);
                    self.model_path = Some(path.to_path_buf());
                    self.model_dirty = false;
                    self.selected_model_idx = 0;
                    self.selected_target = InspectorTarget::None;
                    self.tex_preview_cache = None;
                    self.tex_thumbs.clear();
                    self.tex_thumbs_dirty = true;
                    self.needs_gpu_model_upload = true;
                    self.needs_gpu_tex_upload = true;
                    self.status = format!(
                        "Loaded {} ({mcnt} model(s), {tcnt} texture(s))",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
            }
            Err(e) => {
                self.status = format!("Failed to open {}: {e:#}", path.display());
            }
        }
    }

    fn push_recent_file(&mut self, path: &Path) {
        let pb = path.to_path_buf();
        self.recent_files.retain(|p| p != &pb);
        self.recent_files.insert(0, pb);
        self.recent_files.truncate(12);
        save_recent_files(&self.recent_files);
    }

    fn refresh_tex_thumbs(&mut self, ctx: &egui::Context) {
        if !self.tex_thumbs_dirty {
            return;
        }
        self.tex_thumbs.clear();
        if let Some(bntx) = self.model_pkg.as_ref().and_then(|p| p.bfres.bntx.as_ref()) {
            for tex in &bntx.textures {
                if let Ok(rgba) = tex.decode_rgba8() {
                    // Downscale large textures to 96x96 thumbnails for fast UI rendering
                    let (w, h) = rgba.dimensions();
                    let thumb = if w > 96 || h > 96 {
                        image::imageops::thumbnail(&rgba, 96, 96)
                    } else {
                        rgba
                    };
                    let (tw, th) = thumb.dimensions();
                    let cimg = ColorImage::from_rgba_unmultiplied(
                        [tw as usize, th as usize],
                        thumb.as_raw(),
                    );
                    let handle = ctx.load_texture(
                        format!("bntx_thumb_{}", tex.name),
                        cimg,
                        egui::TextureOptions::LINEAR,
                    );
                    self.tex_thumbs.insert(tex.name.clone(), handle);
                }
            }
        }
        self.tex_thumbs_dirty = false;
    }

    fn save_active_document(&mut self, save_as: bool) {
        if self.tab == WorkspaceTab::Sound {
            if save_as {
                self.sound_studio.save_as();
            } else {
                self.sound_studio.save_in_place();
            }
            self.status = self.sound_studio.status_msg.clone();
            return;
        }
        // Save anim package if currently inspecting an external anim or if anim_dirty & no model_dirty
        let save_anim = self.anim_pkg.is_some()
            && (self.anim_dirty && !self.model_dirty
                || matches!(self.selected_target, InspectorTarget::SkeletalAnim(_) if self.active_ska.map(|(e, _)| e).unwrap_or(false)));

        if save_anim {
            let dest = if save_as || self.anim_path.is_none() {
                rfd::FileDialog::new()
                    .add_filter("NSMBU DX Archive", &["szs", "bfres"])
                    .save_file()
            } else {
                self.anim_path.clone()
            };
            if let (Some(dest), Some(pkg)) = (dest, &self.anim_pkg) {
                match pkg.save_file(&dest) {
                    Ok(_) => {
                        self.anim_path = Some(dest.clone());
                        self.anim_dirty = false;
                        self.status = format!("Saved animation archive -> {}", dest.display());
                    }
                    Err(e) => self.status = format!("Save failed: {e:#}"),
                }
            }
            return;
        }

        let dest = if save_as || self.model_path.is_none() {
            rfd::FileDialog::new()
                .add_filter("NSMBU DX Archive", &["szs", "bfres"])
                .save_file()
        } else {
            self.model_path.clone()
        };
        if let (Some(dest), Some(pkg)) = (dest, &self.model_pkg) {
            match pkg.save_file(&dest) {
                Ok(_) => {
                    self.model_path = Some(dest.clone());
                    self.model_dirty = false;
                    self.status = format!("Saved model archive -> {}", dest.display());
                }
                Err(e) => self.status = format!("Save failed: {e:#}"),
            }
        }
    }

    fn current_max_frame(&self) -> f32 {
        let mut max_f = 0u32;
        if let Some((ext, idx)) = self.active_ska {
            let pkg = if ext { self.anim_pkg.as_ref() } else { self.model_pkg.as_ref() };
            if let Some(a) = pkg.and_then(|p| p.bfres.skeletal_anims.get(idx)) {
                max_f = max_f.max(a.frame_count);
            }
        }
        if let Some((ext, idx)) = self.active_fmaa {
            let pkg = if ext { self.anim_pkg.as_ref() } else { self.model_pkg.as_ref() };
            if let Some(a) = pkg.and_then(|p| p.bfres.material_anims.get(idx)) {
                max_f = max_f.max(a.frame_count);
            }
        }
        if let Some((ext, idx)) = self.active_fbvs {
            let pkg = if ext { self.anim_pkg.as_ref() } else { self.model_pkg.as_ref() };
            if let Some(a) = pkg.and_then(|p| p.bfres.bone_vis_anims.get(idx)) {
                max_f = max_f.max(a.frame_count);
            }
        }
        max_f.max(1) as f32
    }

    fn show_menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.button("Open Model / Anim / Sound...  (Ctrl+O)").clicked() {
                    ui.close();
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("NSMBU DX Files", &["szs", "bfres", "bfsar"])
                        .pick_file()
                    {
                        self.open_any_file(&p);
                    }
                }
                if ui.button("Load Animation .szs onto Model...").clicked() {
                    ui.close();
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("NSMBU DX Anim", &["szs", "bfres"])
                        .pick_file()
                    {
                        self.open_any_file(&p);
                    }
                }
                if ui.button("Open Sound.bfsar...").clicked() {
                    ui.close();
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("Switch Sound Archive", &["bfsar"])
                        .pick_file()
                    {
                        self.open_any_file(&p);
                    }
                }
                ui.menu_button("Open Recent", |ui| {
                    if self.recent_files.is_empty() {
                        ui.label(RichText::new("No recent files").color(tokens::MUTED));
                    } else {
                        let recents = self.recent_files.clone();
                        let mut to_open: Option<PathBuf> = None;
                        for rp in &recents {
                            let fname = rp
                                .file_name()
                                .map(|s| s.to_string_lossy().into_owned())
                                .unwrap_or_else(|| rp.display().to_string());
                            let resp = ui
                                .button(&fname)
                                .on_hover_text(rp.display().to_string());
                            if resp.clicked() {
                                to_open = Some(rp.clone());
                                ui.close();
                            }
                        }
                        ui.separator();
                        if ui.button("Clear Recent").clicked() {
                            self.recent_files.clear();
                            save_recent_files(&self.recent_files);
                            ui.close();
                        }
                        if let Some(p) = to_open {
                            self.open_any_file(&p);
                        }
                    }
                });
                ui.separator();
                if ui.button("Save  (Ctrl+S)").clicked() {
                    ui.close();
                    self.save_active_document(false);
                }
                if ui.button("Save As...  (Ctrl+Shift+S)").clicked() {
                    ui.close();
                    self.save_active_document(true);
                }
            });

            ui.menu_button("Model", |ui| {
                if ui.add_enabled(self.model_pkg.is_some(), egui::Button::new("Fix Skeleton Axes (Align to Vanilla Slot)...")).clicked() {
                    ui.close();
                    self.show_skeleton_fixer = true;
                }
                if ui.add_enabled(self.model_pkg.is_some(), egui::Button::new("Add Texture from PNG/JPG...")).clicked() {
                    ui.close();
                    self.add_texture_dialog();
                }
                if ui.add_enabled(self.model_pkg.is_some(), egui::Button::new("Import Wii_UBER.bfsha from another .szs...")).clicked() {
                    ui.close();
                    self.replace_bfsha_from_szs();
                }
                ui.separator();
                if ui.add_enabled(self.model_pkg.is_some(), egui::Button::new("+ New Bone Vis Anim (FBVS)")).clicked() {
                    ui.close();
                    if let Some(ref mut pkg) = self.model_pkg {
                        let bone_names: Vec<String> = pkg
                            .bfres
                            .models
                            .get(self.selected_model_idx)
                            .map(|m| m.skeleton.bones.iter().map(|b| b.name.clone()).collect())
                            .unwrap_or_default();
                        let base_values = vec![true; bone_names.len()];
                        pkg.bfres.bone_vis_anims.push(BoneVisAnim {
                            name: format!("custom_vis_{}", pkg.bfres.bone_vis_anims.len()),
                            frame_count: 60,
                            looping: false,
                            bone_names,
                            base_values,
                            curves: Vec::new(),
                        });
                        let idx = pkg.bfres.bone_vis_anims.len() - 1;
                        self.active_fbvs = Some((false, idx));
                        self.selected_target = InspectorTarget::BoneVisAnim(idx);
                        self.model_dirty = true;
                    }
                }
                if ui.add_enabled(self.model_pkg.is_some(), egui::Button::new("+ New Material Vis Anim (FMAA _fvm)")).clicked() {
                    ui.close();
                    if let Some(ref mut pkg) = self.model_pkg {
                        let entries: Vec<MaterialAnimEntry> = pkg
                            .bfres
                            .models
                            .get(self.selected_model_idx)
                            .map(|m| {
                                m.materials
                                    .iter()
                                    .map(|mt| MaterialAnimEntry {
                                        material_name: mt.name.clone(),
                                        tex_patterns: Vec::new(),
                                        param_tracks: Vec::new(),
                                        visibility_base: Some(true),
                                        visibility_curve: None,
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        pkg.bfres.material_anims.push(MaterialAnim {
                            name: format!("custom_matvis_{}_fvm", pkg.bfres.material_anims.len()),
                            frame_count: 60,
                            looping: false,
                            kind: MaterialAnimKind::Visibility,
                            texture_names: Vec::new(),
                            entries,
                        });
                        let idx = pkg.bfres.material_anims.len() - 1;
                        self.active_fmaa = Some((false, idx));
                        self.selected_target = InspectorTarget::MaterialAnim(idx);
                        self.model_dirty = true;
                    }
                }
            });

            ui.menu_button("View", |ui| {
                ui.checkbox(&mut self.left_panel_open, "Outliner Panel");
                ui.checkbox(&mut self.right_panel_open, "Inspector Panel");
                ui.separator();
                ui.checkbox(&mut self.show_grid, "Floor Grid");
                ui.checkbox(&mut self.show_skeleton, "Skeleton Bones");
                if ui.checkbox(&mut self.attach_head, "Attach Head (Body + Head)").changed() {
                    self.needs_gpu_model_upload = true;
                }
                ui.separator();
                if ui.button("Front View").clicked() {
                    self.camera.set_front();
                    ui.close();
                }
                if ui.button("Side View").clicked() {
                    self.camera.set_side();
                    ui.close();
                }
                if ui.button("Top View").clicked() {
                    self.camera.set_top();
                    ui.close();
                }
            });

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.model_dirty || self.anim_dirty || self.sound_studio.archive.as_ref().map(|a| a.is_dirty()).unwrap_or(false) {
                    theme::pill_badge(ui, "Unsaved Changes", tokens::UNSAVED);
                }
                if let Some(ref p) = self.model_path {
                    ui.label(RichText::new(p.file_name().unwrap_or_default().to_string_lossy()).small().color(tokens::MUTED));
                }
            });
        });
    }

    fn add_texture_dialog(&mut self) {
        let Some(ref mut pkg) = self.model_pkg else { return };
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("Images", &["png", "jpg", "jpeg", "tga", "bmp", "webp"])
            .pick_file()
        {
            if let Ok(bytes) = std::fs::read(&p) {
                let stem = p.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                match BntxTexture::from_image_bytes(stem.clone(), &bytes, BntxFormat::Bc3Srgb, true) {
                    Ok(tex) => {
                        let bntx = pkg.bfres.bntx.get_or_insert_with(BntxFile::default);
                        bntx.textures.push(tex);
                        let idx = bntx.textures.len() - 1;
                        self.selected_target = InspectorTarget::Texture(idx);
                        self.model_dirty = true;
                        self.needs_gpu_tex_upload = true;
                        self.tex_preview_cache = None;
                        self.tex_thumbs_dirty = true;
                        self.status = format!("Added texture '{stem}' to embedded textures.bntx");
                    }
                    Err(e) => self.status = format!("Failed to import texture: {e:#}"),
                }
            }
        }
    }

    fn replace_bfsha_from_szs(&mut self) {
        let Some(ref mut pkg) = self.model_pkg else { return };
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("NSMBU DX Model or BFSHA", &["szs", "bfsha"])
            .pick_file()
        {
            let res = if p.extension().and_then(|e| e.to_str()) == Some("bfsha") {
                std::fs::read(&p).map_err(anyhow::Error::from).and_then(|b| BfshaFile::from_bytes(&b))
            } else {
                NsmbuPackage::open_file(&p).and_then(|other| {
                    other.bfsha.ok_or_else(|| anyhow::anyhow!("Selected .szs has no Wii_UBER.bfsha"))
                })
            };
            match res {
                Ok(sh) => {
                    let mcnt = sh.shader_models.len();
                    pkg.bfsha = Some(sh);
                    if pkg.bfsha_entry_name.is_none() {
                        pkg.bfsha_entry_name = Some("Wii_UBER.Nin_NX_NVN.bfsha".into());
                    }
                    self.model_dirty = true;
                    self.status = format!("Imported Wii_UBER.bfsha ({mcnt} shader models)");
                }
                Err(e) => self.status = format!("Import BFSHA failed: {e:#}"),
            }
        }
    }

    fn show_left_outliner(&mut self, ui: &mut egui::Ui) {
        let panel_title = match self.tab {
            WorkspaceTab::Model => "Models & Skeleton",
            WorkspaceTab::Materials => "Materials",
            WorkspaceTab::Textures => "Textures (BNTX)",
            WorkspaceTab::Animations => "Animations",
            WorkspaceTab::Shaders => "Wii_UBER BFSHA",
            WorkspaceTab::Sound => "Sound Studio",
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new(panel_title).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("<<").clicked() {
                    self.left_panel_open = false;
                }
            });
        });
        ui.separator();

        // Model switcher bar on Model & Materials tabs when archive has multiple models
        if matches!(self.tab, WorkspaceTab::Model | WorkspaceTab::Materials) {
            if let Some(ref pkg) = self.model_pkg {
                if pkg.bfres.models.len() > 1 {
                    ui.horizontal(|ui| {
                        ui.label("Model:");
                        let cur_name = pkg
                            .bfres
                            .models
                            .get(self.selected_model_idx)
                            .map(|m| m.name.as_str())
                            .unwrap_or("");
                        egui::ComboBox::from_id_salt("active_model_combo")
                            .selected_text(cur_name)
                            .show_ui(ui, |ui| {
                                for (i, m) in pkg.bfres.models.iter().enumerate() {
                                    if ui.selectable_value(&mut self.selected_model_idx, i, &m.name).changed() {
                                        self.needs_gpu_model_upload = true;
                                        self.selected_target = InspectorTarget::None;
                                    }
                                }
                            });
                    });
                    ui.separator();
                }
            }
        }

        egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
            WorkspaceTab::Model => {
                if let Some(ref pkg) = self.model_pkg {
                    if let Some(model) = pkg.bfres.models.get(self.selected_model_idx) {
                        egui::CollapsingHeader::new(format!("Shapes ({})", model.shapes.len()))
                            .default_open(true)
                            .show(ui, |ui| {
                                for (i, s) in model.shapes.iter().enumerate() {
                                    let sel = self.selected_target == InspectorTarget::Shape(i);
                                    if ui
                                        .selectable_label(sel, format!("{}  [SC:{}]", s.name, s.skin_count))
                                        .clicked()
                                    {
                                        self.selected_target = InspectorTarget::Shape(i);
                                        self.right_panel_open = true;
                                    }
                                }
                            });

                        egui::CollapsingHeader::new(format!("Skeleton ({} bones)", model.skeleton.bones.len()))
                            .default_open(true)
                            .show(ui, |ui| {
                                if ui.small_button("Fix Skeleton Axes...").clicked() {
                                    self.show_skeleton_fixer = true;
                                }
                                ui.add_space(2.0);
                                for (i, b) in model.skeleton.bones.iter().enumerate() {
                                    let sel = self.selected_target == InspectorTarget::Bone(i);
                                    if ui.selectable_label(sel, &b.name).clicked() {
                                        self.selected_target = InspectorTarget::Bone(i);
                                        self.show_skeleton = true;
                                        self.right_panel_open = true;
                                    }
                                }
                            });
                    }
                } else {
                    self.show_empty_open_hint(ui);
                }
            }

            WorkspaceTab::Materials => {
                if let Some(ref pkg) = self.model_pkg {
                    if let Some(model) = pkg.bfres.models.get(self.selected_model_idx) {
                        for (i, m) in model.materials.iter().enumerate() {
                            let sel = self.selected_target == InspectorTarget::Material(i);
                            let mode = m.render_info_str("gsys_render_state_mode").unwrap_or("opaque");
                            let badge = if mode == "mask" {
                                " [M]"
                            } else if mode == "translucent" {
                                " [T]"
                            } else {
                                ""
                            };
                            let thumb_name = m.texture_refs.first().map(|s| s.as_str()).unwrap_or("");
                            ui.horizontal(|ui| {
                                if let Some(th) = self.tex_thumbs.get(thumb_name) {
                                    ui.add(
                                        egui::Image::new(th)
                                            .fit_to_exact_size(Vec2::splat(20.0))
                                            .corner_radius(egui::CornerRadius::same(3)),
                                    );
                                }
                                if ui.selectable_label(sel, format!("{}{}", m.name, badge)).clicked() {
                                    self.selected_target = InspectorTarget::Material(i);
                                    self.right_panel_open = true;
                                }
                            });
                        }
                    }
                } else {
                    self.show_empty_open_hint(ui);
                }
            }

            WorkspaceTab::Textures => {
                if self.model_pkg.is_some() {
                    if ui.button("+ Add Texture (PNG/JPG)...").clicked() {
                        self.add_texture_dialog();
                    }
                    ui.add(
                        egui::TextEdit::singleline(&mut self.tex_filter)
                            .hint_text("Filter textures...")
                            .desired_width(f32::INFINITY),
                    );
                    ui.add_space(4.0);
                    let filt = self.tex_filter.to_lowercase();
                    if let Some(bntx) = self.model_pkg.as_ref().and_then(|p| p.bfres.bntx.as_ref()) {
                        for (i, t) in bntx.textures.iter().enumerate() {
                            if !filt.is_empty() && !t.name.to_lowercase().contains(&filt) {
                                continue;
                            }
                            let sel = self.selected_target == InspectorTarget::Texture(i);
                            ui.horizontal(|ui| {
                                if let Some(th) = self.tex_thumbs.get(&t.name) {
                                    ui.add(
                                        egui::Image::new(th)
                                            .fit_to_exact_size(Vec2::splat(28.0))
                                            .corner_radius(egui::CornerRadius::same(4)),
                                    );
                                }
                                if ui
                                    .selectable_label(sel, format!("{}\n{}x{}", t.name, t.width, t.height))
                                    .clicked()
                                {
                                    self.selected_target = InspectorTarget::Texture(i);
                                    self.tex_preview_cache = None;
                                    self.right_panel_open = true;
                                }
                            });
                        }
                    } else {
                        ui.label(RichText::new("No embedded textures.bntx in this file.").color(tokens::MUTED));
                    }
                } else {
                    self.show_empty_open_hint(ui);
                }
            }

            WorkspaceTab::Animations => {
                if ui.button("Load Animation .szs...").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("NSMBU DX Anim", &["szs", "bfres"])
                        .pick_file()
                    {
                        self.open_any_file(&p);
                    }
                }
                ui.add(
                    egui::TextEdit::singleline(&mut self.anim_filter)
                        .hint_text("Filter animations...")
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(4.0);
                let filt = self.anim_filter.to_lowercase();

                // External Loaded Skeletal Anims (`FSKA`)
                if let Some(ref apkg) = self.anim_pkg {
                    let aname = self
                        .anim_path
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "Animations".into());
                    egui::CollapsingHeader::new(format!("Skeletal: {aname} ({})", apkg.bfres.skeletal_anims.len()))
                        .default_open(true)
                        .show(ui, |ui| {
                            for (i, a) in apkg.bfres.skeletal_anims.iter().enumerate() {
                                if !filt.is_empty() && !a.name.to_lowercase().contains(&filt) {
                                    continue;
                                }
                                let sel = self.active_ska == Some((true, i));
                                if ui
                                    .selectable_label(sel, format!("{} ({}f)", a.name, a.frame_count))
                                    .clicked()
                                {
                                    self.active_ska = Some((true, i));
                                    self.selected_target = InspectorTarget::SkeletalAnim(i);
                                    self.anim_frame = 0.0;
                                    self.anim_playing = true;
                                    self.right_panel_open = true;
                                }
                            }
                        });
                }

                // Embedded Material / Eye & Bone Vis Anims from model_pkg
                if let Some(ref pkg) = self.model_pkg {
                    if !pkg.bfres.skeletal_anims.is_empty() {
                        egui::CollapsingHeader::new(format!("Embedded Skeletal ({})", pkg.bfres.skeletal_anims.len()))
                            .default_open(true)
                            .show(ui, |ui| {
                                for (i, a) in pkg.bfres.skeletal_anims.iter().enumerate() {
                                    if !filt.is_empty() && !a.name.to_lowercase().contains(&filt) {
                                        continue;
                                    }
                                    let sel = self.active_ska == Some((false, i));
                                    if ui.selectable_label(sel, format!("{} ({}f)", a.name, a.frame_count)).clicked() {
                                        self.active_ska = Some((false, i));
                                        self.selected_target = InspectorTarget::SkeletalAnim(i);
                                        self.anim_frame = 0.0;
                                        self.anim_playing = true;
                                        self.right_panel_open = true;
                                    }
                                }
                            });
                    }
                    if !pkg.bfres.material_anims.is_empty() {
                        egui::CollapsingHeader::new(format!("Material / Eye Anims ({})", pkg.bfres.material_anims.len()))
                            .default_open(true)
                            .show(ui, |ui| {
                                for (i, a) in pkg.bfres.material_anims.iter().enumerate() {
                                    if !filt.is_empty() && !a.name.to_lowercase().contains(&filt) {
                                        continue;
                                    }
                                    let sel = self.active_fmaa == Some((false, i));
                                    if ui.selectable_label(sel, format!("{} ({}f)", a.name, a.frame_count)).clicked() {
                                        self.active_fmaa = Some((false, i));
                                        self.selected_target = InspectorTarget::MaterialAnim(i);
                                        self.anim_frame = 0.0;
                                        self.anim_playing = true;
                                        self.right_panel_open = true;
                                    }
                                }
                            });
                    }
                    if !pkg.bfres.bone_vis_anims.is_empty() {
                        egui::CollapsingHeader::new(format!("Bone Vis Anims ({})", pkg.bfres.bone_vis_anims.len()))
                            .default_open(true)
                            .show(ui, |ui| {
                                for (i, a) in pkg.bfres.bone_vis_anims.iter().enumerate() {
                                    if !filt.is_empty() && !a.name.to_lowercase().contains(&filt) {
                                        continue;
                                    }
                                    let sel = self.active_fbvs == Some((false, i));
                                    if ui.selectable_label(sel, format!("{} ({}f)", a.name, a.frame_count)).clicked() {
                                        self.active_fbvs = Some((false, i));
                                        self.selected_target = InspectorTarget::BoneVisAnim(i);
                                        self.anim_frame = 0.0;
                                        self.anim_playing = true;
                                        self.right_panel_open = true;
                                    }
                                }
                            });
                    }
                }
            }

            WorkspaceTab::Shaders => {
                if self.model_pkg.is_some() {
                    if ui.button("Import Wii_UBER.bfsha...").clicked() {
                        self.replace_bfsha_from_szs();
                    }
                    ui.add_space(4.0);
                    if let Some(bfsha) = self.model_pkg.as_ref().and_then(|p| p.bfsha.as_ref()) {
                        for (i, sm) in bfsha.shader_models.iter().enumerate() {
                            let sel = self.selected_target == InspectorTarget::BfshaModel(i);
                            if ui.selectable_label(sel, &sm.name).clicked() {
                                self.selected_target = InspectorTarget::BfshaModel(i);
                                self.right_panel_open = true;
                            }
                        }
                    } else {
                        ui.label(RichText::new("No Wii_UBER.bfsha found in this archive.").color(tokens::MUTED));
                    }
                } else {
                    self.show_empty_open_hint(ui);
                }
            }

            WorkspaceTab::Sound => {}
        });
    }

    fn show_empty_open_hint(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("No file loaded.\nDrop a .Nin_NX_NVN.szs here or press Ctrl+O.").color(tokens::MUTED));
        if !self.recent_files.is_empty() {
            ui.add_space(8.0);
            ui.label(RichText::new("Recent Files:").strong().small());
            let recents = self.recent_files.clone();
            let mut to_open = None;
            for rp in recents.iter().take(6) {
                let fname = rp
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| rp.display().to_string());
                if ui.selectable_label(false, fname).on_hover_text(rp.display().to_string()).clicked() {
                    to_open = Some(rp.clone());
                }
            }
            if let Some(p) = to_open {
                self.open_any_file(&p);
            }
        }
    }

    fn show_right_inspector(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Inspector").strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button(">>").clicked() {
                    self.right_panel_open = false;
                }
            });
        });
        ui.separator();

        let mut act = InspectorActions::default();
        let target = self.selected_target.clone();
        egui::ScrollArea::vertical().show(ui, |ui| match target {
            InspectorTarget::None => {
                ui.label(RichText::new("Select a Shape, Material, Bone, Texture, Animation, or BFSHA Shader Model in the Project panel to inspect & edit it.").color(tokens::MUTED));
            }
            InspectorTarget::Shape(si) => {
                if let Some(ref mut pkg) = self.model_pkg {
                    inspector::show_shape_inspector(ui, pkg, self.selected_model_idx, si, &mut act);
                }
            }
            InspectorTarget::Material(mi) => {
                if let Some(ref mut pkg) = self.model_pkg {
                    inspector::show_material_inspector(
                        ui,
                        pkg,
                        self.selected_model_idx,
                        mi,
                        &self.tex_thumbs,
                        &mut self.new_opt_key,
                        &mut self.new_opt_val,
                        &mut act,
                    );
                }
            }
            InspectorTarget::Bone(bi) => {
                if let Some(ref mut pkg) = self.model_pkg {
                    inspector::show_bone_inspector(ui, pkg, self.selected_model_idx, bi, &mut act);
                }
            }
            InspectorTarget::Texture(ti) => {
                // Ensure preview texture handle is cached
                let need_decode = self
                    .tex_preview_cache
                    .as_ref()
                    .map(|(idx, _)| *idx != ti)
                    .unwrap_or(true);
                if need_decode {
                    if let Some(tex) = self
                        .model_pkg
                        .as_ref()
                        .and_then(|p| p.bfres.bntx.as_ref())
                        .and_then(|b| b.textures.get(ti))
                    {
                        if let Ok(rgba) = tex.decode_rgba8() {
                            let img = ColorImage::from_rgba_unmultiplied(
                                [rgba.width() as usize, rgba.height() as usize],
                                rgba.as_raw(),
                            );
                            let handle = ui.ctx().load_texture(
                                format!("bntx_preview_{ti}"),
                                img,
                                egui::TextureOptions::LINEAR,
                            );
                            self.tex_preview_cache = Some((ti, handle));
                        }
                    }
                }
                let handle = self.tex_preview_cache.as_ref().map(|(_, h)| h);
                if let Some(ref mut bntx) = self.model_pkg.as_mut().and_then(|p| p.bfres.bntx.as_mut()) {
                    inspector::show_texture_inspector(ui, bntx, ti, handle, &mut act);
                }
            }
            InspectorTarget::SkeletalAnim(ai) => {
                let from_ext = self.active_ska.map(|(e, _)| e).unwrap_or(true);
                let pkg = if from_ext { self.anim_pkg.as_mut() } else { self.model_pkg.as_mut() };
                if let Some(anim) = pkg.and_then(|p| p.bfres.skeletal_anims.get_mut(ai)) {
                    inspector::show_skeletal_anim_inspector(ui, anim, &mut act);
                    if act.dirty && from_ext {
                        self.anim_dirty = true;
                        act.dirty = false;
                    }
                }
            }
            InspectorTarget::MaterialAnim(ai) => {
                if let Some(anim) = self
                    .model_pkg
                    .as_mut()
                    .and_then(|p| p.bfres.material_anims.get_mut(ai))
                {
                    inspector::show_material_anim_inspector(ui, anim, self.anim_frame, &mut act);
                }
            }
            InspectorTarget::BoneVisAnim(ai) => {
                if let Some(anim) = self
                    .model_pkg
                    .as_mut()
                    .and_then(|p| p.bfres.bone_vis_anims.get_mut(ai))
                {
                    inspector::show_bone_vis_inspector(ui, anim, self.anim_frame, &mut act);
                }
            }
            InspectorTarget::BfshaModel(mi) => {
                if let Some(ref bfsha) = self.model_pkg.as_ref().and_then(|p| p.bfsha.as_ref()) {
                    inspector::show_bfsha_inspector(ui, bfsha, mi);
                }
            }
        });

        if act.dirty {
            self.model_dirty = true;
        }
        if act.reupload_model {
            self.needs_gpu_model_upload = true;
        }
        if act.reupload_textures {
            self.needs_gpu_tex_upload = true;
            self.tex_preview_cache = None;
            self.tex_thumbs_dirty = true;
        }
        if act.open_skeleton_fixer {
            self.show_skeleton_fixer = true;
        }
        if let Some(msg) = act.status {
            self.status = msg;
        }
    }

    fn show_viewport(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        // Viewport top toolbar (SSBH Studio style!)
        ui.horizontal(|ui| {
            ui.label("Shading:");
            egui::ComboBox::from_id_salt("viewport_shading_combo")
                .selected_text(self.shading.label())
                .show_ui(ui, |ui| {
                    for &m in ShadingMode::ALL {
                        ui.selectable_value(&mut self.shading, m, m.label());
                    }
                });
            ui.checkbox(&mut self.show_grid, "Grid");
            ui.checkbox(&mut self.show_skeleton, "Skeleton");
            let has_paired_head = self
                .model_pkg
                .as_ref()
                .and_then(|p| joobitz_render::find_paired_head_model(&p.bfres, self.selected_model_idx))
                .is_some();
            if has_paired_head {
                if ui
                    .checkbox(&mut self.attach_head, "Attach Head")
                    .on_hover_text("Display matching Head model attached to the body's face_1 bone")
                    .changed()
                {
                    self.needs_gpu_model_upload = true;
                }
            }
            ui.separator();
            if ui.small_button("Front").clicked() {
                self.camera.set_front();
            }
            if ui.small_button("Side").clicked() {
                self.camera.set_side();
            }
            if ui.small_button("Reset Pose").clicked() {
                self.active_ska = None;
                self.active_fmaa = None;
                self.active_fbvs = None;
                self.anim_playing = false;
                self.anim_frame = 0.0;
            }
        });

        let avail = ui.available_size();
        let ppp = ui.ctx().pixels_per_point();
        let target_w = ((avail.x * ppp).round() as u32).max(64);
        let target_h = ((avail.y * ppp).round() as u32).max(64);

        if let Some(rs) = frame.wgpu_render_state() {
            let resized = self
                .renderer
                .ensure_target(&rs.device, target_w, target_h, self.viewport_format);
            if resized || self.viewport_tex_id.is_none() {
                if let Some(view) = self.renderer.color_view() {
                    let mut r = rs.renderer.write();
                    if let Some(id) = self.viewport_tex_id {
                        r.update_egui_texture_from_wgpu_texture(
                            &rs.device,
                            view,
                            wgpu::FilterMode::Linear,
                            id,
                        );
                    } else {
                        let id = r.register_native_texture(
                            &rs.device,
                            view,
                            wgpu::FilterMode::Linear,
                        );
                        self.viewport_tex_id = Some(id);
                    }
                }
            }

            if self.needs_gpu_tex_upload {
                if let Some(ref pkg) = self.model_pkg {
                    self.renderer.upload_textures(&rs.device, &rs.queue, &pkg.bfres);
                }
                self.needs_gpu_tex_upload = false;
            }
            if self.needs_gpu_model_upload {
                if let Some(ref pkg) = self.model_pkg {
                    let (min, max) = self.renderer.upload_model_with_head(
                        &rs.device,
                        &pkg.bfres,
                        self.selected_model_idx,
                        self.attach_head,
                    );
                    self.camera.frame_bounds(min, max);
                }
                self.needs_gpu_model_upload = false;
            }

            let active_ska = self.active_ska.and_then(|(ext, i)| {
                let p = if ext { self.anim_pkg.as_ref() } else { self.model_pkg.as_ref() };
                p.and_then(|pkg| pkg.bfres.skeletal_anims.get(i))
            });
            let active_fmaa = self.active_fmaa.and_then(|(ext, i)| {
                let p = if ext { self.anim_pkg.as_ref() } else { self.model_pkg.as_ref() };
                p.and_then(|pkg| pkg.bfres.material_anims.get(i))
            });
            let active_fbvs = self.active_fbvs.and_then(|(ext, i)| {
                let p = if ext { self.anim_pkg.as_ref() } else { self.model_pkg.as_ref() };
                p.and_then(|pkg| pkg.bfres.bone_vis_anims.get(i))
            });

            let sel_shape = match self.selected_target {
                InspectorTarget::Shape(si) => Some(si),
                _ => None,
            };
            let sel_bone = match self.selected_target {
                InspectorTarget::Bone(bi) => Some(bi),
                _ => None,
            };

            let ropts = RenderOptions {
                shading: self.shading,
                show_grid: self.show_grid,
                show_skeleton: self.show_skeleton,
                show_wireframe: self.show_wireframe,
                attach_head: self.attach_head,
                selected_model: self.selected_model_idx,
                selected_shape: sel_shape,
                selected_bone: sel_bone,
                active_skeletal_anim: active_ska,
                active_material_anim: active_fmaa,
                active_bone_vis_anim: active_fbvs,
                anim_frame: self.anim_frame,
            };
            self.renderer.render(
                &rs.device,
                &rs.queue,
                &self.camera,
                self.model_pkg.as_ref().map(|p| &p.bfres),
                &ropts,
            );
        }

        let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
        if let Some(tid) = self.viewport_tex_id {
            ui.painter().image(
                tid,
                rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        // Camera controls: Left-drag = orbit, Middle/Right-drag = pan, Scroll = zoom
        if resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta();
            self.camera.orbit(d.x, d.y);
        }
        if resp.dragged_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Middle) {
            let d = resp.drag_delta();
            self.camera.pan(d.x, d.y);
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.camera.zoom(scroll);
            }
        }
    }

    fn show_timeline_bar(&mut self, ui: &mut egui::Ui) {
        let max_f = self.current_max_frame();
        ui.horizontal(|ui| {
            let play_txt = if self.anim_playing { "Pause" } else { "Play" };
            if ui.button(play_txt).clicked() {
                self.anim_playing = !self.anim_playing;
                self.last_frame_time = Some(std::time::Instant::now());
            }
            if ui.small_button("|<").clicked() {
                self.anim_frame = 0.0;
            }
            if ui.small_button("<").clicked() {
                self.anim_frame = (self.anim_frame - 1.0).max(0.0);
            }
            if ui.small_button(">").clicked() {
                self.anim_frame = (self.anim_frame + 1.0).min(max_f);
            }

            let slider_w = (ui.available_width() - 220.0).max(120.0);
            ui.spacing_mut().slider_width = slider_w;
            ui.add(egui::Slider::new(&mut self.anim_frame, 0.0..=max_f).fixed_decimals(1));

            ui.label(format!("/ {:.0}", max_f));
            ui.add(egui::DragValue::new(&mut self.anim_fps).range(1.0..=120.0).suffix(" fps"));
        });
    }

    fn show_skeleton_fixer_modal(&mut self, ctx: &egui::Context) {
        if !self.show_skeleton_fixer {
            return;
        }
        let mut open = self.show_skeleton_fixer;
        egui::Window::new("Skeleton Axis Fixer (Replaces fix_skeleton.py)")
            .open(&mut open)
            .resizable(false)
            .show(ctx, |ui| {
                ui.label("Aligns this model's bone local axes to a vanilla NSMBU DX slot skeleton while preserving custom proportions & recomputing inverse bind matrices.");
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let lbl = self
                        .ref_skel_path
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "<Pick Vanilla Reference .szs...>".into());
                    ui.label("Reference Slot:");
                    if ui.button(lbl).clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("NSMBU DX Model", &["szs", "bfres"])
                            .pick_file()
                        {
                            self.ref_skel_path = Some(p);
                        }
                    }
                });
                ui.checkbox(&mut self.skel_fix_opts.convert_z_up_to_y_up, "Convert Z-up (Blender) -> Y-up");
                ui.checkbox(&mut self.skel_fix_opts.insert_top_root, "Insert missing *_all_root top bone");
                ui.checkbox(&mut self.skel_fix_opts.straighten_legs, "Straighten bent legs along bone X axis");
                ui.horizontal(|ui| {
                    ui.label("Lift Y:");
                    ui.add(egui::DragValue::new(&mut self.skel_fix_opts.lift_y).speed(0.1));
                    ui.label("Gimbal Nudge (deg):");
                    ui.add(egui::DragValue::new(&mut self.skel_fix_opts.gimbal_nudge_deg).range(0.0..=15.0).speed(0.1));
                });
                let mut use_pelvis = self.skel_fix_opts.pelvis_height.is_some();
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut use_pelvis, "Override Pelvis (skl_root) Y:").changed() {
                        self.skel_fix_opts.pelvis_height = if use_pelvis { Some(6.64) } else { None };
                    }
                    if let Some(ref mut py) = self.skel_fix_opts.pelvis_height {
                        ui.add(egui::DragValue::new(py).speed(0.05));
                    }
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let can_run = self.ref_skel_path.is_some() && self.model_pkg.is_some();
                    if ui.add_enabled(can_run, egui::Button::new("Apply Skeleton Fix")).clicked() {
                        if let (Some(rp), Some(pkg)) = (&self.ref_skel_path, &mut self.model_pkg) {
                            match NsmbuPackage::open_file(rp) {
                                Ok(rpkg) => {
                                    if let (Some(rm), Some(m)) = (
                                        rpkg.bfres.models.first(),
                                        pkg.bfres.models.get_mut(self.selected_model_idx),
                                    ) {
                                        let rep = fix_model_skeleton(m, &rm.skeleton, &self.skel_fix_opts);
                                        self.model_dirty = true;
                                        self.needs_gpu_model_upload = true;
                                        self.status = format!(
                                            "Skeleton fixed: {} bones aligned, {} custom bones inherited",
                                            rep.bones_aligned,
                                            rep.custom_bones_inherited.len()
                                        );
                                    }
                                }
                                Err(e) => self.status = format!("Failed to read reference .szs: {e:#}"),
                            }
                        }
                    }
                    if ui.button("Close").clicked() {
                        self.show_skeleton_fixer = false;
                    }
                });
            });
        self.show_skeleton_fixer = open && self.show_skeleton_fixer;
    }
}

impl eframe::App for JoobitzApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.refresh_tex_thumbs(&ctx);

        // Advance animation playback
        if self.anim_playing {
            let now = std::time::Instant::now();
            if let Some(prev) = self.last_frame_time {
                let dt = now.duration_since(prev).as_secs_f32().min(0.1);
                let max_f = self.current_max_frame();
                self.anim_frame += dt * self.anim_fps;
                if self.anim_frame > max_f {
                    self.anim_frame = self.anim_frame.rem_euclid(max_f.max(1.0));
                }
            }
            self.last_frame_time = Some(now);
            ctx.request_repaint();
        } else {
            self.last_frame_time = None;
        }

        // Global shortcuts & Drag-and-Drop file opening
        if !ctx.egui_wants_keyboard_input() && self.tab != WorkspaceTab::Sound {
            if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::O)) {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter("NSMBU DX Files", &["szs", "bfres", "bfsar"])
                    .pick_file()
                {
                    self.open_any_file(&p);
                }
            }
            if ctx.input(|i| i.modifiers.command && !i.modifiers.shift && i.key_pressed(egui::Key::S)) {
                self.save_active_document(false);
            }
            if ctx.input(|i| i.modifiers.command && i.modifiers.shift && i.key_pressed(egui::Key::S)) {
                self.save_active_document(true);
            }
            if ctx.input(|i| i.key_pressed(egui::Key::Space)) {
                self.anim_playing = !self.anim_playing;
            }
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        for p in dropped {
            self.open_any_file(&p);
        }

        // Top Menu Bar
        egui::Panel::top("menu_bar").show(ui, |ui| {
            self.show_menu_bar(ui);
        });

        // Bottom Status Bar
        egui::Panel::bottom("status_bar").exact_size(24.0).show(ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(RichText::new(&self.status).small().color(tokens::MUTED));
            });
        });

        // Left Navigation Rail (SSBH Studio style: Joobitz logo + crisp icon-only buttons)
        egui::Panel::left("nav_rail")
            .resizable(false)
            .exact_size(56.0)
            .show(ui, |ui| {
                let rail_left = ui.clip_rect().left();
                ui.vertical_centered(|ui| {
                    ui.add_space(6.0);
                    if let Some(ref logo) = self.logo_tex {
                        let logo_img = egui::Image::new(logo)
                            .fit_to_exact_size(Vec2::splat(36.0));
                        ui.add(logo_img)
                            .on_hover_text("Joobitz — NSMBU Deluxe Studio");
                        ui.add_space(6.0);
                        ui.separator();
                    }
                    ui.add_space(4.0);
                    ui.spacing_mut().item_spacing.y = 4.0;
                    for &(t, tooltip) in WorkspaceTab::ALL {
                        let (rect, response) =
                            ui.allocate_exact_size(Vec2::new(42.0, 40.0), Sense::click());
                        let selected = self.tab == t;
                        let hovered = response.hovered();
                        let painter = ui.painter();

                        if selected {
                            let bar_h = 24.0;
                            let bar = egui::Rect::from_min_size(
                                egui::pos2(rail_left, rect.center().y - bar_h * 0.5),
                                Vec2::new(3.0, bar_h),
                            );
                            painter.rect_filled(
                                bar,
                                egui::CornerRadius {
                                    nw: 0,
                                    sw: 0,
                                    ne: 3,
                                    se: 3,
                                },
                                tokens::ACCENT,
                            );
                        }

                        if response.is_pointer_button_down_on() {
                            painter.rect_filled(rect, 8.0, tokens::PRESSED);
                        } else if hovered {
                            painter.rect_filled(rect, 8.0, tokens::HOVER);
                        } else if selected {
                            painter.rect_filled(rect, 8.0, tokens::ACCENT_SOFT);
                        }

                        let icon_color = if selected {
                            tokens::ACCENT
                        } else if hovered {
                            tokens::TEXT
                        } else {
                            tokens::MUTED
                        };
                        let icon_rect = icons::centered_icon_rect(rect, 22.0);
                        icons::paint_tab_icon(painter, icon_rect, t, icon_color);

                        if response.on_hover_text(tooltip).clicked() {
                            self.tab = t;
                            if t != WorkspaceTab::Sound {
                                self.left_panel_open = true;
                            }
                        }
                    }
                });
            });

        // Main Workspace Area
        if self.tab == WorkspaceTab::Sound {
            egui::CentralPanel::default().show(ui, |ui| {
                self.sound_studio.show(ui, &mut self.audio_player);
            });
        } else {
            // Bottom Timeline Panel
            egui::Panel::bottom("timeline_panel").exact_size(34.0).show(ui, |ui| {
                self.show_timeline_bar(ui);
            });

            // Left Outliner
            if self.left_panel_open {
                egui::Panel::left("outliner_panel")
                    .resizable(true)
                    .default_size(250.0)
                    .size_range(180.0..=420.0)
                    .show(ui, |ui| {
                        self.show_left_outliner(ui);
                    });
            } else {
                egui::Panel::left("outliner_strip")
                    .resizable(false)
                    .exact_size(26.0)
                    .show(ui, |ui| {
                        if ui.small_button(">>").clicked() {
                            self.left_panel_open = true;
                        }
                    });
            }

            // Right Inspector
            if self.right_panel_open {
                egui::Panel::right("inspector_panel")
                    .resizable(true)
                    .default_size(360.0)
                    .size_range(260.0..=560.0)
                    .show(ui, |ui| {
                        self.show_right_inspector(ui);
                    });
            } else {
                egui::Panel::right("inspector_strip")
                    .resizable(false)
                    .exact_size(26.0)
                    .show(ui, |ui| {
                        if ui.small_button("<<").clicked() {
                            self.right_panel_open = true;
                        }
                    });
            }

            // Center 3D Viewport
            egui::CentralPanel::default().show(ui, |ui| {
                self.show_viewport(ui, frame);
            });
        }

        self.show_skeleton_fixer_modal(&ctx);
    }
}

fn recent_files_path() -> Option<PathBuf> {
    if let Ok(appdata) = std::env::var("APPDATA") {
        return Some(PathBuf::from(appdata).join("Joobitz").join("recent.json"));
    }
    if let Ok(home) = std::env::var("HOME") {
        return Some(PathBuf::from(home).join(".config").join("joobitz").join("recent.json"));
    }
    None
}

fn load_recent_files() -> Vec<PathBuf> {
    let Some(p) = recent_files_path() else { return Vec::new() };
    let Ok(raw) = std::fs::read_to_string(p) else { return Vec::new() };
    serde_json::from_str::<Vec<PathBuf>>(&raw)
        .unwrap_or_default()
        .into_iter()
        .filter(|path| path.exists())
        .collect()
}

fn save_recent_files(files: &[PathBuf]) {
    let Some(p) = recent_files_path() else { return };
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(files) {
        let _ = std::fs::write(p, json);
    }
}

#[allow(dead_code)]
fn _keep_arc(_: Arc<()>, _: &egui_wgpu::RenderState) {}
