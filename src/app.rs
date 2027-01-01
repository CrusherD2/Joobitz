//! The Joobitz window: tabs in the header, the open file's contents on the left, the model in the
//! middle, what is selected on the right, and the timeline below.

use crate::audio_player::AudioPlayer;
use crate::forms::{self, Flower, Form, Hero};
use crate::game_art::{self, Icons};
use crate::icons;
use crate::panels::course::{self, Coins};
use crate::panels::inspector::{self, InspectorActions, InspectorTarget};
use crate::panels::sound_studio::SoundStudioState;
use crate::panels::view_gizmo::{self, Turn, VIEWS};
use crate::theme::{self, Look, Row, World, tokens};
use crate::update::{self, State, Updater};
use egui::{
    Align, Color32, ColorImage, Key, KeyboardShortcut, Layout, Margin, Modifiers, Panel, Pos2, Rect, RichText, Sense,
    Stroke, StrokeKind, TextureHandle, UiBuilder, Vec2, WidgetInfo, Role,
};
use joobitz_formats::bfres::skeleton_fix::{SkeletonFixOptions, fix_model_skeleton};
use joobitz_formats::bfres::{BoneVisAnim, MaterialAnim, MaterialAnimEntry, MaterialAnimKind};
use joobitz_formats::bfsha::BfshaFile;
use joobitz_formats::bntx::{BntxFile, BntxFormat, BntxTexture};
use joobitz_formats::NsmbuPackage;
use joobitz_render::{DEFAULT_FOV, OrbitCamera, RenderOptions, ShadingMode, ViewportRenderer};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;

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
    fn name(self) -> &'static str {
        Self::ALL.iter().find(|t| t.0 == self).map_or("", |t| t.1)
    }

    const ALL: [(WorkspaceTab, &'static str); 6] = [
        (WorkspaceTab::Model, "Models"),
        (WorkspaceTab::Materials, "Materials"),
        (WorkspaceTab::Textures, "Textures"),
        (WorkspaceTab::Animations, "Animations"),
        (WorkspaceTab::Shaders, "Shaders"),
        (WorkspaceTab::Sound, "Sounds"),
    ];
}

const OPEN: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::O);
const RELOAD: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::R);
const CLOSE_ALL: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::W);
const SAVE: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::S);
const SETTINGS: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Comma);
const SAVE_AS: KeyboardShortcut =
    KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::S);

/// One of the files that can be open at the same time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Document {
    Model,
    Animations,
    Sound,
}

const DOCUMENTS: [Document; 3] = [Document::Model, Document::Animations, Document::Sound];

/// An action that throws away unsaved changes.
#[derive(Debug, Clone)]
enum Action {
    Open(PathBuf),
    Reload,
    CloseAll,
    Exit,
    /// Start again as the version just installed.
    Restart,
}

/// An action waiting for the user to decide about unsaved changes.
struct PendingAction {
    action: Action,
    unsaved: Vec<Document>,
}

pub struct JoobitzApp {
    ctx: egui::Context,
    pending: Option<PendingAction>,
    exiting: bool,
    pub tab: WorkspaceTab,
    // Primary open model (or combined) package
    model_path: Option<PathBuf>,
    pub model_pkg: Option<NsmbuPackage>,
    pub model_dirty: bool,
    selected_model_idx: usize,

    // Attached external animation package (can be loaded BEFORE or AFTER the model in ANY order!)
    pub anim_path: Option<PathBuf>,
    pub anim_pkg: Option<NsmbuPackage>,
    anim_dirty: bool,

    // Active playback selection
    pub active_ska: Option<(bool, usize)>, // (from_anim_pkg, index)
    active_fmaa: Option<(bool, usize)>,
    active_fbvs: Option<(bool, usize)>,
    pub anim_frame: f32,
    /// The color and power-up the character is shown in.
    pub form: Form,
    anim_playing: bool,
    anim_fps: f32,
    last_frame_time: Option<std::time::Instant>,

    // Selection & UI panels
    pub selected_target: InspectorTarget,
    /// The model a selected shape, material or bone is in: the one shown, or the head on it.
    pub target_model: usize,
    left_panel_open: bool,
    right_panel_open: bool,
    new_opt_key: String,
    new_opt_val: String,

    // 3D wgpu viewport
    renderer: ViewportRenderer,
    viewport_tex_id: Option<egui::TextureId>,
    viewport_format: wgpu::TextureFormat,
    pub camera: OrbitCamera,
    shading: ShadingMode,
    show_grid: bool,
    show_skeleton: bool,
    show_bone_axes: bool,
    show_wireframe: bool,
    attach_head: bool,
    needs_gpu_model_upload: bool,
    /// Move the camera to the model once it is uploaded.
    frame_model: bool,
    camera_turn: Option<Turn>,
    /// The animation file that goes with the open model, if it lies in the same folder.
    matching_anim: Option<PathBuf>,
    needs_gpu_tex_upload: bool,

    // Texture preview handle in inspector, cached BNTX thumbnails, & app logo texture
    tex_preview_cache: Option<(usize, TextureHandle)>,
    tex_thumbs: HashMap<String, TextureHandle>,
    tex_thumbs_dirty: bool,
    logo_tex: Option<TextureHandle>,
    /// Shapes left out of the viewport, each with its model. Not part of the file.
    pub hidden_shapes: HashSet<(usize, usize)>,
    /// Whether dragging over the eyes of the shapes hides them, while that goes on.
    eye_drag: Option<bool>,
    icon_set: Icons,
    loading_art: Option<Receiver<(PathBuf, anyhow::Result<Icons>)>>,
    /// Where the game's icons come from, when they are used.
    layout_pack: Option<PathBuf>,
    coins: Coins,
    /// When the tab last changed, for its block to jump.
    tab_bumped: f64,
    /// Where the model is drawn.
    pub viewport_rect: Rect,

    show_settings: bool,
    look: Look,
    pub updater: Updater,
    /// Look for a new version at every start.
    check_updates: bool,
    /// The window offering the version found at the start.
    update_popup: bool,
    /// A version the user doesn't want to be asked about again.
    skipped_version: Option<String>,

    // Per-tab search filters & persisted recent files
    tex_filter: String,
    anim_filter: String,
    recent_files: Vec<PathBuf>,

    // Skeleton Fixer modal
    show_skeleton_fixer: bool,
    ref_skel_path: Option<PathBuf>,
    skel_fix_opts: SkeletonFixOptions,

    // Native Sound Studio
    pub sound_studio: SoundStudioState,
    pub audio_player: AudioPlayer,

    status: String,
}

impl JoobitzApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_file: Option<PathBuf>) -> Self {
        let look = load_look();
        theme::install_fonts(&cc.egui_ctx);
        theme::apply(&cc.egui_ctx, look);
        let rs = cc.wgpu_render_state.as_ref().expect("wgpu render state required");
        let viewport_format = wgpu::TextureFormat::Rgba8Unorm;
        let renderer = ViewportRenderer::new(&rs.device, &rs.queue, viewport_format);

        let logo_tex = image::load_from_memory(crate::LOGO_PNG_BYTES)
            .ok()
            .map(|img| {
                // Close to the size it is drawn at, which looks smoother.
                let rgba = img.resize(96, 96, image::imageops::FilterType::Triangle).to_rgba8();
                let (w, h) = rgba.dimensions();
                let color_img =
                    ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
                cc.egui_ctx
                    .load_texture("joobitz_logo", color_img, egui::TextureOptions::LINEAR)
            });

        let check_updates = load_config("updates.json").unwrap_or(true);
        let mut updater = Updater::default();
        if !cfg!(test) {
            update::remove_old_version();
            if check_updates {
                updater.check(&cc.egui_ctx);
            }
        }

        let mut app = Self {
            ctx: cc.egui_ctx.clone(),
            pending: None,
            exiting: false,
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
            form: Form::default(),
            anim_playing: false,
            anim_fps: 60.0,
            last_frame_time: None,
            selected_target: InspectorTarget::None,
            target_model: 0,
            hidden_shapes: HashSet::new(),
            eye_drag: None,
            left_panel_open: true,
            right_panel_open: true,
            new_opt_key: String::new(),
            new_opt_val: String::new(),
            renderer,
            viewport_tex_id: None,
            viewport_format,
            camera: OrbitCamera { fov_y_rad: load_fov().to_radians(), ..OrbitCamera::default() },
            matching_anim: None,
            shading: ShadingMode::WiiUber,
            show_grid: true,
            show_skeleton: false,
            show_bone_axes: false,
            show_wireframe: false,
            attach_head: true,
            needs_gpu_model_upload: false,
            frame_model: true,
            camera_turn: None,
            needs_gpu_tex_upload: false,
            tex_preview_cache: None,
            tex_thumbs: HashMap::new(),
            tex_thumbs_dirty: false,
            logo_tex,
            icon_set: Icons::own(&cc.egui_ctx),
            loading_art: None,
            layout_pack: None,
            coins: Coins::default(),
            tab_bumped: f64::NEG_INFINITY,
            viewport_rect: Rect::NOTHING,
            show_settings: false,
            look,
            updater,
            check_updates,
            update_popup: false,
            skipped_version: load_config("skipped_version.json"),
            tex_filter: String::new(),
            anim_filter: String::new(),
            recent_files: load_recent_files(),
            show_skeleton_fixer: false,
            ref_skel_path: None,
            skel_fix_opts: SkeletonFixOptions::default(),
            sound_studio: SoundStudioState::default(),
            audio_player: AudioPlayer::default(),
            status: "Open a model, animation or sound file to start (Ctrl+O)".into(),
        };

        if let Some(menus) = load_config::<PathBuf>(LAYOUT_PACK).filter(|path| path.is_file()) {
            app.load_game_art(menus);
        }
        if let Some(path) = initial_file {
            app.open_any_file(&path);
        }
        app
    }

    fn pick_and_open(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("NSMBU Deluxe files", &["szs", "bfres", "bfsar"])
            .add_filter("Models and animations", &["szs", "bfres"])
            .add_filter("Sound archive", &["bfsar"])
            .pick_file()
        {
            self.open_any_file(&path);
        }
    }

    /// Opens a file by what is in it. Models, animations and sounds are open side by side, so this
    /// only replaces the open file of the same kind.
    pub fn open_any_file(&mut self, path: &Path) {
        self.open_file(path, false);
    }

    fn open_file(&mut self, path: &Path, discard_changes: bool) {
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let is_sound = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("bfsar"));
        let package = if is_sound {
            None
        } else {
            match NsmbuPackage::open_file(path) {
                Ok(package) => Some(package),
                Err(e) => {
                    self.status = format!("Couldn't open {}: {e:#}", path.display());
                    return;
                }
            }
        };
        let document = match &package {
            None => Document::Sound,
            Some(p) if is_animation_file(p) => Document::Animations,
            Some(_) => Document::Model,
        };
        if !discard_changes && self.is_dirty(document) {
            self.pending =
                Some(PendingAction { action: Action::Open(path.to_path_buf()), unsaved: vec![document] });
            return;
        }
        match (document, package) {
            (Document::Animations, Some(package)) => {
                let count = package.bfres.skeletal_anims.len();
                self.status = format!("Loaded animations from {name} ({count} skeletal)");
                self.anim_pkg = Some(package);
                self.anim_path = Some(path.to_path_buf());
                self.anim_dirty = false;
                self.active_ska = (count > 0).then_some((true, 0));
                self.anim_frame = 0.0;
            }
            (_, Some(package)) => {
                let textures = package.bfres.bntx.as_ref().map_or(0, |b| b.textures.len());
                self.status =
                    format!("Loaded {name} ({} models, {textures} textures)", package.bfres.models.len());
                self.model_path = Some(path.to_path_buf());
                self.matching_anim = matching_anim(path);
                self.selected_model_idx = 0;
                self.target_model = 0;
                self.hidden_shapes.clear();
                self.selected_target = InspectorTarget::None;
                // Animations inside the previous model file are gone.
                for active in [&mut self.active_ska, &mut self.active_fmaa, &mut self.active_fbvs] {
                    *active = active.filter(|a| a.0);
                }
                self.frame_model = true;
                self.set_model_package(package);
            }
            (_, None) => {
                self.audio_player.stop();
                let opened = self.sound_studio.open_file(path, &self.ctx);
                self.status = self.sound_studio.status_msg.clone();
                if !opened {
                    return;
                }
                self.tab = WorkspaceTab::Sound;
            }
        }
        if document != Document::Sound && self.tab == WorkspaceTab::Sound {
            self.tab = WorkspaceTab::Model;
        }
        self.push_recent_file(path);
    }

    fn set_model_package(&mut self, package: NsmbuPackage) {
        self.model_pkg = Some(package);
        self.model_dirty = false;
        self.form = Form::default();
        self.tex_preview_cache = None;
        self.tex_thumbs.clear();
        self.tex_thumbs_dirty = true;
        self.needs_gpu_model_upload = true;
        self.needs_gpu_tex_upload = true;
    }

    fn document_path(&self, document: Document) -> Option<&Path> {
        match document {
            Document::Model => self.model_path.as_deref(),
            Document::Animations => self.anim_path.as_deref(),
            Document::Sound => self.sound_studio.archive.as_ref().map(|a| a.path.as_path()),
        }
    }

    fn document_name(&self, document: Document) -> String {
        let path = self.document_path(document).and_then(Path::file_name);
        path.unwrap_or_default().to_string_lossy().into_owned()
    }

    fn is_dirty(&self, document: Document) -> bool {
        match document {
            Document::Model => self.model_dirty,
            Document::Animations => self.anim_dirty,
            Document::Sound => self.sound_studio.is_dirty(),
        }
    }

    fn has_open_files(&self) -> bool {
        DOCUMENTS.iter().any(|&d| self.document_path(d).is_some())
    }

    /// Runs an action that affects every open file, asking first if any has unsaved changes.
    fn request(&mut self, action: Action) {
        let unsaved: Vec<Document> = DOCUMENTS.into_iter().filter(|&d| self.is_dirty(d)).collect();
        if unsaved.is_empty() {
            self.perform(action);
        } else {
            self.pending = Some(PendingAction { action, unsaved });
        }
    }

    fn perform(&mut self, action: Action) {
        match action {
            Action::Open(path) => self.open_file(&path, true),
            Action::Reload => self.reload_files(),
            Action::CloseAll => self.close_all(),
            Action::Exit => {
                self.exiting = true;
                self.ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            Action::Restart => self.restart(),
        }
    }

    fn restart(&mut self) {
        let mut command = match std::env::current_exe() {
            Ok(program) => std::process::Command::new(program),
            Err(e) => {
                self.status = format!("Couldn't restart: {e}. Close Joobitz and open it again");
                return;
            }
        };
        if let Some(path) = DOCUMENTS.iter().find_map(|&d| self.document_path(d)) {
            command.arg(path);
        }
        match command.spawn() {
            Ok(_) => self.perform(Action::Exit),
            Err(e) => self.status = format!("Couldn't restart: {e}. Close Joobitz and open it again"),
        }
    }

    /// Reads every open file again, keeping the camera, the selection and the playing animation.
    fn reload_files(&mut self) {
        let mut reloaded = Vec::new();
        let mut failed = Vec::new();
        for document in DOCUMENTS {
            let Some(path) = self.document_path(document).map(Path::to_path_buf) else { continue };
            let name = self.document_name(document);
            let result = match document {
                Document::Sound => {
                    self.audio_player.stop();
                    if self.sound_studio.open_file(&path, &self.ctx) {
                        Ok(())
                    } else {
                        Err(self.sound_studio.status_msg.clone())
                    }
                }
                _ => NsmbuPackage::open_file(&path).map_err(|e| format!("{name}: {e:#}")).map(|package| {
                    if document == Document::Animations {
                        self.anim_pkg = Some(package);
                        self.anim_dirty = false;
                    } else {
                        let last = package.bfres.models.len().saturating_sub(1);
                        self.selected_model_idx = self.selected_model_idx.min(last);
                        self.set_model_package(package);
                    }
                }),
            };
            match result {
                Ok(()) => reloaded.push(name),
                Err(e) => failed.push(e),
            }
        }
        self.anim_frame = self.anim_frame.min(self.current_max_frame());
        self.status = match (reloaded.is_empty(), failed.is_empty()) {
            (_, false) => format!("Couldn't reload {}", failed.join("; ")),
            (false, true) => format!("Reloaded {}", reloaded.join(", ")),
            (true, true) => "Nothing is open to reload".into(),
        };
    }

    fn close_all(&mut self) {
        self.audio_player.stop();
        self.sound_studio.close();
        self.renderer.clear();
        (self.model_pkg, self.model_path, self.model_dirty) = (None, None, false);
        (self.anim_pkg, self.anim_path, self.anim_dirty) = (None, None, false);
        (self.active_ska, self.active_fmaa, self.active_fbvs) = (None, None, None);
        self.anim_playing = false;
        self.anim_frame = 0.0;
        self.selected_model_idx = 0;
        self.target_model = 0;
        self.hidden_shapes.clear();
        self.selected_target = InspectorTarget::None;
        self.tex_preview_cache = None;
        self.tex_thumbs.clear();
        self.show_skeleton_fixer = false;
        self.camera = OrbitCamera { fov_y_rad: self.camera.fov_y_rad, ..OrbitCamera::default() };
        self.status = "Closed all files".into();
    }

    fn show_unsaved_prompt(&mut self) {
        let Some(pending) = &self.pending else { return };
        let names: Vec<String> = pending.unsaved.iter().map(|&d| self.document_name(d)).collect();
        let question = match pending.action {
            Action::Open(_) => "Save changes before opening another file?",
            Action::Reload => "Save changes before reloading?",
            Action::CloseAll => "Save changes before closing?",
            Action::Exit => "Save changes before exiting?",
            Action::Restart => "Save changes before restarting?",
        };
        #[derive(PartialEq)]
        enum Choice {
            Save,
            Discard,
            Cancel,
        }
        let mut choice = None;
        let modal = egui::Modal::new(egui::Id::unique("unsaved_prompt"));
        let modal = modal.frame(egui::Frame::window(&self.ctx.global_style())).show(&self.ctx.clone(), |ui| {
            ui.set_width(340.0);
            ui.heading(question);
            ui.add_space(4.0);
            for name in names {
                ui.label(RichText::new(name).color(tokens::muted()));
            }
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                if theme::go_button(ui, true, "Save", 15.0).clicked() {
                    choice = Some(Choice::Save);
                }
                if theme::button(ui, "Discard Changes").clicked() {
                    choice = Some(Choice::Discard);
                }
                if theme::button(ui, "Cancel").clicked() {
                    choice = Some(Choice::Cancel);
                }
            });
        });
        if choice.is_none() && modal.should_close() {
            choice = Some(Choice::Cancel);
        }
        let Some(choice) = choice else { return };
        let pending = self.pending.take().unwrap();
        let go_on = match choice {
            Choice::Save => pending.unsaved.iter().all(|&d| self.save_document(d, false)),
            Choice::Discard => true,
            Choice::Cancel => false,
        };
        if go_on {
            self.perform(pending.action);
        }
    }

    fn push_recent_file(&mut self, path: &Path) {
        let pb = path.to_path_buf();
        self.recent_files.retain(|p| p != &pb);
        self.recent_files.insert(0, pb);
        self.recent_files.truncate(12);
        save_recent_files(&self.recent_files);
    }

    pub fn load_game_art(&mut self, menus: PathBuf) {
        self.loading_art = Some(game_art::load(menus, self.ctx.clone()));
    }

    #[cfg(test)]
    pub fn has_game_art(&self) -> bool {
        self.icon_set.from_game
    }

    fn receive_game_art(&mut self) {
        let Some((menus, art)) = self.loading_art.as_ref().and_then(|loading| loading.try_recv().ok()) else {
            return;
        };
        self.loading_art = None;
        match art {
            Ok(art) => {
                self.icon_set = art;
                save_config(LAYOUT_PACK, &menus);
                self.layout_pack = Some(menus);
            }
            Err(e) => self.status = format!("Couldn't use the game's icons: {e:#}"),
        }
    }

    #[cfg(test)]
    pub fn show_model(&mut self, model: usize) {
        self.selected_model_idx = model;
        self.target_model = model;
        self.needs_gpu_model_upload = true;
        self.frame_model = true;
    }

    fn use_own_icons(&mut self) {
        self.icon_set = Icons::own(&self.ctx);
        self.layout_pack = None;
        if let Some(path) = config_path(LAYOUT_PACK) {
            let _ = std::fs::remove_file(path);
        }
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

    /// The file being worked on.
    fn current_document(&self) -> Document {
        let external_anim = matches!(self.selected_target, InspectorTarget::SkeletalAnim(_))
            && self.active_ska.is_some_and(|a| a.0);
        if self.tab == WorkspaceTab::Sound {
            Document::Sound
        } else if self.anim_pkg.is_some() && (external_anim || self.model_pkg.is_none()) {
            Document::Animations
        } else {
            Document::Model
        }
    }

    /// Saves every changed file, or the one being worked on when none has changes. "Save As" is
    /// always about the one being worked on.
    fn save(&mut self, save_as: bool) {
        let current = self.current_document();
        let changed: Vec<Document> = DOCUMENTS.into_iter().filter(|&d| self.is_dirty(d)).collect();
        if save_as || changed.is_empty() {
            self.save_document(current, save_as);
            return;
        }
        let names: Vec<String> = changed.iter().map(|&d| self.document_name(d)).collect();
        if changed.into_iter().all(|d| self.save_document(d, false)) {
            self.status = format!("Saved {}", names.join(", "));
        }
    }

    /// Returns whether the file was saved.
    fn save_document(&mut self, document: Document, save_as: bool) -> bool {
        if document == Document::Sound {
            let saved = if save_as { self.sound_studio.save_as() } else { self.sound_studio.save() };
            self.status = self.sound_studio.status_msg.clone();
            return saved;
        }
        let animations = document == Document::Animations;
        let package = if animations { &self.anim_pkg } else { &self.model_pkg };
        let (Some(package), Some(path)) = (package, self.document_path(document)) else {
            self.status = "Nothing is open to save".into();
            return false;
        };
        let destination = if save_as {
            rfd::FileDialog::new()
                .set_file_name(path.file_name().unwrap_or_default().to_string_lossy())
                .add_filter("NSMBU Deluxe archive", &["szs", "bfres"])
                .save_file()
        } else {
            Some(path.to_path_buf())
        };
        let Some(destination) = destination else { return false };
        if let Err(e) = package.save_file(&destination) {
            self.status = format!("Save failed: {e:#}");
            return false;
        }
        self.status = format!("Saved {}", destination.display());
        if animations {
            (self.anim_path, self.anim_dirty) = (Some(destination), false);
        } else {
            (self.model_path, self.model_dirty) = (Some(destination), false);
        }
        true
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

    fn show_recent_files(&mut self, ui: &mut egui::Ui) {
        let mut open = None;
        for path in &self.recent_files {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            // Many files share a name, so the folder is shown as well.
            let folder = path.parent().and_then(Path::file_name).unwrap_or_default().to_string_lossy();
            let note = RichText::new(folder).small().color(tokens::muted());
            let button = egui::Button::new(name).right_text(note);
            if ui.add(button).on_hover_text(path.display().to_string()).clicked() {
                open = Some(path.clone());
            }
        }
        ui.separator();
        if ui.button("Clear Recent Files").clicked() {
            self.recent_files.clear();
            save_recent_files(&self.recent_files);
        }
        if let Some(path) = open {
            ui.close();
            self.open_any_file(&path);
        }
    }

    fn frame_model(&mut self) {
        self.frame_model = true;
        self.needs_gpu_model_upload = self.model_pkg.is_some();
    }

    fn show_menus(&mut self, ui: &mut egui::Ui) {
        // Named in white, as they are on the frame rather than on a block.
        let title = |text| RichText::new(text).font(theme::bold(15.5)).color(Color32::WHITE);
        egui::MenuBar::new().ui(ui, |ui| {
            let widgets = &mut ui.visuals_mut().widgets;
            for state in [&mut widgets.hovered, &mut widgets.active, &mut widgets.open] {
                state.weak_bg_fill = Color32::from_black_alpha(60);
                state.bg_stroke = Stroke::NONE;
            }
            ui.spacing_mut().button_padding = Vec2::new(10.0, 3.0);
            ui.spacing_mut().item_spacing.x = 2.0;
            ui.menu_button(title("File"), |ui| {
                ui.set_min_width(200.0);
                if menu_item(ui, "Open...", Some(&OPEN), true) {
                    self.pick_and_open();
                }
                ui.add_enabled_ui(!self.recent_files.is_empty(), |ui| {
                    ui.menu_button("Open Recent", |ui| self.show_recent_files(ui));
                });
                ui.separator();
                let open = self.has_open_files();
                if menu_item(ui, "Save", Some(&SAVE), open) {
                    self.save(false);
                }
                if menu_item(ui, "Save As...", Some(&SAVE_AS), open) {
                    self.save(true);
                }
                ui.separator();
                if menu_item(ui, "Reload Files", Some(&RELOAD), open) {
                    self.request(Action::Reload);
                }
                if menu_item(ui, "Close All", Some(&CLOSE_ALL), open) {
                    self.request(Action::CloseAll);
                }
                ui.separator();
                if menu_item(ui, "Settings...", Some(&SETTINGS), true) {
                    self.show_settings = true;
                }
                if menu_item(ui, "Check for Updates...", None, true) {
                    self.show_settings = true;
                    self.updater.check(&self.ctx);
                }
                if menu_item(ui, "Exit", None, true) {
                    self.request(Action::Exit);
                }
            });

            ui.menu_button(title("Model"), |ui| {
                if ui.add_enabled(self.model_pkg.is_some(), egui::Button::new("Fix Skeleton Axes...")).clicked() {
                    ui.close();
                    self.show_skeleton_fixer = true;
                }
                if ui.add_enabled(self.model_pkg.is_some(), egui::Button::new("Add Texture...")).clicked() {
                    ui.close();
                    self.add_texture_dialog();
                }
                if ui.add_enabled(self.model_pkg.is_some(), egui::Button::new("Import Shaders From Another File...")).clicked() {
                    ui.close();
                    self.replace_bfsha_from_szs();
                }
                ui.separator();
                if ui.add_enabled(self.model_pkg.is_some(), egui::Button::new("New Bone Visibility Animation")).clicked() {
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
                if ui.add_enabled(self.model_pkg.is_some(), egui::Button::new("New Material Visibility Animation")).clicked() {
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

            ui.menu_button(title("View"), |ui| {
                ui.checkbox(&mut self.left_panel_open, "Contents Panel");
                ui.checkbox(&mut self.right_panel_open, "Properties Panel");
                ui.separator();
                ui.checkbox(&mut self.show_grid, "Floor Grid");
                ui.checkbox(&mut self.show_skeleton, "Skeleton");
                ui.add_enabled(self.show_skeleton, egui::Checkbox::new(&mut self.show_bone_axes, "Bone Axes"));
                if ui.checkbox(&mut self.attach_head, "Attach Head").changed() {
                    self.head_toggled();
                }
                ui.separator();
                for (index, key) in VIEW_KEYS {
                    let shortcut = KeyboardShortcut::new(Modifiers::NONE, key);
                    if menu_item(ui, &format!("{} View", VIEWS[index].name), Some(&shortcut), true) {
                        self.camera_turn = Some(Turn::to_view(&self.ctx, &self.camera, index));
                    }
                }
                let frame = KeyboardShortcut::new(Modifiers::NONE, Key::F);
                if menu_item(ui, "Frame Model", Some(&frame), self.model_pkg.is_some()) {
                    self.frame_model();
                }
            });

        });
    }

    fn select_tab(&mut self, tab: WorkspaceTab) {
        self.tab = tab;
        self.tab_bumped = self.ctx.input(|i| i.time);
        self.ctx.request_repaint();
    }

    /// The tab `by` places from this one, around the ends.
    fn step_tab(&mut self, by: isize) {
        let at = WorkspaceTab::ALL.iter().position(|t| t.0 == self.tab).unwrap_or(0) as isize;
        self.select_tab(WorkspaceTab::ALL[(at + by).rem_euclid(WorkspaceTab::ALL.len() as isize) as usize].0);
    }

    fn set_look(&mut self, look: Look) {
        self.look = look;
        theme::apply(&self.ctx, look);
        save_look(look);
    }

    fn show_header(&mut self, ui: &mut egui::Ui) {
        let rect = ui.max_rect().shrink2(Vec2::new(f32::from(theme::GAP), 0.0));
        let blocks = self.show_tabs(ui, rect);

        let left = Rect::from_min_max(rect.min, Pos2::new(blocks.left() - 8.0, rect.bottom()));
        ui.scope_builder(UiBuilder::new().max_rect(left).layout(Layout::left_to_right(Align::Center)), |ui| {
            if let Some(logo) = &self.logo_tex {
                let (rect, response) = ui.allocate_exact_size(Vec2::splat(46.0), Sense::hover());
                let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
                ui.painter().image(logo.id(), rect, uv, Color32::WHITE);
                ui.painter().circle_stroke(rect.center(), 22.5, Stroke::new(3.0, tokens::line()));
                response.on_hover_text(concat!("Joobitz ", env!("CARGO_PKG_VERSION")));
            }
            let left = ui.available_rect_before_wrap();
            let menus = Rect::from_center_size(left.center(), Vec2::new(left.width(), 29.0));
            ui.scope_builder(UiBuilder::new().max_rect(menus), |ui| self.show_menus(ui));
        });

        let right = Rect::from_min_max(Pos2::new(blocks.right() + 8.0, rect.top()), rect.max);
        ui.scope_builder(UiBuilder::new().max_rect(right).layout(Layout::right_to_left(Align::Center)), |ui| {
            let unsaved: Vec<Document> = DOCUMENTS.into_iter().filter(|&d| self.is_dirty(d)).collect();
            if theme::go_button(ui, !unsaved.is_empty(), "Save", 16.0).clicked() {
                self.save(false);
            }
            let (response, color) = theme::icon_button(ui, "Settings");
            icons::paint_gear(ui.painter(), response.rect.center(), 21.0, color);
            if response.clicked() {
                self.show_settings = !self.show_settings;
            }
            let dark = self.look.dark;
            let (response, color) =
                theme::icon_button(ui, if dark { "Switch to light mode" } else { "Switch to dark mode" });
            if dark {
                icons::paint_sun(ui.painter(), response.rect.center(), 21.0, color);
            } else {
                icons::paint_moon(ui.painter(), response.rect.center(), 19.0, color, tokens::tile());
            }
            if response.clicked() {
                self.set_look(Look { dark: !dark, ..self.look });
            }

            let document = self.current_document();
            let shown = if self.document_path(document).is_some() {
                document
            } else if let Some(&open) = DOCUMENTS.iter().find(|&&d| self.document_path(d).is_some()) {
                open
            } else {
                return;
            };
            let state = if unsaved.is_empty() { "All changes saved" } else { "Unsaved changes" };
            let size = Vec2::new(ui.available_width().min(300.0), 40.0);
            let response = ui
                .allocate_ui_with_layout(size, Layout::top_down(Align::Max), |ui| {
                    ui.spacing_mut().item_spacing.y = -3.0;
                    let name = RichText::new(self.document_name(shown)).font(theme::bold(14.5)).color(Color32::WHITE);
                    ui.add(egui::Label::new(name).truncate());
                    let state = RichText::new(state).size(13.0).color(Color32::from_white_alpha(230));
                    ui.add(egui::Label::new(state).truncate());
                })
                .response;
            response.on_hover_ui(|ui| {
                for document in DOCUMENTS {
                    let Some(path) = self.document_path(document) else { continue };
                    let note = if self.is_dirty(document) { " (unsaved changes)" } else { "" };
                    ui.label(format!("{}{note}", path.display()));
                }
            });
        });
    }

    /// The tabs in the middle of the header, between the L and R keys. Returns the room they take.
    fn show_tabs(&mut self, ui: &mut egui::Ui, header: Rect) -> Rect {
        const BLOCK: f32 = 48.0;
        const SPACE: f32 = 7.0;
        const CAP: Vec2 = Vec2::new(27.0, 25.0);
        let name = ui.painter().layout_no_wrap(self.tab.name().into(), theme::bold(17.0), tokens::INK);
        let open = BLOCK + name.size().x + 14.0;
        let width = 2.0 * (CAP.x + SPACE + 4.0) + 5.0 * (BLOCK + SPACE) + open;
        let bar = Rect::from_center_size(header.center(), Vec2::new(width, BLOCK));

        let mut step = 0;
        let caps = [
            ("L", "Previous tab (Q)", -1, bar.left() + CAP.x * 0.5),
            ("R", "Next tab (E)", 1, bar.right() - CAP.x * 0.5),
        ];
        for (letter, hint, by, x) in caps {
            let rect = Rect::from_center_size(Pos2::new(x, bar.center().y), CAP);
            let response = ui.interact(rect, ui.scope_id().with(letter), Sense::click());
            response.widget_info(|| WidgetInfo::labeled(Role::Button, true, hint));
            let radius = if by < 0 {
                egui::CornerRadius { nw: 11, ne: 4, sw: 4, se: 4 }
            } else {
                egui::CornerRadius { nw: 4, ne: 11, sw: 4, se: 4 }
            };
            let fill = if response.hovered() { tokens::hover() } else { tokens::block() };
            ui.painter().rect(rect, radius, fill, Stroke::new(2.5, tokens::line()), StrokeKind::Inside);
            ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, letter, theme::bold(14.0), tokens::text());
            if response.on_hover_text(hint).clicked() {
                step = by;
            }
        }

        // The picked block jumps as if hit from below.
        let since = (ui.input(|i| i.time) - self.tab_bumped) as f32 / 0.26;
        let jump = if (0.0..1.0).contains(&since) {
            ui.ctx().request_repaint();
            -9.0 * (since * std::f32::consts::PI).sin()
        } else {
            0.0
        };
        let mut x = bar.left() + CAP.x + SPACE + 4.0;
        let mut picked = None;
        for (tab, text) in WorkspaceTab::ALL {
            let selected = self.tab == tab;
            let size = Vec2::new(if selected { open } else { BLOCK }, BLOCK);
            let rect = Rect::from_min_size(Pos2::new(x, bar.top()), size);
            x += size.x + SPACE;
            let response = ui.interact(rect, ui.scope_id().with(text), Sense::click());
            response.widget_info(|| WidgetInfo::selected(Role::Button, true, selected, text));
            let rect = if selected { rect.translate(Vec2::Y * jump) } else { rect };
            let color = theme::tab_block(ui.painter(), rect, selected, &response);
            let icon = Pos2::new(rect.left() + BLOCK * 0.5 + if selected { 2.0 } else { 0.0 }, rect.center().y);
            icons::paint_tab_icon(ui.painter(), icon, 24.0, tab, color);
            if selected {
                let at = Pos2::new(rect.left() + BLOCK - 2.0, rect.center().y - name.size().y * 0.5);
                ui.painter().galley(at, name.clone(), color);
            }
            if response.on_hover_text(text).clicked() {
                picked = Some(tab);
            }
        }
        if let Some(tab) = picked {
            self.select_tab(tab);
        } else if step != 0 {
            self.step_tab(step);
        }
        bar
    }

    fn show_settings_window(&mut self) {
        let (mut open, mut look) = (self.show_settings, self.look);
        let ctx = self.ctx.clone();
        egui::Window::new("Settings")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .show(&ctx, |ui| {
                theme::section_heading(ui, "Mode");
                ui.horizontal(|ui| {
                    for (dark, name) in [(true, "Dark"), (false, "Light")] {
                        if theme::toggle(ui, &mut (look.dark == dark), name).clicked() {
                            look.dark = dark;
                        }
                    }
                });
                ui.add_space(8.0);
                theme::section_heading(ui, "Color");
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    for world in World::ALL {
                        if world_card(ui, world, look.dark, look.world == world).clicked() {
                            look.world = world;
                        }
                    }
                });
                ui.add_space(8.0);
                theme::section_heading(ui, "Icons");
                self.show_game_art(ui);
                ui.add_space(8.0);
                theme::section_heading(ui, "Updates");
                self.show_updates(ui);
                ui.add_space(4.0);
            });
        self.show_settings = open;
        if look != self.look {
            self.set_look(look);
        }
    }

    fn show_game_art(&mut self, ui: &mut egui::Ui) {
        ui.label(match (&self.loading_art, self.icon_set.from_game) {
            (Some(_), _) => "Reading them from your game files...",
            (None, true) => "These are the game's, read from the file you chose:",
            (None, false) => "These come with Joobitz. If you have the game's files, you can use\nits icons instead: choose Layout.pack in the Pack folder of its romfs.",
        });
        if let Some(path) = &self.layout_pack {
            let path = path.display().to_string();
            let text = RichText::new(&path).color(theme::tokens::muted());
            ui.scope(|ui| {
                ui.set_max_width(440.0);
                ui.add(egui::Label::new(text).wrap());
            });
        }
        ui.add_enabled_ui(self.loading_art.is_none(), |ui| {
            ui.horizontal(|ui| {
                if ui.button("Choose Layout.pack...").clicked() {
                    if let Some(menus) = rfd::FileDialog::new().add_filter("Game menus", &["pack"]).pick_file() {
                        self.load_game_art(menus);
                    }
                }
                if self.icon_set.from_game && ui.button("Use Joobitz's Icons").clicked() {
                    self.use_own_icons();
                }
            });
        });
    }

    /// Asks about a new version, unless the user said not to for this one.
    pub fn offer_update(&mut self) {
        if let State::Available(new) = &self.updater.state {
            self.update_popup = self.skipped_version.as_deref() != Some(new.version());
        }
    }

    fn show_update_popup(&mut self) {
        // One question at a time.
        if !self.update_popup || self.pending.is_some() {
            return;
        }
        let state = self.updater.state.clone();
        let (title, text) = match &state {
            State::Available(new) => (
                format!("Joobitz {} is out!", new.version()),
                concat!("You have ", env!("CARGO_PKG_VERSION"), ". Do you want to update now?").to_string(),
            ),
            State::Installing(new) => (format!("Updating to Joobitz {}", new.version()), "Downloading...".into()),
            State::Installed(new) => {
                (format!("Joobitz {} is installed", new.version()), "Restart Joobitz to use it.".into())
            }
            State::Failed(error) => ("The update didn't work".into(), error.clone()),
            State::Unknown | State::Checking | State::UpToDate => {
                self.update_popup = false;
                return;
            }
        };
        let ctx = self.ctx.clone();
        let modal = egui::Modal::new(egui::Id::unique("update_popup"));
        let modal = modal.frame(egui::Frame::window(&ctx.global_style())).show(&ctx, |ui| {
            ui.set_width(400.0);
            ui.heading(title);
            ui.add_space(4.0);
            ui.label(RichText::new(text).color(tokens::muted()));
            ui.add_space(12.0);
            ui.horizontal(|ui| match &state {
                State::Available(new) => {
                    if new.can_install() {
                        if theme::go_button(ui, true, "Update Now", 15.0).clicked() {
                            self.updater.install(&self.ctx);
                        }
                    } else if theme::go_button(ui, true, "Open Download Page", 15.0).clicked() {
                        self.ctx.open_url(egui::OpenUrl::new_tab(&new.html_url));
                        self.update_popup = false;
                    }
                    if theme::button(ui, "Later").clicked() {
                        self.update_popup = false;
                    }
                    if theme::button(ui, "See What's New").clicked() {
                        self.ctx.open_url(egui::OpenUrl::new_tab(&new.html_url));
                    }
                }
                State::Installed(_) => {
                    if theme::go_button(ui, true, "Restart Now", 15.0).clicked() {
                        self.update_popup = false;
                        self.request(Action::Restart);
                    }
                    if theme::button(ui, "Later").clicked() {
                        self.update_popup = false;
                    }
                }
                State::Failed(_) => {
                    if theme::go_button(ui, true, "Open Download Page", 15.0).clicked() {
                        self.ctx.open_url(egui::OpenUrl::new_tab(update::RELEASES_PAGE));
                        self.update_popup = false;
                    }
                    if theme::button(ui, "Close").clicked() {
                        self.update_popup = false;
                    }
                }
                _ => {
                    ui.spinner();
                }
            });
            if let State::Available(new) = &state {
                ui.add_space(6.0);
                let mut skip = false;
                if ui.checkbox(&mut skip, "Don't ask again about this version").clicked() {
                    self.skipped_version = Some(new.version().to_string());
                    save_config("skipped_version.json", &self.skipped_version);
                    self.update_popup = false;
                }
            }
        });
        if modal.should_close() && !matches!(state, State::Installing(_)) {
            self.update_popup = false;
        }
    }

    fn show_updates(&mut self, ui: &mut egui::Ui) {
        const CURRENT: &str = concat!("You have Joobitz ", env!("CARGO_PKG_VERSION"), ".");
        // Long messages wrap instead of making the window wider.
        ui.set_max_width(ui.min_rect().width());
        let text = match &self.updater.state {
            State::Unknown => CURRENT.into(),
            State::Checking => "Checking for updates...".into(),
            State::UpToDate => format!("{CURRENT} That's the newest version."),
            State::Available(new) => format!("{CURRENT} Joobitz {} is available.", new.version()),
            State::Installing(new) => format!("Downloading Joobitz {}...", new.version()),
            State::Installed(new) => format!("Joobitz {} is installed. Restart to use it.", new.version()),
            State::Failed(error) => error.clone(),
        };
        ui.label(text);
        ui.add_space(4.0);
        ui.horizontal(|ui| match self.updater.state.clone() {
            State::Checking | State::Installing(_) => {
                ui.spinner();
            }
            State::Available(new) => {
                if new.can_install() && theme::go_button(ui, true, "Update Now", 15.0).clicked() {
                    self.updater.install(&self.ctx);
                }
                if theme::button(ui, "See What's New").clicked() {
                    self.ctx.open_url(egui::OpenUrl::new_tab(&new.html_url));
                }
            }
            State::Installed(_) => {
                if theme::go_button(ui, true, "Restart Now", 15.0).clicked() {
                    self.request(Action::Restart);
                }
            }
            State::Unknown | State::UpToDate | State::Failed(_) => {
                if theme::button(ui, "Check for Updates").clicked() {
                    self.updater.check(&self.ctx);
                }
                if matches!(self.updater.state, State::Failed(_)) && theme::button(ui, "Open Download Page").clicked() {
                    self.ctx.open_url(egui::OpenUrl::new_tab(update::RELEASES_PAGE));
                }
            }
        });
        ui.add_space(4.0);
        if ui.checkbox(&mut self.check_updates, "Check when Joobitz starts").changed() {
            save_config("updates.json", &self.check_updates);
        }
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

    fn show_contents(&mut self, ui: &mut egui::Ui) {
        let (title, note) = self.contents_title();
        if theme::panel_title(ui, &title, &note, Some("<")) {
            self.left_panel_open = false;
        }
        let shows_model = matches!(self.tab, WorkspaceTab::Model | WorkspaceTab::Materials);
        if let Some(pkg) = &self.model_pkg
            && shows_model
            && pkg.bfres.models.len() > 1
        {
            let models = &pkg.bfres.models;
            let name = models.get(self.selected_model_idx).map_or("", |m| m.name.as_str());
            egui::ComboBox::from_id_salt("active_model_combo")
                .width(ui.available_width())
                .selected_text(name)
                .show_ui(ui, |ui| {
                    for (i, model) in models.iter().enumerate() {
                        if ui.selectable_value(&mut self.selected_model_idx, i, &model.name).changed() {
                            self.needs_gpu_model_upload = true;
                            self.frame_model = true;
                            self.selected_target = InspectorTarget::None;
                            self.target_model = i;
                        }
                    }
                });
        }
        if self.model_pkg.is_none() && !(self.tab == WorkspaceTab::Animations && self.anim_pkg.is_some()) {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| self.show_empty_open_hint(ui));
            return;
        }
        match self.tab {
            WorkspaceTab::Textures => {
                theme::search(ui, &mut self.tex_filter, "Find a texture");
            }
            WorkspaceTab::Animations => {
                theme::search(ui, &mut self.anim_filter, "Find an animation");
            }
            _ => {}
        }

        // Buttons for the whole list stay at the bottom of the panel.
        let action = match self.tab {
            WorkspaceTab::Model => Some("Fix Skeleton Axes..."),
            WorkspaceTab::Textures => Some("Add Texture..."),
            WorkspaceTab::Shaders => Some("Import Shaders..."),
            _ => None,
        };
        let footer = if action.is_some() { 46.0 } else { 0.0 };
        let list = ui.available_height() - footer;
        egui::ScrollArea::vertical()
            .id_salt(self.tab.name())
            .auto_shrink(false)
            .max_height(list)
            .show(ui, |ui| self.show_list(ui));
        if let Some(action) = action {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.add_space(8.0);
                if theme::button(ui, action).clicked() {
                    match self.tab {
                        WorkspaceTab::Model => self.show_skeleton_fixer = true,
                        WorkspaceTab::Textures => self.add_texture_dialog(),
                        _ => self.replace_bfsha_from_szs(),
                    }
                }
            });
        }
    }

    /// The name of the contents panel and how much is in it.
    fn contents_title(&self) -> (String, String) {
        let bfres = self.model_pkg.as_ref().map(|p| &p.bfres);
        let model = bfres.and_then(|b| b.models.get(self.selected_model_idx));
        let count = match self.tab {
            WorkspaceTab::Model => {
                let note = match bfres.map_or(0, |b| b.models.len()) {
                    0 | 1 => String::new(),
                    n => format!("{} of {n}", self.selected_model_idx + 1),
                };
                return (model.map_or("Models".into(), |m| m.name.clone()), note);
            }
            WorkspaceTab::Materials => model.map(|m| {
                let head = self.attached_head().and_then(|head| bfres?.models.get(head));
                m.materials.len() + head.map_or(0, |head| head.materials.len())
            }),
            WorkspaceTab::Textures => bfres.and_then(|b| b.bntx.as_ref()).map(|b| b.textures.len()),
            WorkspaceTab::Animations => {
                let own = bfres.map(|b| b.skeletal_anims.len() + b.material_anims.len() + b.bone_vis_anims.len());
                let attached = self.anim_pkg.as_ref().map(|p| p.bfres.skeletal_anims.len());
                (own.is_some() || attached.is_some()).then(|| own.unwrap_or(0) + attached.unwrap_or(0))
            }
            WorkspaceTab::Shaders => {
                self.model_pkg.as_ref().and_then(|p| p.bfsha.as_ref()).map(|b| b.shader_models.len())
            }
            WorkspaceTab::Sound => None,
        };
        (self.tab.name().into(), count.map_or(String::new(), |n| n.to_string()))
    }

    /// The head that is shown on the body, if this model is one that has it.
    fn attached_head(&self) -> Option<usize> {
        let bfres = &self.model_pkg.as_ref().filter(|_| self.attach_head)?.bfres;
        joobitz_render::find_paired_head_model(bfres, self.selected_model_idx).map(|(head, _)| head)
    }

    fn head_toggled(&mut self) {
        self.needs_gpu_model_upload = true;
        if self.selected_target.is_in_model() && self.target_model != self.selected_model_idx {
            self.selected_target = InspectorTarget::None;
        }
    }

    fn show_list(&mut self, ui: &mut egui::Ui) {
        let mut target = None;
        let selected = self.selected_target.clone();
        let selected_in = self.target_model;
        // What a row is about, and the model it belongs to.
        let mut row = |ui: &mut egui::Ui, row: Row, (model, of): (usize, InspectorTarget)| {
            let selected = selected == of && (selected_in == model || !of.is_in_model());
            if (Row { selected, ..row }).show(ui).clicked() {
                target = Some((model, of));
            }
        };
        let bfres = self.model_pkg.as_ref().map(|p| &p.bfres);
        // The model that is shown, and the head on it.
        let models = [Some(self.selected_model_idx), self.attached_head()].into_iter().flatten();
        let models: Vec<_> = models.filter_map(|index| Some((index, bfres?.models.get(index)?))).collect();
        match self.tab {
            WorkspaceTab::Model => {
                // How far the pointer went since the last frame, as a fast one skips rows.
                let (pressed, held, path) = ui.input(|i| {
                    let (now, moved) = (i.pointer.interact_pos().unwrap_or_default().y, i.pointer.delta().y);
                    let path = egui::Rangef::new(now.min(now - moved), now.max(now - moved));
                    (i.pointer.primary_pressed(), i.pointer.primary_down(), path)
                });
                let shapes: usize = models.iter().map(|(_, m)| m.shapes.len()).sum();
                theme::group(ui, format!("Shapes ({shapes})"), true, |ui| {
                    for &(index, model) in &models {
                        if index != self.selected_model_idx {
                            head_heading(ui, &model.name);
                        }
                        for (i, shape) in model.shapes.iter().enumerate() {
                            let note = format!("Skin count {}", shape.skin_count);
                            let id = (index, i);
                            let hidden = self.hidden_shapes.contains(&id);
                            let line = Vec2::new(ui.available_width(), theme::CONTROL);
                            let eye = ui.allocate_ui_with_layout(line, Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 2.0;
                                let name = format!("{} {}", if hidden { "Show" } else { "Hide" }, shape.name);
                                let eye = theme::eye(ui, !hidden, &name);
                                let of = InspectorTarget::Shape(i);
                                row(ui, Row { name: &shape.name, note: &note, dim: hidden, ..Row::default() }, (index, of));
                                eye.on_hover_text("Show or hide it here. The file stays as it is.\nDrag over more eyes to change several.")
                            });
                            let eye = eye.inner;
                            let hide = if pressed && eye.is_pointer_button_down_on() {
                                self.eye_drag = Some(!hidden);
                                !hidden
                            } else {
                                match self.eye_drag {
                                    Some(hide) if held && !pressed && path.intersects(eye.rect.y_range()) => hide,
                                    // With the keyboard.
                                    None if eye.clicked() => !hidden,
                                    _ => hidden,
                                }
                            };
                            if hide != hidden {
                                if hide {
                                    self.hidden_shapes.insert(id);
                                } else {
                                    self.hidden_shapes.remove(&id);
                                }
                                ui.ctx().request_repaint();
                            }
                        }
                    }
                });
                let bones: usize = models.iter().map(|(_, m)| m.skeleton.bones.len()).sum();
                theme::group(ui, format!("Bones ({bones})"), true, |ui| {
                    for &(index, model) in &models {
                        if index != self.selected_model_idx {
                            head_heading(ui, &model.name);
                        }
                        let bones = &model.skeleton.bones;
                        let mut depths: Vec<usize> = Vec::with_capacity(bones.len());
                        for (i, bone) in bones.iter().enumerate() {
                            // Parents come before their children.
                            let depth = bone.parent.and_then(|p| depths.get(p)).map_or(0, |d| d + 1);
                            depths.push(depth);
                            let indent = 11.0 * depth.min(9) as f32;
                            row(ui, Row { name: &bone.name, indent, ..Row::default() }, (index, InspectorTarget::Bone(i)));
                        }
                    }
                });
                if !held {
                    self.eye_drag = None;
                }
            }
            WorkspaceTab::Materials => {
                for &(index, model) in &models {
                    if index != self.selected_model_idx {
                        head_heading(ui, &model.name);
                    }
                    for (i, material) in model.materials.iter().enumerate() {
                        let note = match material.render_info_str("gsys_render_state_mode") {
                            Some("mask") => "Cutout",
                            Some("translucent") => "See-through",
                            _ => "",
                        };
                        let thumb = material.texture_refs.first().and_then(|name| self.tex_thumbs.get(name));
                        let image = Some(thumb.map(TextureHandle::id));
                        row(ui, Row { name: &material.name, note, image, ..Row::default() }, (index, InspectorTarget::Material(i)));
                    }
                }
            }
            WorkspaceTab::Textures => {
                let Some(bntx) = bfres.and_then(|b| b.bntx.as_ref()) else {
                    theme::note(ui, "This file has no textures of its own.");
                    return;
                };
                let filter = self.tex_filter.to_lowercase();
                for (i, texture) in bntx.textures.iter().enumerate() {
                    if !texture.name.to_lowercase().contains(&filter) {
                        continue;
                    }
                    let note = format!("{} x {}", texture.width, texture.height);
                    let image = Some(self.tex_thumbs.get(&texture.name).map(TextureHandle::id));
                    let entry = Row { name: &texture.name, note: &note, image, ..Row::default() };
                    row(ui, entry, (self.selected_model_idx, InspectorTarget::Texture(i)));
                }
            }
            WorkspaceTab::Animations => {
                self.show_animations(ui);
                return;
            }
            WorkspaceTab::Shaders => {
                let Some(bfsha) = self.model_pkg.as_ref().and_then(|p| p.bfsha.as_ref()) else {
                    theme::note(ui, "This file has no shaders of its own.");
                    return;
                };
                for (i, shader) in bfsha.shader_models.iter().enumerate() {
                    let of = (self.selected_model_idx, InspectorTarget::BfshaModel(i));
                    row(ui, Row { name: &shader.name, ..Row::default() }, of);
                }
            }
            WorkspaceTab::Sound => {}
        }
        if let Some((model, target)) = target {
            match target {
                InspectorTarget::Bone(_) => self.show_skeleton = true,
                InspectorTarget::Texture(_) => self.tex_preview_cache = None,
                _ => {}
            }
            self.selected_target = target;
            self.target_model = model;
            self.right_panel_open = true;
        }
    }

    fn show_animations(&mut self, ui: &mut egui::Ui) {
        /// Returns the animation that was clicked.
        fn list<'a>(
            ui: &mut egui::Ui,
            title: String,
            filter: &str,
            anims: impl Iterator<Item = (&'a str, u32)>,
            active: Option<usize>,
        ) -> Option<usize> {
            let anims: Vec<(&str, u32)> = anims.collect();
            let mut clicked = None;
            if anims.is_empty() {
                return None;
            }
            theme::group(ui, format!("{title} ({})", anims.len()), true, |ui| {
                for (i, (name, frames)) in anims.into_iter().enumerate() {
                    if !name.to_lowercase().contains(filter) {
                        continue;
                    }
                    let row = Row { name, note: &frames.to_string(), selected: active == Some(i), ..Row::default() };
                    if row.show(ui).on_hover_text(format!("{frames} frames")).clicked() {
                        clicked = Some(i);
                    }
                }
            });
            clicked
        }

        let offered = self.matching_anim.clone().filter(|path| self.anim_path.as_ref() != Some(path));
        if let Some(path) = offered.filter(|_| self.model_pkg.is_some()) {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            theme::group(ui, "Matching animations".into(), true, |ui| {
                theme::note(ui, format!("{name} is in the same folder as this model."));
                ui.add_space(4.0);
                if theme::go_button(ui, true, "Open Animations", 15.0).on_hover_text(path.display().to_string()).clicked() {
                    self.open_any_file(&path);
                }
                ui.add_space(4.0);
            });
        }

        let filter = self.anim_filter.to_lowercase();
        let active = |slot: Option<(bool, usize)>, attached| slot.filter(|a| a.0 == attached).map(|a| a.1);
        let mut picked = None;
        if let Some(pkg) = &self.anim_pkg {
            let anims = pkg.bfres.skeletal_anims.iter().map(|a| (a.name.as_str(), a.frame_count));
            let title = if self.model_pkg.is_some() { "From the animation file" } else { "Skeleton" };
            if let Some(i) = list(ui, title.into(), &filter, anims, active(self.active_ska, true)) {
                self.active_ska = Some((true, i));
                picked = Some(InspectorTarget::SkeletalAnim(i));
            }
        }
        if let Some(pkg) = &self.model_pkg {
            let bfres = &pkg.bfres;
            let anims = bfres.skeletal_anims.iter().map(|a| (a.name.as_str(), a.frame_count));
            if let Some(i) = list(ui, "Skeleton".into(), &filter, anims, active(self.active_ska, false)) {
                self.active_ska = Some((false, i));
                picked = Some(InspectorTarget::SkeletalAnim(i));
            }
            let anims = bfres.material_anims.iter().map(|a| (a.name.as_str(), a.frame_count));
            if let Some(i) = list(ui, "Materials and eyes".into(), &filter, anims, active(self.active_fmaa, false)) {
                self.active_fmaa = Some((false, i));
                picked = Some(InspectorTarget::MaterialAnim(i));
            }
            let anims = bfres.bone_vis_anims.iter().map(|a| (a.name.as_str(), a.frame_count));
            if let Some(i) = list(ui, "Bone visibility".into(), &filter, anims, active(self.active_fbvs, false)) {
                self.active_fbvs = Some((false, i));
                picked = Some(InspectorTarget::BoneVisAnim(i));
            }
        }
        if let Some(target) = picked {
            self.selected_target = target;
            self.anim_frame = 0.0;
            self.anim_playing = true;
            self.right_panel_open = true;
        }
    }

    fn show_empty_open_hint(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.vertical_centered(|ui| {
            theme::note(ui, "Drop a model or animation file here, or open one.");
            ui.add_space(8.0);
            if theme::go_button(ui, true, "Open", 16.0).clicked() {
                self.pick_and_open();
            }
        });
        if !self.recent_files.is_empty() {
            ui.add_space(12.0);
            theme::section_heading(ui, "Recent files");
            let mut open = None;
            for path in self.recent_files.iter().take(8) {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                let row = Row { name: &name, ..Row::default() };
                if row.show(ui).on_hover_text(path.display().to_string()).clicked() {
                    open = Some(path.clone());
                }
            }
            if let Some(path) = open {
                self.open_any_file(&path);
            }
        }
    }

    /// The name of what the properties panel shows, and what it is.
    fn target_title(&self) -> (String, &'static str) {
        let bfres = self.model_pkg.as_ref().map(|p| &p.bfres);
        let model = bfres.and_then(|b| b.models.get(self.target_model));
        let skeletal = match self.active_ska {
            Some((false, _)) => bfres,
            _ => self.anim_pkg.as_ref().map(|p| &p.bfres),
        };
        let (name, kind) = match self.selected_target {
            InspectorTarget::None => (None, ""),
            InspectorTarget::Shape(i) => (model.and_then(|m| m.shapes.get(i)).map(|s| &s.name), "Shape"),
            InspectorTarget::Material(i) => (model.and_then(|m| m.materials.get(i)).map(|m| &m.name), "Material"),
            InspectorTarget::Bone(i) => (model.and_then(|m| m.skeleton.bones.get(i)).map(|b| &b.name), "Bone"),
            InspectorTarget::Texture(i) => {
                (bfres.and_then(|b| b.bntx.as_ref()).and_then(|b| b.textures.get(i)).map(|t| &t.name), "Texture")
            }
            InspectorTarget::SkeletalAnim(i) => {
                (skeletal.and_then(|b| b.skeletal_anims.get(i)).map(|a| &a.name), "Skeleton animation")
            }
            InspectorTarget::MaterialAnim(i) => {
                (bfres.and_then(|b| b.material_anims.get(i)).map(|a| &a.name), "Material animation")
            }
            InspectorTarget::BoneVisAnim(i) => {
                (bfres.and_then(|b| b.bone_vis_anims.get(i)).map(|a| &a.name), "Bone visibility")
            }
            InspectorTarget::BfshaModel(i) => {
                let bfsha = self.model_pkg.as_ref().and_then(|p| p.bfsha.as_ref());
                (bfsha.and_then(|b| b.shader_models.get(i)).map(|s| &s.name), "Shader")
            }
        };
        name.map_or(("Properties".into(), ""), |name| (name.clone(), kind))
    }

    fn show_properties(&mut self, ui: &mut egui::Ui) {
        let (title, kind) = self.target_title();
        if theme::panel_title(ui, &title, kind, Some(">")) {
            self.right_panel_open = false;
        }
        let mut act = InspectorActions::default();
        let target = self.selected_target.clone();
        egui::ScrollArea::vertical().id_salt("properties").auto_shrink(false).show(ui, |ui| match target {
            InspectorTarget::None => {
                ui.vertical_centered(|ui| theme::note(ui, "Pick something on the left to see and change it."));
            }
            InspectorTarget::Shape(si) => {
                if let Some(ref mut pkg) = self.model_pkg {
                    inspector::show_shape_inspector(ui, pkg, self.target_model, si, &mut act);
                }
            }
            InspectorTarget::Material(mi) => {
                if let Some(ref mut pkg) = self.model_pkg {
                    inspector::show_material_inspector(
                        ui,
                        pkg,
                        self.target_model,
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
                    // That works on the model that is shown, not on the head on it.
                    let can_fix_skeleton = self.target_model == self.selected_model_idx;
                    inspector::show_bone_inspector(ui, pkg, self.target_model, bi, can_fix_skeleton, &mut act);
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
        let avail = ui.available_size();
        self.renderer.clear_color = tokens::viewport().to_array().map(|c| f64::from(c) / 255.0)[..3].try_into().unwrap();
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
                    if std::mem::take(&mut self.frame_model) {
                        self.camera.frame_bounds(min, max);
                    }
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

            let looks = self.model_pkg.as_ref().map_or_else(Vec::new, |pkg| {
                let model = pkg.bfres.models.get(self.selected_model_idx).map_or("", |m| m.name.as_str());
                forms::hero(&pkg.bfres).map_or_else(Vec::new, |_| forms::looks(&pkg.bfres, model, self.form))
            });
            let looks: Vec<_> = looks.iter().map(|(anim, frame)| (anim, *frame)).collect();
            let ropts = RenderOptions {
                looks: &looks,
                shading: self.shading,
                show_grid: self.show_grid,
                show_skeleton: self.show_skeleton,
                show_bone_axes: self.show_bone_axes,
                pixels_per_point: ppp,
                show_wireframe: self.show_wireframe,
                attach_head: self.attach_head,
                selected_model: self.selected_model_idx,
                selected_shape: sel_shape,
                selected_in: self.target_model,
                hidden_shapes: &self.hidden_shapes,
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
        self.viewport_rect = rect;
        const ROUND: f32 = 24.0;
        let painter = ui.painter().with_clip_rect(ui.clip_rect().expand(8.0));
        painter.rect_filled(rect.translate(Vec2::Y * 4.0), ROUND, Color32::from_black_alpha(75));
        if let Some(id) = self.viewport_tex_id {
            let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
            painter.add(egui::epaint::RectShape::filled(rect, ROUND, Color32::WHITE).with_texture(id, uv));
        }
        painter.rect_stroke(rect, ROUND, Stroke::new(3.5, tokens::line()), StrokeKind::Inside);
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
        // A click beside the model lets go of what is selected. Dragging moves the camera instead.
        if resp.clicked()
            && self.selected_target != InspectorTarget::None
            && let (Some(at), Some(rs)) = (resp.interact_pointer_pos(), frame.wgpu_render_state())
        {
            let at = (at - rect.min) * ppp;
            if !self.renderer.is_model_at(&rs.device, &rs.queue, at.x.max(0.0) as u32, at.y.max(0.0) as u32) {
                self.selected_target = InspectorTarget::None;
            }
        }
        view_gizmo::show(ui, rect, &mut self.camera, &mut self.camera_turn);

        // The gizmo keeps the right corner.
        let tools = Rect::from_min_max(rect.min + Vec2::new(16.0, 14.0), rect.max - Vec2::new(110.0, 14.0));
        ui.scope_builder(UiBuilder::new().max_rect(tools), |ui| self.show_viewport_tools(ui));
        self.show_forms(ui, rect);
    }

    /// Buttons to see the character in its other colors.
    fn show_forms(&mut self, ui: &mut egui::Ui, viewport: Rect) {
        let Some(bfres) = self.model_pkg.as_ref().map(|p| &p.bfres) else { return };
        let Some(hero) = forms::hero(bfres) else { return };
        let Some(model) = bfres.models.get(self.selected_model_idx) else { return };
        let has_flowers = forms::has_flowers(&model.name);
        let has_super_acorn = forms::has_super_acorn(bfres, &model.name);
        let pictures = &self.icon_set.forms;
        let form = &mut self.form;
        const SPACE: f32 = 7.0;
        const GROUPS: f32 = 18.0;
        const BUTTON: f32 = 46.0;
        let heroes = if hero == Hero::Toads { 2.0 } else { 1.0 };
        let items = if has_super_acorn { 1.0 } else { 2.0 };
        let width = (heroes + items) * BUTTON + (heroes + items - 2.0) * SPACE + GROUPS;
        let row = Rect::from_center_size(
            Pos2::new(viewport.center().x, viewport.bottom() - 18.0 - 0.5 * BUTTON),
            Vec2::new(width, BUTTON),
        );
        ui.scope_builder(UiBuilder::new().max_rect(row).layout(Layout::left_to_right(Align::Center)), |ui| {
            ui.spacing_mut().item_spacing.x = SPACE;
            if hero == Hero::Toads {
                for (yellow, picture, name) in
                    [(false, &pictures.blue_toad, "Blue Toad"), (true, &pictures.yellow_toad, "Yellow Toad")]
                {
                    let response = theme::picture_button(ui, form.yellow == yellow, true, picture, name);
                    if response.on_hover_text(format!("Show the {name} colors")).clicked() {
                        form.yellow = yellow;
                    }
                }
            } else {
                let (picture, name) = match hero {
                    Hero::Mario => (&pictures.mario, "Mario"),
                    Hero::Luigi => (&pictures.luigi, "Luigi"),
                    _ => (&pictures.toadette, "Toadette"),
                };
                let base = if has_super_acorn { !form.super_acorn } else { form.flower.is_none() || !has_flowers };
                if theme::picture_button(ui, base, true, picture, name).on_hover_text("Show the usual colors").clicked() {
                    form.flower = None;
                    form.super_acorn = false;
                }
            }
            ui.add_space(GROUPS - SPACE);
            if has_super_acorn {
                let response = theme::picture_button(ui, form.super_acorn, true, &pictures.super_acorn, "Super Acorn")
                    .on_hover_text("Show the Super Acorn colors. Click again for the usual ones");
                if response.clicked() {
                    form.super_acorn = !form.super_acorn;
                }
                return;
            }
            for (flower, picture, name) in
                [(Flower::Fire, &pictures.fire, "Fire Flower"), (Flower::Ice, &pictures.ice, "Ice Flower")]
            {
                let on = has_flowers && form.flower == Some(flower);
                let response = theme::picture_button(ui, on, has_flowers, picture, name)
                    .on_hover_text(format!("Show the {name} colors. Click again for the usual ones"))
                    .on_disabled_hover_text("This suit has no fire or ice colors");
                if response.clicked() {
                    form.flower = if on { None } else { Some(flower) };
                }
            }
        });
    }

    fn show_viewport_tools(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(7.0, 8.0);
            theme::toggle(ui, &mut self.show_grid, "Grid");
            theme::toggle(ui, &mut self.show_skeleton, "Skeleton");
            let has_head = self
                .model_pkg
                .as_ref()
                .is_some_and(|p| joobitz_render::find_paired_head_model(&p.bfres, self.selected_model_idx).is_some());
            if has_head {
                let response = theme::toggle(ui, &mut self.attach_head, "Head");
                if response.on_hover_text("Show the head that goes with this body").changed() {
                    self.head_toggled();
                }
            }
            if theme::button(ui, "Frame").on_hover_text("Fit the model in the view (F)").clicked() {
                self.frame_model();
            }
            if theme::button(ui, "Reset Pose").on_hover_text("Stop all animations").clicked() {
                self.active_ska = None;
                self.active_fmaa = None;
                self.active_fbvs = None;
                self.anim_playing = false;
                self.anim_frame = 0.0;
            }
            theme::outline_widgets(ui);
            egui::ComboBox::from_id_salt("viewport_shading_combo").selected_text(self.shading.label()).show_ui(
                ui,
                |ui| {
                    for &mode in ShadingMode::ALL {
                        ui.selectable_value(&mut self.shading, mode, mode.label());
                    }
                },
            );
            let mut fov = self.camera.fov_y_rad.to_degrees();
            // Sliders don't move to the next row by themselves.
            if ui.available_size_before_wrap().x < 210.0 {
                ui.end_row();
            }
            let slider = egui::Slider::new(&mut fov, FOV_RANGE).prefix("FOV ").suffix("°").fixed_decimals(0);
            let response = ui.add(slider).on_hover_text("Field of view. Double-click for the usual one");
            if response.double_clicked() {
                fov = DEFAULT_FOV;
            }
            if fov != self.camera.fov_y_rad.to_degrees() {
                self.camera.fov_y_rad = fov.to_radians();
            }
            let done = response.drag_stopped() || response.lost_focus() || response.double_clicked();
            if done {
                save_config("fov.json", &fov);
            }
        });
    }

    /// Name, whether it loops, and where the playing animation is. With several, the skeleton's.
    fn playing_anim(&self) -> Option<(&str, bool, (u8, bool, usize))> {
        let bfres = |attached| {
            let package = if attached { &self.anim_pkg } else { &self.model_pkg };
            package.as_ref().map(|p: &NsmbuPackage| &p.bfres)
        };
        if let Some((attached, i)) = self.active_ska
            && let Some(anim) = bfres(attached).and_then(|b| b.skeletal_anims.get(i))
        {
            return Some((&anim.name, anim.looping, (0, attached, i)));
        }
        if let Some((attached, i)) = self.active_fmaa
            && let Some(anim) = bfres(attached).and_then(|b| b.material_anims.get(i))
        {
            return Some((&anim.name, anim.looping, (1, attached, i)));
        }
        let (attached, i) = self.active_fbvs?;
        let anim = bfres(attached)?.bone_vis_anims.get(i)?;
        Some((&anim.name, anim.looping, (2, attached, i)))
    }

    fn set_looping(&mut self, (kind, attached, i): (u8, bool, usize), looping: bool) {
        let (package, dirty) = if attached {
            (&mut self.anim_pkg, &mut self.anim_dirty)
        } else {
            (&mut self.model_pkg, &mut self.model_dirty)
        };
        let Some(bfres) = package.as_mut().map(|p| &mut p.bfres) else { return };
        let flag = match kind {
            0 => bfres.skeletal_anims.get_mut(i).map(|a| &mut a.looping),
            1 => bfres.material_anims.get_mut(i).map(|a| &mut a.looping),
            _ => bfres.bone_vis_anims.get_mut(i).map(|a| &mut a.looping),
        };
        if let Some(flag) = flag {
            *flag = looping;
            *dirty = true;
        }
    }

    fn toggle_play(&mut self) {
        let Some((_, looping, _)) = self.playing_anim() else { return };
        self.anim_playing = !self.anim_playing;
        if self.anim_playing && !looping && self.anim_frame >= self.current_max_frame() {
            self.anim_frame = 0.0;
        }
    }

    fn show_timeline(&mut self, ui: &mut egui::Ui) {
        let last = self.current_max_frame();
        let anim = self.playing_anim().map(|(name, looping, of)| (name.to_owned(), looping, of));
        if let Some((_, _, of @ (kind, attached, i))) = anim {
            let package = if attached { &self.anim_pkg } else { &self.model_pkg };
            let bfres = &package.as_ref().unwrap().bfres;
            match kind {
                0 => self.coins.update(of, bfres.skeletal_anims[i].bones.iter().flat_map(|b| &b.curves)),
                1 => self.coins.update(
                    of,
                    bfres.material_anims[i].entries.iter().flat_map(|e| {
                        let patterns = e.tex_patterns.iter().filter_map(|t| t.curve.as_ref());
                        patterns.chain(e.param_tracks.iter().flat_map(|t| &t.curves)).chain(&e.visibility_curve)
                    }),
                ),
                _ => self.coins.update(of, bfres.bone_vis_anims[i].curves.iter()),
            }
        } else {
            self.coins.clear();
        }

        let content = ui.max_rect();
        ui.scope_builder(UiBuilder::new().max_rect(content).layout(Layout::left_to_right(Align::Center)), |ui| {
            ui.add_space(4.0);
            let (rect, response) = ui.allocate_exact_size(Vec2::splat(60.0), Sense::click());
            let hint = if self.anim_playing { "Pause" } else { "Play" };
            response.widget_info(|| WidgetInfo::labeled(Role::Button, anim.is_some(), hint));
            let (fill, color) =
                if anim.is_some() { (tokens::go(), Color32::WHITE) } else { (tokens::well(), tokens::muted()) };
            let mut center = rect.center();
            let painter = ui.painter();
            if response.is_pointer_button_down_on() {
                center.y += 2.0;
            } else {
                painter.circle_filled(center + Vec2::Y * 3.0, 28.0, Color32::from_black_alpha(80));
            }
            let outline = if response.has_focus() { tokens::COIN } else { tokens::line() };
            painter.circle(center, 26.5, fill, Stroke::new(3.0, outline));
            icons::paint_play(painter, center, 27.0, color, self.anim_playing);
            if response.on_hover_text(format!("{hint} (Space)")).clicked() {
                self.toggle_play();
            }

            let size = Vec2::new(158.0, 50.0);
            ui.allocate_ui_with_layout(size, Layout::top_down(Align::Min), |ui| {
                ui.set_min_width(size.x);
                ui.spacing_mut().item_spacing.y = 0.0;
                let Some((name, ..)) = &anim else {
                    ui.add_space(12.0);
                    ui.label(RichText::new("No animation").font(theme::bold(16.0)).color(tokens::muted()));
                    return;
                };
                ui.add(egui::Label::new(RichText::new(name).font(theme::bold(16.0))).truncate());
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    ui.spacing_mut().interact_size = Vec2::new(40.0, 22.0);
                    ui.spacing_mut().button_padding = Vec2::new(5.0, 0.0);
                    ui.label(RichText::new("Frame").size(13.5).color(tokens::muted()));
                    ui.add(egui::DragValue::new(&mut self.anim_frame).range(0.0..=last).speed(0.25).custom_formatter(
                        |frame, _| format!("{}", (frame * 10.0).round() / 10.0),
                    ));
                    ui.label(RichText::new(format!("of {last:.0}")).size(13.5).color(tokens::muted()));
                });
            });

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(6.0);
                ui.allocate_ui_with_layout(Vec2::new(72.0, 66.0), Layout::top_down(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;
                    let mut looping = anim.as_ref().is_some_and(|a| a.1);
                    ui.add_enabled_ui(anim.is_some(), |ui| {
                        let hint = "Whether it starts over at the end, in the game too";
                        if theme::toggle(ui, &mut looping, "Loop").on_hover_text(hint).changed()
                            && let Some((_, _, of)) = anim
                        {
                            self.set_looping(of, looping);
                        }
                    });
                    ui.add(egui::DragValue::new(&mut self.anim_fps).range(1.0..=120.0).max_decimals(1).suffix(" fps"))
                        .on_hover_text("Speed of this preview. The game plays at 60.");
                });
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let looping = anim.as_ref().is_some_and(|a| a.1);
                    let coins = anim.is_some().then_some(&self.coins);
                    if course::show(ui, &mut self.anim_frame, last, looping, coins, &self.icon_set).changed() {
                        self.anim_playing = false;
                    }
                });
            });
        });
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let pressed = |shortcut: &KeyboardShortcut| ctx.input_mut(|i| i.consume_shortcut(shortcut));
        // The longer shortcut first, as Ctrl+S also matches Ctrl+Shift+S.
        if pressed(&SAVE_AS) {
            self.save(true);
        } else if pressed(&SAVE) {
            self.save(false);
        } else if pressed(&OPEN) {
            self.pick_and_open();
        } else if pressed(&RELOAD) {
            self.request(Action::Reload);
        } else if pressed(&CLOSE_ALL) {
            self.request(Action::CloseAll);
        } else if pressed(&SETTINGS) {
            self.show_settings = !self.show_settings;
        }
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let pressed = |key| ctx.input_mut(|i| i.consume_key(Modifiers::NONE, key));
        if pressed(Key::Q) {
            self.step_tab(-1);
        }
        if pressed(Key::E) {
            self.step_tab(1);
        }
        if self.tab == WorkspaceTab::Sound {
            return;
        }
        if pressed(Key::Space) {
            self.toggle_play();
        }
        if self.playing_anim().is_some() {
            for (key, by) in [(Key::ArrowLeft, -1.0), (Key::ArrowRight, 1.0)] {
                if pressed(key) {
                    self.anim_playing = false;
                    self.anim_frame = (self.anim_frame.round() + by).clamp(0.0, self.current_max_frame());
                }
            }
        }
        if pressed(Key::F) {
            self.frame_model();
        }
        for (index, key) in VIEW_KEYS {
            if pressed(key) {
                self.camera_turn = Some(Turn::to_view(ctx, &self.camera, index));
            }
        }
    }

    fn show_skeleton_fixer_modal(&mut self, ctx: &egui::Context) {
        if !self.show_skeleton_fixer {
            return;
        }
        let mut open = self.show_skeleton_fixer;
        egui::Window::new("Fix Skeleton Axes")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                ui.label("Turns this model's bones the way they are in one of the game's own models. Its proportions stay as they are.");
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let lbl = self
                        .ref_skel_path
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "Pick a file from the game...".into());
                    ui.label("Match the skeleton of");
                    if theme::button(ui, lbl).clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("NSMBU DX Model", &["szs", "bfres"])
                            .pick_file()
                        {
                            self.ref_skel_path = Some(p);
                        }
                    }
                });
                ui.checkbox(&mut self.skel_fix_opts.convert_z_up_to_y_up, "The model has Z pointing up, as in Blender");
                ui.checkbox(&mut self.skel_fix_opts.insert_top_root, "Add the top bone when it is missing");
                ui.checkbox(&mut self.skel_fix_opts.straighten_legs, "Straighten bent legs");
                ui.horizontal(|ui| {
                    ui.label("Raise by");
                    ui.add(egui::DragValue::new(&mut self.skel_fix_opts.lift_y).speed(0.1));
                    ui.label("Nudge rotation (degrees)");
                    ui.add(egui::DragValue::new(&mut self.skel_fix_opts.gimbal_nudge_deg).range(0.0..=15.0).speed(0.1));
                });
                let mut use_pelvis = self.skel_fix_opts.pelvis_height.is_some();
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut use_pelvis, "Set the height of the hips").changed() {
                        self.skel_fix_opts.pelvis_height = if use_pelvis { Some(6.64) } else { None };
                    }
                    if let Some(ref mut py) = self.skel_fix_opts.pelvis_height {
                        ui.add(egui::DragValue::new(py).speed(0.05));
                    }
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let can_run = self.ref_skel_path.is_some() && self.model_pkg.is_some();
                    if theme::go_button(ui, can_run, "Fix Skeleton", 15.0).clicked() {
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
                    if theme::button(ui, "Close").clicked() {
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
                    if self.playing_anim().is_none_or(|a| a.1) {
                        self.anim_frame = self.anim_frame.rem_euclid(max_f);
                    } else {
                        self.anim_frame = max_f;
                        self.anim_playing = false;
                    }
                }
            }
            self.last_frame_time = Some(now);
            ctx.request_repaint();
        } else {
            self.last_frame_time = None;
        }

        self.sound_studio.poll(&ctx, &mut self.audio_player);
        let starting = !self.show_settings;
        if self.updater.poll() && starting {
            self.offer_update();
        }

        if ctx.input(|i| i.viewport().close_requested()) && !self.exiting {
            let unsaved = DOCUMENTS.iter().any(|&d| self.is_dirty(d));
            if unsaved {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.request(Action::Exit);
            }
        }
        if self.pending.is_none() && !self.update_popup {
            self.handle_shortcuts(&ctx);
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

        self.receive_game_art();
        theme::paint_frame(ui.painter(), ui.max_rect(), &self.icon_set.pattern);
        let gap = theme::GAP;
        let bare = egui::Frame::NONE;
        let fixed = |panel: Panel, size: f32| panel.resizable(false).show_separator_line(false).exact_size(size);
        fixed(Panel::top("header").frame(bare), 64.0).show(ui, |ui| self.show_header(ui));
        fixed(Panel::bottom("status_bar").frame(bare), 27.0).show(ui, |ui| {
            let left = ui.max_rect().left_center() + Vec2::new(f32::from(gap) + 6.0, 0.0);
            ui.scope_builder(UiBuilder::new().max_rect(ui.max_rect().shrink2(Vec2::new(left.x, 0.0))), |ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let news = match &self.updater.state {
                        State::Available(new) => format!("Update to Joobitz {}", new.version()),
                        State::Installing(_) => "Updating...".into(),
                        State::Installed(_) => "Restart to finish updating".into(),
                        _ => String::new(),
                    };
                    if !news.is_empty() {
                        let text = RichText::new(news).font(theme::bold(13.5)).color(Color32::WHITE).underline();
                        if ui.add(egui::Label::new(text).sense(Sense::click())).clicked() {
                            self.show_settings = true;
                        }
                        ui.add_space(12.0);
                    }
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let text = RichText::new(&self.status).size(13.5).color(Color32::WHITE);
                    ui.add(egui::Label::new(text).truncate());
                    });
                });
            });
        });

        if self.tab == WorkspaceTab::Sound {
            self.sound_studio.show(ui, &mut self.audio_player);
        } else {
            let tile = theme::tile();
            let margin = |left, right, top, bottom| Margin { left, right, top, bottom };
            let timeline = tile.outer_margin(margin(gap, gap, 0, 4)).inner_margin(Margin::symmetric(9, 4));
            Panel::bottom("timeline")
                .resizable(false)
                .show_separator_line(false)
                .exact_size(course::HEIGHT + 18.0)
                .frame(timeline)
                .show(ui, |ui| self.show_timeline(ui));

            if self.left_panel_open {
                Panel::left("contents")
                    .default_size(290.0)
                    .size_range(230.0..=460.0)
                    .show_separator_line(false)
                    .frame(tile.outer_margin(margin(gap, 0, 0, gap)))
                    .show(ui, |ui| {
                        theme::panel_rivets(ui);
                        self.show_contents(ui);
                    });
            } else if folded_panel(ui, Panel::left("contents_folded"), false) {
                self.left_panel_open = true;
            }
            if self.right_panel_open {
                Panel::right("properties")
                    .default_size(350.0)
                    .size_range(290.0..=560.0)
                    .show_separator_line(false)
                    .frame(tile.outer_margin(margin(0, gap, 0, gap)))
                    .show(ui, |ui| {
                        theme::panel_rivets(ui);
                        self.show_properties(ui);
                    });
            } else if folded_panel(ui, Panel::right("properties_folded"), true) {
                self.right_panel_open = true;
            }
            egui::CentralPanel::default()
                .frame(bare.outer_margin(margin(gap, gap, 0, gap)))
                .show(ui, |ui| self.show_viewport(ui, frame));
        }

        self.show_settings_window();
        self.show_skeleton_fixer_modal(&ctx);
        self.show_update_popup();
        self.show_unsaved_prompt();
    }
}

/// Views with a number key, as on Blender's numpad. Pressing it again looks from the other side.
const VIEW_KEYS: [(usize, Key); 3] = [(4, Key::Num1), (0, Key::Num3), (2, Key::Num7)];

/// A small window in the colors of `world`, to pick it by.
fn world_card(ui: &mut egui::Ui, world: World, dark: bool, selected: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(98.0, 90.0), Sense::click());
    response.widget_info(|| WidgetInfo::selected(Role::RadioButton, true, selected, world.name()));
    let card = Rect::from_min_size(rect.min, Vec2::new(98.0, 62.0));
    let line = Stroke::new(3.0, tokens::line());
    let painter = ui.painter();
    painter.rect(card, 11.0, world.frame(dark), line, StrokeKind::Inside);
    let tile = Rect::from_min_max(card.min + Vec2::new(11.0, 11.0), card.max - Vec2::new(11.0, 11.0));
    painter.rect(tile, 6.0, tokens::tile(), Stroke::new(2.0, tokens::line()), StrokeKind::Inside);
    let [top, body] = world.ground(dark);
    let ground = Rect::from_min_max(Pos2::new(tile.left() + 2.0, tile.bottom() - 13.0), tile.max - Vec2::splat(2.0));
    painter.rect_filled(ground, 3.0, body);
    painter.rect_filled(Rect::from_min_size(ground.min, Vec2::new(ground.width(), 4.0)), 2.0, top);
    for x in [-20.0, 0.0, 20.0] {
        painter.circle_filled(Pos2::new(tile.center().x + x, ground.top() - 9.0), 4.0, tokens::COIN);
    }
    if selected || response.hovered() || response.has_focus() {
        let color = if selected { tokens::COIN } else { tokens::muted() };
        painter.rect_stroke(card.expand(4.0), 14.0, Stroke::new(3.0, color), StrokeKind::Inside);
    }
    let text = Pos2::new(rect.center().x, card.bottom() + 17.0);
    let font = if selected { theme::bold(14.5) } else { egui::FontId::proportional(14.5) };
    painter.text(text, egui::Align2::CENTER_CENTER, world.name(), font, tokens::text());
    response
}

/// What is left of a folded panel. Returns whether it should open again.
fn folded_panel(ui: &mut egui::Ui, panel: Panel, opens_left: bool) -> bool {
    let frame = egui::Frame::NONE;
    panel
        .resizable(false)
        .show_separator_line(false)
        .exact_size(34.0)
        .frame(frame)
        .show(ui, |ui| {
            let at = ui.max_rect().center_top() + Vec2::new(if opens_left { -6.0 } else { 6.0 }, 24.0);
            let rect = Rect::from_center_size(at, Vec2::new(26.0, 46.0));
            let response = ui.interact(rect, ui.scope_id().with("unfold"), Sense::click());
            response.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Open this panel"));
            let fill = if response.hovered() { tokens::hover() } else { tokens::tile() };
            ui.painter().rect(rect, 9.0, fill, Stroke::new(3.0, tokens::line()), StrokeKind::Inside);
            theme::chevron(ui.painter(), rect.center(), opens_left, tokens::text());
            response.on_hover_text("Open this panel").clicked()
        })
        .inner
}

fn is_animation_file(package: &NsmbuPackage) -> bool {
    let bfres = &package.bfres;
    bfres.models.is_empty()
        && !(bfres.skeletal_anims.is_empty()
            && bfres.material_anims.is_empty()
            && bfres.bone_vis_anims.is_empty())
}

/// A menu entry with its shortcut at the right edge. Closes the menu when clicked.
fn menu_item(ui: &mut egui::Ui, text: &str, shortcut: Option<&KeyboardShortcut>, enabled: bool) -> bool {
    let mut button = egui::Button::new(text);
    if let Some(shortcut) = shortcut {
        button = button.shortcut_text(ui.ctx().format_shortcut(shortcut).replace("Comma", ","));
    }
    let clicked = ui.add_enabled(enabled, button).clicked();
    if clicked {
        ui.close();
    }
    clicked
}

/// Where a file the program keeps for itself goes. Tests don't touch the user's.
fn config_path(name: &str) -> Option<PathBuf> {
    if cfg!(test) {
        return None;
    }
    if let Ok(appdata) = std::env::var("APPDATA") {
        return Some(PathBuf::from(appdata).join("Joobitz").join(name));
    }
    if let Ok(home) = std::env::var("HOME") {
        return Some(PathBuf::from(home).join(".config").join("joobitz").join(name));
    }
    None
}

/// Above what belongs to the head, in the lists of a body.
fn head_heading(ui: &mut egui::Ui, name: &str) {
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.add_space(10.0);
        ui.label(RichText::new(format!("Head: {name}")).size(13.0).color(tokens::muted()));
    });
}

/// Remembers the file the user chose for the game's icons.
const LAYOUT_PACK: &str = "layout_pack.json";

fn load_config<T: serde::de::DeserializeOwned>(name: &str) -> Option<T> {
    serde_json::from_str(&std::fs::read_to_string(config_path(name)?).ok()?).ok()
}

const FOV_RANGE: std::ops::RangeInclusive<f32> = 10.0..=100.0;

fn load_fov() -> f32 {
    load_config("fov.json").unwrap_or(DEFAULT_FOV).clamp(*FOV_RANGE.start(), *FOV_RANGE.end())
}

/// WarioMdl.Nin_NX_NVN.szs -> WarioAnm.Nin_NX_NVN.szs in the same folder, if it is there.
fn matching_anim(model: &Path) -> Option<PathBuf> {
    let name = model.file_name()?.to_str()?;
    let at = name.rfind("Mdl")?;
    let path = model.with_file_name(format!("{}Anm{}", &name[..at], &name[at + 3..]));
    path.is_file().then_some(path)
}

fn load_look() -> Look {
    load_config("settings.json").unwrap_or_default()
}

fn save_look(look: Look) {
    save_config("settings.json", &look);
}

fn save_config(name: &str, value: &impl serde::Serialize) {
    let Some(path) = config_path(name) else { return };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(value) {
        let _ = std::fs::write(path, json);
    }
}

fn load_recent_files() -> Vec<PathBuf> {
    let Some(p) = config_path("recent.json") else { return Vec::new() };
    let Ok(raw) = std::fs::read_to_string(p) else { return Vec::new() };
    serde_json::from_str::<Vec<PathBuf>>(&raw)
        .unwrap_or_default()
        .into_iter()
        .filter(|path| path.exists())
        .collect()
}

fn save_recent_files(files: &[PathBuf]) {
    save_config("recent.json", &files);
}
