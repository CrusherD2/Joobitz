//! Native NSMBU Deluxe `Sound.bfsar` Studio Panel.
//!
//! Eliminates every frustration from the web-based sound tool:
//! - Instant click-to-play & `Space` playback (no "Render and play" wait, no blank trailing silence!)
//! - Full keyboard shortcuts: `Ctrl+S` Save, `Ctrl+Shift+S` Save As, `Ctrl+R` Replace WAV, `Ctrl+E` Export WAV, `Space` Play/Stop
//! - Character quick-filter chips (Mario, Luigi, Peach, Toad, Toadette, Wario, Waluigi, Yoshi, BGM, Voices)
//! - Multi-select checkboxes + Bulk Export Filtered/Selected WAVs + Bulk Replace from Folder!
//! - Crisp waveform preview with live playhead & shared-wave usage warning!

use crate::audio_player::AudioPlayer;
use crate::theme::{self, tokens};
use egui::{Pos2, RichText, Sense, Stroke, Vec2};
use joobitz_formats::audio::bfsar::{BfsarArchive, SoundKind};
use joobitz_formats::audio::bfwav::BfwavFile;
use std::collections::HashSet;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoundBrowseMode {
    Sounds,
    WaveArchives,
}

pub struct SoundStudioState {
    pub archive: Option<BfsarArchive>,
    pub browse_mode: SoundBrowseMode,
    pub search: String,
    pub kind_filter: Option<SoundKind>,
    pub selected_sound: Option<usize>,
    pub selected_war_idx: Option<usize>,
    pub selected_wave_in_war: usize,
    pub checked_sounds: HashSet<usize>,
    pub current_wave: Option<BfwavFile>,
    pub current_wave_key: Option<(u32, usize)>,
    pub waveform_peaks: Vec<(f32, f32)>,
    pub loop_playback: bool,
    pub volume: f32,
    pub auto_play_on_select: bool,
    pub status_msg: String,
}

impl Default for SoundStudioState {
    fn default() -> Self {
        Self {
            archive: None,
            browse_mode: SoundBrowseMode::Sounds,
            search: String::new(),
            kind_filter: None,
            selected_sound: None,
            selected_war_idx: None,
            selected_wave_in_war: 0,
            checked_sounds: HashSet::new(),
            current_wave: None,
            current_wave_key: None,
            waveform_peaks: Vec::new(),
            loop_playback: false,
            volume: 0.85,
            auto_play_on_select: true,
            status_msg: "Open romfs/Sound/Sound.bfsar to browse, play, export, and replace sounds.".into(),
        }
    }
}

impl SoundStudioState {
    pub fn open_file(&mut self, path: &Path) {
        match BfsarArchive::open(path) {
            Ok(arch) => {
                self.status_msg = format!(
                    "Loaded {} ({} sounds, {} wave archives)",
                    path.file_name().unwrap_or_default().to_string_lossy(),
                    arch.sounds.len(),
                    arch.wave_archives.len()
                );
                self.archive = Some(arch);
                self.selected_sound = None;
                self.selected_war_idx = None;
                self.checked_sounds.clear();
                self.current_wave = None;
                self.current_wave_key = None;
                self.waveform_peaks.clear();
            }
            Err(e) => {
                self.status_msg = format!("Failed to open BFSAR: {e:#}");
            }
        }
    }

    pub fn load_wave(&mut self, war_file_id: u32, wave_idx: usize, player: &mut AudioPlayer, auto_play: bool) {
        let Some(ref mut arch) = self.archive else { return };
        match arch.decode_wave(war_file_id, wave_idx) {
            Ok(wav) => {
                self.waveform_peaks = compute_waveform_peaks(&wav, 320);
                self.current_wave_key = Some((war_file_id, wave_idx));
                if auto_play {
                    let (pcm, ch, sr) = wav.to_interleaved_f32();
                    player.set_volume(self.volume);
                    player.play_pcm(pcm, ch, sr, self.loop_playback || wav.looping);
                }
                self.current_wave = Some(wav);
            }
            Err(e) => {
                self.status_msg = format!("Could not decode WARC {war_file_id} #{wave_idx}: {e:#}");
                self.current_wave = None;
                self.waveform_peaks.clear();
            }
        }
    }

    pub fn export_current_wav(&mut self) {
        let Some(ref wav) = self.current_wave else { return };
        let default_name = self
            .selected_sound
            .and_then(|si| self.archive.as_ref().and_then(|a| a.sounds.get(si)))
            .map(|s| format!("{}.wav", s.label))
            .unwrap_or_else(|| {
                if let Some((fid, wi)) = self.current_wave_key {
                    format!("warc{fid}_w{wi:03}.wav")
                } else {
                    "sound.wav".into()
                }
            });
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("WAV Audio", &["wav"])
            .save_file()
        {
            match std::fs::write(&path, wav.to_wav_bytes()) {
                Ok(_) => self.status_msg = format!("Exported WAV -> {}", path.display()),
                Err(e) => self.status_msg = format!("Export failed: {e}"),
            }
        }
    }

    pub fn replace_current_wav(&mut self, player: &mut AudioPlayer) {
        let Some((fid, wi)) = self.current_wave_key else { return };
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("WAV or BFWAV Audio", &["wav", "bfwav"])
            .pick_file()
        {
            match std::fs::read(&path) {
                Ok(bytes) => {
                    let res = if let Some(ref mut arch) = self.archive {
                        if BfwavFile::is_bfwav(&bytes) {
                            arch.replace_wave_raw(fid, wi, bytes)
                        } else {
                            arch.replace_wave_from_wav(fid, wi, &bytes, None)
                        }
                    } else {
                        return;
                    };
                    match res {
                        Ok(_) => {
                            self.status_msg = format!(
                                "Replaced WARC {fid} #{wi} from {} (press Ctrl+S to save Sound.bfsar)",
                                path.file_name().unwrap_or_default().to_string_lossy()
                            );
                            self.load_wave(fid, wi, player, true);
                        }
                        Err(e) => self.status_msg = format!("Replace failed: {e:#}"),
                    }
                }
                Err(e) => self.status_msg = format!("Failed to read file: {e}"),
            }
        }
    }

    pub fn save_in_place(&mut self) {
        let Some(ref mut arch) = self.archive else { return };
        let dest = arch.path.clone();
        match arch.save_to(&dest) {
            Ok(_) => self.status_msg = format!("Saved BFSAR -> {}", dest.display()),
            Err(e) => self.status_msg = format!("Save failed: {e:#}"),
        }
    }

    pub fn save_as(&mut self) {
        let Some(ref mut arch) = self.archive else { return };
        if let Some(dest) = rfd::FileDialog::new()
            .set_file_name("Sound.bfsar")
            .add_filter("Switch Sound Archive", &["bfsar"])
            .save_file()
        {
            match arch.save_to(&dest) {
                Ok(_) => self.status_msg = format!("Saved BFSAR -> {}", dest.display()),
                Err(e) => self.status_msg = format!("Save failed: {e:#}"),
            }
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, player: &mut AudioPlayer) {
        // Keyboard shortcuts right inside Sound Studio!
        let ctx = ui.ctx().clone();
        if !ctx.egui_wants_keyboard_input() {
            if ctx.input(|i| i.modifiers.command && !i.modifiers.shift && i.key_pressed(egui::Key::S)) {
                self.save_in_place();
            }
            if ctx.input(|i| i.modifiers.command && i.modifiers.shift && i.key_pressed(egui::Key::S)) {
                self.save_as();
            }
            if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::E)) {
                self.export_current_wav();
            }
            if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::R)) {
                self.replace_current_wav(player);
            }
            if ctx.input(|i| i.key_pressed(egui::Key::Space)) {
                if player.is_playing() {
                    player.stop();
                } else if let Some(ref wav) = self.current_wave {
                    let (pcm, ch, sr) = wav.to_interleaved_f32();
                    player.set_volume(self.volume);
                    player.play_pcm(pcm, ch, sr, self.loop_playback || wav.looping);
                }
            }
        }

        // Top Action Bar
        ui.horizontal(|ui| {
            if ui.button("Open Sound.bfsar...").clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter("Switch Sound Archive", &["bfsar"])
                    .pick_file()
                {
                    self.open_file(&p);
                }
            }
            let dirty = self.archive.as_ref().map(|a| a.is_dirty()).unwrap_or(false);
            let save_lbl = if dirty { "Save (Ctrl+S) *" } else { "Save (Ctrl+S)" };
            if ui.add_enabled(self.archive.is_some(), egui::Button::new(save_lbl)).clicked() {
                self.save_in_place();
            }
            if ui.add_enabled(self.archive.is_some(), egui::Button::new("Save As...")).clicked() {
                self.save_as();
            }
            ui.separator();
            ui.selectable_value(&mut self.browse_mode, SoundBrowseMode::Sounds, "Sounds");
            ui.selectable_value(&mut self.browse_mode, SoundBrowseMode::WaveArchives, "Wave Archives (WARC)");
            ui.separator();
            ui.checkbox(&mut self.auto_play_on_select, "Auto-Play on Click");
            ui.checkbox(&mut self.loop_playback, "Loop");
            ui.label("Vol");
            if ui.add(egui::Slider::new(&mut self.volume, 0.0..=1.2).show_value(false)).changed() {
                player.set_volume(self.volume);
            }
        });
        ui.separator();

        if self.archive.is_none() {
            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(60.0);
                    ui.heading("Joobitz Sound Studio (BFSAR / BFWAR / BFWAV)");
                    ui.add_space(8.0);
                    ui.label(RichText::new("Native, instant playback & bulk voice replacement for NSMBU Deluxe — no browser, no blank trailing noise, full Ctrl+S / Ctrl+R / Ctrl+E / Space shortcuts.").color(tokens::MUTED));
                    ui.add_space(16.0);
                    if ui.button("Open Sound.bfsar...").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("Switch Sound Archive", &["bfsar"])
                            .pick_file()
                        {
                            self.open_file(&p);
                        }
                    }
                });
            });
            return;
        }

        // Character & Category Quick-Filter Bar!
        ui.horizontal_wrapped(|ui| {
            ui.label("Search:");
            ui.add(
                egui::TextEdit::singleline(&mut self.search)
                    .hint_text("Filter labels (e.g. SE_VOC_WA, SE_VOC_MA, BGM)...")
                    .desired_width(240.0),
            );
            if ui.small_button("Clear").clicked() {
                self.search.clear();
            }
            ui.separator();
            for (label, prefix) in [
                ("All", ""),
                ("Voices", "SE_VOC_"),
                ("Mario", "SE_VOC_MA"),
                ("Luigi", "SE_VOC_LU"),
                ("Toad", "SE_VOC_KI"),
                ("Toadette", "SE_VOC_KO"),
                ("Peach", "SE_VOC_PE"),
                ("Wario", "SE_VOC_WA"),
                ("Yoshi", "SE_VOC_YS"),
                ("BGM", "BGM_"),
            ] {
                let active = self.search.eq_ignore_ascii_case(prefix);
                if ui.selectable_label(active, label).clicked() {
                    self.search = prefix.to_string();
                }
            }
        });
        ui.separator();

        // Split view: Left List | Right Waveform + Wave Details + Bulk Actions
        let avail = ui.available_size();
        ui.horizontal(|ui| {
            // LEFT: Filterable sound or WARC list
            ui.vertical(|ui| {
                ui.set_width((avail.x * 0.36).clamp(260.0, 420.0));
                ui.set_min_height(avail.y - 28.0);

                match self.browse_mode {
                    SoundBrowseMode::Sounds => self.show_sound_list(ui, player),
                    SoundBrowseMode::WaveArchives => self.show_warc_list(ui, player),
                }
            });

            ui.separator();

            // RIGHT: Player, Waveform, Big Export/Replace Buttons, Wave list in WARC
            ui.vertical(|ui| {
                ui.set_min_height(avail.y - 28.0);
                self.show_detail_pane(ui, player);
            });
        });

        ui.separator();
        ui.label(RichText::new(&self.status_msg).small().color(tokens::MUTED));
    }

    fn show_sound_list(&mut self, ui: &mut egui::Ui, player: &mut AudioPlayer) {
        let q = self.search.to_lowercase();
        let filtered: Vec<(usize, String, SoundKind, Vec<(u32, usize)>)> = {
            let arch = self.archive.as_ref().unwrap();
            arch.sounds
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    (q.is_empty() || s.label.to_lowercase().contains(&q))
                        && self.kind_filter.map(|k| s.kind == k).unwrap_or(true)
                })
                .map(|(i, s)| (i, s.label.clone(), s.kind, s.wave_refs.clone()))
                .collect()
        };

        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("{} matching sounds", filtered.len())).small().color(tokens::MUTED));
            if ui.small_button("Check All").clicked() {
                for (i, _, _, _) in &filtered {
                    self.checked_sounds.insert(*i);
                }
            }
            if ui.small_button("Uncheck").clicked() {
                self.checked_sounds.clear();
            }
            if !self.checked_sounds.is_empty() || !filtered.is_empty() {
                if ui.small_button("Bulk Export WAVs...").clicked() {
                    let targets: Vec<(usize, String, Vec<(u32, usize)>)> = if !self.checked_sounds.is_empty() {
                        filtered
                            .iter()
                            .filter(|(i, _, _, _)| self.checked_sounds.contains(i))
                            .map(|(i, l, _, w)| (*i, l.clone(), w.clone()))
                            .collect()
                    } else {
                        filtered
                            .iter()
                            .map(|(i, l, _, w)| (*i, l.clone(), w.clone()))
                            .collect()
                    };
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        self.bulk_export_sounds(&targets, &dir);
                    }
                }
            }
        });

        let mut clicked: Option<(usize, Vec<(u32, usize)>)> = None;
        egui::ScrollArea::vertical().id_salt("bfsar_sound_list").show_rows(
            ui,
            22.0,
            filtered.len(),
            |ui, range| {
                for idx in range {
                    let (si, ref label, kind, ref wrefs) = filtered[idx];
                    ui.horizontal(|ui| {
                        let mut chk = self.checked_sounds.contains(&si);
                        if ui.checkbox(&mut chk, "").changed() {
                            if chk {
                                self.checked_sounds.insert(si);
                            } else {
                                self.checked_sounds.remove(&si);
                            }
                        }
                        let sel = self.selected_sound == Some(si);
                        let tag_col = match kind {
                            SoundKind::Sequence => tokens::ACCENT,
                            SoundKind::Wave => tokens::SUCCESS,
                            SoundKind::Stream => tokens::WARNING,
                            SoundKind::Unknown(_) => tokens::MUTED,
                        };
                        ui.label(RichText::new(kind.label()).size(10.5).color(tag_col));
                        if ui.selectable_label(sel, label).clicked() {
                            clicked = Some((si, wrefs.clone()));
                        }
                    });
                }
            },
        );

        if let Some((si, wrefs)) = clicked {
            self.selected_sound = Some(si);
            if let Some(&(fid, wi)) = wrefs.first() {
                self.load_wave(fid, wi, player, self.auto_play_on_select);
            }
        }
    }

    fn show_warc_list(&mut self, ui: &mut egui::Ui, player: &mut AudioPlayer) {
        let q = self.search.to_lowercase();
        let wars: Vec<(usize, String, u32, u32)> = {
            let arch = self.archive.as_ref().unwrap();
            arch.wave_archives
                .iter()
                .enumerate()
                .filter(|(_, w)| q.is_empty() || w.label.to_lowercase().contains(&q))
                .map(|(i, w)| (i, w.label.clone(), w.file_id, w.wave_count))
                .collect()
        };

        ui.label(RichText::new(format!("{} wave archives", wars.len())).small().color(tokens::MUTED));

        let mut pick_war: Option<(usize, u32)> = None;
        egui::ScrollArea::vertical().id_salt("bfsar_warc_list").show_rows(
            ui,
            22.0,
            wars.len(),
            |ui, range| {
                for idx in range {
                    let (wi, ref label, fid, cnt) = wars[idx];
                    let sel = self.selected_war_idx == Some(wi);
                    if ui
                        .selectable_label(sel, format!("{label}  (file {fid}, {cnt} waves)"))
                        .clicked()
                    {
                        pick_war = Some((wi, fid));
                    }
                }
            },
        );

        if let Some((wi, fid)) = pick_war {
            self.selected_war_idx = Some(wi);
            self.selected_wave_in_war = 0;
            self.load_wave(fid, 0, player, self.auto_play_on_select);
        }
    }

    fn show_detail_pane(&mut self, ui: &mut egui::Ui, player: &mut AudioPlayer) {
        // Header for active sound or WARC
        let mut sound_wrefs: Vec<(u32, usize)> = Vec::new();
        if let Some(si) = self.selected_sound {
            if let Some(s) = self.archive.as_ref().and_then(|a| a.sounds.get(si)) {
                ui.horizontal(|ui| {
                    ui.heading(&s.label);
                    theme::pill_badge(ui, s.kind.label(), tokens::ACCENT);
                    ui.label(RichText::new(format!("file {} · vol {}", s.file_id, s.volume)).color(tokens::MUTED));
                });
                sound_wrefs = s.wave_refs.clone();
            }
        } else if let Some(wi) = self.selected_war_idx {
            if let Some(w) = self.archive.as_ref().and_then(|a| a.wave_archives.get(wi)) {
                ui.horizontal(|ui| {
                    ui.heading(&w.label);
                    theme::pill_badge(ui, "BFWAR", tokens::SUCCESS);
                    ui.label(RichText::new(format!("file {}", w.file_id)).color(tokens::MUTED));
                });
            }
        }

        // Big, unmistakable transport + Export WAV + Replace WAV controls!
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let has_wav = self.current_wave.is_some();
            let play_label = if player.is_playing() { "Stop (Space)" } else { "Play (Space)" };
            if ui.add_enabled(has_wav, egui::Button::new(RichText::new(play_label).strong())).clicked() {
                if player.is_playing() {
                    player.stop();
                } else if let Some(ref wav) = self.current_wave {
                    let (pcm, ch, sr) = wav.to_interleaved_f32();
                    player.set_volume(self.volume);
                    player.play_pcm(pcm, ch, sr, self.loop_playback || wav.looping);
                }
            }
            if ui.add_enabled(has_wav, egui::Button::new(RichText::new("Export WAV (Ctrl+E)").strong())).clicked() {
                self.export_current_wav();
            }
            if ui.add_enabled(has_wav, egui::Button::new(RichText::new("Replace WAV (Ctrl+R)").strong())).clicked() {
                self.replace_current_wav(player);
            }
            if let Some((fid, _)) = self.current_wave_key {
                if ui.button("Export Entire WARC...").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        if let Some(ref mut arch) = self.archive {
                            match arch.bulk_export_war_waves(fid, &format!("warc_{fid}"), &dir) {
                                Ok(n) => self.status_msg = format!("Exported {n} WAVs -> {}", dir.display()),
                                Err(e) => self.status_msg = format!("Bulk export failed: {e:#}"),
                            }
                        }
                    }
                }
                if ui.button("Bulk Replace WARC from Folder...").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        self.bulk_replace_war_from_folder(fid, &dir);
                    }
                }
            }
        });

        // Wave metadata & shared-usage badge
        if let (Some(wav), Some((fid, wi))) = (&self.current_wave, self.current_wave_key) {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(format!(
                    "WARC file {} #{}  ·  {:.3} s  ·  {} Hz  ·  {} ch  ·  {} samples  ·  {}",
                    fid,
                    wi,
                    wav.duration_seconds(),
                    wav.sample_rate,
                    wav.channels.len(),
                    wav.sample_count,
                    if wav.looping { format!("Loops @ {}", wav.loop_start) } else { "One-shot".into() }
                ));
            });
            if let Some(users) = self.archive.as_ref().and_then(|a| a.wave_usage.get(&(fid, wi))) {
                if users.len() > 1 {
                    ui.label(
                        RichText::new(format!("Shared by {} sounds in this BFSAR", users.len()))
                            .small()
                            .color(tokens::WARNING),
                    );
                }
            }
        }

        // Waveform visualization with live playhead
        ui.add_space(8.0);
        let wf_height = 130.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width().max(200.0), wf_height), Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 6.0, tokens::BASE);
        painter.rect_stroke(rect, 6.0, Stroke::new(1.0, tokens::LINE), egui::StrokeKind::Inside);

        let mid_y = rect.center().y;
        painter.line_segment(
            [Pos2::new(rect.left(), mid_y), Pos2::new(rect.right(), mid_y)],
            Stroke::new(1.0, tokens::LINE),
        );

        if !self.waveform_peaks.is_empty() {
            let n = self.waveform_peaks.len() as f32;
            let half_h = rect.height() * 0.45;
            for (i, &(mn, mx)) in self.waveform_peaks.iter().enumerate() {
                let x = rect.left() + (i as f32 + 0.5) / n * rect.width();
                let y0 = mid_y - mx * half_h;
                let y1 = mid_y - mn * half_h;
                painter.line_segment([Pos2::new(x, y0), Pos2::new(x, y1)], Stroke::new(1.5, tokens::ACCENT));
            }
            if player.is_playing() {
                let px = rect.left() + player.progress() * rect.width();
                painter.line_segment(
                    [Pos2::new(px, rect.top()), Pos2::new(px, rect.bottom())],
                    Stroke::new(2.0, tokens::WARNING),
                );
                ui.ctx().request_repaint();
            }
        } else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Select a sound or wave archive entry to preview waveform",
                egui::FontId::proportional(13.0),
                tokens::MUTED,
            );
        }

        // Wave picker inside the active WARC so the user can step through EVERY wave cleanly!
        let active_war_fid = self
            .current_wave_key
            .map(|(fid, _)| fid)
            .or_else(|| sound_wrefs.first().map(|&(fid, _)| fid))
            .or_else(|| {
                self.selected_war_idx
                    .and_then(|wi| self.archive.as_ref().and_then(|a| a.wave_archives.get(wi)))
                    .map(|w| w.file_id)
            });

        if let Some(fid) = active_war_fid {
            let wave_count = self
                .archive
                .as_mut()
                .and_then(|a| a.get_war(fid).ok())
                .map(|w| w.waves.len())
                .unwrap_or(0);
            if wave_count > 0 {
                ui.add_space(10.0);
                theme::section_heading(ui, &format!("Waves in WARC (file {fid}) — {wave_count} waves"));
                let mut pick_w: Option<usize> = None;
                egui::ScrollArea::vertical().id_salt("warc_waves_scroll").show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for wi in 0..wave_count {
                            let active = self.current_wave_key == Some((fid, wi));
                            if ui.selectable_label(active, format!("#{wi:03}")).clicked() {
                                pick_w = Some(wi);
                            }
                        }
                    });
                });
                if let Some(wi) = pick_w {
                    self.selected_wave_in_war = wi;
                    self.load_wave(fid, wi, player, self.auto_play_on_select);
                }
            }
        }
    }

    fn bulk_export_sounds(&mut self, targets: &[(usize, String, Vec<(u32, usize)>)], out_dir: &Path) {
        let Some(ref mut arch) = self.archive else { return };
        let _ = std::fs::create_dir_all(out_dir);
        let mut count = 0usize;
        let mut exported_war_waves: HashSet<(u32, usize)> = HashSet::new();
        for (_, label, wrefs) in targets {
            for &(fid, wi) in wrefs {
                if exported_war_waves.insert((fid, wi)) {
                    if let Ok(wav) = arch.decode_wave(fid, wi) {
                        let safe: String = label
                            .chars()
                            .map(|c| if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') { '_' } else { c })
                            .collect();
                        let fname = format!("{safe}__warc{fid}_w{wi:03}.wav");
                        if std::fs::write(out_dir.join(fname), wav.to_wav_bytes()).is_ok() {
                            count += 1;
                        }
                    }
                }
            }
        }
        self.status_msg = format!("Bulk exported {count} unique WAVs -> {}", out_dir.display());
    }

    fn bulk_replace_war_from_folder(&mut self, war_file_id: u32, dir: &Path) {
        let Some(ref mut arch) = self.archive else { return };
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut replaced = 0usize;
        for entry in rd.flatten() {
            let p = entry.path();
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
            if ext != "wav" && ext != "bfwav" {
                continue;
            }
            let stem = p.file_stem().unwrap_or_default().to_string_lossy();
            // Match `_wNNN` or trailing digits for wave index
            let wave_idx = stem
                .rsplit("_w")
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .or_else(|| stem.parse::<usize>().ok());
            if let Some(wi) = wave_idx {
                if let Ok(bytes) = std::fs::read(&p) {
                    let res = if ext == "bfwav" {
                        arch.replace_wave_raw(war_file_id, wi, bytes)
                    } else {
                        arch.replace_wave_from_wav(war_file_id, wi, &bytes, None)
                    };
                    if res.is_ok() {
                        replaced += 1;
                    }
                }
            }
        }
        self.status_msg = format!(
            "Bulk replaced {replaced} wave(s) in WARC file {war_file_id} (press Ctrl+S to save)"
        );
    }
}

fn compute_waveform_peaks(wav: &BfwavFile, bins: usize) -> Vec<(f32, f32)> {
    let Some(ch) = wav.channels.first() else {
        return Vec::new();
    };
    if ch.is_empty() || bins == 0 {
        return Vec::new();
    }
    let step = (ch.len() as f32 / bins as f32).max(1.0);
    let mut out = Vec::with_capacity(bins);
    for b in 0..bins {
        let s = (b as f32 * step) as usize;
        let e = (((b + 1) as f32 * step) as usize).min(ch.len()).max(s + 1);
        let mut mn = 0.0f32;
        let mut mx = 0.0f32;
        for &v in &ch[s..e.min(ch.len())] {
            let f = v as f32 / 32768.0;
            if f < mn {
                mn = f;
            }
            if f > mx {
                mx = f;
            }
        }
        out.push((mn, mx));
    }
    out
}
