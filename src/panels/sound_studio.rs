//! Sound tab: browse, play, export and replace the sounds of `Sound.bfsar`.
//!
//! A sound is played the way the game plays it: its sequence or wave sound is rendered with the
//! waves, pitches, volumes and pans it asks for. The waves it is made of are listed below it, and
//! those are what gets replaced. Rendering, bulk exports and bulk replaces run on their own thread
//! with a clone of the archive, so the window never freezes.

use crate::audio_player::{AudioPlayer, Clip};
use crate::game_art::Terrain;
use crate::theme::{self, tokens};
use anyhow::{Context, Result, bail};
use egui::{Key, Modifiers, Pos2, RichText, Sense, Stroke, Vec2};
use joobitz_formats::audio::bfsar::{BfsarArchive, SoundKind};
use joobitz_formats::audio::bfwav::BfwavFile;
use joobitz_formats::audio::synth;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, TryRecvError, channel};

/// A wave: the index of its wave archive in the BFSAR, and its index in there.
type WaveId = (usize, usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BrowseMode {
    Sounds,
    WaveArchives,
}

/// What the lists have selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Selection {
    Sound(usize),
    WaveArchive(usize),
}

/// What the player has loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    Sound(usize),
    Wave(WaveId),
}

struct WaveInfo {
    seconds: f32,
    sample_rate: u32,
    channels: usize,
    looping: bool,
}

struct WaveRow {
    id: WaveId,
    info: Result<WaveInfo, String>,
}

struct LoadedClip {
    source: Source,
    clip: Clip,
    peaks: Vec<(f32, f32)>,
}

/// What the loader thread sends back for a selection.
struct Loaded {
    rows: Vec<WaveRow>,
    clip: Option<Result<LoadedClip, String>>,
}

/// The result of a bulk export or replace.
#[derive(Default)]
struct Report {
    summary: String,
    /// What was left out, by reason.
    problems: BTreeMap<String, Vec<String>>,
    /// The archive with its replaced waves.
    archive: Option<BfsarArchive>,
}

#[derive(Clone, Default)]
struct Progress {
    done: Arc<AtomicUsize>,
    cancel: Arc<AtomicBool>,
}

struct Job {
    title: String,
    total: usize,
    progress: Progress,
    result: Receiver<Report>,
}

pub struct SoundStudioState {
    pub archive: Option<BfsarArchive>,
    pub status_msg: String,
    mode: BrowseMode,
    search: String,
    kind_filter: Option<SoundKind>,
    /// Label prefix picked under Category, such as `SE_VOC_MA_`.
    category: Option<Category>,
    categories: Vec<Category>,
    checked: HashSet<usize>,
    check_drag: Option<CheckDrag>,

    selection: Option<Selection>,
    rows: Vec<WaveRow>,
    clip: Option<LoadedClip>,
    clip_error: Option<String>,
    loading: Option<Receiver<Loaded>>,
    play_when_loaded: bool,

    /// Found in the background after opening.
    uses: Option<Arc<Uses>>,
    uses_result: Option<Receiver<Uses>>,

    job: Option<Job>,
    report: Option<Report>,

    repeat: bool,
    pub volume: f32,
    auto_play: bool,
}

impl Default for SoundStudioState {
    fn default() -> Self {
        Self {
            archive: None,
            status_msg: String::new(),
            mode: BrowseMode::Sounds,
            search: String::new(),
            kind_filter: None,
            category: None,
            categories: Vec::new(),
            checked: HashSet::new(),
            check_drag: None,
            selection: None,
            rows: Vec::new(),
            clip: None,
            clip_error: None,
            loading: None,
            play_when_loaded: false,
            uses: None,
            uses_result: None,
            job: None,
            report: None,
            repeat: false,
            volume: 0.85,
            auto_play: true,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct Category {
    name: String,
    /// The label starts with this, or contains it when it starts with `_`.
    pattern: String,
    count: usize,
}

impl Category {
    fn matches(&self, label: &str) -> bool {
        if self.pattern.starts_with('_') {
            label.contains(&self.pattern)
        } else {
            label.starts_with(&self.pattern)
        }
    }
}

/// Names for the codes the game's labels use. Codes without a sure name are shown as they are.
const VOICE_NAMES: &[(&str, &str)] = &[
    ("MA", "Mario"),
    ("LU", "Luigi"),
    ("PCH", "Peach"),
    ("KO", "Toad"),
    ("KO2", "Toad 2"),
    ("KC", "Toadette"),
    ("TT", "Nabbit"),
    ("YS", "Yoshi"),
    ("KP", "Bowser"),
    ("JR", "Bowser Jr."),
    ("KMC", "Kamek"),
    ("ROY", "Roy"),
    ("LUD", "Ludwig"),
    ("WEN", "Wendy"),
    ("MOR", "Morton"),
    ("LEM", "Lemmy"),
    ("LAR", "Larry"),
];
const GROUP_NAMES: &[(&str, &str)] = &[
    ("VOC", "Voices"),
    ("OBJ", "Objects"),
    ("EMY", "Enemies"),
    ("BOSS", "Bosses"),
    ("PLY", "Player"),
    ("SYS", "Menus and system"),
    ("DEMO", "Cutscenes"),
    ("MG", "Minigames"),
    ("AMB", "Ambience"),
];

/// The categories found in the file's own labels, so a modded archive gets its own.
fn find_categories<'a>(labels: impl Iterator<Item = &'a str>) -> Vec<Category> {
    let mut music = 0;
    let mut groups: BTreeMap<&str, usize> = BTreeMap::new();
    let mut voices: BTreeMap<&str, usize> = BTreeMap::new();
    for label in labels {
        if label.contains("_BGM_") {
            music += 1;
        }
        let mut parts = label.split('_');
        if parts.next() != Some("SE") {
            continue;
        }
        let Some(group) = parts.next() else { continue };
        *groups.entry(group).or_default() += 1;
        if group == "VOC" && let Some(code) = parts.next() {
            *voices.entry(code).or_default() += 1;
        }
    }
    let list = |found: BTreeMap<&str, usize>, names: &[(&str, &str)], prefix: &str| {
        let mut list: Vec<Category> = found
            .into_iter()
            .filter(|&(_, count)| count >= 5)
            .map(|(code, count)| Category {
                name: match names.iter().find(|(c, _)| *c == code) {
                    Some((_, name)) => format!("{name} ({code})"),
                    None => code.to_string(),
                },
                pattern: format!("{prefix}{code}_"),
                count,
            })
            .collect();
        list.sort_by_key(|c| std::cmp::Reverse(c.count));
        list
    };
    let mut out = Vec::new();
    if music > 0 {
        out.push(Category { name: "Music (BGM)".into(), pattern: "_BGM_".into(), count: music });
    }
    out.extend(list(groups, GROUP_NAMES, "SE_"));
    for mut voice in list(voices, VOICE_NAMES, "SE_VOC_") {
        voice.name = format!("Voice: {}", voice.name);
        out.push(voice);
    }
    out
}

fn archive_name(archive: &BfsarArchive, war: usize) -> String {
    match archive.wave_archives.get(war) {
        Some(w) if !w.label.is_empty() => w.label.clone(),
        Some(w) => format!("warc_{}", w.file_id),
        None => format!("warc_index_{war}"),
    }
}

/// Which sounds play which waves.
struct Uses {
    waves: Vec<Vec<WaveId>>,
    sounds: HashMap<WaveId, Vec<usize>>,
}

impl Uses {
    fn find(archive: &mut BfsarArchive) -> Self {
        // Read once here, then shared by the threads.
        for war in 0..archive.wave_archives.len() {
            let _ = archive.get_war(archive.wave_archives[war].file_id);
        }
        let count = archive.sounds.len();
        let next = AtomicUsize::new(0);
        let mut waves = vec![Vec::new(); count];
        std::thread::scope(|scope| {
            let threads = std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(1).clamp(1, 8));
            let running: Vec<_> = (0..threads)
                .map(|_| {
                    let (mut archive, next) = (archive.clone(), &next);
                    scope.spawn(move || {
                        let mut found = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            if i >= count {
                                return found;
                            }
                            found.push((i, synth::waves_used(&mut archive, i).unwrap_or_default()));
                        }
                    })
                })
                .collect();
            for (i, used) in running.into_iter().flat_map(|t| t.join().unwrap_or_default()) {
                waves[i] = used;
            }
        });
        let mut sounds: HashMap<WaveId, Vec<usize>> = HashMap::new();
        for (i, used) in waves.iter().enumerate() {
            for &id in used {
                sounds.entry(id).or_default().push(i);
            }
        }
        Self { waves, sounds }
    }

    /// The sound a wave is named after: the one with the fewest other waves.
    fn owner(&self, id: WaveId) -> Option<usize> {
        self.sounds.get(&id)?.iter().copied().min_by_key(|&i| (self.waves[i].len(), i))
    }
}

/// Between a sound's name and the number of one of its waves.
const WAVE_NUMBER: &str = "_wave";

/// The file name (without extension) a wave is exported as, which a folder replace reads back.
/// Waves have no names of their own, so they go by the sound that plays them.
fn wave_name(archive: &BfsarArchive, uses: Option<&Uses>, id: WaveId) -> String {
    uses.and_then(|uses| {
        let sound = uses.owner(id)?;
        name_in_sound(archive, sound, &uses.waves[sound], id)
    })
    .unwrap_or_else(|| stored_name(archive, id))
}

fn name_in_sound(archive: &BfsarArchive, sound: usize, waves: &[WaveId], id: WaveId) -> Option<String> {
    let label = safe_name(&archive.sounds[sound].label);
    match waves {
        _ if label.is_empty() => None,
        [_] => Some(label),
        _ => Some(format!("{label}{WAVE_NUMBER}{}", waves.iter().position(|&w| w == id)? + 1)),
    }
}

/// Where a wave is, for those no sound plays.
fn stored_name(archive: &BfsarArchive, (war, wave): WaveId) -> String {
    format!("{}_w{wave:03}", safe_name(&archive_name(archive, war)))
}

fn safe_name(label: &str) -> String {
    label
        .chars()
        .map(|c| if c.is_control() || r#"<>:"/\|?*"#.contains(c) { '_' } else { c })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Work on the archive
// ---------------------------------------------------------------------------------------------

fn decode(archive: &mut BfsarArchive, (war, wave): WaveId) -> Result<BfwavFile> {
    let file_id = archive.wave_archives.get(war).context("no such wave archive")?.file_id;
    archive.decode_wave(file_id, wave)
}

fn load_clip(archive: &mut BfsarArchive, source: Source) -> Result<LoadedClip> {
    let clip = match source {
        Source::Sound(i) => {
            let sound = synth::render(archive, i)?;
            Clip {
                samples: Arc::new(sound.samples),
                channels: 2,
                sample_rate: sound.sample_rate,
                looping: sound.looping,
            }
        }
        Source::Wave(id) => {
            let wave = decode(archive, id)?;
            let (samples, channels, sample_rate) = wave.to_interleaved_f32();
            let looping =
                wave.looping.then_some((wave.loop_start as usize, samples.len() / channels.max(1) as usize));
            Clip { samples: Arc::new(samples), channels, sample_rate, looping }
        }
    };
    let peaks = waveform_peaks(&clip, 600);
    Ok(LoadedClip { source, clip, peaks })
}

fn load_selection(archive: &mut BfsarArchive, selection: Selection, source: Option<Source>) -> Loaded {
    let (waves, default_source): (Vec<WaveId>, _) = match selection {
        Selection::Sound(i) => {
            (synth::waves_used(archive, i).unwrap_or_default(), Some(Source::Sound(i)))
        }
        Selection::WaveArchive(war) => {
            let file_id = archive.wave_archives[war].file_id;
            let count = archive.get_war(file_id).map(|w| w.waves.len()).unwrap_or(0);
            ((0..count).map(|wave| (war, wave)).collect(), None)
        }
    };
    let rows = waves
        .into_iter()
        .map(|id| WaveRow {
            id,
            info: decode(archive, id)
                .map(|w| WaveInfo {
                    seconds: w.duration_seconds(),
                    sample_rate: w.sample_rate,
                    channels: w.channels.len(),
                    looping: w.looping,
                })
                .map_err(|e| format!("{e:#}")),
        })
        .collect();
    let clip = source
        .or(default_source)
        .map(|source| load_clip(archive, source).map_err(|e| format!("{e:#}")));
    Loaded { rows, clip }
}

/// Lowest and highest sample of each of `bins` slices.
fn waveform_peaks(clip: &Clip, bins: usize) -> Vec<(f32, f32)> {
    let channels = clip.channels.max(1) as usize;
    let frames = clip.frames();
    let bins = bins.min(frames);
    (0..bins)
        .map(|b| {
            let slice = &clip.samples[b * frames / bins * channels..(b + 1) * frames / bins * channels];
            slice.iter().fold((0f32, 0f32), |(lo, hi), &s| (lo.min(s), hi.max(s)))
        })
        .collect()
}

/// Writes sounds as WAV files: as heard in the game, or the waves they are made of.
fn export_sounds(
    archive: &mut BfsarArchive,
    sounds: &[usize],
    raw_waves: bool,
    folder: &Path,
    progress: &Progress,
) -> Report {
    let mut report = Report::default();
    let mut written = 0;
    let mut used_names = HashSet::new();
    let mut seen = HashSet::new();
    for &i in sounds {
        if progress.cancel.load(Relaxed) {
            break;
        }
        let label = archive.sounds[i].label.clone();
        let result = if raw_waves {
            synth::waves_used(archive, i).and_then(|used| {
                let before = written;
                for &id in used.iter().filter(|&&w| seen.insert(w)) {
                    let bytes = decode(archive, id)?.to_wav_bytes();
                    let name = name_in_sound(archive, i, &used, id)
                        .filter(|name| used_names.insert(name.to_lowercase()))
                        .unwrap_or_else(|| stored_name(archive, id));
                    write_file(&folder.join(format!("{name}.wav")), &bytes)?;
                    written += 1;
                }
                if written == before && !used.is_empty() {
                    bail!("its waves were already exported under the name of another sound");
                }
                Ok(())
            })
        } else {
            synth::render(archive, i).and_then(|sound| {
                let mut name = safe_name(&label);
                // Windows file names ignore case.
                if name.is_empty() || !used_names.insert(name.to_lowercase()) {
                    name = format!("{name}_{i}");
                    used_names.insert(name.to_lowercase());
                }
                write_file(&folder.join(format!("{name}.wav")), &sound.to_wav_bytes())?;
                written += 1;
                Ok(())
            })
        };
        if let Err(e) = result {
            report.problems.entry(format!("{e:#}")).or_default().push(label);
        }
        progress.done.fetch_add(1, Relaxed);
    }
    let what = if raw_waves { "waves" } else { "sounds" };
    report.summary = format!("Exported {written} {what} to {}", folder.display());
    finish(report, progress)
}

/// Writes every wave of a wave archive.
fn export_waves(
    archive: &mut BfsarArchive,
    uses: Option<Arc<Uses>>,
    war: usize,
    folder: &Path,
    progress: &Progress,
) -> Report {
    let uses = uses.unwrap_or_else(|| Arc::new(Uses::find(archive)));
    let mut used_names = HashSet::new();
    let mut report = Report::default();
    let mut written = 0;
    let file_id = archive.wave_archives[war].file_id;
    let count = archive.get_war(file_id).map(|w| w.waves.len()).unwrap_or(0);
    for wave in 0..count {
        if progress.cancel.load(Relaxed) {
            break;
        }
        let mut name = wave_name(archive, Some(&uses), (war, wave));
        if !used_names.insert(name.to_lowercase()) {
            name = stored_name(archive, (war, wave));
        }
        let result = decode(archive, (war, wave))
            .and_then(|w| write_file(&folder.join(format!("{name}.wav")), &w.to_wav_bytes()));
        match result {
            Ok(()) => written += 1,
            Err(e) => report.problems.entry(format!("{e:#}")).or_default().push(name),
        }
        progress.done.fetch_add(1, Relaxed);
    }
    report.summary = format!("Exported {written} waves to {}", folder.display());
    finish(report, progress)
}

/// Replaces waves with the files of a folder, matched by the names an export gives them. A file
/// named after a sound replaces that sound's wave, if it has just one.
fn replace_from_files(mut archive: BfsarArchive, files: &[PathBuf], progress: &Progress) -> Report {
    let mut report = Report::default();
    let mut names: HashMap<String, Vec<usize>> = HashMap::new();
    for war in 0..archive.wave_archives.len() {
        names.entry(safe_name(&archive_name(&archive, war)).to_lowercase()).or_default().push(war);
    }
    let sounds: HashMap<String, usize> =
        archive.sounds.iter().enumerate().map(|(i, s)| (safe_name(&s.label).to_lowercase(), i)).collect();
    let mut replaced = 0;
    for path in files {
        if progress.cancel.load(Relaxed) {
            break;
        }
        let stem = path.file_stem().unwrap_or_default().to_string_lossy().to_lowercase();
        let named_wave = stem
            .rsplit_once("_w")
            .and_then(|(war, wave)| Some((names.get(war)?, wave.parse::<usize>().ok()?)));
        let numbered = stem
            .rsplit_once(WAVE_NUMBER)
            .and_then(|(sound, number)| Some((*sounds.get(sound)?, number.parse::<usize>().ok()?)));
        let target = if let Some((i, number)) = numbered.filter(|_| !sounds.contains_key(&stem)) {
            match synth::waves_used(&mut archive, i) {
                Ok(waves) => number
                    .checked_sub(1)
                    .and_then(|n| waves.get(n).copied())
                    .ok_or_else(|| format!("the sound has {} waves, not {number}", waves.len())),
                Err(e) => Err(format!("{e:#}")),
            }
        } else if let Some((wars, wave)) = named_wave {
            match wars.as_slice() {
                [war] => Ok((*war, wave)),
                _ => Err("several wave archives have this name".to_string()),
            }
        } else if let Some(&i) = sounds.get(&stem) {
            match synth::waves_used(&mut archive, i).as_deref() {
                Ok([id]) => Ok(*id),
                Ok(waves) => Err(format!(
                    "the sound is made of {} waves, so replace them one by one",
                    waves.len()
                )),
                Err(e) => Err(format!("{e:#}")),
            }
        } else {
            Err("no sound or wave has this name".to_string())
        };
        let result = target.and_then(|(war, wave)| {
            let file_id = archive.wave_archives[war].file_id;
            std::fs::read(path)
                .map_err(anyhow::Error::from)
                .and_then(|bytes| archive.replace_wave(file_id, wave, &bytes))
                .map_err(|e| format!("{e:#}"))
        });
        match result {
            Ok(()) => replaced += 1,
            Err(e) => report
                .problems
                .entry(e)
                .or_default()
                .push(path.file_name().unwrap_or_default().to_string_lossy().into_owned()),
        }
        progress.done.fetch_add(1, Relaxed);
    }
    report.summary = format!("Replaced {replaced} waves. Save (Ctrl+S) to write them to the file.");
    if replaced == 0 {
        report.summary = "Replaced nothing.".into();
    }
    report.archive = (replaced > 0).then_some(archive);
    finish(report, progress)
}

fn finish(mut report: Report, progress: &Progress) -> Report {
    if progress.cancel.load(Relaxed) {
        report.summary.insert_str(0, "Cancelled. ");
    }
    report
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    std::fs::write(path, bytes).with_context(|| format!("can't write to {}", path.parent().unwrap_or(path).display()))
}

fn sound_files_in(folder: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(folder)?.flatten().map(|e| e.path()).collect();
    files.retain(|p| {
        p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav") || e.eq_ignore_ascii_case("bfwav"))
    });
    files.sort();
    Ok(files)
}

fn pick_folder() -> Option<PathBuf> {
    rfd::FileDialog::new().pick_folder()
}

// ---------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------

impl SoundStudioState {
    /// Opens a file. When it is the one already open, the selection and filters stay.
    pub fn open_file(&mut self, path: &Path, ctx: &egui::Context) -> bool {
        let archive = match BfsarArchive::open(path) {
            Ok(archive) => archive,
            Err(e) => {
                self.status_msg = format!("Couldn't open {}: {e:#}", path.display());
                return false;
            }
        };
        self.status_msg = format!(
            "Loaded {} ({} sounds, {} wave archives)",
            path.file_name().unwrap_or_default().to_string_lossy(),
            archive.sounds.len(),
            archive.wave_archives.len()
        );
        let status = std::mem::take(&mut self.status_msg);
        let old_path = self.archive.as_ref().map(|a| a.path.clone());
        let (mode, search) = (self.mode, std::mem::take(&mut self.search));
        let (kind_filter, category, selection) = (self.kind_filter, self.category.take(), self.selection);
        self.close();
        self.status_msg = status;
        self.categories = find_categories(archive.sounds.iter().map(|s| s.label.as_str()));

        let mut worker = archive.clone();
        let repaint = ctx.clone();
        let (send, receive) = channel();
        std::thread::spawn(move || {
            let _ = send.send(Uses::find(&mut worker));
            repaint.request_repaint();
        });
        self.uses_result = Some(receive);

        let same_file = old_path.as_ref() == Some(&archive.path);
        let selection = selection.filter(|s| match *s {
            Selection::Sound(i) => i < archive.sounds.len(),
            Selection::WaveArchive(i) => i < archive.wave_archives.len(),
        });
        self.archive = Some(archive);
        if same_file {
            self.mode = mode;
            self.search = search;
            self.kind_filter = kind_filter;
            self.category = category;
            if let Some(selection) = selection {
                self.select(selection, None, false, ctx);
            }
        }
        true
    }

    pub fn is_dirty(&self) -> bool {
        self.archive.as_ref().is_some_and(|a| a.is_dirty())
    }

    /// Closes the archive, keeping the playback settings.
    pub fn close(&mut self) {
        let old = std::mem::take(self);
        (self.repeat, self.volume, self.auto_play) = (old.repeat, old.volume, old.auto_play);
        if let Some(job) = old.job {
            job.progress.cancel.store(true, Relaxed);
        }
    }

    fn select(&mut self, selection: Selection, source: Option<Source>, play: bool, ctx: &egui::Context) {
        let Some(archive) = &self.archive else { return };
        if self.selection != Some(selection) {
            self.rows.clear();
            self.clip = None;
        }
        self.selection = Some(selection);
        self.clip_error = None;
        self.play_when_loaded = play;
        let mut worker = archive.clone();
        let repaint = ctx.clone();
        let (send, receive) = channel();
        std::thread::spawn(move || {
            let _ = send.send(load_selection(&mut worker, selection, source));
            repaint.request_repaint();
        });
        // Replacing the receiver drops the result of a selection that is no longer wanted.
        self.loading = Some(receive);
    }

    fn load_wave(&mut self, id: WaveId, player: &mut AudioPlayer) {
        let Some(archive) = &mut self.archive else { return };
        match load_clip(archive, Source::Wave(id)) {
            Ok(clip) => {
                self.clip = Some(clip);
                self.clip_error = None;
                self.play(player);
            }
            Err(e) => self.clip_error = Some(format!("{e:#}")),
        }
    }

    fn play(&mut self, player: &mut AudioPlayer) {
        if let Some(loaded) = &self.clip {
            player.set_volume(self.volume);
            if let Err(e) = player.play(&loaded.clip, self.repeat) {
                self.clip_error = Some(format!("Couldn't play it: {e:#}"));
            }
        }
    }

    fn toggle_play(&mut self, player: &mut AudioPlayer) {
        if player.is_playing() {
            player.stop();
        } else if self.clip.is_some() {
            self.clip_error = None;
            self.play(player);
        } else if self.loading.is_some() {
            self.play_when_loaded = true;
        }
    }

    fn start_job(
        &mut self,
        title: String,
        total: usize,
        ctx: &egui::Context,
        work: impl FnOnce(BfsarArchive, &Progress) -> Report + Send + 'static,
    ) {
        let Some(archive) = self.archive.clone() else { return };
        let progress = Progress::default();
        let (send, result) = channel();
        let (repaint, thread_progress) = (ctx.clone(), progress.clone());
        std::thread::spawn(move || {
            let _ = send.send(work(archive, &thread_progress));
            repaint.request_repaint();
        });
        self.report = None;
        self.job = Some(Job { title, total, progress, result });
    }

    /// Takes in what the background threads have finished. Call once per frame.
    pub fn poll(&mut self, ctx: &egui::Context, player: &mut AudioPlayer) {
        const CRASHED: &str = "something went wrong while reading it";
        if let Some(receiver) = &self.loading {
            let loaded = match receiver.try_recv() {
                Ok(loaded) => Some(loaded),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => {
                    Some(Loaded { rows: Vec::new(), clip: Some(Err(CRASHED.into())) })
                }
            };
            if let Some(loaded) = loaded {
                self.loading = None;
                self.rows = loaded.rows;
                match loaded.clip {
                    Some(Ok(clip)) => {
                        self.clip = Some(clip);
                        if self.play_when_loaded {
                            self.play(player);
                        }
                    }
                    Some(Err(e)) => {
                        self.clip = None;
                        self.clip_error = Some(e);
                    }
                    None => {}
                }
            }
        }
        if let Some(receiver) = &self.uses_result {
            match receiver.try_recv() {
                Ok(uses) => {
                    self.uses = Some(Arc::new(uses));
                    self.uses_result = None;
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => self.uses_result = None,
            }
        }
        if let Some(job) = &self.job {
            let report = match job.result.try_recv() {
                Ok(report) => Some(report),
                Err(TryRecvError::Empty) => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                    None
                }
                Err(TryRecvError::Disconnected) => {
                    Some(Report { summary: format!("{} stopped: {CRASHED}.", job.title), ..Default::default() })
                }
            };
            if let Some(mut report) = report {
                self.job = None;
                if let Some(archive) = report.archive.take() {
                    self.archive = Some(archive);
                    if let Some(selection) = self.selection {
                        player.stop();
                        self.clip = None;
                        self.select(selection, None, false, ctx);
                    }
                }
                self.status_msg = report.summary.clone();
                self.report = Some(report);
            }
        }
        if let Some(e) = player.take_error() {
            self.clip_error = Some(format!("The audio output device stopped: {e}"));
        }
        if player.is_playing() {
            ctx.request_repaint();
        }
    }

    // ----- Export, replace and save -----

    #[cfg(test)]
    pub fn knows_wave_names(&self) -> bool {
        self.uses.is_some()
    }

    #[cfg(test)]
    pub fn checked(&self) -> Vec<usize> {
        let mut checked: Vec<usize> = self.checked.iter().copied().collect();
        checked.sort_unstable();
        checked
    }

    /// Sounds that are all made of one and the same wave.
    #[cfg(test)]
    pub fn sounds_sharing_a_wave(&self) -> Option<Vec<usize>> {
        let uses = self.uses.as_ref()?;
        let shared = uses.sounds.values().filter(|s| s.len() > 1 && s.iter().all(|&i| uses.waves[i].len() == 1));
        shared.min_by_key(|s| s[0]).cloned()
    }

    #[cfg(test)]
    pub fn sound_label(&self, sound: usize) -> String {
        self.archive.as_ref().unwrap().sounds[sound].label.clone()
    }

    #[cfg(test)]
    pub fn open_sound(&mut self, sound: usize, ctx: &egui::Context) {
        self.select(Selection::Sound(sound), None, false, ctx);
    }

    #[cfg(test)]
    pub fn shows_sound(&self, sound: usize) -> bool {
        self.selection == Some(Selection::Sound(sound)) && self.clip.is_some()
    }

    /// What a wave is called here: after the selected sound if it plays it.
    fn wave_name(&self, id: WaveId) -> String {
        let Some(archive) = &self.archive else { return String::new() };
        if let Some(Selection::Sound(i)) = self.selection {
            let waves: Vec<WaveId> = self.rows.iter().map(|r| r.id).collect();
            if let Some(name) = name_in_sound(archive, i, &waves, id).filter(|_| waves.contains(&id)) {
                return name;
            }
        }
        wave_name(archive, self.uses.as_deref(), id)
    }

    fn export_source(&mut self, source: Source) {
        let name = match source {
            Source::Wave(id) => self.wave_name(id),
            Source::Sound(_) => String::new(),
        };
        let Some(archive) = &mut self.archive else { return };
        let (name, bytes) = match source {
            Source::Sound(i) => (
                safe_name(&archive.sounds[i].label),
                synth::render(archive, i).map(|s| s.to_wav_bytes()),
            ),
            Source::Wave(id) => (name, decode(archive, id).map(|w| w.to_wav_bytes())),
        };
        let bytes = match bytes {
            Ok(bytes) => bytes,
            Err(e) => {
                self.clip_error = Some(format!("Couldn't export it: {e:#}"));
                return;
            }
        };
        let Some(path) = rfd::FileDialog::new()
            .set_file_name(format!("{name}.wav"))
            .add_filter("WAV audio", &["wav"])
            .save_file()
        else {
            return;
        };
        self.status_msg = match write_file(&path, &bytes) {
            Ok(()) => format!("Exported {}", path.display()),
            Err(e) => format!("Export failed: {e:#}"),
        };
    }

    fn replace_wave(&mut self, id: WaveId, player: &mut AudioPlayer, ctx: &egui::Context) {
        let Some(path) =
            rfd::FileDialog::new().add_filter("WAV or BFWAV audio", &["wav", "bfwav"]).pick_file()
        else {
            return;
        };
        let name = self.wave_name(id);
        let Some(archive) = &mut self.archive else { return };
        let file_id = archive.wave_archives[id.0].file_id;
        let result = std::fs::read(&path)
            .map_err(anyhow::Error::from)
            .and_then(|bytes| archive.replace_wave(file_id, id.1, &bytes));
        match result {
            Ok(()) => {
                self.status_msg = format!(
                    "Replaced {name} with {}. Save (Ctrl+S) to write it to the file.",
                    path.file_name().unwrap_or_default().to_string_lossy()
                );
                player.stop();
                if let Some(selection) = self.selection {
                    // Play what was replaced, in the way it was being listened to.
                    let source = match selection {
                        Selection::Sound(_) => None,
                        Selection::WaveArchive(_) => Some(Source::Wave(id)),
                    };
                    self.select(selection, source, true, ctx);
                }
            }
            Err(e) => self.clip_error = Some(format!("Couldn't replace it: {e:#}")),
        }
    }

    /// The wave that "Replace" applies to: the one playing, or the only one of the sound.
    fn replace_target(&self) -> Option<WaveId> {
        match (self.selection?, self.clip.as_ref().map(|c| c.source)) {
            (_, Some(Source::Wave(id))) => Some(id),
            (Selection::Sound(_), _) if self.rows.len() == 1 => Some(self.rows[0].id),
            _ => None,
        }
    }

    pub fn save(&mut self) -> bool {
        let Some(path) = self.archive.as_ref().map(|a| a.path.clone()) else { return false };
        self.save_to(&path)
    }

    pub fn save_as(&mut self) -> bool {
        if self.archive.is_none() {
            return false;
        }
        match rfd::FileDialog::new()
            .set_file_name("Sound.bfsar")
            .add_filter("Switch sound archive", &["bfsar"])
            .save_file()
        {
            Some(path) => self.save_to(&path),
            None => false,
        }
    }

    fn save_to(&mut self, path: &Path) -> bool {
        if self.job.is_some() {
            self.status_msg = "Wait for the current export or replace to finish before saving.".into();
            return false;
        }
        let Some(archive) = &mut self.archive else { return false };
        match archive.save_to(path) {
            Ok(()) => {
                self.status_msg = format!("Saved {}", path.display());
                true
            }
            Err(e) => {
                self.status_msg = format!("Save failed: {e:#}");
                false
            }
        }
    }

    // ----- UI -----

    pub fn show(&mut self, ui: &mut egui::Ui, player: &mut AudioPlayer, terrain: Option<&Terrain>) {
        let ctx = ui.ctx().clone();
        let tile = theme::tile();
        let gap = theme::GAP;
        let margin = |left, right| egui::Margin { left, right, top: 0, bottom: gap };
        if self.archive.is_none() {
            egui::CentralPanel::default().frame(tile.outer_margin(margin(gap, gap))).show(ui, |ui| {
                theme::panel_rivets(ui);
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.35);
                    ui.heading("No sound file open");
                    theme::note(ui, "Open Sound.bfsar from the game's romfs/Sound folder.");
                    ui.add_space(10.0);
                    if theme::go_button(ui, true, "Open Sound.bfsar", 17.0).clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("Switch sound archive", &["bfsar"])
                            .pick_file()
                    {
                        self.open_file(&path, &ctx);
                    }
                    if !self.status_msg.is_empty() {
                        ui.add_space(8.0);
                        theme::note(ui, &self.status_msg);
                    }
                });
            });
            return;
        }

        if !ctx.egui_wants_keyboard_input() {
            // Consumed, so a focused button doesn't take the key as a click too.
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Space)) {
                self.toggle_play(player);
            }
            if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::E))
                && let Some(source) = self.clip.as_ref().map(|c| c.source)
            {
                self.export_source(source);
            }
            if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::H))
                && self.job.is_none()
                && let Some(id) = self.replace_target()
            {
                self.replace_wave(id, player, &ctx);
            }
        }

        egui::Panel::left("sound_list_panel")
            .default_size(370.0)
            .size_range(320.0..=600.0)
            .show_separator_line(false)
            .frame(tile.outer_margin(margin(gap, 0)))
            .show(ui, |ui| {
                theme::panel_rivets(ui);
                let archive = self.archive.as_ref().unwrap();
                let count = match self.mode {
                    BrowseMode::Sounds => archive.sounds.len(),
                    BrowseMode::WaveArchives => archive.wave_archives.len(),
                };
                theme::panel_title(ui, "Sounds", &count.to_string(), None);
                ui.horizontal(|ui| {
                    ui.add_space(4.0);
                    for (mode, name) in
                        [(BrowseMode::Sounds, "Sounds"), (BrowseMode::WaveArchives, "Wave Archives")]
                    {
                        if theme::toggle(ui, &mut (self.mode == mode), name).clicked() && self.mode != mode {
                            self.mode = mode;
                            self.search.clear();
                        }
                    }
                });
                ui.add_space(5.0);
                theme::search(ui, &mut self.search, "Find by name");
                match self.mode {
                    BrowseMode::Sounds => self.show_sound_list(ui),
                    BrowseMode::WaveArchives => self.show_wave_archive_list(ui),
                }
            });
        egui::Panel::right("sound_waves_panel")
            .default_size(330.0)
            .size_range(290.0..=520.0)
            .show_separator_line(false)
            .frame(tile.outer_margin(margin(0, gap)))
            .show(ui, |ui| {
                theme::panel_rivets(ui);
                self.show_waves(ui, player);
            });
        egui::CentralPanel::default().frame(tile.outer_margin(margin(gap, gap)).fill(tokens::viewport())).show(
            ui,
            |ui| {
                self.show_job(ui);
                self.show_player(ui, player, terrain);
            },
        );
    }

    fn show_sound_list(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.horizontal(|ui| {
            let selected = self.category.as_ref().map_or("All categories", |c| c.name.as_str()).to_string();
            egui::ComboBox::from_id_salt("sound_category")
                .selected_text(selected)
                                .height(420.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.category, None, "All categories");
                    for category in &self.categories {
                        let text = format!("{} ({})", category.name, category.count);
                        ui.selectable_value(&mut self.category, Some(category.clone()), text);
                    }
                });
            let kinds = [
                (None, "All types"),
                (Some(SoundKind::Sequence), "Sequences"),
                (Some(SoundKind::Wave), "Wave sounds"),
                (Some(SoundKind::Stream), "Streams"),
            ];
            egui::ComboBox::from_id_salt("sound_kind")
                .selected_text(kinds.iter().find(|k| k.0 == self.kind_filter).map_or("", |k| k.1))
                .show_ui(ui, |ui| {
                    for (kind, name) in kinds {
                        ui.selectable_value(&mut self.kind_filter, kind, name);
                    }
                });
        });

        let query = self.search.to_lowercase();
        let sounds = &self.archive.as_ref().unwrap().sounds;
        let listed: Vec<usize> = (0..sounds.len())
            .filter(|&i| {
                let sound = &sounds[i];
                (query.is_empty() || sound.label.to_lowercase().contains(&query))
                    && self.kind_filter.is_none_or(|k| sound.kind == k)
                    && self.category.as_ref().is_none_or(|c| c.matches(&sound.label))
            })
            .collect();

        ui.horizontal(|ui| {
            let mut all = !listed.is_empty() && listed.iter().all(|i| self.checked.contains(i));
            if ui.checkbox(&mut all, "").on_hover_text("Check or uncheck every sound listed").changed() {
                if all {
                    self.checked.extend(&listed);
                } else {
                    self.checked.retain(|i| !listed.contains(i));
                }
            }
            let mut text = if listed.len() == 1 { "1 sound".into() } else { format!("{} sounds", listed.len()) };
            if !self.checked.is_empty() {
                text += &format!(", {} checked", self.checked.len());
            }
            ui.label(RichText::new(text).color(tokens::muted()));
        });

        let mut clicked = None;
        let row_height = ui.spacing().interact_size.y;
        let row_step = row_height + ui.spacing().item_spacing.y;
        let pointer = ui.input(|i| i.pointer.interact_pos());
        let (pressed, held) = ui.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_down()));
        let list = egui::ScrollArea::vertical().id_salt("sound_list").auto_shrink(false);
        let shown = list.max_height(ui.available_height() - FOOTER).show_rows(
            ui,
            row_height,
            listed.len(),
            |ui, range| {
                if self.check_drag.is_some()
                    && let Some(pos) = pointer
                {
                    let scroll = edge_scroll(ui.clip_rect(), pos.y, ui.input(|i| i.stable_dt).min(0.05));
                    if scroll != 0.0 {
                        ui.scroll_with_delta_animation(Vec2::Y * scroll, egui::style::ScrollAnimation::none());
                        ui.ctx().request_repaint();
                    }
                }
                for row in range {
                    let i = listed[row];
                    let sound = &self.archive.as_ref().unwrap().sounds[i];
                    ui.horizontal(|ui| {
                        let mut checked = self.checked.contains(&i);
                        let box_response = ui.checkbox(&mut checked, "");
                        if pressed && box_response.is_pointer_button_down_on() {
                            self.check_drag =
                                Some(CheckDrag { before: self.checked.clone(), start: row, check: !checked });
                        } else if box_response.changed() && self.check_drag.is_none() {
                            // With the keyboard.
                            if checked {
                                self.checked.insert(i);
                            } else {
                                self.checked.remove(&i);
                            }
                        }
                        let selected = self.selection == Some(Selection::Sound(i));
                        if list_row(ui, selected, &sound.label, sound.kind.label()) {
                            clicked = Some(i);
                        }
                    });
                }
            },
        );
        if let Some(drag) = &self.check_drag {
            if let Some(pos) = pointer
                && !listed.is_empty()
            {
                let view = shown.inner_rect;
                let y = pos.y.clamp(view.top(), view.bottom() - 1.0) - view.top() + shown.state.clamped_offset().y;
                let end = ((y / row_step).max(0.0) as usize).min(listed.len() - 1);
                let mut checked = drag.before.clone();
                for i in &listed[drag.start.min(end)..=drag.start.max(end)] {
                    if drag.check {
                        checked.insert(*i);
                    } else {
                        checked.remove(i);
                    }
                }
                if checked != self.checked {
                    self.checked = checked;
                    ctx.request_repaint();
                }
            }
            if !held {
                self.check_drag = None;
            }
        }
        let total = self.archive.as_ref().unwrap().sounds.len();
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.add_space(8.0);
            let mut targets: Vec<usize> = self.checked.iter().copied().collect();
            targets.sort_unstable();
            let label = if targets.is_empty() {
                targets = listed.clone();
                if targets.len() == total { "Export All".into() } else { format!("Export Listed ({})", targets.len()) }
            } else {
                format!("Export Checked ({})", targets.len())
            };
            ui.add_enabled_ui(self.job.is_none() && !targets.is_empty(), |ui| {
                theme::outline_widgets(ui);
                ui.menu_button(label, |ui| {
                    for (name, raw, hint) in [
                        ("As heard in the game...", false, "One WAV per sound, with its pitch, volume and layers."),
                        (
                            "The waves they are made of...",
                            true,
                            "The original recordings, named so Replace From Folder can read them back.",
                        ),
                    ] {
                        if ui.button(name).on_hover_text(hint).clicked() {
                            ui.close();
                            if let Some(folder) = pick_folder() {
                                let targets = targets.clone();
                                self.start_job(
                                    "Exporting sounds".into(),
                                    targets.len(),
                                    &ctx,
                                    move |mut archive, progress| {
                                        export_sounds(&mut archive, &targets, raw, &folder, progress)
                                    },
                                );
                            }
                        }
                    }
                });
                self.replace_folder_button(ui);
            });
        });
        if let Some(i) = clicked {
            self.select(Selection::Sound(i), None, self.auto_play, &ctx);
        }
    }

    fn show_wave_archive_list(&mut self, ui: &mut egui::Ui) {
        let query = self.search.to_lowercase();
        let archive = self.archive.as_ref().unwrap();
        let listed: Vec<(usize, String, u32)> = archive
            .wave_archives
            .iter()
            .enumerate()
            .map(|(i, w)| (i, archive_name(archive, i), w.wave_count))
            .filter(|(_, name, _)| query.is_empty() || name.to_lowercase().contains(&query))
            .collect();
        let mut clicked = None;
        let row_height = ui.spacing().interact_size.y;
        let list = egui::ScrollArea::vertical().id_salt("wave_archive_list").auto_shrink(false);
        list.max_height(ui.available_height() - FOOTER).show_rows(
            ui,
            row_height,
            listed.len(),
            |ui, range| {
                for (i, name, count) in &listed[range] {
                    let selected = self.selection == Some(Selection::WaveArchive(*i));
                    let waves = match count {
                        // Most archives don't say.
                        0 => String::new(),
                        1 => "1 wave".into(),
                        n => format!("{n} waves"),
                    };
                    if list_row(ui, selected, name, &waves) {
                        clicked = Some(*i);
                    }
                }
            },
        );
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.add_space(8.0);
            ui.add_enabled_ui(self.job.is_none(), |ui| self.replace_folder_button(ui));
        });
        if let Some(i) = clicked {
            self.select(Selection::WaveArchive(i), None, false, &ui.ctx().clone());
        }
    }

    fn replace_folder_button(&mut self, ui: &mut egui::Ui) {
        let hint = "Replaces waves with the WAV or BFWAV files in a folder. Files are matched by name: \
                    the names exported waves get, or the name of a sound made of a single wave.";
        if theme::button(ui, "Replace From Folder...").on_hover_text(hint).clicked()
            && let Some(folder) = pick_folder()
        {
            match sound_files_in(&folder) {
                Ok(files) if files.is_empty() => {
                    self.status_msg = format!("No WAV or BFWAV files in {}", folder.display());
                }
                Ok(files) => {
                    let total = files.len();
                    self.start_job("Replacing waves".into(), total, &ui.ctx().clone(), move |archive, progress| {
                        replace_from_files(archive, &files, progress)
                    });
                }
                Err(e) => self.status_msg = format!("Couldn't read {}: {e:#}", folder.display()),
            }
        }
    }

    fn show_job(&mut self, ui: &mut egui::Ui) {
        let frame = theme::tile().inner_margin(8).outer_margin(egui::Margin { bottom: 6, ..egui::Margin::ZERO });
        if let Some(job) = &self.job {
            let done = job.progress.done.load(Relaxed);
            frame.show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(&job.title);
                    if theme::button(ui, "Cancel").clicked() {
                        job.progress.cancel.store(true, Relaxed);
                    }
                    ui.add(
                        egui::ProgressBar::new(done as f32 / job.total.max(1) as f32)
                            .text(format!("{done} of {}", job.total)),
                    );
                });
            });
            ui.add_space(6.0);
        }
        let mut close = false;
        if let Some(report) = &self.report {
            frame.show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        close = theme::button(ui, "Close").clicked();
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            ui.add(egui::Label::new(&report.summary).truncate());
                        });
                    });
                });
                let skipped: usize = report.problems.values().map(Vec::len).sum();
                if skipped > 0 {
                    egui::CollapsingHeader::new(
                        RichText::new(format!("{skipped} left out")).color(tokens::warning()),
                    )
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical().max_height(180.0).auto_shrink([false, true]).show(ui, |ui| {
                            for (reason, names) in &report.problems {
                                ui.label(format!("{} because {reason}:", names.len()));
                                ui.label(RichText::new(names.join(", ")).small().color(tokens::muted()));
                            }
                        });
                    });
                }
            });
            ui.add_space(6.0);
        }
        if close {
            self.report = None;
        }
    }

    /// The middle: what is playing, as blocks to click on, and how to play it.
    fn show_player(&mut self, ui: &mut egui::Ui, player: &mut AudioPlayer, terrain: Option<&Terrain>) {
        let area = ui.available_rect_before_wrap();
        let center = egui::Align2::CENTER_CENTER;
        let Some(selection) = self.selection else {
            theme::outlined_text(ui.painter(), area.center(), "Pick a sound on the left to hear it", 22.0);
            return;
        };
        let archive = self.archive.as_ref().unwrap();
        let (title, kind) = match selection {
            Selection::Sound(i) => {
                let sound = &archive.sounds[i];
                let kind = match sound.kind {
                    SoundKind::Sequence => "Sequence",
                    SoundKind::Wave => "Wave sound",
                    SoundKind::Stream => "Stream",
                    SoundKind::Unknown(_) => "Unknown type",
                };
                (sound.label.clone(), format!("{kind}, volume {}", sound.volume))
            }
            Selection::WaveArchive(i) => (archive_name(archive, i), "Wave archive".to_string()),
        };
        let title = match self.clip.as_ref().map(|c| c.source) {
            Some(Source::Wave(id)) => self.wave_name(id),
            _ => title,
        };
        let height = (area.height() * 0.45).clamp(110.0, 300.0);
        let top = area.top() + ((area.height() - height - 220.0) * 0.5).max(4.0);
        // Long names are drawn smaller rather than cut.
        let size = (area.width() / (title.len().max(1) as f32 * 0.66)).clamp(13.0, 28.0);
        theme::outlined_text(ui.painter(), Pos2::new(area.center().x, top + 20.0), &title, size);
        let (facts, color) = if let Some(error) = &self.clip_error {
            (error.clone(), tokens::warning())
        } else if let Some(loaded) = &self.clip {
            let looping = if loaded.clip.looping.is_some() { ", loops" } else { "" };
            (format!("{kind}, {:.2} s{looping}", loaded.clip.seconds()), tokens::text())
        } else if self.loading.is_some() {
            ("Loading...".into(), tokens::text())
        } else if matches!(selection, Selection::WaveArchive(_)) {
            ("Pick a wave on the right to hear it".into(), tokens::text())
        } else {
            ("Nothing to play".into(), tokens::text())
        };
        let font = egui::FontId::proportional(14.5);
        let galley = ui.painter().layout(facts, font, color, area.width() - 60.0);
        let pill = egui::Rect::from_center_size(Pos2::new(area.center().x, top + 56.0), galley.size() + Vec2::new(24.0, 6.0));
        let line = Stroke::new(2.5, tokens::line());
        ui.painter().rect(pill, 9.0, tokens::tile(), line, egui::StrokeKind::Inside);
        ui.painter().galley(center.align_size_within_rect(galley.size(), pill).min, galley, color);

        let blocks = egui::Rect::from_min_size(
            Pos2::new(area.left() + 14.0, top + 82.0),
            Vec2::new(area.width() - 28.0, height),
        );
        self.show_blocks(ui, blocks, player, terrain);

        let controls = egui::Rect::from_min_max(Pos2::new(area.left(), blocks.bottom() + 16.0), area.max);
        ui.scope_builder(egui::UiBuilder::new().max_rect(controls), |ui| {
            ui.vertical_centered(|ui| {
                let label = if player.is_playing() { "Stop" } else { "Play" };
                let ready = self.clip.is_some();
                if theme::go_button(ui, ready, label, 22.0).on_hover_text("Space").clicked() {
                    self.toggle_play(player);
                }
                ui.add_space(12.0);
                let size = Vec2::new(360.0_f32.min(area.width()), 38.0);
                ui.allocate_ui_with_layout(size, egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    theme::toggle(ui, &mut self.auto_play, "Play on Click");
                    if theme::toggle(ui, &mut self.repeat, "Repeat").changed() {
                        player.set_repeat(self.repeat);
                    }
                    ui.add_space(4.0);
                    ui.label("Volume");
                    ui.spacing_mut().slider_width = (ui.available_width() - 12.0).max(40.0);
                    if ui.add(egui::Slider::new(&mut self.volume, 0.0..=1.0).show_value(false)).changed() {
                        player.set_volume(self.volume);
                    }
                });
            });
        });
    }

    /// The waveform as stacks of blocks on the ground. Those already heard are coins' yellow.
    /// With the game's tiles it is a landscape, darker where it wasn't heard yet.
    fn show_blocks(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        player: &mut AudioPlayer,
        terrain: Option<&Terrain>,
    ) {
        const GROUND: f32 = 26.0;
        const TILE: f32 = 20.0;
        let step = if terrain.is_some() { Vec2::splat(TILE) } else { Vec2::new(15.0, 19.0) };
        let response = ui.interact(rect, ui.scope_id().with("blocks"), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        let ground = egui::Rect::from_min_max(Pos2::new(rect.left(), rect.bottom() - GROUND), rect.max);
        let columns = ((rect.width() / step.x) as usize).max(1);
        let rows = ((rect.height() - GROUND) / step.y).floor().max(1.0);
        let left = rect.center().x - columns as f32 * step.x * 0.5;
        let playing = player.is_playing();
        if let Some(loaded) = &self.clip {
            let heard = if playing { player.progress() } else { 0.0 };
            let line = Stroke::new(2.0, tokens::line());
            let peaks = &loaded.peaks;
            let mut heights = Vec::with_capacity(columns);
            let is_heard = |column: usize| playing && column as f32 / columns as f32 <= heard;
            for column in 0..columns {
                let range = column * peaks.len() / columns..((column + 1) * peaks.len()).div_ceil(columns);
                let peak = peaks[range].iter().fold(0f32, |most, &(lo, hi)| most.max(-lo).max(hi));
                // Quiet parts are still a row, so the length of the sound shows.
                let count = (peak.min(1.0).powf(0.75) * rows).round().max(1.0) as usize;
                heights.push(count);
                if terrain.is_some() {
                    continue;
                }
                let fill = if is_heard(column) {
                    tokens::COIN
                } else if theme::look().dark {
                    egui::Color32::from_rgb(0xC9, 0xD5, 0xDB)
                } else {
                    egui::Color32::WHITE
                };
                for row in 0..count {
                    let corner = Pos2::new(left + column as f32 * step.x, ground.top() + 1.0 - (row + 1) as f32 * step.y);
                    let block = egui::Rect::from_min_size(corner, step).shrink(0.5);
                    painter.rect(block, 3.5, fill, line, egui::StrokeKind::Inside);
                }
            }
            if let Some(terrain) = terrain {
                let corner = Pos2::new(left, ground.top() + TILE);
                let dark = egui::Color32::from_gray(105);
                let tint = |column| if playing && !is_heard(column) { dark } else { egui::Color32::WHITE };
                terrain.paint(&painter, corner, TILE, &heights, tint);
            } else {
                super::course::ground(&painter, ground);
            }
            if let Some((start, end)) = loaded.clip.looping {
                // The part that repeats, marked in the ground below it.
                let at = |frame: usize| {
                    left + frame as f32 / loaded.clip.frames().max(1) as f32 * columns as f32 * step.x
                };
                let y = ground.bottom() - 9.0;
                painter.hline(at(start) + 4.0..=at(end) - 4.0, y, Stroke::new(4.0, tokens::COIN));
            }
        } else if let Some(terrain) = terrain {
            let corner = Pos2::new(left, ground.top() + TILE);
            terrain.paint(&painter, corner, TILE, &vec![0; columns], |_| egui::Color32::WHITE);
        } else {
            super::course::ground(&painter, ground);
        }
        if (response.clicked() || response.dragged())
            && let Some(pos) = response.interact_pointer_pos()
            && self.clip.is_some()
        {
            if !playing {
                self.play(player);
            }
            player.seek(((pos.x - left) / (columns as f32 * step.x)).clamp(0.0, 1.0));
        }
        response.on_hover_text("Click to listen from there");
    }

    /// The panel on the right: the waves of what is selected, and the one that is loaded.
    fn show_waves(&mut self, ui: &mut egui::Ui, player: &mut AudioPlayer) {
        let ctx = ui.ctx().clone();
        let Some(selection) = self.selection else {
            theme::panel_title(ui, "Waves", "", None);
            ui.vertical_centered(|ui| theme::note(ui, "The recordings a sound is made of show here."));
            return;
        };
        theme::panel_title(ui, "Waves", &self.rows.len().to_string(), None);
        let source = self.clip.as_ref().map(|c| c.source);
        let archive = self.archive.as_ref().unwrap();
        let mut load = None;
        if let Selection::Sound(i) = selection {
            let whole = theme::Row {
                name: "As heard in the game",
                selected: matches!(source, Some(Source::Sound(_))),
                ..Default::default()
            };
            if whole.show(ui).on_hover_text("The whole sound, with its pitch, volume and layers").clicked() {
                load = Some(Source::Sound(i));
            }
        }

        let target = self.replace_target();
        // The sounds that change with the wave are listed in the details, a few at a time.
        let users = target.and_then(|id| self.uses.as_ref()?.sounds.get(&id)).map_or(&[][..], Vec::as_slice);
        let room = (ui.available_height() - 242.0 - 60.0).max(theme::CONTROL);
        let users_height = (users.len().min(5) as f32 * (theme::CONTROL + 1.0)).min(room);
        let details = 242.0 + users_height;
        let mut open = None;
        let list = egui::ScrollArea::vertical().id_salt("wave_rows").auto_shrink(false);
        list.max_height((ui.available_height() - details).max(60.0)).show_rows(
            ui,
            theme::CONTROL,
            self.rows.len(),
            |ui, range| {
                for row in &self.rows[range] {
                    let note = match &row.info {
                        Ok(info) => format!("{:.2} s", info.seconds),
                        Err(_) => "Can't be read".into(),
                    };
                    let name = self.wave_name(row.id);
                    let selected = source == Some(Source::Wave(row.id));
                    let entry = theme::Row { name: &name, note: &note, selected, ..Default::default() };
                    if entry.show(ui).clicked() {
                        load = Some(Source::Wave(row.id));
                    }
                }
            },
        );

        // Of the wave that is loaded, or the only one.
        if let Some(row) = target.and_then(|id| self.rows.iter().find(|r| r.id == id)) {
            theme::section_heading(ui, "Details");
            let fact = |ui: &mut egui::Ui, name: &str, value: &str, color: egui::Color32| {
                let (rect, response) =
                    ui.allocate_exact_size(Vec2::new(ui.available_width(), 23.0), Sense::hover());
                let font = egui::FontId::proportional(14.5);
                let (left, right) = (rect.left_center() + Vec2::X * 10.0, rect.right_center() - Vec2::X * 10.0);
                let painter = ui.painter();
                painter.text(left, egui::Align2::LEFT_CENTER, name, font.clone(), tokens::text());
                painter.text(right, egui::Align2::RIGHT_CENTER, value, font, color);
                response
            };
            ui.spacing_mut().item_spacing.y = 1.0;
            match &row.info {
                Ok(info) => {
                    fact(ui, "Rate", &format!("{} Hz", info.sample_rate), tokens::muted());
                    let channels = if info.channels == 1 { "Mono" } else { "Stereo" };
                    let looping = if info.looping { ", loops" } else { "" };
                    fact(ui, "Channels", &format!("{channels}{looping}"), tokens::muted());
                }
                Err(e) => {
                    ui.label(RichText::new(e).color(tokens::error()));
                }
            }
            fact(ui, "Stored as", &stored_name(archive, row.id), tokens::muted());
            if self.uses.is_some() {
                let used = match users.len() {
                    0 => "Nothing".into(),
                    1 => "1 sound".into(),
                    n => format!("{n} sounds"),
                };
                let color = if users.len() > 1 { tokens::warning() } else { tokens::muted() };
                let response = fact(ui, "Used by", &used, color);
                if users.len() > 1 {
                    response.on_hover_text("Replacing this wave changes all of them.");
                }
                let list = egui::ScrollArea::vertical().id_salt("wave_users").auto_shrink(false);
                list.max_height(users_height).min_scrolled_height(users_height).show_rows(
                    ui,
                    theme::CONTROL,
                    users.len(),
                    |ui, range| {
                        for &i in &users[range] {
                            let row = theme::Row {
                                name: &archive.sounds[i].label,
                                selected: selection == Selection::Sound(i),
                                indent: 10.0,
                                ..Default::default()
                            };
                            if row.show(ui).clicked() {
                                open = Some(i);
                            }
                        }
                    },
                );
            }
        }

        let idle = self.job.is_none();
        let mut replace = false;
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.add_space(6.0);
                replace = theme::button_enabled(ui, idle && target.is_some(), "Replace WAV...")
                    .on_hover_text("Ctrl+H")
                    .on_disabled_hover_text("Pick the wave to replace in the list above.")
                    .clicked();
                if theme::button_enabled(ui, source.is_some(), "Export WAV...").on_hover_text("Ctrl+E").clicked()
                    && let Some(source) = source
                {
                    self.export_source(source);
                }
            });
            if let Selection::WaveArchive(war) = selection {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.add_space(6.0);
                    if theme::button_enabled(ui, idle && !self.rows.is_empty(), "Export All Waves...").clicked()
                        && let Some(folder) = pick_folder()
                    {
                        let uses = self.uses.clone();
                        self.start_job("Exporting waves".into(), self.rows.len(), &ctx, move |mut archive, progress| {
                            export_waves(&mut archive, uses, war, &folder, progress)
                        });
                    }
                });
            }
        });

        match load {
            Some(Source::Wave(id)) => self.load_wave(id, player),
            Some(Source::Sound(_)) => self.select(selection, None, true, &ctx),
            None => {}
        }
        if replace && let Some(id) = target {
            self.replace_wave(id, player, &ctx);
        } else if let Some(i) = open {
            self.select(Selection::Sound(i), None, self.auto_play, &ctx);
        }
    }
}

/// Checking or unchecking several sounds by dragging over their boxes.
struct CheckDrag {
    /// What was checked before, so that dragging back undoes it.
    before: HashSet<usize>,
    /// The row it started at.
    start: usize,
    check: bool,
}

/// How far a list moves in a frame while something is dragged past its edge.
fn edge_scroll(view: egui::Rect, y: f32, seconds: f32) -> f32 {
    let past = (view.top() - y).max(0.0) - (y - view.bottom()).max(0.0);
    (past * 12.0).clamp(-1500.0, 1500.0) * seconds
}

/// Room below a list for its buttons.
const FOOTER: f32 = 46.0;

/// A full-width list row with a note at its right edge. Returns whether it was clicked.
fn list_row(ui: &mut egui::Ui, selected: bool, name: &str, note: &str) -> bool {
    theme::Row { name, note, selected, ..Default::default() }.show(ui).clicked()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categories_come_from_the_labels() {
        let labels = ["SE_VOC_MA_JUMP"; 6].into_iter().chain(["SE_VOC_KO2_JUMP"; 5]).chain(["STRM_BGM_X"]);
        let found = find_categories(labels);
        let names: Vec<_> = found.iter().map(|c| (c.name.as_str(), c.count)).collect();
        assert_eq!(
            names,
            [("Music (BGM)", 1), ("Voices (VOC)", 11), ("Voice: Mario (MA)", 6), ("Voice: Toad 2 (KO2)", 5)]
        );
        assert!(found[0].matches("STRM_BGM_X") && !found[2].matches("SE_VOC_MAP_X"));
    }

    /// Needs the game's sound archive: set `JOOBITZ_BFSAR` and run with `--ignored`.
    #[test]
    #[ignore]
    fn exports_and_replaces_in_bulk() {
        let path = std::env::var("JOOBITZ_BFSAR").expect("JOOBITZ_BFSAR");
        let mut archive = BfsarArchive::open(&path).unwrap();
        let folder = std::env::temp_dir().join(format!("joobitz_sound_test_{}", std::process::id()));
        let (heard, raw) = (folder.join("heard"), folder.join("raw"));
        std::fs::create_dir_all(&heard).unwrap();
        std::fs::create_dir_all(&raw).unwrap();
        let sounds: Vec<usize> =
            (0..archive.sounds.len()).filter(|&i| archive.sounds[i].label.starts_with("SE_VOC_LEM_")).collect();
        let count = |dir: &Path| sound_files_in(dir).unwrap().len();

        let report = export_sounds(&mut archive, &sounds, false, &heard, &Progress::default());
        println!("{} {:?}", report.summary, report.problems);
        let skipped: usize = report.problems.values().map(Vec::len).sum();
        assert_eq!(count(&heard) + skipped, sounds.len());
        assert!(count(&heard) > sounds.len() / 2);

        let report = export_sounds(&mut archive, &sounds, true, &raw, &Progress::default());
        println!("{} {:?}", report.summary, report.problems);
        assert!(count(&raw) > 0);
        assert!(report.problems.keys().all(|p| p.contains("already exported")));
        assert!(raw.join("SE_VOC_LEM_JUMP.wav").exists() || sound_files_in(&raw).unwrap().iter().all(|f| {
            f.file_name().unwrap().to_string_lossy().starts_with("SE_VOC_LEM_")
        }));

        let files = sound_files_in(&raw).unwrap();
        let report = replace_from_files(archive.clone(), &files, &Progress::default());
        println!("{} {:?}", report.summary, report.problems);
        assert!(report.problems.is_empty());
        assert!(report.archive.unwrap().is_dirty() && !archive.is_dirty());

        // Every wave of an archive gets its own name, and each name leads back to its wave.
        let start = std::time::Instant::now();
        let uses = Arc::new(Uses::find(&mut archive));
        println!("found the uses in {:?}", start.elapsed());
        let war = uses.waves[sounds[0]].first().or(uses.waves[sounds[1]].first()).unwrap().0;
        let whole = folder.join("whole");
        std::fs::create_dir_all(&whole).unwrap();
        let report = export_waves(&mut archive, Some(uses.clone()), war, &whole, &Progress::default());
        let files = sound_files_in(&whole).unwrap();
        println!("{} {:?} {:?}", report.summary, report.problems, &files[..5.min(files.len())]);
        let failed: usize = report.problems.values().map(Vec::len).sum();
        let file_id = archive.wave_archives[war].file_id;
        assert_eq!(files.len() + failed, archive.get_war(file_id).unwrap().waves.len());
        let report = replace_from_files(archive.clone(), &files, &Progress::default());
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let mut replaced = report.archive.unwrap();
        for wave in 0..files.len() {
            let (old, new) = (decode(&mut archive, (war, wave)), decode(&mut replaced, (war, wave)));
            let (Ok(old), Ok(new)) = (old, new) else { continue };
            assert_eq!(old.channels[0].len(), new.channels[0].len(), "wave {wave} went elsewhere");
        }

        let files = sound_files_in(&heard).unwrap();
        let report = replace_from_files(archive, &files, &Progress::default());
        println!("by sound name: {} {:?}", report.summary, report.problems);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
