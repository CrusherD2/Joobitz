//! Plays the archive's sounds offline, the way the game's player does.
//!
//! Sequences run tick by tick (tempo, waits, calls, loops, variables, conditions) and start notes,
//! which are then synthesized from the bank's waves: pitch from the key, the ADSHR envelope in 1 ms
//! steps, velocity and volume squared, and pan. Vibrato, portamento, filters and effect sends are
//! not rendered, and volume, pan and bend changes apply from the next note on.
//!
//! Ported from <https://github.com/CrusherD2/nsmbudx-music>.

use super::bank::{Adshr, Bank, Region, WaveId, WaveSoundFile};
use super::bfsar::{BfsarArchive, SoundDetail};
use super::bfwav::write_wav;
use super::sequence::{Arg, Command, decode, sequence_data};
use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

pub const RATE: u32 = 48000;
const MAX_SECONDS: f64 = 360.0;

pub struct RenderedSound {
    /// Interleaved stereo.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Loop start and end, in frames.
    pub looping: Option<(usize, usize)>,
}

struct Wave {
    channels: Vec<Vec<i16>>,
    rate: f64,
    loop_start: Option<usize>,
    samples: usize,
}

struct Voice {
    start: f64,
    end: Option<f64>,
    ticks_left: i32,
    wave: Rc<Wave>,
    /// Source samples per output sample.
    ratio: f64,
    gain: f32,
    pan: i32,
    adshr: Adshr,
}

impl Voice {
    fn natural_end(&self) -> f64 {
        self.start + self.wave.samples as f64 / (self.ratio * RATE as f64)
    }

    fn loop_span(&self) -> Option<(f64, f64)> {
        let start = self.wave.loop_start?;
        Some((self.start + start as f64 / (self.ratio * RATE as f64), self.natural_end()))
    }

    fn done(&self, now: f64) -> bool {
        match self.end {
            Some(end) => now >= end,
            None => self.ticks_left < 0 && self.wave.loop_start.is_none() && now >= self.natural_end(),
        }
    }
}

struct Performance {
    voices: Vec<Voice>,
    looping: Option<(f64, f64)>,
    end: f64,
    waves: Vec<WaveId>,
}

#[derive(Default)]
struct EnvelopeOverride {
    attack: Option<u8>,
    decay: Option<u8>,
    sustain: Option<u8>,
    hold: Option<u8>,
    release: Option<u8>,
}

struct Track {
    pc: usize,
    wait: i32,
    /// Voice that has to end before the track goes on.
    wait_voice: Option<usize>,
    active: bool,
    muted: bool,
    calls: Vec<usize>,
    loops: Vec<(usize, i32)>,
    note_wait: bool,
    volume: i32,
    volume2: i32,
    velocity_range: i32,
    pan: i32,
    transpose: i32,
    bend: i32,
    bend_range: i32,
    program: i32,
    bank: i32,
    condition: bool,
    envelope: EnvelopeOverride,
    vars: [i32; 16],
}

impl Track {
    fn new(pc: usize) -> Self {
        Self {
            pc,
            wait: 0,
            wait_voice: None,
            active: true,
            muted: false,
            calls: Vec::new(),
            loops: Vec::new(),
            note_wait: true,
            volume: 127,
            volume2: 127,
            velocity_range: 127,
            pan: 64,
            transpose: 0,
            bend: 0,
            bend_range: 2,
            program: 0,
            bank: 0,
            condition: true,
            envelope: EnvelopeOverride::default(),
            vars: [-1; 16],
        }
    }
}

struct Player<'a> {
    archive: &'a mut BfsarArchive,
    waves: HashMap<WaveId, Option<Rc<Wave>>>,
    banks: HashMap<u32, Option<Rc<Bank>>>,
    voices: Vec<Voice>,
    used: Vec<WaveId>,
}

impl Player<'_> {
    fn wave(&mut self, id: WaveId) -> Option<Rc<Wave>> {
        if let Some(w) = self.waves.get(&id) {
            return w.clone();
        }
        let file = self.archive.wave_archives.get(id.0).map(|w| w.file_id);
        let wave = file.and_then(|f| self.archive.decode_wave(f, id.1).ok()).map(|w| {
            Rc::new(Wave {
                rate: w.sample_rate as f64,
                loop_start: (w.looping && w.sample_count > w.loop_start).then_some(w.loop_start as usize),
                samples: w.channels.first().map_or(0, |c| c.len()),
                channels: w.channels,
            })
        });
        let wave = wave.filter(|w| w.samples > 0);
        self.waves.insert(id, wave.clone());
        wave
    }

    fn bank(&mut self, id: u32) -> Option<Rc<Bank>> {
        if let Some(b) = self.banks.get(&id) {
            return b.clone();
        }
        let bank = self
            .archive
            .bank_files
            .get(id as usize)
            .copied()
            .and_then(|f| self.archive.read_internal_file(f).ok())
            .and_then(|b| Bank::from_bytes(&b).ok())
            .map(Rc::new);
        self.banks.insert(id, bank.clone());
        bank
    }

    /// Starts a voice and returns its index.
    fn play(&mut self, id: WaveId, start: f64, semitones: f64, pitch: f64, gain: f32, pan: i32, adshr: Adshr) -> Option<usize> {
        let wave = self.wave(id)?;
        if !self.used.contains(&id) {
            self.used.push(id);
        }
        let ratio = 2f64.powf(semitones / 12.0) * pitch * wave.rate / RATE as f64;
        self.voices.push(Voice {
            start,
            end: None,
            ticks_left: -1,
            wave,
            ratio: ratio.max(1e-6),
            gain,
            pan: pan.clamp(0, 127),
            adshr,
        });
        Some(self.voices.len() - 1)
    }
}

fn variable<'v>(no: u8, player: &'v mut [i32; 16], global: &'v mut [i32; 16], track: &'v mut [i32; 16]) -> &'v mut i32 {
    match no {
        0..=15 => &mut player[no as usize],
        16..=31 => &mut global[no as usize - 16],
        _ => &mut track[(no as usize - 32) & 15],
    }
}

struct Sequencer<'a> {
    player: Player<'a>,
    data: &'a [u8],
    bank_ids: &'a [u32],
    track_flags: u32,
    tracks: BTreeMap<u8, Track>,
    opened: Vec<u8>,
    player_vars: [i32; 16],
    global_vars: [i32; 16],
    tempo: i32,
    timebase: i32,
    now: f64,
    looping: Option<(f64, f64)>,
    /// Loop of a held looping wave, which is how course music repeats.
    held_loop: Option<(f64, f64)>,
    /// When each track first reached each command.
    reached: HashMap<(u8, usize), f64>,
}

impl Sequencer<'_> {
    fn value(&mut self, arg: Arg, track: &mut Track) -> i32 {
        match arg {
            Arg::None => 0,
            Arg::Value(v) => v,
            Arg::Random(lo, hi) => (lo + hi).div_euclid(2),
            Arg::Variable(no) => *variable(no, &mut self.player_vars, &mut self.global_vars, &mut track.vars),
        }
    }

    fn note(&mut self, c: &Command, track: &mut Track) {
        let key = (c.op as i32 + track.transpose).clamp(0, 127);
        let velocity = c.first as i32 * track.velocity_range / 127;
        let length = self.value(c.arg, track);
        let bank = usize::try_from(track.bank)
            .ok()
            .and_then(|b| self.bank_ids.get(b).copied())
            .and_then(|id| self.player.bank(id));
        let mut voice = None;
        if let Some(bank) = bank.filter(|_| !track.muted)
            && let Some(region) = bank.region(track.program, key, velocity)
            && let Some(&id) = bank.waves.get(region.wave)
        {
            let semitones = (key - region.key as i32) as f64 + (track.bend * track.bend_range) as f64 / 128.0;
            let unit = |v: i32| v as f32 / 127.0;
            let volume = unit(track.volume) * unit(track.volume2);
            let gain = volume * volume * unit(velocity) * unit(velocity) * unit(region.volume as i32);
            let base = region.adshr.unwrap_or_default();
            let e = &track.envelope;
            let adshr = Adshr {
                attack: e.attack.unwrap_or(base.attack),
                decay: e.decay.unwrap_or(base.decay),
                sustain: e.sustain.unwrap_or(base.sustain),
                hold: e.hold.unwrap_or(base.hold),
                release: e.release.unwrap_or(base.release),
            };
            let pan = track.pan + region.pan as i32 - 64;
            voice = self.player.play(id, self.now, semitones, region.pitch as f64, gain, pan, adshr);
            if let Some(v) = voice {
                let v = &mut self.player.voices[v];
                v.ticks_left = if length > 0 { length } else { -1 };
                if length <= 0 && self.held_loop.is_none() {
                    self.held_loop = v.loop_span();
                }
            }
        }
        if track.note_wait {
            track.wait = length;
            if length == 0 {
                track.wait_voice = voice;
            }
        }
    }

    /// Called when an endless loop goes back to `target`. The loop of the first track, or of the only
    /// one left, is the sound's. Very short ones are repeated until they are worth listening to.
    fn mark_loop(&mut self, no: u8, target: usize) {
        const SHORTEST: f64 = 2.0;
        // The running track is not in `tracks`.
        if self.looping.is_none()
            && self.held_loop.is_none()
            && (no == 0 || self.tracks.values().all(|t| !t.active))
            && let Some(&start) = self.reached.get(&(no, target))
            && self.now - start >= SHORTEST
        {
            self.looping = Some((start, self.now));
        }
    }

    /// Runs a track until it has to wait.
    fn step(&mut self, no: u8, track: &mut Track) {
        let mut guard = 0;
        while track.active && track.wait <= 0 && track.wait_voice.is_none() {
            guard += 1;
            let command = decode(self.data, track.pc);
            // Stop a track that loops without waiting or runs off the data.
            let (Ok(c), true) = (command, guard <= 10000) else {
                track.active = false;
                return;
            };
            self.reached.entry((no, c.offset)).or_insert(self.now);
            track.pc += c.size;
            if c.conditional && !track.condition {
                continue;
            }
            let op = c.op;
            match op {
                0x00..=0x7F => self.note(&c, track),
                0x88 => {
                    let allowed = self.track_flags == 0 || self.track_flags >> (c.first & 31) & 1 != 0;
                    if allowed && c.first != no && !self.tracks.contains_key(&c.first) {
                        self.tracks.insert(c.first, Track::new(c.target));
                        self.opened.push(c.first);
                    }
                }
                0x89 => {
                    if c.target < c.offset && !c.conditional {
                        self.mark_loop(no, c.target);
                    }
                    track.pc = c.target;
                }
                0x8A => {
                    if track.calls.len() < 3 {
                        track.calls.push(track.pc);
                        track.pc = c.target;
                    }
                }
                0xFD => match track.calls.pop() {
                    Some(pc) => track.pc = pc,
                    None => track.active = false,
                },
                0xFF => track.active = false,
                0xFC => {
                    if let Some(&(pc, count)) = track.loops.last() {
                        match count {
                            0 => {
                                self.mark_loop(no, pc);
                                track.pc = pc;
                            }
                            1 => {
                                track.loops.pop();
                            }
                            _ => {
                                track.loops.last_mut().unwrap().1 -= 1;
                                track.pc = pc;
                            }
                        }
                    }
                }
                0xFB => track.envelope = EnvelopeOverride::default(),
                0xF0 if c.ex < 0xA0 => self.variable_command(&c, track),
                0xF0 | 0xFE => {}
                _ => {
                    let v = self.value(c.arg, track);
                    match op {
                        0x80 => track.wait = v.max(0),
                        0x81 => track.program = v,
                        0xD4 => track.loops.push((track.pc, v)),
                        0xE1 => self.tempo = v.max(1),
                        0xB0 => self.timebase = v.max(1),
                        0xC1 => track.volume = v,
                        0xD5 => track.volume2 = v,
                        0xC0 => track.pan = v,
                        0xC3 => track.transpose = v,
                        0xC4 => track.bend = v,
                        0xC5 => track.bend_range = v,
                        0xC7 => track.note_wait = v != 0,
                        0xDD => track.muted = v != 0,
                        0xB6 => track.bank = v,
                        0xB3 => track.velocity_range = v,
                        0xD0 => track.envelope.attack = Some(v.clamp(0, 127) as u8),
                        0xD1 => track.envelope.decay = Some(v.clamp(0, 127) as u8),
                        0xD2 => track.envelope.sustain = Some(v.clamp(0, 127) as u8),
                        0xD3 => track.envelope.release = Some(v.clamp(0, 127) as u8),
                        0xB1 => track.envelope.hold = Some(v.clamp(0, 127) as u8),
                        _ => {}
                    }
                }
            }
        }
    }

    fn variable_command(&mut self, c: &Command, track: &mut Track) {
        let v = self.value(c.arg, track);
        let slot = variable(c.first, &mut self.player_vars, &mut self.global_vars, &mut track.vars);
        let cur = *slot;
        let new = match c.ex {
            0x80 => v,
            0x81 => cur + v,
            0x82 => cur - v,
            0x83 => cur.wrapping_mul(v),
            0x84 => cur.checked_div(v).unwrap_or(cur),
            0x85 if v >= 0 => cur.checked_shl(v as u32).unwrap_or(0),
            0x85 => cur >> (-v).min(31),
            0x86 => v.div_euclid(2),
            0x87 => cur & v,
            0x88 => cur | v,
            0x89 => cur ^ v,
            0x8A => !v,
            0x8B => cur.checked_rem_euclid(v).unwrap_or(cur),
            _ => {
                track.condition = match c.ex {
                    0x90 => cur == v,
                    0x91 => cur >= v,
                    0x92 => cur > v,
                    0x93 => cur <= v,
                    0x94 => cur < v,
                    0x95 => cur != v,
                    _ => track.condition,
                };
                return;
            }
        };
        *slot = new as i16 as i32;
    }

    fn step_track(&mut self, no: u8) {
        // The track is taken out while it runs, so it can open others.
        let Some(mut track) = self.tracks.remove(&no) else { return };
        self.step(no, &mut track);
        self.tracks.insert(no, track);
    }

    fn run(mut self) -> Performance {
        // Voices still sounding, and how many voices have been looked at so far.
        let (mut live, mut seen) = (Vec::<usize>::new(), 0);
        while self.now < MAX_SECONDS {
            for no in self.tracks.keys().copied().collect::<Vec<_>>() {
                let track = self.tracks.get_mut(&no).unwrap();
                if !track.active {
                    continue;
                }
                if track.wait > 0 {
                    track.wait -= 1;
                    if track.wait > 0 {
                        continue;
                    }
                }
                if let Some(v) = track.wait_voice {
                    if !self.player.voices[v].done(self.now) {
                        continue;
                    }
                    track.wait_voice = None;
                }
                self.step_track(no);
            }
            while !self.opened.is_empty() {
                let no = self.opened.remove(0);
                self.step_track(no);
            }
            let tick = 60.0 / (self.tempo as f64 * self.timebase as f64);
            live.extend(seen..self.player.voices.len());
            seen = self.player.voices.len();
            live.retain(|&v| {
                let v = &mut self.player.voices[v];
                if v.end.is_none() && v.ticks_left > 0 {
                    v.ticks_left -= 1;
                    if v.ticks_left == 0 {
                        v.end = Some(self.now + tick);
                    }
                }
                !v.done(self.now)
            });
            if self.looping.is_none() && self.held_loop.is_some_and(|l| self.now >= l.1) {
                self.looping = self.held_loop;
            }
            let idle = live.is_empty() && self.tracks.values().all(|t| !t.active);
            if self.looping.is_some() || idle {
                break;
            }
            self.now += tick;
        }
        Performance {
            end: self.looping.map_or(self.now, |l| l.1),
            looping: self.looping,
            voices: self.player.voices,
            waves: self.player.used,
        }
    }
}

fn perform(archive: &mut BfsarArchive, index: usize) -> Result<Performance> {
    let sound = archive.sounds.get(index).context("no such sound")?;
    let (file_id, volume, detail) = (sound.file_id, sound.volume, sound.detail.clone());
    let mut player = Player {
        waves: HashMap::new(),
        banks: HashMap::new(),
        voices: Vec::new(),
        used: Vec::new(),
        archive,
    };
    match detail {
        SoundDetail::Sequence { banks, start, track_flags } => {
            let file = player.archive.read_internal_file(file_id)?;
            let data = sequence_data(&file)?;
            Ok(Sequencer {
                player,
                data,
                bank_ids: &banks,
                track_flags,
                tracks: BTreeMap::from([(0, Track::new(start as usize))]),
                opened: Vec::new(),
                player_vars: [-1; 16],
                global_vars: [-1; 16],
                tempo: 120,
                timebase: 48,
                now: 0.0,
                looping: None,
                held_loop: None,
                reached: HashMap::new(),
            }
            .run())
        }
        SoundDetail::Wave { index } => {
            let file = WaveSoundFile::from_bytes(&player.archive.read_internal_file(file_id)?)?;
            let sound = file
                .sounds
                .get(index as usize)
                .and_then(|s| s.as_ref())
                .with_context(|| format!("wave sound {index} is missing from file {file_id}"))?;
            let (mut looping, mut end) = (None, 0f64);
            for e in sound.tracks.iter().flatten() {
                let Some(note) = sound.notes.get(e.note) else { continue };
                let Some(&id) = file.waves.get(note.wave) else { continue };
                let Region { key, volume: level, pan, pitch, adshr, .. } = *note;
                let gain = level as f32 / 127.0 * (volume as f32 / 127.0);
                let pitch = pitch as f64 * sound.pitch as f64;
                let pan = sound.pan as i32 + pan as i32 - 64;
                let start = e.position as f64;
                let adshr = adshr.unwrap_or(sound.adshr);
                let Some(v) = player.play(id, start, 60.0 - key as f64, pitch, gain, pan, adshr) else {
                    continue;
                };
                let v = &mut player.voices[v];
                v.end = (e.length > 0.0).then_some(start + e.length as f64);
                if v.end.is_none() && looping.is_none() {
                    looping = v.loop_span();
                }
                end = end.max(v.end.unwrap_or(v.natural_end()));
            }
            Ok(Performance {
                end: looping.map_or(end.min(MAX_SECONDS), |l: (f64, f64)| l.1),
                looping,
                voices: player.voices,
                waves: player.used,
            })
        }
        SoundDetail::Stream => bail!("streamed sounds are separate files, not part of this archive"),
        SoundDetail::Unknown => bail!("unknown kind of sound"),
    }
}

impl RenderedSound {
    /// As a 16-bit WAV file, with the loop point.
    pub fn to_wav_bytes(&self) -> Vec<u8> {
        let samples: Vec<i16> = self.samples.iter().map(|s| (s.clamp(-1.0, 1.0) * 32767.0) as i16).collect();
        write_wav(&samples, 2, self.sample_rate, self.looping.map(|(a, b)| (a as u32, b as u32)))
    }
}

/// Waves a sound plays, as `(wave archive index, wave index)`, in the order they start.
pub fn waves_used(archive: &mut BfsarArchive, index: usize) -> Result<Vec<WaveId>> {
    Ok(perform(archive, index)?.waves)
}

/// Renders a sound the way the game plays it.
pub fn render(archive: &mut BfsarArchive, index: usize) -> Result<RenderedSound> {
    let p = perform(archive, index)?;
    if p.voices.is_empty() {
        bail!("this sound starts no notes (the game drives it from code)");
    }
    let rate = RATE as f64;
    let end = (p.end * rate).ceil() as usize;
    let total = end + if p.looping.is_none() { 2 * RATE as usize } else { 0 };
    let mut samples = vec![0f32; total * 2];
    for v in p.voices.iter().filter(|v| v.gain > 0.0) {
        mix_voice(v, &mut samples);
    }
    let Some(last) = samples.iter().rposition(|s| s.abs() > 1e-4) else {
        bail!("this sound is silent (its waves are empty, or the game sets its volume while playing)");
    };
    let mut looping = None;
    match p.looping {
        Some((a, _)) => looping = Some((((a * rate) as usize).min(end.saturating_sub(1)), end)),
        None => {
            // Drop the silence after the last audible sample.
            samples.truncate((last / 2 + RATE as usize / 100).min(total) * 2);
        }
    }
    Ok(RenderedSound { samples, sample_rate: RATE, looping })
}

fn mix_voice(v: &Voice, out: &mut [f32]) {
    let total = out.len() / 2;
    let start = (v.start * RATE as f64).round() as usize;
    if start >= total {
        return;
    }
    let note_end = v.end.map(|e| (e * RATE as f64).round() as usize);
    let limit = note_end.map_or(total, |e| total.min(e + 4 * RATE as usize));
    let w = &v.wave;
    let left = &w.channels[0];
    let right = w.channels.get(1).unwrap_or(left);
    let pan = v.pan as f32 / 127.0;
    let gains = [(2.0 * (1.0 - pan)).min(1.0) * v.gain, (2.0 * pan).min(1.0) * v.gain];
    let note_ms = note_end.map(|e| e.saturating_sub(start) * 1000 / RATE as usize);
    let mut envelope = Envelope::new(v.adshr, note_ms);
    let per_ms = RATE as usize / 1000;
    let (mut from, mut to) = (envelope.next(), envelope.next());
    for (n, frame) in out[start * 2..limit.max(start) * 2].chunks_exact_mut(2).enumerate() {
        if n > 0 && n % per_ms == 0 {
            (from, to) = (to, envelope.next());
            if envelope.finished() && from < 1e-5 {
                break;
            }
        }
        let mut pos = n as f64 * v.ratio;
        let mut i = pos as usize;
        let next = match w.loop_start {
            Some(ls) => {
                if i >= w.samples {
                    pos = ls as f64 + (pos - ls as f64) % (w.samples - ls) as f64;
                    i = (pos as usize).min(w.samples - 1);
                }
                if i + 1 >= w.samples { ls } else { i + 1 }
            }
            None if i + 1 >= w.samples => break,
            None => i + 1,
        };
        let frac = (pos - i as f64) as f32;
        let level = (from + (to - from) * (n % per_ms) as f32 / per_ms as f32) / 32768.0;
        for (c, pcm) in [left, right].into_iter().enumerate() {
            let s = pcm[i] as f32 * (1.0 - frac) + pcm[next] as f32 * frac;
            frame[c] += s * level * gains[c];
        }
    }
}

/// The game's envelope, one gain per millisecond, computed in units of 0.1 dB: attack multiplies
/// -90.4 dB towards 0, hold stays there, decay falls to the sustain level, release falls to silence.
struct Envelope {
    ms: usize,
    note_ms: Option<usize>,
    attack: f64,
    attack_ms: usize,
    hold_ms: usize,
    decay: f64,
    release: f64,
    sustain: f64,
    level: f64,
}

const SILENCE: f64 = -904.0;

impl Envelope {
    fn new(a: Adshr, note_ms: Option<usize>) -> Self {
        const FAST_ATTACK: [u8; 19] =
            [0, 1, 5, 14, 26, 38, 51, 63, 73, 84, 92, 100, 109, 116, 123, 127, 132, 137, 143];
        let speed = |v: u8| match v {
            127.. => 65535.0,
            126 => 24.0,
            0..50 => (v as f64 * 2.0 + 1.0) / 128.0 / 5.0,
            _ => 60.0 / (126.0 - v as f64) / 5.0,
        };
        let x = if a.attack < 109 { 255 - a.attack } else { FAST_ATTACK[127 - a.attack.min(127) as usize] };
        let attack = (x as f64 / 256.0).powf(0.2);
        let attack_ms = if attack <= 0.0 { 0.0 } else { ((1.0 / 32.0 / 904.0f64).ln() / attack.ln()).floor() };
        let sustain = if a.sustain > 0 { 400.0 * (a.sustain as f64 / 127.0).log10() } else { -723.0 };
        let hold = a.hold as usize + 1;
        Self {
            ms: 0,
            note_ms,
            attack,
            attack_ms: attack_ms.max(0.0) as usize,
            hold_ms: (hold * hold / 4).max(1),
            decay: speed(a.decay),
            release: speed(a.release),
            sustain: sustain.max(-723.0),
            level: SILENCE,
        }
    }

    fn finished(&self) -> bool {
        self.note_ms.is_some_and(|n| self.ms > n)
    }

    fn next(&mut self) -> f32 {
        if self.note_ms.is_some_and(|n| self.ms >= n) {
            self.level -= self.release;
        } else if self.ms < self.attack_ms {
            self.level *= self.attack;
        } else if self.ms < self.attack_ms + self.hold_ms {
            self.level = 0.0;
        } else {
            self.level = (self.level - self.decay).max(self.sustain);
        }
        self.ms += 1;
        if self.level <= SILENCE { 0.0 } else { 10f64.powf(self.level / 200.0) as f32 }
    }
}
