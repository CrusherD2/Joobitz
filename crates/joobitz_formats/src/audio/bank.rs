//! Banks (`FBNK`) and wave sound data (`FWSD`): which wave a sound plays, and how.
//!
//! Instrument -> key regions -> velocity regions. Every level is reached through a "chooser":
//! 0x6000 direct, 0x6001 ranges with upper bounds, 0x6002 one entry per value.

use super::bfsar::Bytes;
use anyhow::{Context, Result, bail};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Adshr {
    pub attack: u8,
    pub decay: u8,
    pub sustain: u8,
    pub hold: u8,
    pub release: u8,
}

impl Default for Adshr {
    fn default() -> Self {
        Self { attack: 127, decay: 127, sustain: 127, hold: 0, release: 127 }
    }
}

#[derive(Debug, Clone)]
pub struct Region {
    /// Index into the file's wave table.
    pub wave: usize,
    pub key: u8,
    pub volume: u8,
    pub pan: u8,
    pub pitch: f32,
    pub adshr: Option<Adshr>,
}

/// `(wave archive index, wave index)`.
pub type WaveId = (usize, usize);

struct VelocityRegion {
    lo: i32,
    hi: i32,
    region: Region,
}

struct KeyRegion {
    lo: i32,
    hi: i32,
    velocities: Vec<VelocityRegion>,
}

pub struct Bank {
    pub waves: Vec<WaveId>,
    instruments: Vec<Vec<KeyRegion>>,
}

pub struct WaveEvent {
    pub position: f32,
    pub length: f32,
    pub note: usize,
}

pub struct WaveSound {
    pub pan: u8,
    pub pitch: f32,
    pub adshr: Adshr,
    pub tracks: Vec<Vec<WaveEvent>>,
    pub notes: Vec<Region>,
}

pub struct WaveSoundFile {
    pub waves: Vec<WaveId>,
    pub sounds: Vec<Option<WaveSound>>,
}

/// Offset of the u32 for `bit` in the option field at `at`.
fn option_slot(r: Bytes, at: usize, bit: u32) -> Result<Option<usize>> {
    let flags = r.u32(at)?;
    if flags & (1 << bit) == 0 {
        return Ok(None);
    }
    Ok(Some(at + 4 + 4 * (flags & ((1 << bit) - 1)).count_ones() as usize))
}

fn read_adshr(r: Bytes, owner: usize, options: usize) -> Result<Option<Adshr>> {
    let Some(slot) = option_slot(r, options, 9)? else {
        return Ok(None);
    };
    let reference = owner + r.u32(slot)? as usize;
    let Some(a) = r.reference(reference, reference)?.1 else {
        return Ok(None);
    };
    Ok(Some(Adshr {
        attack: r.u8(a)?,
        decay: r.u8(a + 1)?,
        sustain: r.u8(a + 2)?,
        hold: r.u8(a + 3)?,
        release: r.u8(a + 4)?,
    }))
}

fn read_region(r: Bytes, at: usize) -> Result<Region> {
    let byte = |bit, default| -> Result<u8> {
        option_slot(r, at + 4, bit)?.map_or(Ok(default), |s| r.u8(s))
    };
    Ok(Region {
        wave: r.u32(at)? as usize,
        key: byte(0, 60)?,
        volume: byte(1, 127)?,
        pan: byte(2, 64)?,
        pitch: option_slot(r, at + 4, 3)?.map_or(Ok(1.0), |s| r.f32(s))?,
        adshr: read_adshr(r, at, at + 4)?,
    })
}

/// Entries of the chooser referenced at `at`: `(low, high, item type, item offset)`.
fn chooser(r: Bytes, at: usize) -> Result<Vec<(i32, i32, u16, usize)>> {
    let (kind, Some(table)) = r.reference(at, at)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    match kind {
        0x6000 => {
            if let (t, Some(o)) = r.reference(table, table)? {
                out.push((0, 127, t, o));
            }
        }
        0x6001 => {
            let n = r.u32(table)? as usize;
            let refs = table + ((4 + n + 3) & !3);
            let mut lo = 0;
            for k in 0..n {
                let hi = r.u8(table + 4 + k)? as i32;
                if let (t, Some(o)) = r.reference(refs + 8 * k, table)? {
                    out.push((lo, hi, t, o));
                }
                lo = hi + 1;
            }
        }
        0x6002 => {
            let (lo, hi) = (r.u8(table)? as i32, r.u8(table + 1)? as i32);
            for k in 0..(hi - lo + 1).max(0) {
                if let (t, Some(o)) = r.reference(table + 4 + 8 * k as usize, table)? {
                    out.push((lo + k, lo + k, t, o));
                }
            }
        }
        _ => {}
    }
    Ok(out)
}

fn wave_table(r: Bytes, info: usize) -> Result<Vec<WaveId>> {
    let Some(table) = r.reference(info, info)?.1 else {
        return Ok(Vec::new());
    };
    (0..r.u32(table)? as usize)
        .map(|k| {
            let at = table + 4 + 8 * k;
            Ok(((r.u32(at)? & 0xFF_FFFF) as usize, r.u32(at + 4)? as usize))
        })
        .collect()
}

impl Bank {
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.get(..4) != Some(b"FBNK") {
            bail!("not a bank (FBNK) file");
        }
        let r = Bytes(data);
        let info = r.block(0x5800)?.context("bank has no INFO block")?.0 + 8;
        let mut instruments = Vec::new();
        if let Some(table) = r.reference(info + 8, info)?.1 {
            for (kind, at) in r.reference_table(table)? {
                let mut keys = Vec::new();
                if let (0x5900, Some(at)) = (kind, at) {
                    for (lo, hi, kind, key) in chooser(r, at)? {
                        // Some banks point straight at a velocity region.
                        let entries = if kind == 0x5901 {
                            chooser(r, key)?
                        } else {
                            vec![(0, 127, kind, key)]
                        };
                        let mut velocities = Vec::new();
                        for (lo, hi, kind, at) in entries {
                            if kind == 0x5902 {
                                velocities.push(VelocityRegion { lo, hi, region: read_region(r, at)? });
                            }
                        }
                        keys.push(KeyRegion { lo, hi, velocities });
                    }
                }
                instruments.push(keys);
            }
        }
        Ok(Self { waves: wave_table(r, info)?, instruments })
    }

    pub fn region(&self, program: i32, key: i32, velocity: i32) -> Option<&Region> {
        let keys = self.instruments.get(usize::try_from(program).ok()?)?;
        keys.iter()
            .filter(|k| (k.lo..=k.hi).contains(&key))
            .flat_map(|k| &k.velocities)
            .find(|v| (v.lo..=v.hi).contains(&velocity))
            .map(|v| &v.region)
    }
}

impl WaveSoundFile {
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.get(..4) != Some(b"FWSD") {
            bail!("not a wave sound (FWSD) file");
        }
        let r = Bytes(data);
        let info = r.block(0x6800)?.context("wave sound file has no INFO block")?.0 + 8;
        let mut sounds = Vec::new();
        if let Some(table) = r.reference(info + 8, info)?.1 {
            for (_, at) in r.reference_table(table)? {
                sounds.push(at.map(|at| read_wave_sound(r, at)).transpose()?);
            }
        }
        Ok(Self { waves: wave_table(r, info)?, sounds })
    }
}

fn read_wave_sound(r: Bytes, at: usize) -> Result<WaveSound> {
    let info = r.reference(at, at)?.1.context("wave sound has no info")?;
    let mut tracks = Vec::new();
    if let Some(table) = r.reference(at + 8, at)?.1 {
        for track in r.reference_table(table)?.into_iter().filter_map(|(_, t)| t) {
            let mut events = Vec::new();
            if let Some(table) = r.reference(track, track)?.1 {
                for e in r.reference_table(table)?.into_iter().filter_map(|(_, e)| e) {
                    events.push(WaveEvent {
                        position: r.f32(e)?,
                        length: r.f32(e + 4)?,
                        note: r.u32(e + 8)? as usize,
                    });
                }
            }
            tracks.push(events);
        }
    }
    let mut notes = Vec::new();
    if let Some(table) = r.reference(at + 16, at)?.1 {
        for n in r.reference_table(table)?.into_iter().filter_map(|(_, n)| n) {
            notes.push(read_region(r, n)?);
        }
    }
    Ok(WaveSound {
        pan: option_slot(r, info, 0)?.map_or(Ok(64), |s| r.u8(s))?,
        pitch: option_slot(r, info, 1)?.map_or(Ok(1.0), |s| r.f32(s))?,
        adshr: read_adshr(r, info, info)?.unwrap_or_default(),
        tracks,
        notes,
    })
}
