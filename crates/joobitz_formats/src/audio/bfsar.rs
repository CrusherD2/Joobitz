//! Switch `Sound.bfsar` (`FSAR` v2.5) reader and writer.
//!
//! Only the header, names and tables are read when opening, so the 354 MB archive opens at once.
//! Saving lays the FILE block out again and copies every untouched file as it is.

use super::{bfwar::BfwarFile, bfwav::BfwavFile};
use crate::sarc::align_up;
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Little-endian reads shared by the sound formats.
#[derive(Clone, Copy)]
pub(super) struct Bytes<'a>(pub &'a [u8]);

impl Bytes<'_> {
    fn array<const N: usize>(self, at: usize) -> Result<[u8; N]> {
        self.0
            .get(at..at.saturating_add(N))
            .map(|b| b.try_into().unwrap())
            .with_context(|| format!("sound data ends before {at:#x}"))
    }

    pub fn u8(self, at: usize) -> Result<u8> {
        Ok(self.array::<1>(at)?[0])
    }

    pub fn u16(self, at: usize) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array(at)?))
    }

    pub fn u32(self, at: usize) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array(at)?))
    }

    pub fn f32(self, at: usize) -> Result<f32> {
        Ok(f32::from_le_bytes(self.array(at)?))
    }

    /// A reference: its type, and its target (stored relative to `base`) unless it is empty.
    pub fn reference(self, at: usize, base: usize) -> Result<(u16, Option<usize>)> {
        let offset = self.u32(at + 4)?;
        Ok((self.u16(at)?, (offset != u32::MAX).then_some(base + offset as usize)))
    }

    /// A counted table of references relative to the table.
    pub fn reference_table(self, table: usize) -> Result<Vec<(u16, Option<usize>)>> {
        (0..self.u32(table)? as usize).map(|i| self.reference(table + 4 + 8 * i, table)).collect()
    }

    /// Offset and size of a block listed in the file header.
    pub fn block(self, kind: u16) -> Result<Option<(usize, usize)>> {
        for i in 0..self.u16(0x10)? as usize {
            let at = 0x14 + 12 * i;
            if self.u16(at)? == kind {
                return Ok(Some((self.u32(at + 4)? as usize, self.u32(at + 8)? as usize)));
            }
        }
        Ok(None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoundKind {
    Sequence,
    Wave,
    Stream,
    Unknown(u16),
}

impl SoundKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Sequence => "SEQ",
            Self::Wave => "WSD",
            Self::Stream => "STRM",
            Self::Unknown(_) => "UNK",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SoundEntry {
    pub index: usize,
    pub label: String,
    pub kind: SoundKind,
    pub file_id: u32,
    pub volume: u8,
    pub detail: SoundDetail,
}

#[derive(Debug, Clone)]
pub enum SoundDetail {
    Sequence { banks: Vec<u32>, start: u32, track_flags: u32 },
    Wave { index: u32 },
    Stream,
    Unknown,
}

#[derive(Debug, Clone)]
pub struct WaveArchiveEntry {
    pub index: usize,
    pub label: String,
    pub file_id: u32,
    pub wave_count: u32,
}

#[derive(Debug, Clone)]
pub struct FileLocation {
    pub file_id: u32,
    /// Relative to `file_section_offset + 8` inside the BFSAR.
    pub offset: u32,
    pub size: u32,
    /// Offset of the `(offset, size)` pair inside the BFSAR `INFO` section for surgical patching.
    pub info_patch_offset: usize,
    pub is_internal: bool,
}

/// Cheap to clone: wave archives are shared, so a clone can be used on another thread.
#[derive(Clone)]
pub struct BfsarArchive {
    pub path: PathBuf,
    pub file_section_offset: usize,
    pub file_section_size: usize,
    pub strings: Vec<String>,
    pub sounds: Vec<SoundEntry>,
    pub wave_archives: Vec<WaveArchiveEntry>,
    /// File id of each bank.
    pub bank_files: Vec<u32>,
    pub files: Vec<FileLocation>,
    /// In-memory modified BFWAR archives keyed by `file_id`, written back on `save()`.
    pub modified_wars: HashMap<u32, Arc<BfwarFile>>,
    /// Cache of parsed BFWAR wave counts & headers loaded on demand.
    war_cache: HashMap<u32, Arc<BfwarFile>>,
}

impl BfsarArchive {
    /// Opens a Switch `Sound.bfsar` lazily (reads only Header + STRG + INFO, ~1 MB, in <20 ms!).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path).with_context(|| format!("failed to open {:?}", path))?;
        let mut hdr = [0u8; 0x40];
        f.read_exact(&mut hdr)?;
        if &hdr[0..4] != b"FSAR" {
            bail!("not a BFSAR file");
        }
        let r16_h = |o: usize| u16::from_le_bytes(hdr[o..o + 2].try_into().unwrap());
        let r32_h = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());

        let sec_cnt = r16_h(0x10) as usize;
        let mut strg_off = 0usize;
        let mut strg_sz = 0usize;
        let mut info_off = 0usize;
        let mut info_sz = 0usize;
        let mut file_off = 0usize;
        let mut file_sz = 0usize;
        for i in 0..sec_cnt {
            let o = 0x14 + i * 12;
            let tid = r16_h(o);
            let off = r32_h(o + 4) as usize;
            let sz = r32_h(o + 8) as usize;
            match tid {
                0x2000 => {
                    strg_off = off;
                    strg_sz = sz;
                }
                0x2001 => {
                    info_off = off;
                    info_sz = sz;
                }
                0x2002 => {
                    file_off = off;
                    file_sz = sz;
                }
                _ => {}
            }
        }
        if strg_off == 0 || info_off == 0 || file_off == 0 {
            bail!("BFSAR missing STRG, INFO, or FILE section");
        }

        // Read STRG & INFO into memory (~700 KB total)
        let mut strg = vec![0u8; strg_sz];
        f.seek(SeekFrom::Start(strg_off as u64))?;
        f.read_exact(&mut strg)?;

        let mut info = vec![0u8; info_sz];
        f.seek(SeekFrom::Start(info_off as u64))?;
        f.read_exact(&mut info)?;

        // Parse STRG string table
        let st_rel = u32::from_le_bytes(strg[12..16].try_into().unwrap()) as usize;
        let st_abs = 8 + st_rel;
        let str_cnt = u32::from_le_bytes(strg[st_abs..st_abs + 4].try_into().unwrap()) as usize;
        let mut strings = Vec::with_capacity(str_cnt);
        for i in 0..str_cnt {
            let eo = st_abs + 4 + i * 12;
            let off = u32::from_le_bytes(strg[eo + 4..eo + 8].try_into().unwrap()) as usize;
            let len = u32::from_le_bytes(strg[eo + 8..eo + 12].try_into().unwrap()) as usize;
            let slice = strg.get(st_abs + off..st_abs + off + len).unwrap_or(&[]);
            let s = String::from_utf8_lossy(slice)
                .trim_end_matches('\0')
                .to_string();
            strings.push(s);
        }

        let u16_i = |o: usize| -> u16 {
            info.get(o..o + 2)
                .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
                .unwrap_or(0)
        };
        let u32_i = |o: usize| -> u32 {
            info.get(o..o + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .unwrap_or(0)
        };

        // INFO body starts at offset 8 with 8 References:
        // 0: SoundInfoTable, 1: SoundGroupInfoTable, 2: BankInfoTable,
        // 3: WaveArchiveInfoTable, 4: GroupInfoTable, 5: PlayerInfoTable, 6: FileInfoTable
        let ref_table = |idx: usize| -> usize { 8 + u32_i(8 + idx * 8 + 4) as usize };

        // 1. Parse FileInfoTable (ref 6)
        let ft_off = ref_table(6);
        let file_cnt = u32_i(ft_off) as usize;
        let mut files = Vec::with_capacity(file_cnt);
        for i in 0..file_cnt {
            let rel = u32_i(ft_off + 4 + i * 8 + 4) as usize;
            if rel == u32::MAX as usize {
                files.push(FileLocation {
                    file_id: i as u32,
                    offset: 0,
                    size: 0,
                    info_patch_offset: 0,
                    is_internal: false,
                });
                continue;
            }
            let fi_abs = ft_off + rel;
            let loc_type = u16_i(fi_abs);
            let loc_rel = u32_i(fi_abs + 4) as usize;
            if loc_type == 0x220C && loc_rel != u32::MAX as usize {
                let int_abs = fi_abs + loc_rel;
                // InternalFileInfo (0x220C) starts with a SizedReference (12 bytes):
                // +0: type_id(u16=0x1F00), pad(u16), +4: offset(u32), +8: size(u32)
                let off = u32_i(int_abs + 4);
                let sz = u32_i(int_abs + 8);
                files.push(FileLocation {
                    file_id: i as u32,
                    offset: off,
                    size: sz,
                    info_patch_offset: info_off + int_abs + 4,
                    is_internal: true,
                });
            } else {
                files.push(FileLocation {
                    file_id: i as u32,
                    offset: 0,
                    size: 0,
                    info_patch_offset: 0,
                    is_internal: false,
                });
            }
        }

        // 2. Parse WaveArchiveInfoTable (ref 3)
        let wat_off = ref_table(3);
        let war_cnt = u32_i(wat_off) as usize;
        let mut wave_archives = Vec::with_capacity(war_cnt);
        for i in 0..war_cnt {
            let rel = u32_i(wat_off + 4 + i * 8 + 4) as usize;
            if rel == u32::MAX as usize {
                continue;
            }
            let wa_abs = wat_off + rel;
            let file_id = u32_i(wa_abs);
            let _load_indiv = info.get(wa_abs + 4).copied().unwrap_or(0);
            let flags = u32_i(wa_abs + 8);
            let mut label = format!("WARC_{i:03}");
            let mut wave_count = 0u32;
            let mut cursor = wa_abs + 12;
            if (flags & 1) != 0 {
                let sid = u32_i(cursor) as usize;
                if let Some(s) = strings.get(sid) {
                    if !s.is_empty() {
                        label = s.clone();
                    }
                }
                cursor += 4;
            }
            if (flags & 2) != 0 {
                wave_count = u32_i(cursor);
            }
            wave_archives.push(WaveArchiveEntry {
                index: i,
                label,
                file_id,
                wave_count,
            });
        }

        // 3. Parse BankInfoTable (ref 2)
        let bt_off = ref_table(2);
        let bank_files = (0..u32_i(bt_off) as usize)
            .map(|i| match u32_i(bt_off + 4 + i * 8 + 4) {
                u32::MAX => u32::MAX,
                rel => u32_i(bt_off + rel as usize),
            })
            .collect();

        // 4. Parse SoundInfoTable (ref 0)
        let st_off = ref_table(0);
        let sound_cnt = u32_i(st_off) as usize;
        let mut sounds = Vec::with_capacity(sound_cnt);
        for i in 0..sound_cnt {
            let rel = u32_i(st_off + 4 + i * 8 + 4) as usize;
            if rel == u32::MAX as usize {
                continue;
            }
            let sa = st_off + rel;
            let file_id = u32_i(sa);
            let _player_id = u32_i(sa + 4);
            let volume = info.get(sa + 8).copied().unwrap_or(127);
            let detail_type = u16_i(sa + 12);
            let detail_rel = u32_i(sa + 16) as usize;
            let flags = u32_i(sa + 20);

            let mut label = format!("SOUND_{i:04}");
            if (flags & 1) != 0 {
                let sid = u32_i(sa + 24) as usize;
                if let Some(s) = strings.get(sid) {
                    if !s.is_empty() {
                        label = s.clone();
                    }
                }
            }

            let kind = match detail_type {
                0x2201 => SoundKind::Stream,
                0x2202 => SoundKind::Wave,
                0x2203 => SoundKind::Sequence,
                other => SoundKind::Unknown(other),
            };

            let da = sa + detail_rel;
            let detail = match kind {
                _ if detail_rel == u32::MAX as usize => SoundDetail::Unknown,
                SoundKind::Sequence => {
                    let banks = match u32_i(da + 4) {
                        u32::MAX => Vec::new(),
                        rel => {
                            let table = da + rel as usize;
                            (0..u32_i(table) as usize).map(|j| u32_i(table + 4 + j * 4) & 0xFF_FFFF).collect()
                        }
                    };
                    // Option 0 is where the sequence starts.
                    let start = if u32_i(da + 12) & 1 != 0 { u32_i(da + 16) } else { 0 };
                    SoundDetail::Sequence { banks, start, track_flags: u32_i(da + 8) }
                }
                SoundKind::Wave => SoundDetail::Wave { index: u32_i(da) },
                SoundKind::Stream => SoundDetail::Stream,
                SoundKind::Unknown(_) => SoundDetail::Unknown,
            };

            sounds.push(SoundEntry {
                index: i,
                label,
                kind,
                file_id,
                volume,
                detail,
            });
        }

        Ok(Self {
            path,
            file_section_offset: file_off,
            file_section_size: file_sz,
            strings,
            sounds,
            wave_archives,
            bank_files,
            files,
            modified_wars: HashMap::new(),
            war_cache: HashMap::new(),
        })
    }

    /// Reads raw bytes for an internal file by `file_id`.
    pub fn read_internal_file(&self, file_id: u32) -> Result<Vec<u8>> {
        let loc = self
            .files
            .get(file_id as usize)
            .with_context(|| format!("invalid BFSAR file_id {file_id}"))?;
        if !loc.is_internal || loc.size == 0 {
            bail!("BFSAR file_id {file_id} is not an internal file");
        }
        let mut f = File::open(&self.path)?;
        let abs = (self.file_section_offset + 8 + loc.offset as usize) as u64;
        f.seek(SeekFrom::Start(abs))?;
        let mut buf = vec![0u8; loc.size as usize];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Loads (or returns cached/modified) `BfwarFile` for `war_file_id`.
    pub fn get_war(&mut self, war_file_id: u32) -> Result<&BfwarFile> {
        if self.modified_wars.contains_key(&war_file_id) {
            return Ok(&self.modified_wars[&war_file_id]);
        }
        if !self.war_cache.contains_key(&war_file_id) {
            let bytes = self.read_internal_file(war_file_id)?;
            let war = BfwarFile::from_bytes(&bytes)?;
            self.war_cache.insert(war_file_id, Arc::new(war));
        }
        Ok(&self.war_cache[&war_file_id])
    }

    /// Decodes a specific wave `(war_file_id, wave_index)` into a `BfwavFile` ready for instant playback or export.
    pub fn decode_wave(&mut self, war_file_id: u32, wave_index: usize) -> Result<BfwavFile> {
        let war = self.get_war(war_file_id)?;
        let bytes = war
            .waves
            .get(wave_index)
            .with_context(|| format!("wave[{wave_index}] out of range in WARC file {war_file_id}"))?;
        BfwavFile::from_bytes(bytes)
    }

    /// Replaces a wave with a WAV or BFWAV file. A WAV takes over the channel count and loop setting
    /// of the wave it replaces, which is what the game's sound data expects.
    pub fn replace_wave(&mut self, war_file_id: u32, wave_index: usize, file: &[u8]) -> Result<()> {
        if BfwavFile::is_bfwav(file) {
            BfwavFile::from_bytes(file)?;
            return self.replace_wave_raw(war_file_id, wave_index, file.to_vec());
        }
        let old = self.decode_wave(war_file_id, wave_index).ok();
        let new = BfwavFile::from_wav_bytes(file, old.as_ref())?;
        self.replace_wave_raw(war_file_id, wave_index, new.raw_bytes)
    }

    /// Replaces wave `(war_file_id, wave_index)` with raw BFWAV bytes.
    pub fn replace_wave_raw(
        &mut self,
        war_file_id: u32,
        wave_index: usize,
        bfwav_bytes: Vec<u8>,
    ) -> Result<()> {
        if !self.modified_wars.contains_key(&war_file_id) {
            self.get_war(war_file_id)?;
            self.modified_wars.insert(war_file_id, self.war_cache[&war_file_id].clone());
        }
        let war = Arc::make_mut(self.modified_wars.get_mut(&war_file_id).unwrap());
        if wave_index >= war.waves.len() {
            bail!("wave index {wave_index} out of range ({} waves)", war.waves.len());
        }
        war.waves[wave_index] = bfwav_bytes;
        Ok(())
    }

    /// Writes the archive with all replaced waves. The old file stays in place until the new one is
    /// complete.
    pub fn save_to(&mut self, dest_path: &Path) -> Result<()> {
        let mut source = File::open(&self.path)
            .with_context(|| format!("failed to read source BFSAR {:?}", self.path))?;
        let body = self.file_section_offset + 8;
        let mut head = vec![0u8; body];
        source.read_exact(&mut head)?;

        // Files keep their order and start at multiples of 0x40, like in the game's archive.
        let mut order: Vec<usize> = (0..self.files.len()).filter(|&i| self.files[i].is_internal && self.files[i].offset != u32::MAX).collect();
        order.sort_by_key(|&i| self.files[i].offset);
        let mut files = self.files.clone();
        let mut end = body;
        let mut replaced = HashMap::new();
        for &i in &order {
            let f = &mut files[i];
            if let Some(war) = self.modified_wars.get(&f.file_id) {
                let bytes = war.to_bytes();
                f.size = bytes.len() as u32;
                replaced.insert(i, bytes);
            }
            let start = align_up(end, 0x40);
            f.offset = u32::try_from(start - body).context("the archive would pass 4 GB")?;
            end = start + f.size as usize;
            head[f.info_patch_offset..f.info_patch_offset + 4].copy_from_slice(&f.offset.to_le_bytes());
            head[f.info_patch_offset + 4..f.info_patch_offset + 8].copy_from_slice(&f.size.to_le_bytes());
        }
        let total = u32::try_from(end).context("the archive would pass 4 GB")?;
        let section = (end - self.file_section_offset) as u32;
        head[0x0C..0x10].copy_from_slice(&total.to_le_bytes());
        for i in 0..Bytes(&head).u16(0x10)? as usize {
            let at = 0x14 + i * 12;
            if Bytes(&head).u16(at)? == 0x2002 {
                head[at + 8..at + 12].copy_from_slice(&section.to_le_bytes());
            }
        }
        head[body - 4..].copy_from_slice(&section.to_le_bytes());

        let temp = dest_path.with_extension("bfsar.tmp");
        let write = || -> Result<()> {
            let mut out = BufWriter::with_capacity(1 << 20, File::create(&temp)?);
            out.write_all(&head)?;
            let mut at = body;
            let mut buf = Vec::new();
            for &i in &order {
                let start = body + files[i].offset as usize;
                out.write_all(&[0; 0x40][..start - at])?;
                let bytes = match replaced.get(&i) {
                    Some(b) => b,
                    None => {
                        let old = &self.files[i];
                        buf.resize(old.size as usize, 0);
                        source.seek(SeekFrom::Start((body + old.offset as usize) as u64))?;
                        source.read_exact(&mut buf)?;
                        &buf
                    }
                };
                out.write_all(bytes)?;
                at = start + bytes.len();
            }
            out.into_inner()?.sync_all()?;
            drop(source);
            std::fs::rename(&temp, dest_path)?;
            Ok(())
        };
        if let Err(e) = write() {
            let _ = std::fs::remove_file(&temp);
            return Err(e.context(format!("failed to write {}", dest_path.display())));
        }
        self.files = files;
        self.path = dest_path.to_path_buf();
        self.file_section_size = section as usize;
        self.war_cache.extend(self.modified_wars.drain());
        Ok(())
    }

    pub fn is_dirty(&self) -> bool {
        !self.modified_wars.is_empty()
    }
}
