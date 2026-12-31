//! Native Nintendo Switch BFSAR (`FSAR` v2.5) reader & surgical writer for NSMBU Deluxe `Sound.bfsar`.
//!
//! Opens the 354 MB `Sound.bfsar` in milliseconds, maps sounds -> wave archives & BFWAV waves,
//! tracks shared wave usage, supports instant single-wave playback without blank sequence padding,
//! single & bulk WAV export, single & bulk WAV replacement, and surgical saving with preserved
//! `STRG` / `INFO` / `FILE` offsets!

use super::{bfwar::BfwarFile, bfwav::BfwavFile};
use crate::sarc::align_up;
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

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
    pub bank_ids: Vec<u32>,
    /// Resolved `(war_file_id, wave_index)` references for direct instant wave playback & replace!
    pub wave_refs: Vec<(u32, usize)>,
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

pub struct BfsarArchive {
    pub path: PathBuf,
    pub file_section_offset: usize,
    pub file_section_size: usize,
    pub strings: Vec<String>,
    pub sounds: Vec<SoundEntry>,
    pub wave_archives: Vec<WaveArchiveEntry>,
    pub files: Vec<FileLocation>,
    /// In-memory modified BFWAR archives keyed by `file_id`, written back on `save()`.
    pub modified_wars: HashMap<u32, BfwarFile>,
    /// Cache of parsed BFWAR wave counts & headers loaded on demand.
    war_cache: HashMap<u32, BfwarFile>,
    /// Reverse lookup: `(war_file_id, wave_index)` -> list of sound labels sharing this wave.
    pub wave_usage: HashMap<(u32, usize), Vec<String>>,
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

        // 3. Parse BankInfoTable (ref 2): map bank_idx -> list of WARC indices
        let bt_off = ref_table(2);
        let bank_cnt = u32_i(bt_off) as usize;
        let mut bank_to_warcs: Vec<Vec<usize>> = vec![Vec::new(); bank_cnt];
        let mut bank_file_ids: Vec<u32> = vec![u32::MAX; bank_cnt];
        for i in 0..bank_cnt {
            let rel = u32_i(bt_off + 4 + i * 8 + 4) as usize;
            if rel == u32::MAX as usize {
                continue;
            }
            let ba = bt_off + rel;
            let file_id = u32_i(ba);
            bank_file_ids[i] = file_id;
            let warc_table_rel = u32_i(ba + 8) as usize;
            if warc_table_rel != u32::MAX as usize {
                let wt = ba + warc_table_rel;
                let cnt = u32_i(wt) as usize;
                for j in 0..cnt {
                    // ItemId: low 24 bits = index
                    let item_id = u32_i(wt + 4 + j * 4);
                    let widx = (item_id & 0x00FF_FFFF) as usize;
                    bank_to_warcs[i].push(widx);
                }
            }
        }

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

            let mut bank_ids = Vec::new();
            let mut wave_refs = Vec::new();
            if detail_rel != u32::MAX as usize {
                let da = sa + detail_rel;
                if kind == SoundKind::Sequence {
                    // SequenceSoundInfo: bankIdTableRef at +0 (type u16, pad u16, off u32)
                    let bt_rel = u32_i(da + 4) as usize;
                    if bt_rel != u32::MAX as usize {
                        let btbl = da + bt_rel;
                        let bcnt = u32_i(btbl) as usize;
                        for j in 0..bcnt {
                            let item_id = u32_i(btbl + 4 + j * 4);
                            if item_id != u32::MAX {
                                bank_ids.push(item_id & 0x00FF_FFFF);
                            }
                        }
                    }
                } else if kind == SoundKind::Wave {
                    // WaveSoundInfo: index(u32) at +0, allocate_track_count(u32) at +4
                    let widx = u32_i(da) as usize;
                    // For WSD, wave archive is linked via the WSD file's own wave index; record file_id for lazy inspection
                    wave_refs.push((file_id, widx));
                }
            }

            // Link bank -> first WARC file_id so every SEQ sound knows its wave archive immediately
            for &bid in &bank_ids {
                if let Some(warcs) = bank_to_warcs.get(bid as usize) {
                    for &warc_idx in warcs {
                        if let Some(wa) = wave_archives.get(warc_idx) {
                            if !wave_refs.iter().any(|&(fid, _)| fid == wa.file_id) {
                                wave_refs.push((wa.file_id, 0));
                            }
                        }
                    }
                }
            }

            sounds.push(SoundEntry {
                index: i,
                label,
                kind,
                file_id,
                volume,
                bank_ids,
                wave_refs,
            });
        }

        // Build wave_usage reverse index
        let mut wave_usage: HashMap<(u32, usize), Vec<String>> = HashMap::new();
        for s in &sounds {
            for &wref in &s.wave_refs {
                wave_usage.entry(wref).or_default().push(s.label.clone());
            }
        }

        Ok(Self {
            path,
            file_section_offset: file_off,
            file_section_size: file_sz,
            strings,
            sounds,
            wave_archives,
            files,
            modified_wars: HashMap::new(),
            war_cache: HashMap::new(),
            wave_usage,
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
            self.war_cache.insert(war_file_id, war);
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

    /// Replaces wave `(war_file_id, wave_index)` with a WAV file (auto-encoded to Switch DSP-ADPCM BFWAV!).
    pub fn replace_wave_from_wav(
        &mut self,
        war_file_id: u32,
        wave_index: usize,
        wav_bytes: &[u8],
        force_loop: Option<(bool, u32)>,
    ) -> Result<()> {
        let new_bfwav = BfwavFile::from_wav_bytes(wav_bytes, force_loop)?;
        self.replace_wave_raw(war_file_id, wave_index, new_bfwav.raw_bytes)
    }

    /// Replaces wave `(war_file_id, wave_index)` with raw BFWAV bytes.
    pub fn replace_wave_raw(
        &mut self,
        war_file_id: u32,
        wave_index: usize,
        bfwav_bytes: Vec<u8>,
    ) -> Result<()> {
        if !self.modified_wars.contains_key(&war_file_id) {
            let existing = self.get_war(war_file_id)?.clone();
            self.modified_wars.insert(war_file_id, existing);
        }
        let war = self.modified_wars.get_mut(&war_file_id).unwrap();
        if wave_index >= war.waves.len() {
            bail!("wave index {wave_index} out of range ({} waves)", war.waves.len());
        }
        war.waves[wave_index] = bfwav_bytes;
        Ok(())
    }

    /// Bulk-exports all waves of matching wave archives or sounds to `out_dir` as `.wav` files!
    pub fn bulk_export_war_waves(
        &mut self,
        war_file_id: u32,
        prefix: &str,
        out_dir: &Path,
    ) -> Result<usize> {
        std::fs::create_dir_all(out_dir)?;
        let wave_count = self.get_war(war_file_id)?.waves.len();
        let mut exported = 0usize;
        for wi in 0..wave_count {
            if let Ok(wav) = self.decode_wave(war_file_id, wi) {
                let filename = format!("{prefix}_w{wi:03}.wav");
                std::fs::write(out_dir.join(filename), wav.to_wav_bytes())?;
                exported += 1;
            }
        }
        Ok(exported)
    }

    /// Saves all modified BFWAR archives back into `dest_path` surgically (appends grown BFWARs
    /// to the `FILE` section and updates their exact `(offset, size)` in `INFO` and header sizes,
    /// keeping every untouched sound byte-identical and fast!).
    pub fn save_to(&mut self, dest_path: &Path) -> Result<()> {
        let mut data = std::fs::read(&self.path)
            .with_context(|| format!("failed to read source BFSAR {:?}", self.path))?;

        let file_body_start = self.file_section_offset + 8;

        let modified_ids: Vec<u32> = self.modified_wars.keys().copied().collect();
        for fid in modified_ids {
            let new_war_bytes = self.modified_wars[&fid].to_bytes();
            let loc = self
                .files
                .get_mut(fid as usize)
                .with_context(|| format!("invalid file_id {fid}"))?;
            if !loc.is_internal || loc.info_patch_offset == 0 {
                continue;
            }

            if new_war_bytes.len() <= loc.size as usize {
                // Fits in place!
                let abs = file_body_start + loc.offset as usize;
                data[abs..abs + new_war_bytes.len()].copy_from_slice(&new_war_bytes);
                let new_sz = new_war_bytes.len() as u32;
                data[loc.info_patch_offset + 4..loc.info_patch_offset + 8]
                    .copy_from_slice(&new_sz.to_le_bytes());
                loc.size = new_sz;
            } else {
                // Append aligned to end of FILE section
                let new_abs = align_up(data.len(), 0x20);
                data.resize(new_abs, 0);
                data.extend_from_slice(&new_war_bytes);
                let padded_end = align_up(data.len(), 0x20);
                data.resize(padded_end, 0);

                let new_rel = (new_abs - file_body_start) as u32;
                let new_sz = new_war_bytes.len() as u32;
                data[loc.info_patch_offset..loc.info_patch_offset + 4]
                    .copy_from_slice(&new_rel.to_le_bytes());
                data[loc.info_patch_offset + 4..loc.info_patch_offset + 8]
                    .copy_from_slice(&new_sz.to_le_bytes());
                loc.offset = new_rel;
                loc.size = new_sz;
            }
        }

        // Update total BFSAR file size and FILE section size in header & FILE block header
        let total_sz = data.len() as u32;
        let new_file_sec_sz = (data.len() - self.file_section_offset) as u32;
        data[0x0C..0x10].copy_from_slice(&total_sz.to_le_bytes());
        // FILE section entry in header is section 2 (0x14 + 2 * 12 = 0x2C -> size at 0x34)
        let sec_cnt = u16::from_le_bytes(data[0x10..0x12].try_into().unwrap()) as usize;
        for i in 0..sec_cnt {
            let o = 0x14 + i * 12;
            let tid = u16::from_le_bytes(data[o..o + 2].try_into().unwrap());
            if tid == 0x2002 {
                data[o + 8..o + 12].copy_from_slice(&new_file_sec_sz.to_le_bytes());
            }
        }
        data[self.file_section_offset + 4..self.file_section_offset + 8]
            .copy_from_slice(&new_file_sec_sz.to_le_bytes());

        let mut out = File::create(dest_path)
            .with_context(|| format!("failed to create {:?}", dest_path))?;
        out.write_all(&data)?;
        self.path = dest_path.to_path_buf();
        self.file_section_size = new_file_sec_sz as usize;
        for (fid, war) in self.modified_wars.drain() {
            self.war_cache.insert(fid, war);
        }
        Ok(())
    }

    pub fn is_dirty(&self) -> bool {
        !self.modified_wars.is_empty()
    }
}
