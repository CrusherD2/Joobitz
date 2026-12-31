//! Nintendo SARC archive reader and writer (Switch little-endian and Wii U big-endian).

use crate::yaz0;
use anyhow::{Context, Result, bail};

#[derive(Debug, Clone)]
pub struct SarcEntry {
    pub name: String,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct SarcArchive {
    pub big_endian: bool,
    pub hash_key: u32,
    pub entries: Vec<SarcEntry>,
}

impl Default for SarcArchive {
    fn default() -> Self {
        Self {
            big_endian: false,
            hash_key: 0x65,
            entries: Vec::new(),
        }
    }
}

pub fn sarc_hash(name: &str, key: u32) -> u32 {
    let mut h = 0u32;
    for b in name.as_bytes() {
        h = h.wrapping_mul(key).wrapping_add(*b as u32);
    }
    h
}

impl SarcArchive {
    pub fn is_sarc(data: &[u8]) -> bool {
        data.len() >= 20 && &data[0..4] == b"SARC"
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if !Self::is_sarc(data) {
            bail!("not a SARC archive");
        }
        let big_endian = match &data[6..8] {
            [0xFE, 0xFF] => true,
            [0xFF, 0xFE] => false,
            bom => bail!("invalid SARC BOM: {bom:02X?}"),
        };
        let r_u16 = |off: usize| -> Result<u16> {
            let b: [u8; 2] = data
                .get(off..off + 2)
                .context("SARC EOF")?
                .try_into()
                .unwrap();
            Ok(if big_endian {
                u16::from_be_bytes(b)
            } else {
                u16::from_le_bytes(b)
            })
        };
        let r_u32 = |off: usize| -> Result<u32> {
            let b: [u8; 4] = data
                .get(off..off + 4)
                .context("SARC EOF")?
                .try_into()
                .unwrap();
            Ok(if big_endian {
                u32::from_be_bytes(b)
            } else {
                u32::from_le_bytes(b)
            })
        };

        let header_len = r_u16(4)? as usize;
        let data_offset = r_u32(12)? as usize;
        let sfat_off = header_len;
        if data.get(sfat_off..sfat_off + 4) != Some(b"SFAT") {
            bail!("missing SFAT header in SARC");
        }
        let sfat_hdr_len = r_u16(sfat_off + 4)? as usize;
        let node_count = r_u16(sfat_off + 6)? as usize;
        let hash_key = r_u32(sfat_off + 8)?;

        let nodes_off = sfat_off + sfat_hdr_len;
        let sfnt_off = nodes_off + node_count * 16;
        if data.get(sfnt_off..sfnt_off + 4) != Some(b"SFNT") {
            bail!("missing SFNT header in SARC");
        }
        let sfnt_hdr_len = r_u16(sfnt_off + 4)? as usize;
        let names_off = sfnt_off + sfnt_hdr_len;

        let mut entries = Vec::with_capacity(node_count);
        for i in 0..node_count {
            let noff = nodes_off + i * 16;
            let name_hash = r_u32(noff)?;
            let flags_and_name = r_u32(noff + 4)?;
            let start = r_u32(noff + 8)? as usize;
            let end = r_u32(noff + 12)? as usize;

            let name = if (flags_and_name & 0x0100_0000) != 0 {
                let rel = ((flags_and_name & 0x00FF_FFFF) as usize) * 4;
                let s_start = names_off + rel;
                let s_end = data[s_start..]
                    .iter()
                    .position(|&b| b == 0)
                    .map(|p| s_start + p)
                    .context("unterminated SARC entry name")?;
                String::from_utf8_lossy(&data[s_start..s_end]).into_owned()
            } else {
                format!("0x{name_hash:08X}")
            };

            let abs_start = data_offset + start;
            let abs_end = data_offset + end;
            let slice = data
                .get(abs_start..abs_end)
                .with_context(|| format!("SARC entry {name:?} out of bounds"))?;
            entries.push(SarcEntry {
                name,
                data: slice.to_vec(),
            });
        }

        Ok(Self {
            big_endian,
            hash_key,
            entries,
        })
    }

    pub fn from_szs_or_sarc(bytes: &[u8]) -> Result<(Self, bool)> {
        if yaz0::is_yaz0(bytes) {
            let dec = yaz0::decompress(bytes)?;
            Ok((Self::from_bytes(&dec)?, true))
        } else {
            Ok((Self::from_bytes(bytes)?, false))
        }
    }

    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.entries
            .iter()
            .find(|e| e.name == name)
            .map(|e| e.data.as_slice())
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut Vec<u8>> {
        self.entries
            .iter_mut()
            .find(|e| e.name == name)
            .map(|e| &mut e.data)
    }

    pub fn set(&mut self, name: impl Into<String>, data: Vec<u8>) {
        let name = name.into();
        if let Some(e) = self.entries.iter_mut().find(|e| e.name == name) {
            e.data = data;
        } else {
            self.entries.push(SarcEntry { name, data });
        }
    }

    /// Computes Nintendo-compatible alignment for a file inside SARC.
    fn entry_alignment(entry: &SarcEntry) -> usize {
        if entry.data.len() >= 16 {
            let m = &entry.data[0..4];
            if m == b"FRES" || m == b"FSHA" || m == b"BNTX" {
                // Switch BFRES/BFSHA/BNTX GPU pools require 4096-byte (0x1000) alignment.
                return 0x1000;
            }
            if m == b"SARC" || m == b"Yaz0" {
                return 0x2000;
            }
        }
        if entry.name.ends_with(".bfres")
            || entry.name.ends_with(".bfsha")
            || entry.name.ends_with(".bntx")
        {
            return 0x1000;
        }
        0x80
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let be = self.big_endian;
        let w_u16 = |buf: &mut Vec<u8>, v: u16| {
            buf.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
        };
        let w_u32 = |buf: &mut Vec<u8>, v: u32| {
            buf.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
        };

        // SFAT nodes MUST be sorted ascending by name hash for binary search on Switch.
        let mut indexed: Vec<(u32, usize)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| (sarc_hash(&e.name, self.hash_key), i))
            .collect();
        indexed.sort_by_key(|&(h, i)| (h, i));

        // Build SFNT string table.
        let mut sfnt_strings = Vec::new();
        let mut name_offsets = Vec::with_capacity(indexed.len());
        for &(_, idx) in &indexed {
            let off = sfnt_strings.len();
            name_offsets.push(off);
            sfnt_strings.extend_from_slice(self.entries[idx].name.as_bytes());
            sfnt_strings.push(0);
            while sfnt_strings.len() % 4 != 0 {
                sfnt_strings.push(0);
            }
        }

        let header_size = 0x14usize;
        let sfat_size = 0x0C + indexed.len() * 16;
        let sfnt_size = 0x08 + sfnt_strings.len();
        let raw_data_start = header_size + sfat_size + sfnt_size;

        let max_align = indexed
            .iter()
            .map(|&(_, idx)| Self::entry_alignment(&self.entries[idx]))
            .max()
            .unwrap_or(0x100)
            .max(0x100);
        let data_offset = align_up(raw_data_start, max_align);

        // Lay out entry data offsets relative to data_offset.
        let mut rel_spans = Vec::with_capacity(indexed.len());
        let mut cur = 0usize;
        for &(_, idx) in &indexed {
            let align = Self::entry_alignment(&self.entries[idx]);
            cur = align_up(cur, align);
            let start = cur;
            cur += self.entries[idx].data.len();
            rel_spans.push((start, cur));
        }
        let total_size = data_offset + cur;

        let mut out = Vec::with_capacity(total_size);
        // SARC header (0x14 bytes)
        out.extend_from_slice(b"SARC");
        w_u16(&mut out, 0x0014);
        out.extend_from_slice(if be { &[0xFE, 0xFF] } else { &[0xFF, 0xFE] });
        w_u32(&mut out, total_size as u32);
        w_u32(&mut out, data_offset as u32);
        w_u16(&mut out, 0x0100); // version 1.0
        w_u16(&mut out, 0x0000);

        // SFAT header (0x0C bytes)
        out.extend_from_slice(b"SFAT");
        w_u16(&mut out, 0x000C);
        w_u16(&mut out, indexed.len() as u16);
        w_u32(&mut out, self.hash_key);

        // SFAT nodes (16 bytes each)
        for (i, &(hash, _)) in indexed.iter().enumerate() {
            w_u32(&mut out, hash);
            let name_attr = 0x0100_0000u32 | ((name_offsets[i] / 4) as u32);
            w_u32(&mut out, name_attr);
            w_u32(&mut out, rel_spans[i].0 as u32);
            w_u32(&mut out, rel_spans[i].1 as u32);
        }

        // SFNT header + string table
        out.extend_from_slice(b"SFNT");
        w_u16(&mut out, 0x0008);
        w_u16(&mut out, 0x0000);
        out.extend_from_slice(&sfnt_strings);

        // Pad to data_offset
        out.resize(data_offset, 0);

        // Write file payloads
        for (i, &(_, idx)) in indexed.iter().enumerate() {
            let abs_start = data_offset + rel_spans[i].0;
            out.resize(abs_start, 0);
            out.extend_from_slice(&self.entries[idx].data);
        }

        out
    }

    pub fn to_szs_bytes(&self) -> Vec<u8> {
        let sarc = self.to_bytes();
        yaz0::compress_with_alignment(&sarc, 0x1000)
    }
}

pub fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    (v + align - 1) & !(align - 1)
}
