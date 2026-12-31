//! Nintendo Switch BFWAR (`FWAR`) wave archive reader & writer.

use crate::sarc::align_up;
use anyhow::{Context, Result, bail};

#[derive(Debug, Clone)]
pub struct BfwarFile {
    pub waves: Vec<Vec<u8>>,
}

impl BfwarFile {
    pub fn is_bfwar(data: &[u8]) -> bool {
        data.len() >= 0x40 && &data[0..4] == b"FWAR"
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if !Self::is_bfwar(data) {
            bail!("not a BFWAR file");
        }
        let r16 = |o: usize| -> Result<u16> {
            Ok(u16::from_le_bytes(
                data.get(o..o + 2).context("BFWAR EOF")?.try_into().unwrap(),
            ))
        };
        let r32 = |o: usize| -> Result<u32> {
            Ok(u32::from_le_bytes(
                data.get(o..o + 4).context("BFWAR EOF")?.try_into().unwrap(),
            ))
        };

        let sec_count = r16(0x10)? as usize;
        let mut info_off = 0usize;
        let mut file_off = 0usize;
        for i in 0..sec_count {
            let o = 0x14 + i * 12;
            let tid = r16(o)?;
            let off = r32(o + 4)? as usize;
            match tid {
                0x6800 => info_off = off,
                0x6801 => file_off = off,
                _ => {}
            }
        }
        if info_off == 0 || file_off == 0 {
            bail!("BFWAR missing INFO or FILE section");
        }

        let count = r32(info_off + 8)? as usize;
        let file_body = file_off + 8;
        let mut waves = Vec::with_capacity(count);
        for i in 0..count {
            // SizedReference (12 bytes): type_id(u16), pad(u16), offset(u32), size(u32)
            let ro = info_off + 12 + i * 12;
            let off = r32(ro + 4)? as usize;
            let sz = r32(ro + 8)? as usize;
            if off == u32::MAX as usize || sz == 0 {
                waves.push(Vec::new());
            } else {
                let start = file_body + off;
                let slice = data
                    .get(start..start + sz)
                    .with_context(|| format!("BFWAR wave[{i}] out of bounds"))?;
                waves.push(slice.to_vec());
            }
        }

        Ok(Self { waves })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        // Waves start at multiples of 0x40 from the start of the archive.
        let info_len = align_up(12 + 12 * self.waves.len(), 0x20);
        let base = 0x40 + info_len + 8;
        let mut file_body = Vec::new();
        let mut spans = Vec::with_capacity(self.waves.len());
        for w in &self.waves {
            if w.is_empty() {
                spans.push((u32::MAX, 0u32));
            } else {
                let start = align_up(base + file_body.len(), 0x40) - base;
                file_body.resize(start, 0);
                file_body.extend_from_slice(w);
                spans.push((start as u32, w.len() as u32));
            }
        }

        // INFO section
        let mut info = Vec::new();
        info.extend_from_slice(b"INFO");
        info.extend_from_slice(&0u32.to_le_bytes());
        info.extend_from_slice(&(self.waves.len() as u32).to_le_bytes());
        for &(off, sz) in &spans {
            info.extend_from_slice(&0x1F00u16.to_le_bytes());
            info.extend_from_slice(&0u16.to_le_bytes());
            info.extend_from_slice(&off.to_le_bytes());
            info.extend_from_slice(&sz.to_le_bytes());
        }
        let info_aligned = align_up(info.len(), 0x20);
        info.resize(info_aligned, 0);
        let info_sz = info.len() as u32;
        info[4..8].copy_from_slice(&info_sz.to_le_bytes());

        // FILE section
        let file_sz = (8 + file_body.len()) as u32;

        let info_off = 0x40u32;
        let file_off = info_off + info_sz;
        let total_sz = file_off + file_sz;

        let mut out = Vec::with_capacity(total_sz as usize);
        out.extend_from_slice(b"FWAR");
        out.extend_from_slice(&0xFEFFu16.to_le_bytes());
        out.extend_from_slice(&0x0040u16.to_le_bytes());
        out.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        out.extend_from_slice(&total_sz.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0x6800u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&info_off.to_le_bytes());
        out.extend_from_slice(&info_sz.to_le_bytes());
        out.extend_from_slice(&0x6801u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&file_off.to_le_bytes());
        out.extend_from_slice(&file_sz.to_le_bytes());
        out.resize(0x40, 0);
        out.extend_from_slice(&info);
        out.extend_from_slice(b"FILE");
        out.extend_from_slice(&file_sz.to_le_bytes());
        out.extend_from_slice(&file_body);
        out
    }
}
