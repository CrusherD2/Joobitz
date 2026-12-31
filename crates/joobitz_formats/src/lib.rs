//! Core NSMBU Deluxe file format library for Joobitz.
//!
//! Supports:
//! - Yaz0 decompression & compression (`.Nin_NX_NVN.szs`)
//! - SARC archive reading & writing (with Switch 4096-byte GPU pool alignment)
//! - Switch BFRES v8.1.1 reading & writing (FMDL, FSKL, FVTX, FSHP, FMAT, FSKA, FMAA, FBVS, `_RLT`, Patricia `_DIC`)
//! - Embedded Switch BNTX reading & writing (Tegra X1 Block Linear swizzle/deswizzle, BC1..BC7/RGBA8, mipmaps)
//! - Switch BFSHA v7.0.0 (`Wii_UBER.Nin_NX_NVN.bfsha`) shader model / option / uniform inspector
//! - Native Skeleton Axis Alignment & Z-up/Y-up fixer (`skeleton_fix`)
//! - Native Switch BFSAR v2.5 / BFWAR / BFWAV / DSP-ADPCM audio studio engine
//! - Lossless `.jbtz` Blender <-> Joobitz exchange schema

pub mod audio;
pub mod bfres;
pub mod bfsha;
pub mod bntx;
pub mod exchange;
pub mod patricia;
pub mod sarc;
pub mod yaz0;

use anyhow::{Context, Result};
use bfres::BfresFile;
use bfsha::BfshaFile;
use sarc::SarcArchive;
use std::path::Path;

/// A loaded NSMBU Deluxe asset package (typically a `.Nin_NX_NVN.szs` SARC containing
/// `output.bfres` and optionally `Wii_UBER.Nin_NX_NVN.bfsha`, or a standalone `.bfres`).
#[derive(Debug, Clone)]
pub struct NsmbuPackage {
    pub is_szs_compressed: bool,
    pub sarc: Option<SarcArchive>,
    pub bfres_entry_name: String,
    pub bfres: BfresFile,
    pub bfsha_entry_name: Option<String>,
    pub bfsha: Option<BfshaFile>,
}

impl NsmbuPackage {
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())
            .with_context(|| format!("failed to read {:?}", path.as_ref()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() >= 4 && &bytes[0..4] == b"FRES" {
            let bfres = BfresFile::from_bytes(bytes)?;
            return Ok(Self {
                is_szs_compressed: false,
                sarc: None,
                bfres_entry_name: "output.bfres".to_string(),
                bfres,
                bfsha_entry_name: None,
                bfsha: None,
            });
        }
        let (sarc, is_szs) = SarcArchive::from_szs_or_sarc(bytes)?;
        let bfres_entry = sarc
            .entries
            .iter()
            .find(|e| e.data.len() >= 4 && &e.data[0..4] == b"FRES")
            .context("SARC archive contains no BFRES file")?;
        let bfres_entry_name = bfres_entry.name.clone();
        let bfres = BfresFile::from_bytes(&bfres_entry.data)?;

        let mut bfsha_entry_name = None;
        let mut bfsha = None;
        if let Some(sh) = sarc
            .entries
            .iter()
            .find(|e| BfshaFile::is_bfsha(&e.data))
        {
            bfsha_entry_name = Some(sh.name.clone());
            bfsha = BfshaFile::from_bytes(&sh.data).ok();
        }

        Ok(Self {
            is_szs_compressed: is_szs,
            sarc: Some(sarc),
            bfres_entry_name,
            bfres,
            bfsha_entry_name,
            bfsha,
        })
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let bfres_bytes = self.bfres.to_bytes()?;
        if let Some(ref sarc) = self.sarc {
            let mut out_sarc = sarc.clone();
            out_sarc.set(self.bfres_entry_name.clone(), bfres_bytes);
            if let (Some(name), Some(sh)) = (&self.bfsha_entry_name, &self.bfsha) {
                out_sarc.set(name.clone(), sh.raw_bytes.clone());
            }
            if self.is_szs_compressed {
                Ok(out_sarc.to_szs_bytes())
            } else {
                Ok(out_sarc.to_bytes())
            }
        } else {
            Ok(bfres_bytes)
        }
    }

    pub fn save_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_bytes()?;
        std::fs::write(path.as_ref(), bytes)
            .with_context(|| format!("failed to write {:?}", path.as_ref()))?;
        Ok(())
    }
}
