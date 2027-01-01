//! Switch BNTX texture archive reader & writer with Tegra X1 Block Linear swizzle/deswizzle
//! and BC1/BC2/BC3/BC4/BC5/BC7/RGBA8 encoding & decoding.

use crate::patricia::build_res_dic;
use crate::sarc::align_up;
use anyhow::{Context, Result, bail};
use image::{DynamicImage, RgbaImage, imageops::FilterType};
use image_dds::{ImageFormat, Mipmaps, Quality, Surface};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tegra_swizzle::surface::{self, BlockDim};
use tegra_swizzle::{block_height_mip0, div_round_up, mip_block_height};

/// Common Switch BNTX surface formats (`(format_code << 8) | type_code`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BntxFormat {
    R8Unorm,
    R8G8Unorm,
    R8G8B8A8Unorm,
    R8G8B8A8Srgb,
    Bc1Unorm,
    Bc1Srgb,
    Bc2Unorm,
    Bc2Srgb,
    Bc3Unorm,
    Bc3Srgb,
    Bc4Unorm,
    Bc4Snorm,
    Bc5Unorm,
    Bc5Snorm,
    Bc7Unorm,
    Bc7Srgb,
    /// Can only be read.
    Astc4x4Unorm,
    Astc4x4Srgb,
    Unknown(u32),
}

impl BntxFormat {
    pub fn from_raw(raw: u32) -> Self {
        match raw {
            0x0201 => Self::R8Unorm,
            0x0901 => Self::R8G8Unorm,
            0x0B01 => Self::R8G8B8A8Unorm,
            0x0B06 => Self::R8G8B8A8Srgb,
            0x1A01 => Self::Bc1Unorm,
            0x1A06 => Self::Bc1Srgb,
            0x1B01 => Self::Bc2Unorm,
            0x1B06 => Self::Bc2Srgb,
            0x1C01 => Self::Bc3Unorm,
            0x1C06 => Self::Bc3Srgb,
            0x1D01 => Self::Bc4Unorm,
            0x1D02 => Self::Bc4Snorm,
            0x1E01 => Self::Bc5Unorm,
            0x1E02 => Self::Bc5Snorm,
            0x2001 => Self::Bc7Unorm,
            0x2006 => Self::Bc7Srgb,
            0x2D01 => Self::Astc4x4Unorm,
            0x2D06 => Self::Astc4x4Srgb,
            other => Self::Unknown(other),
        }
    }

    pub fn to_raw(self) -> u32 {
        match self {
            Self::R8Unorm => 0x0201,
            Self::R8G8Unorm => 0x0901,
            Self::R8G8B8A8Unorm => 0x0B01,
            Self::R8G8B8A8Srgb => 0x0B06,
            Self::Bc1Unorm => 0x1A01,
            Self::Bc1Srgb => 0x1A06,
            Self::Bc2Unorm => 0x1B01,
            Self::Bc2Srgb => 0x1B06,
            Self::Bc3Unorm => 0x1C01,
            Self::Bc3Srgb => 0x1C06,
            Self::Bc4Unorm => 0x1D01,
            Self::Bc4Snorm => 0x1D02,
            Self::Bc5Unorm => 0x1E01,
            Self::Bc5Snorm => 0x1E02,
            Self::Bc7Unorm => 0x2001,
            Self::Bc7Srgb => 0x2006,
            Self::Astc4x4Unorm => 0x2D01,
            Self::Astc4x4Srgb => 0x2D06,
            Self::Unknown(v) => v,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::R8Unorm => "R8_UNORM",
            Self::R8G8Unorm => "RG8_UNORM",
            Self::R8G8B8A8Unorm => "RGBA8_UNORM",
            Self::R8G8B8A8Srgb => "RGBA8_SRGB",
            Self::Bc1Unorm => "BC1_UNORM (DXT1)",
            Self::Bc1Srgb => "BC1_SRGB (DXT1)",
            Self::Bc2Unorm => "BC2_UNORM (DXT3)",
            Self::Bc2Srgb => "BC2_SRGB (DXT3)",
            Self::Bc3Unorm => "BC3_UNORM (DXT5)",
            Self::Bc3Srgb => "BC3_SRGB (DXT5)",
            Self::Bc4Unorm => "BC4_UNORM",
            Self::Bc4Snorm => "BC4_SNORM",
            Self::Bc5Unorm => "BC5_UNORM",
            Self::Bc5Snorm => "BC5_SNORM",
            Self::Bc7Unorm => "BC7_UNORM",
            Self::Bc7Srgb => "BC7_SRGB",
            Self::Astc4x4Unorm => "ASTC_4x4_UNORM",
            Self::Astc4x4Srgb => "ASTC_4x4_SRGB",
            Self::Unknown(_) => "UNKNOWN",
        }
    }

    pub fn is_srgb(self) -> bool {
        matches!(
            self,
            Self::R8G8B8A8Srgb
                | Self::Bc1Srgb
                | Self::Bc2Srgb
                | Self::Bc3Srgb
                | Self::Bc7Srgb
                | Self::Astc4x4Srgb
        )
    }

    pub fn block_dim_and_bpp(self) -> Option<(BlockDim, u32)> {
        match self {
            Self::R8Unorm => Some((BlockDim::uncompressed(), 1)),
            Self::R8G8Unorm => Some((BlockDim::uncompressed(), 2)),
            Self::R8G8B8A8Unorm | Self::R8G8B8A8Srgb => Some((BlockDim::uncompressed(), 4)),
            Self::Bc1Unorm | Self::Bc1Srgb | Self::Bc4Unorm | Self::Bc4Snorm => {
                Some((BlockDim::block_4x4(), 8))
            }
            Self::Bc2Unorm
            | Self::Bc2Srgb
            | Self::Bc3Unorm
            | Self::Bc3Srgb
            | Self::Bc5Unorm
            | Self::Bc5Snorm
            | Self::Bc7Unorm
            | Self::Bc7Srgb
            | Self::Astc4x4Unorm
            | Self::Astc4x4Srgb => Some((BlockDim::block_4x4(), 16)),
            Self::Unknown(_) => None,
        }
    }

    pub fn to_image_dds(self) -> Option<ImageFormat> {
        match self {
            Self::R8Unorm => Some(ImageFormat::R8Unorm),
            Self::R8G8Unorm => Some(ImageFormat::Rg8Unorm),
            Self::R8G8B8A8Unorm => Some(ImageFormat::Rgba8Unorm),
            Self::R8G8B8A8Srgb => Some(ImageFormat::Rgba8UnormSrgb),
            Self::Bc1Unorm => Some(ImageFormat::BC1RgbaUnorm),
            Self::Bc1Srgb => Some(ImageFormat::BC1RgbaUnormSrgb),
            Self::Bc2Unorm => Some(ImageFormat::BC2RgbaUnorm),
            Self::Bc2Srgb => Some(ImageFormat::BC2RgbaUnormSrgb),
            Self::Bc3Unorm => Some(ImageFormat::BC3RgbaUnorm),
            Self::Bc3Srgb => Some(ImageFormat::BC3RgbaUnormSrgb),
            Self::Bc4Unorm => Some(ImageFormat::BC4RUnorm),
            Self::Bc4Snorm => Some(ImageFormat::BC4RSnorm),
            Self::Bc5Unorm => Some(ImageFormat::BC5RgUnorm),
            Self::Bc5Snorm => Some(ImageFormat::BC5RgSnorm),
            Self::Bc7Unorm => Some(ImageFormat::BC7RgbaUnorm),
            Self::Bc7Srgb => Some(ImageFormat::BC7RgbaUnormSrgb),
            Self::Astc4x4Unorm | Self::Astc4x4Srgb | Self::Unknown(_) => None,
        }
    }

    pub const EDITABLE_FORMATS: &'static [BntxFormat] = &[
        BntxFormat::Bc1Srgb,
        BntxFormat::Bc1Unorm,
        BntxFormat::Bc3Srgb,
        BntxFormat::Bc3Unorm,
        BntxFormat::Bc4Unorm,
        BntxFormat::Bc5Unorm,
        BntxFormat::Bc7Srgb,
        BntxFormat::Bc7Unorm,
        BntxFormat::R8G8B8A8Srgb,
        BntxFormat::R8G8B8A8Unorm,
    ];
}

#[derive(Debug, Clone)]
pub struct BntxTexture {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_count: u32,
    pub array_length: u32,
    pub format: BntxFormat,
    /// Block height log2 at mip 0 (stored in BRTI).
    pub block_height_log2: u32,
    /// Channel mapping [R, G, B, A] (2=R, 3=G, 4=B, 5=A, 0=Zero, 1=One).
    pub channel_types: [u8; 4],
    /// Storage dimension (2 = 2D, 3 = 3D, 4 = Cube, etc.).
    pub surface_dim: u8,
    /// Linear (deswizzled) raw surface bytes for all array layers & mipmaps concatenated.
    pub linear_data: Vec<u8>,
    /// Original swizzled bytes if loaded unmodified, for lossless round-trip when untouched.
    pub original_swizzled: Option<(Vec<u8>, Vec<u64>)>,
}

impl BntxTexture {
    /// Decodes mip 0 (layer 0) into an RGBA8 image for preview or PNG export.
    pub fn decode_rgba8(&self) -> Result<RgbaImage> {
        let mut pixels = match self.format {
            BntxFormat::Astc4x4Unorm | BntxFormat::Astc4x4Srgb => self.decode_astc()?,
            _ => self.decode_dds()?,
        };
        // Apply BNTX channel swizzle if non-identity ([2,3,4,5]).
        if self.channel_types != [2, 3, 4, 5] {
            for px in pixels.chunks_exact_mut(4) {
                let src = [0u8, 255u8, px[0], px[1], px[2], px[3]];
                for c in 0..4 {
                    let sel = self.channel_types[c] as usize;
                    px[c] = src.get(sel).copied().unwrap_or(px[c]);
                }
            }
        }
        // Slice only layer 0, mip 0.
        pixels.truncate((self.width as usize) * (self.height as usize) * 4);
        RgbaImage::from_raw(self.width, self.height, pixels).context("decoded RGBA8 dimensions mismatch")
    }

    fn decode_astc(&self) -> Result<Vec<u8>> {
        let (width, height) = (self.width as usize, self.height as usize);
        let needed = width.div_ceil(4) * height.div_ceil(4) * 16;
        anyhow::ensure!(self.linear_data.len() >= needed, "texture {:?} is cut short", self.name);
        let mut pixels = vec![0u32; width * height];
        texture2ddecoder::decode_astc_4_4(&self.linear_data, width, height, &mut pixels)
            .map_err(|e| anyhow::anyhow!("failed to decode BNTX texture {:?}: {e}", self.name))?;
        // Blue first.
        Ok(pixels.into_iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, p as u8, (p >> 24) as u8]).collect())
    }

    fn decode_dds(&self) -> Result<Vec<u8>> {
        let fmt = self
            .format
            .to_image_dds()
            .with_context(|| format!("unsupported BNTX format {:?}", self.format))?;
        let surface = Surface {
            width: self.width,
            height: self.height,
            depth: 1,
            layers: self.array_length.max(1),
            mipmaps: self.mip_count.max(1),
            image_format: fmt,
            data: self.linear_data.as_slice(),
        };
        let rgba = surface
            .decode_rgba8()
            .with_context(|| format!("failed to decode BNTX texture {:?}", self.name))?;
        Ok(rgba.data)
    }

    /// Creates a new Switch BNTX texture from an RGBA8 image in the requested format with mipmaps.
    pub fn from_rgba8(
        name: impl Into<String>,
        img: &RgbaImage,
        format: BntxFormat,
        generate_mips: bool,
    ) -> Result<Self> {
        let name = name.into();
        let width = img.width();
        let height = img.height();
        let fmt = format
            .to_image_dds()
            .with_context(|| format!("cannot encode BNTX format {:?}", format))?;
        let mip_count = if generate_mips {
            (width.max(height) as f32).log2().floor() as u32 + 1
        } else {
            1
        };

        let mips = if generate_mips && mip_count > 1 {
            Mipmaps::GeneratedAutomatic
        } else {
            Mipmaps::Disabled
        };
        let encoded = image_dds::SurfaceRgba8::from_image(img)
            .encode(fmt, Quality::Normal, mips)
            .with_context(|| format!("failed to encode texture {name:?} as {format:?}"))?;

        let (block_dim, _) = format.block_dim_and_bpp().unwrap();
        let bh = block_height_mip0(div_round_up(height, block_dim.height.get()));
        let block_height_log2 = (bh as u32).trailing_zeros();

        Ok(Self {
            name,
            width,
            height,
            depth: 1,
            mip_count: encoded.mipmaps,
            array_length: 1,
            format,
            block_height_log2,
            channel_types: [2, 3, 4, 5],
            surface_dim: 2,
            linear_data: encoded.data,
            original_swizzled: None,
        })
    }

    /// Loads a PNG/JPG/TGA/BMP/WebP/DDS image from disk and encodes it into a BNTX texture.
    pub fn from_image_bytes(
        name: impl Into<String>,
        bytes: &[u8],
        format: BntxFormat,
        generate_mips: bool,
    ) -> Result<Self> {
        let dyn_img: DynamicImage =
            image::load_from_memory(bytes).context("failed to decode image file")?;
        let rgba = dyn_img.to_rgba8();
        Self::from_rgba8(name, &rgba, format, generate_mips)
    }

    /// Resizes this texture to `(new_w, new_h)` using Lanczos3 filtering and re-encodes it.
    pub fn resized(&self, new_w: u32, new_h: u32) -> Result<Self> {
        let rgba = self.decode_rgba8()?;
        let resized = image::imageops::resize(&rgba, new_w, new_h, FilterType::Lanczos3);
        Self::from_rgba8(self.name.clone(), &resized, self.format, self.mip_count > 1)
    }

    /// Swizzles the texture into Tegra X1 Block Linear layout and returns `(swizzled_bytes, mip_offsets)`.
    pub fn swizzle_surface(&self) -> Result<(Vec<u8>, Vec<u64>)> {
        if let Some((ref orig, ref offs)) = self.original_swizzled {
            return Ok((orig.clone(), offs.clone()));
        }
        let (block_dim, bpp) = self
            .format
            .block_dim_and_bpp()
            .with_context(|| format!("unsupported format {:?}", self.format))?;
        let bh = block_height_mip0(div_round_up(self.height, block_dim.height.get()));
        let swizzled = surface::swizzle_surface(
            self.width,
            self.height,
            self.depth.max(1),
            &self.linear_data,
            block_dim,
            Some(bh),
            bpp,
            self.mip_count.max(1),
            self.array_length.max(1),
        )
        .map_err(|e| anyhow::anyhow!("tegra_swizzle error for {:?}: {e:?}", self.name))?;

        // Compute per-mip byte offsets within layer 0.
        let mut mip_offsets = Vec::with_capacity(self.mip_count.max(1) as usize);
        let mut off = 0u64;
        for m in 0..self.mip_count.max(1) {
            mip_offsets.push(off);
            let mw = (self.width >> m).max(1);
            let mh = (self.height >> m).max(1);
            let md = (self.depth.max(1) >> m).max(1);
            let bw = div_round_up(mw, block_dim.width.get());
            let bh_blocks = div_round_up(mh, block_dim.height.get());
            let mip_bh = mip_block_height(bh_blocks, bh);
            let mip_sz = tegra_swizzle::swizzle::swizzled_mip_size(bw, bh_blocks, md, mip_bh, bpp);
            off += mip_sz as u64;
        }
        Ok((swizzled, mip_offsets))
    }
}

#[derive(Debug, Clone)]
pub struct BntxFile {
    pub name: String,
    pub textures: Vec<BntxTexture>,
}

impl Default for BntxFile {
    fn default() -> Self {
        Self {
            name: "textures".to_string(),
            textures: Vec::new(),
        }
    }
}

impl BntxFile {
    pub fn is_bntx(data: &[u8]) -> bool {
        data.len() >= 0x40 && &data[0..4] == b"BNTX"
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if !Self::is_bntx(data) {
            bail!("not a BNTX file");
        }
        let u16_at = |o: usize| -> Result<u16> {
            Ok(u16::from_le_bytes(
                data.get(o..o + 2).context("BNTX EOF")?.try_into().unwrap(),
            ))
        };
        let u32_at = |o: usize| -> Result<u32> {
            Ok(u32::from_le_bytes(
                data.get(o..o + 4).context("BNTX EOF")?.try_into().unwrap(),
            ))
        };
        let u64_at = |o: usize| -> Result<u64> {
            Ok(u64::from_le_bytes(
                data.get(o..o + 8).context("BNTX EOF")?.try_into().unwrap(),
            ))
        };
        let read_str = |off: usize| -> Result<String> {
            if off == 0 || off + 2 > data.len() {
                return Ok(String::new());
            }
            let len = u16_at(off)? as usize;
            let s = data
                .get(off + 2..off + 2 + len)
                .context("BNTX string out of bounds")?;
            Ok(String::from_utf8_lossy(s).into_owned())
        };

        let name_off = u32_at(0x10)? as usize;
        let name = if name_off >= 2 && name_off < data.len() {
            read_str(name_off - 2).unwrap_or_else(|_| "textures".into())
        } else {
            "textures".into()
        };

        // NX container header starts at 0x20.
        if data.get(0x20..0x24) != Some(b"NX  ") {
            bail!("unsupported BNTX target (expected 'NX  ')");
        }
        let tex_count = u32_at(0x24)? as usize;
        let info_ptr_array = u64_at(0x28)? as usize;

        let mut textures = Vec::with_capacity(tex_count);
        for i in 0..tex_count {
            let brti_off = u64_at(info_ptr_array + i * 8)? as usize;
            if data.get(brti_off..brti_off + 4) != Some(b"BRTI") {
                bail!("expected BRTI at {brti_off:#x}");
            }
            let _flags = data[brti_off + 0x10];
            let surface_dim = data[brti_off + 0x11];
            let tile_mode = u16_at(brti_off + 0x12)?;
            let swizzle_val = u16_at(brti_off + 0x14)?;
            let mip_count = u16_at(brti_off + 0x16)? as u32;
            let _sample_count = u32_at(brti_off + 0x18)?;
            let raw_format = u32_at(brti_off + 0x1C)?;
            let _access_flags = u32_at(brti_off + 0x20)?;
            let width = u32_at(brti_off + 0x24)?;
            let height = u32_at(brti_off + 0x28)?;
            let depth = u32_at(brti_off + 0x2C)?.max(1);
            let array_length = u32_at(brti_off + 0x30)?.max(1);
            let block_height_log2 = u32_at(brti_off + 0x34)?;
            let image_size = u32_at(brti_off + 0x50)? as usize;
            let _alignment = u32_at(brti_off + 0x54)?;
            let channel_packed = u32_at(brti_off + 0x58)?;
            let channel_types = [
                (channel_packed & 0xFF) as u8,
                ((channel_packed >> 8) & 0xFF) as u8,
                ((channel_packed >> 16) & 0xFF) as u8,
                ((channel_packed >> 24) & 0xFF) as u8,
            ];
            let tex_name_off = u64_at(brti_off + 0x60)? as usize;
            let tex_name = read_str(tex_name_off)?;
            let mip_ptr_array = u64_at(brti_off + 0x70)? as usize;

            let mut mip_offsets_abs = Vec::with_capacity(mip_count.max(1) as usize);
            for m in 0..mip_count.max(1) as usize {
                mip_offsets_abs.push(u64_at(mip_ptr_array + m * 8)?);
            }
            let base_off = mip_offsets_abs.first().copied().unwrap_or(0) as usize;
            let swizzled = data
                .get(base_off..base_off + image_size)
                .with_context(|| format!("BRTI {tex_name:?} pixel data out of bounds"))?
                .to_vec();
            let mip_offsets_rel: Vec<u64> = mip_offsets_abs
                .iter()
                .map(|&o| o.saturating_sub(base_off as u64))
                .collect();

            let format = BntxFormat::from_raw(raw_format);
            let linear_data = if let Some((block_dim, bpp)) = format.block_dim_and_bpp() {
                if tile_mode == 1 {
                    // Linear tiled
                    swizzled.clone()
                } else {
                    let bh = tegra_swizzle::BlockHeight::new(1 << block_height_log2.min(5))
                        .unwrap_or_else(|| {
                            block_height_mip0(div_round_up(height, block_dim.height.get()))
                        });
                    surface::deswizzle_surface(
                        width,
                        height,
                        depth,
                        &swizzled,
                        block_dim,
                        Some(bh),
                        bpp,
                        mip_count.max(1),
                        array_length,
                    )
                    .unwrap_or_else(|_| swizzled.clone())
                }
            } else {
                swizzled.clone()
            };

            let _ = swizzle_val;
            textures.push(BntxTexture {
                name: tex_name,
                width,
                height,
                depth,
                mip_count: mip_count.max(1),
                array_length,
                format,
                block_height_log2,
                channel_types,
                surface_dim,
                linear_data,
                original_swizzled: Some((swizzled, mip_offsets_rel)),
            });
        }

        Ok(Self { name, textures })
    }

    pub fn get(&self, name: &str) -> Option<&BntxTexture> {
        self.textures.iter().find(|t| t.name == name)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut BntxTexture> {
        self.textures.iter_mut().find(|t| t.name == name)
    }

    /// Serializes a complete Nintendo Switch `BNTX` binary with `_STR`, `_DIC` (Patricia Trie),
    /// `BRTI` headers, `BRTD` 4096-byte aligned Tegra X1 swizzled pixel pool, and `_RLT` relocation table!
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        // Pre-swizzle every texture.
        let mut swizzled_list = Vec::with_capacity(self.textures.len());
        for tex in &self.textures {
            swizzled_list.push(tex.swizzle_surface()?);
        }

        // Collect strings for `_STR` pool: file name + empty string + texture names.
        let mut strings: Vec<String> = Vec::new();
        let mut str_map: HashMap<String, usize> = HashMap::new();
        let mut intern = |s: &str| -> usize {
            if let Some(&idx) = str_map.get(s) {
                return idx;
            }
            let idx = strings.len();
            strings.push(s.to_string());
            str_map.insert(s.to_string(), idx);
            idx
        };
        intern("");
        let file_name_idx = intern(&self.name);
        let tex_name_indices: Vec<usize> = self.textures.iter().map(|t| intern(&t.name)).collect();

        let mut buf: Vec<u8> = Vec::with_capacity(4096);
        let mut sec0_ptrs: Vec<usize> = Vec::new();
        let mut sec1_ptrs: Vec<usize> = Vec::new();

        // Reserve 0x20 BNTX file header + 0x38 NX container header = 0x58 bytes.
        buf.resize(0x58, 0);
        // Header magic & metadata
        buf[0x00..0x08].copy_from_slice(b"BNTX\0\0\0\0");
        buf[0x08..0x0C].copy_from_slice(&0x0004_0000u32.to_le_bytes()); // v4.0.0
        buf[0x0C..0x0E].copy_from_slice(&0xFEFFu16.to_le_bytes());
        buf[0x0E] = 12; // alignment 2^12 = 4096
        buf[0x0F] = 0; // address size
        // 0x10 file_name_offset (u32, points to chars not len prefix)
        buf[0x14..0x16].copy_from_slice(&0u16.to_le_bytes()); // flags
        buf[0x16..0x18].copy_from_slice(&0x0020u16.to_le_bytes()); // first block offset = 0x20

        // NX container header at 0x20
        buf[0x20..0x24].copy_from_slice(b"NX  ");
        buf[0x24..0x28].copy_from_slice(&(self.textures.len() as u32).to_le_bytes());
        // 0x28: info_ptr_array (u64) [sec0]
        // 0x30: brtd_offset (u64) [sec1]
        // 0x38: tex_dict_offset (u64) [sec0]
        // 0x40: mem_pool_size (u32) = 0x120
        buf[0x40..0x44].copy_from_slice(&0x120u32.to_le_bytes());

        // Memory pool placeholder (0x120 bytes) at 0x58 -> actually put memory pool right after header (0x58..0x178)
        let mem_pool_off = align_up(buf.len(), 8);
        buf.resize(mem_pool_off + 0x120, 0);

        // Info pointer array
        let info_arr_off = align_up(buf.len(), 8);
        buf.resize(info_arr_off + self.textures.len() * 8, 0);
        write_u64(&mut buf, 0x28, info_arr_off as u64);
        sec0_ptrs.push(0x28);

        // Texture dictionary `_DIC`
        let tex_names: Vec<String> = self.textures.iter().map(|t| t.name.clone()).collect();
        let dic_nodes = build_res_dic(&tex_names);
        let dic_off = align_up(buf.len(), 8);
        buf.resize(dic_off, 0);
        write_u64(&mut buf, 0x38, dic_off as u64);
        sec0_ptrs.push(0x38);
        buf.extend_from_slice(b"_DIC");
        buf.extend_from_slice(&(self.textures.len() as u32).to_le_bytes());
        let mut str_fixups: Vec<(usize, usize)> = Vec::new();
        for node in &dic_nodes {
            buf.extend_from_slice(&node.ref_bit.to_le_bytes());
            buf.extend_from_slice(&node.idx_left.to_le_bytes());
            buf.extend_from_slice(&node.idx_right.to_le_bytes());
            let ptr_pos = buf.len();
            buf.extend_from_slice(&0u64.to_le_bytes());
            sec0_ptrs.push(ptr_pos);
            let sidx = *str_map.get(&node.key).unwrap_or(&0);
            str_fixups.push((ptr_pos, sidx));
        }

        // Write BRTI blocks + mip offset arrays + runtime placeholders
        let mut mip_arr_fixups: Vec<(usize, usize, usize)> = Vec::new(); // (ptr_pos, tex_idx, mip_idx)
        let mut brti_offsets = Vec::with_capacity(self.textures.len());
        for (i, tex) in self.textures.iter().enumerate() {
            let brti_off = align_up(buf.len(), 8);
            buf.resize(brti_off, 0);
            brti_offsets.push(brti_off);
            write_u64(&mut buf, info_arr_off + i * 8, brti_off as u64);
            sec0_ptrs.push(info_arr_off + i * 8);

            // BRTI struct (0x98 bytes)
            let brti_start = buf.len();
            buf.resize(brti_start + 0x98, 0);
            buf[brti_start..brti_start + 4].copy_from_slice(b"BRTI");
            // 0x04 next_block_offset, 0x08 block_size (filled below)
            buf[brti_start + 0x10] = 1; // flags: TextureInfo
            buf[brti_start + 0x11] = tex.surface_dim;
            write_u16(&mut buf, brti_start + 0x12, 0); // tile_mode = Optimal
            write_u16(&mut buf, brti_start + 0x14, 0); // swizzle
            write_u16(&mut buf, brti_start + 0x16, tex.mip_count.max(1) as u16);
            write_u32(&mut buf, brti_start + 0x18, 1); // multisample count = 1
            write_u32(&mut buf, brti_start + 0x1C, tex.format.to_raw());
            write_u32(&mut buf, brti_start + 0x20, 0x20); // GPU access flags (Texture)
            write_u32(&mut buf, brti_start + 0x24, tex.width);
            write_u32(&mut buf, brti_start + 0x28, tex.height);
            write_u32(&mut buf, brti_start + 0x2C, tex.depth.max(1));
            write_u32(&mut buf, brti_start + 0x30, tex.array_length.max(1));
            write_u32(&mut buf, brti_start + 0x34, tex.block_height_log2);
            // 0x38..0x50: 6 reserved/texture layout ints (0)
            let img_size = swizzled_list[i].0.len() as u32;
            write_u32(&mut buf, brti_start + 0x50, img_size);
            write_u32(&mut buf, brti_start + 0x54, 0x200); // alignment = 512
            let ch = (tex.channel_types[0] as u32)
                | ((tex.channel_types[1] as u32) << 8)
                | ((tex.channel_types[2] as u32) << 16)
                | ((tex.channel_types[3] as u32) << 24);
            write_u32(&mut buf, brti_start + 0x58, ch);
            write_u32(&mut buf, brti_start + 0x5C, 1); // image_dim = 2D

            // 0x60: name offset (u64)
            sec0_ptrs.push(brti_start + 0x60);
            str_fixups.push((brti_start + 0x60, tex_name_indices[i]));

            // 0x68: parent NX header offset (0x20)
            write_u64(&mut buf, brti_start + 0x68, 0x20);
            sec0_ptrs.push(brti_start + 0x68);

            // 0x70: mip offset array (u64)
            let mip_arr_off = align_up(buf.len(), 8);
            buf.resize(mip_arr_off, 0);
            write_u64(&mut buf, brti_start + 0x70, mip_arr_off as u64);
            sec0_ptrs.push(brti_start + 0x70);

            let mips = &swizzled_list[i].1;
            for (m_idx, _) in mips.iter().enumerate() {
                let pos = buf.len();
                buf.extend_from_slice(&0u64.to_le_bytes());
                sec1_ptrs.push(pos);
                mip_arr_fixups.push((pos, i, m_idx));
            }

            // 0x80: texture descriptor slot (0x100 bytes), 0x88: texture view (0x100 bytes)
            let tex_slot_off = align_up(buf.len(), 8);
            buf.resize(tex_slot_off + 0x100, 0);
            write_u64(&mut buf, brti_start + 0x80, tex_slot_off as u64);
            sec0_ptrs.push(brti_start + 0x80);

            let view_slot_off = align_up(buf.len(), 8);
            buf.resize(view_slot_off + 0x100, 0);
            write_u64(&mut buf, brti_start + 0x88, view_slot_off as u64);
            sec0_ptrs.push(brti_start + 0x88);

            let brti_block_size = (buf.len() - brti_start) as u32;
            write_u32(&mut buf, brti_start + 0x04, brti_block_size);
            write_u64(&mut buf, brti_start + 0x08, brti_block_size as u64);
        }

        // Write `_STR` string table
        let str_blk_off = align_up(buf.len(), 8);
        buf.resize(str_blk_off, 0);
        buf.extend_from_slice(b"_STR");
        let str_size_pos = buf.len();
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&(strings.len() as u32).to_le_bytes());
        let mut str_offsets = Vec::with_capacity(strings.len());
        for s in &strings {
            let align_pos = align_up(buf.len(), 2);
            buf.resize(align_pos, 0);
            str_offsets.push(buf.len());
            buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
            buf.push(0);
        }
        let str_blk_size = (buf.len() - str_blk_off) as u32;
        write_u32(&mut buf, str_size_pos, str_blk_size);
        write_u64(&mut buf, str_size_pos + 4, str_blk_size as u64);

        // Patch string offsets
        write_u32(&mut buf, 0x10, (str_offsets[file_name_idx] + 2) as u32);
        for (ptr_pos, sidx) in str_fixups {
            write_u64(&mut buf, ptr_pos, str_offsets[sidx] as u64);
        }

        let sec0_size = buf.len();

        // Section 1: BRTD (4096-byte aligned!)
        let brtd_off = align_up(buf.len(), 0x1000);
        buf.resize(brtd_off, 0);
        write_u64(&mut buf, 0x30, brtd_off as u64);
        sec1_ptrs.push(0x30);

        buf.extend_from_slice(b"BRTD");
        buf.extend_from_slice(&0u32.to_le_bytes()); // next block = 0
        let brtd_size_pos = buf.len();
        buf.extend_from_slice(&0u64.to_le_bytes()); // block size filled below

        // Each texture's swizzled data starts on a 512-byte (or 4096-byte) boundary inside BRTD.
        let mut tex_data_offsets = Vec::with_capacity(self.textures.len());
        for (swizzled, _) in &swizzled_list {
            let start = align_up(buf.len(), 0x200);
            buf.resize(start, 0);
            tex_data_offsets.push(start as u64);
            buf.extend_from_slice(swizzled);
        }
        let brtd_end = align_up(buf.len(), 0x1000);
        buf.resize(brtd_end, 0);
        let brtd_size = (brtd_end - brtd_off) as u64;
        write_u64(&mut buf, brtd_size_pos, brtd_size);

        // Patch mip offset arrays
        for (ptr_pos, tex_idx, mip_idx) in mip_arr_fixups {
            let abs = tex_data_offsets[tex_idx] + swizzled_list[tex_idx].1[mip_idx];
            write_u64(&mut buf, ptr_pos, abs);
        }

        // Write `_RLT` Relocation Table
        let rlt_off = buf.len();
        write_u32(&mut buf, 0x18, rlt_off as u32);
        write_rlt(
            &mut buf,
            rlt_off,
            &[
                (0, sec0_size, &sec0_ptrs),
                (brtd_off, brtd_end - brtd_off, &sec1_ptrs),
            ],
        );

        let total_size = buf.len() as u32;
        write_u32(&mut buf, 0x1C, total_size);
        Ok(buf)
    }
}

/// Writes a Nintendo Switch `_RLT` Relocation Table for the given sections:
/// `(section_pos, section_size, pointer_positions_pointing_into_section)`.
pub fn write_rlt(buf: &mut Vec<u8>, rlt_off: usize, sections: &[(usize, usize, &[usize])]) {
    // Each entry encodes a run of `offset_count` pointers separated by `struct_count` steps.
    // For maximum compatibility and simplicity, we group contiguous 8-byte pointers into compact entries.
    #[derive(Clone, Copy)]
    struct RltEntry {
        pos: u32,
        struct_count: u16,
        offset_count: u8,
        padding_count: u8,
    }

    let mut all_entries: Vec<RltEntry> = Vec::new();
    let mut sec_meta: Vec<(usize, usize, u32, u32)> = Vec::with_capacity(sections.len());

    for &(sec_pos, sec_size, ptrs) in sections {
        let mut sorted = ptrs.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let start_idx = all_entries.len() as u32;

        let mut i = 0;
        while i < sorted.len() {
            let run_start = sorted[i];
            let mut count = 1usize;
            while i + count < sorted.len()
                && count < 255
                && sorted[i + count] == run_start + count * 8
            {
                count += 1;
            }
            all_entries.push(RltEntry {
                pos: run_start as u32,
                struct_count: 1,
                offset_count: count as u8,
                padding_count: 0,
            });
            i += count;
        }

        let entry_cnt = all_entries.len() as u32 - start_idx;
        sec_meta.push((sec_pos, sec_size, start_idx, entry_cnt));
    }

    buf.extend_from_slice(b"_RLT");
    buf.extend_from_slice(&(rlt_off as u32).to_le_bytes());
    buf.extend_from_slice(&(sections.len() as u32).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());

    for &(pos, sz, e_idx, e_cnt) in &sec_meta {
        buf.extend_from_slice(&0u64.to_le_bytes()); // base ptr (runtime)
        buf.extend_from_slice(&(pos as u32).to_le_bytes());
        buf.extend_from_slice(&(sz as u32).to_le_bytes());
        buf.extend_from_slice(&e_idx.to_le_bytes());
        buf.extend_from_slice(&e_cnt.to_le_bytes());
    }

    for e in &all_entries {
        buf.extend_from_slice(&e.pos.to_le_bytes());
        buf.extend_from_slice(&e.struct_count.to_le_bytes());
        buf.push(e.offset_count);
        buf.push(e.padding_count);
    }
}

fn write_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
