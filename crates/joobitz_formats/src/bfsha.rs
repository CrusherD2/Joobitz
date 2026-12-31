//! Switch BFSHA v7.0.0 (`Wii_UBER.Nin_NX_NVN.bfsha`) reader & inspector.
//!
//! Lets Joobitz inspect every shader model, its static/dynamic options (including
//! `gsys_weight`, `gsys_renderstate`, `gsys_alpha_test_enable`, `gsys_alpha_test_func`),
//! vertex attributes, samplers, and uniform block layouts so the shader editor can
//! show valid options and validate material + skin count compatibility.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BfshaOption {
    pub name: String,
    pub choices: Vec<String>,
    pub default_index: u32,
    pub is_branch: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BfshaUniform {
    pub name: String,
    pub index: i32,
    pub offset: u16,
    pub block_index: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BfshaUniformBlock {
    pub name: String,
    pub index: u8,
    pub block_type: u8,
    pub size: u16,
    pub uniforms: Vec<BfshaUniform>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BfshaShaderModel {
    pub name: String,
    pub static_options: Vec<BfshaOption>,
    pub dynamic_options: Vec<BfshaOption>,
    pub attributes: Vec<(String, i8)>,
    pub samplers: Vec<String>,
    pub uniform_blocks: Vec<BfshaUniformBlock>,
    pub program_count: u32,
}

impl BfshaShaderModel {
    /// Returns the allowed `gsys_weight` skin count values supported by this shader model.
    pub fn supported_skin_counts(&self) -> Vec<u8> {
        let opt = self
            .dynamic_options
            .iter()
            .chain(self.static_options.iter())
            .find(|o| o.name == "gsys_weight");
        let Some(opt) = opt else {
            return vec![0, 1, 2, 3, 4];
        };
        let parsed: Vec<u8> = opt
            .choices
            .iter()
            .filter_map(|c| c.parse::<u8>().ok())
            .collect();
        if parsed.is_empty() {
            vec![0, 1, 2, 3, 4]
        } else {
            parsed
        }
    }

    /// Checks whether this shader model has alpha test / mask / translucent options available.
    pub fn supports_alpha_modes(&self) -> (bool, bool) {
        let has_alpha_test = self
            .static_options
            .iter()
            .any(|o| o.name == "gsys_alpha_test_enable");
        let has_renderstate = self
            .static_options
            .iter()
            .any(|o| o.name == "gsys_renderstate");
        (has_alpha_test, has_renderstate)
    }
}

#[derive(Debug, Clone)]
pub struct BfshaFile {
    pub name: String,
    pub version: (u32, u32, u32),
    pub shader_models: Vec<BfshaShaderModel>,
    /// Original raw bytes preserved for lossless SARC re-packing.
    pub raw_bytes: Vec<u8>,
}

impl BfshaFile {
    pub fn is_bfsha(data: &[u8]) -> bool {
        data.len() >= 0x80 && &data[0..4] == b"FSHA"
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if !Self::is_bfsha(data) {
            bail!("not a BFSHA file");
        }
        let u16_at = |o: usize| -> Result<u16> {
            Ok(u16::from_le_bytes(
                data.get(o..o + 2).context("BFSHA EOF")?.try_into().unwrap(),
            ))
        };
        let u32_at = |o: usize| -> Result<u32> {
            Ok(u32::from_le_bytes(
                data.get(o..o + 4).context("BFSHA EOF")?.try_into().unwrap(),
            ))
        };
        let u64_at = |o: usize| -> Result<u64> {
            Ok(u64::from_le_bytes(
                data.get(o..o + 8).context("BFSHA EOF")?.try_into().unwrap(),
            ))
        };
        let read_str = |off: usize| -> Result<String> {
            if off == 0 || off + 2 > data.len() {
                return Ok(String::new());
            }
            let len = u16_at(off)? as usize;
            let bytes = data
                .get(off + 2..off + 2 + len)
                .context("BFSHA string out of bounds")?;
            Ok(String::from_utf8_lossy(bytes).into_owned())
        };
        let read_dic = |off: usize| -> Result<Vec<String>> {
            if off == 0 || off + 8 > data.len() {
                return Ok(Vec::new());
            }
            let count = u32_at(off + 4)? as usize;
            if count > 4096 {
                bail!("implausible BFSHA dictionary count {count}");
            }
            let mut out = Vec::with_capacity(count);
            for i in 1..=count {
                let noff = u64_at(off + 8 + i * 16 + 8)? as usize;
                out.push(read_str(noff)?);
            }
            Ok(out)
        };

        let raw_ver = u32_at(0x08)?;
        let version = (raw_ver >> 16, (raw_ver >> 8) & 0xFF, raw_ver & 0xFF);
        let arch_off = u64_at(0x20)? as usize;
        let name_off = u64_at(arch_off)? as usize;
        let name = read_str(name_off)?;
        let model_arr_off = u64_at(arch_off + 0x10)? as usize;
        let model_dic_off = u64_at(arch_off + 0x18)? as usize;
        let model_names = read_dic(model_dic_off)?;

        // BFSHA v7 Switch ShaderModel stride is 0xE8 bytes (0x80..0x168..0x250 -> 2 * 0xE8 = 0x1D0).
        let stride = 0xE8usize;
        let mut shader_models = Vec::with_capacity(model_names.len());
        for (i, mname) in model_names.iter().enumerate() {
            let mo = model_arr_off + i * stride;
            if mo + stride > data.len() {
                break;
            }
            let static_arr = u64_at(mo + 0x08)? as usize;
            let static_dic = u64_at(mo + 0x10)? as usize;
            let dyn_arr = u64_at(mo + 0x18)? as usize;
            let dyn_dic = u64_at(mo + 0x20)? as usize;
            let attr_arr = u64_at(mo + 0x28)? as usize;
            let attr_dic = u64_at(mo + 0x30)? as usize;
            let _samp_arr = u64_at(mo + 0x38)? as usize;
            let samp_dic = u64_at(mo + 0x40)? as usize;
            let ub_arr = u64_at(mo + 0x48)? as usize;
            let ub_dic = u64_at(mo + 0x50)? as usize;

            let static_options = read_bfsha_options(data, static_arr, static_dic, &read_str, &read_dic)?;
            let dynamic_options = read_bfsha_options(data, dyn_arr, dyn_dic, &read_str, &read_dic)?;

            let attr_names = read_dic(attr_dic)?;
            let mut attributes = Vec::with_capacity(attr_names.len());
            for (ai, aname) in attr_names.into_iter().enumerate() {
                let loc = data
                    .get(attr_arr + ai * 2 + 1)
                    .map(|&b| b as i8)
                    .unwrap_or(-1);
                attributes.push((aname, loc));
            }

            let samplers = read_dic(samp_dic)?;

            let ub_names = read_dic(ub_dic)?;
            let mut uniform_blocks = Vec::with_capacity(ub_names.len());
            for (ui, uname) in ub_names.into_iter().enumerate() {
                // Switch BFSHA v7 UniformBlock header is 0x20 bytes:
                // +0x00: uniform_arr (u64), +0x08: uniform_dic (u64), +0x10: default_data (u64),
                // +0x18: index(u8), type(u8), size(u16), uniform_count(u16), pad(u16)
                let ubo = ub_arr + ui * 0x20;
                if ubo + 0x20 > data.len() {
                    break;
                }
                let u_arr = u64_at(ubo)? as usize;
                let u_dic = u64_at(ubo + 0x08)? as usize;
                let index = data[ubo + 0x18];
                let block_type = data[ubo + 0x19];
                let size = u16_at(ubo + 0x1A)?;
                let unames = read_dic(u_dic)?;
                let mut uniforms = Vec::with_capacity(unames.len());
                for (fi, fname) in unames.into_iter().enumerate() {
                    // ResUniform: 0x08 bytes -> index(i32), offset(u16), block_idx(u8), pad(u8)
                    let fo = u_arr + fi * 8;
                    if fo + 8 <= data.len() {
                        let idx = i32::from_le_bytes(data[fo..fo + 4].try_into().unwrap());
                        let off = u16_at(fo + 4)?;
                        let bidx = data[fo + 6];
                        uniforms.push(BfshaUniform {
                            name: fname,
                            index: idx,
                            offset: off,
                            block_index: bidx,
                        });
                    }
                }
                uniform_blocks.push(BfshaUniformBlock {
                    name: uname,
                    index,
                    block_type,
                    size,
                    uniforms,
                });
            }

            let program_count = u32_at(mo + 0xC8).unwrap_or(0);

            shader_models.push(BfshaShaderModel {
                name: mname.clone(),
                static_options,
                dynamic_options,
                attributes,
                samplers,
                uniform_blocks,
                program_count,
            });
        }

        Ok(Self {
            name,
            version,
            shader_models,
            raw_bytes: data.to_vec(),
        })
    }

    pub fn find_model(&self, name: &str) -> Option<&BfshaShaderModel> {
        self.shader_models.iter().find(|m| m.name == name)
    }
}

fn read_bfsha_options(
    data: &[u8],
    arr_off: usize,
    dic_off: usize,
    read_str: &impl Fn(usize) -> Result<String>,
    read_dic: &impl Fn(usize) -> Result<Vec<String>>,
) -> Result<Vec<BfshaOption>> {
    let names = read_dic(dic_off)?;
    let mut out = Vec::with_capacity(names.len());
    // BFSHA v7 ShaderOption entry is 0x28 bytes:
    // +0x00: name(u64), +0x08: choice_dic(u64), +0x10: choice_values(u64),
    // +0x18: choice_count(u16), default_idx(u16), flag(u16), key_offset(u16),
    // +0x20: bit32_index(u8), bit32_shift(u8), bit32_mask(u32)...
    for (i, name) in names.into_iter().enumerate() {
        let o = arr_off + i * 0x28;
        if o + 0x28 > data.len() {
            break;
        }
        let name_ptr = u64::from_le_bytes(data[o..o + 8].try_into().unwrap()) as usize;
        let choice_dic = u64::from_le_bytes(data[o + 8..o + 16].try_into().unwrap()) as usize;
        let default_idx = u16::from_le_bytes(data[o + 0x1A..o + 0x1C].try_into().unwrap()) as u32;
        let flags = u16::from_le_bytes(data[o + 0x1C..o + 0x1E].try_into().unwrap());
        let choices = read_dic(choice_dic).unwrap_or_default();
        let resolved = read_str(name_ptr).unwrap_or(name.clone());
        out.push(BfshaOption {
            name: if resolved.is_empty() { name } else { resolved },
            choices,
            default_index: default_idx,
            is_branch: (flags & 1) != 0,
        });
    }
    Ok(out)
}
