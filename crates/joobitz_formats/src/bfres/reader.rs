//! Complete Switch BFRES v8 (and v5-v9) reader: FMDL, FSKL, FVTX, FSHP, FMAT, FSKA, FMAA, FBVS, and embedded BNTX.

use super::*;
use crate::bntx::BntxFile;
use anyhow::{Context, Result, bail};

struct Reader<'a> {
    data: &'a [u8],
    major: u32,
    buffer_base: usize,
}

impl<'a> Reader<'a> {
    fn u8(&self, off: usize) -> Result<u8> {
        self.data
            .get(off)
            .copied()
            .with_context(|| format!("BFRES EOF at {off:#x}"))
    }
    fn i8(&self, off: usize) -> Result<i8> {
        Ok(self.u8(off)? as i8)
    }
    fn u16(&self, off: usize) -> Result<u16> {
        let end = off.checked_add(2).context("BFRES u16 offset overflow")?;
        let b: [u8; 2] = self
            .data
            .get(off..end)
            .with_context(|| format!("BFRES EOF u16 at {off:#x}"))?
            .try_into()
            .unwrap();
        Ok(u16::from_le_bytes(b))
    }
    fn i16(&self, off: usize) -> Result<i16> {
        Ok(self.u16(off)? as i16)
    }
    fn u32(&self, off: usize) -> Result<u32> {
        let end = off.checked_add(4).context("BFRES u32 offset overflow")?;
        let b: [u8; 4] = self
            .data
            .get(off..end)
            .with_context(|| format!("BFRES EOF u32 at {off:#x}"))?
            .try_into()
            .unwrap();
        Ok(u32::from_le_bytes(b))
    }
    fn i32(&self, off: usize) -> Result<i32> {
        Ok(self.u32(off)? as i32)
    }
    fn u64(&self, off: usize) -> Result<u64> {
        let end = off.checked_add(8).context("BFRES u64 offset overflow")?;
        let b: [u8; 8] = self
            .data
            .get(off..end)
            .with_context(|| format!("BFRES EOF u64 at {off:#x}"))?
            .try_into()
            .unwrap();
        Ok(u64::from_le_bytes(b))
    }
    fn f32(&self, off: usize) -> Result<f32> {
        Ok(f32::from_bits(self.u32(off)?))
    }

    fn string_at_ptr(&self, ptr_off: usize) -> Result<String> {
        let off = self.u64(ptr_off)? as usize;
        self.string_at(off)
    }

    fn string_at(&self, off: usize) -> Result<String> {
        let Some(end2) = off.checked_add(2) else {
            return Ok(String::new());
        };
        if off == 0 || end2 > self.data.len() {
            return Ok(String::new());
        }
        let len = self.u16(off)? as usize;
        let end_s = end2.checked_add(len).context("BFRES string len overflow")?;
        let slice = self
            .data
            .get(end2..end_s)
            .with_context(|| format!("BFRES string out of bounds at {off:#x}"))?;
        Ok(String::from_utf8_lossy(slice).into_owned())
    }

    fn dict_keys(&self, off: usize) -> Result<Vec<String>> {
        if off == 0 {
            return Ok(Vec::new());
        }
        let count = self.u32(off + 4)? as usize;
        if count > 65536 {
            bail!("implausible BFRES dictionary count {count} at {off:#x}");
        }
        let mut keys = Vec::with_capacity(count);
        for i in 1..=count {
            let name_off = self.u64(off + 8 + i * 16 + 8)? as usize;
            keys.push(self.string_at(name_off)?);
        }
        Ok(keys)
    }
}

pub fn read_bfres(data: &[u8]) -> Result<BfresFile> {
    if data.len() < 0xC8 || &data[0..4] != b"FRES" {
        bail!("not a BFRES file");
    }
    if &data[4..8] != b"    " {
        bail!("only Nintendo Switch BFRES files are supported (got Wii U header)");
    }
    let raw_ver = u32::from_le_bytes(data[8..12].try_into().unwrap());
    let version = Version {
        major: raw_ver >> 16,
        minor: (raw_ver >> 8) & 0xFF,
        micro: raw_ver & 0xFF,
    };

    let mut r = Reader {
        data,
        major: version.major,
        buffer_base: 0,
    };

    let name = r.string_at_ptr(0x20)?;
    let model_arr = r.u64(0x28)? as usize;
    let model_dic = r.u64(0x30)? as usize;
    let mut cur = 0x38usize;
    if r.major >= 9 {
        cur += 32; // v9+ reserved
    }
    let ska_arr = r.u64(cur)? as usize;
    let ska_dic = r.u64(cur + 8)? as usize;
    let fmaa_arr = r.u64(cur + 16)? as usize;
    let fmaa_dic = r.u64(cur + 24)? as usize;
    let fbvs_arr = r.u64(cur + 32)? as usize;
    let fbvs_dic = r.u64(cur + 40)? as usize;
    // skip shape anim (16), scene anim (16), memory pool (8)
    let buf_info_off = r.u64(cur + 88)? as usize;
    let ext_arr = r.u64(cur + 96)? as usize;
    let ext_dic = r.u64(cur + 104)? as usize;

    if buf_info_off != 0 {
        r.buffer_base = r.u64(buf_info_off + 8)? as usize;
    }

    // External files (including embedded `textures.bntx`)
    let mut bntx = None;
    let mut external_files = Vec::new();
    let ext_names = r.dict_keys(ext_dic)?;
    for (i, ename) in ext_names.into_iter().enumerate() {
        let eo = ext_arr + i * 16;
        let off = r.u64(eo)? as usize;
        let sz = r.u64(eo + 8)? as usize;
        let payload = if off != 0 && sz > 0 {
            data.get(off..off + sz)
                .with_context(|| format!("external file {ename:?} out of bounds"))?
                .to_vec()
        } else {
            Vec::new()
        };
        if BntxFile::is_bntx(&payload) && bntx.is_none() {
            match BntxFile::from_bytes(&payload) {
                Ok(parsed) => bntx = Some(parsed),
                Err(_) => external_files.push((ename, payload)),
            }
        } else {
            external_files.push((ename, payload));
        }
    }

    // Models (`FMDL`, 0x78 bytes each)
    let model_names = r.dict_keys(model_dic)?;
    let mut models = Vec::with_capacity(model_names.len());
    for (i, _mname) in model_names.iter().enumerate() {
        let mo = model_arr + i * 0x78;
        models.push(read_model(&r, mo)?);
    }

    // Skeletal animations (`FSKA`, 0x60 bytes in v5..v8, 0x50 in v9+)
    let ska_names = r.dict_keys(ska_dic)?;
    let ska_stride = if r.major >= 9 { 0x50 } else { 0x60 };
    let mut skeletal_anims = Vec::with_capacity(ska_names.len());
    for (i, _) in ska_names.iter().enumerate() {
        let so = ska_arr + i * ska_stride;
        if let Ok(a) = read_skeletal_anim(&r, so) {
            skeletal_anims.push(a);
        }
    }

    // Material animations (`FMAA`, 0x78 bytes in v5..v8)
    let fmaa_names = r.dict_keys(fmaa_dic)?;
    let mut material_anims = Vec::with_capacity(fmaa_names.len());
    if fmaa_arr != 0 && r.major < 9 {
        for (i, _) in fmaa_names.iter().enumerate() {
            let mo = fmaa_arr + i * 0x78;
            if let Ok(a) = read_material_anim(&r, mo) {
                material_anims.push(a);
            }
        }
    }

    // Bone visibility animations (`FBVS`, 0x68 bytes in v5..v8)
    let fbvs_names = r.dict_keys(fbvs_dic)?;
    let mut bone_vis_anims = Vec::with_capacity(fbvs_names.len());
    if fbvs_arr != 0 && r.major < 9 {
        for (i, _) in fbvs_names.iter().enumerate() {
            let vo = fbvs_arr + i * 0x68;
            if let Ok(a) = read_bone_vis_anim(&r, vo) {
                bone_vis_anims.push(a);
            }
        }
    }

    Ok(BfresFile {
        name,
        version,
        models,
        skeletal_anims,
        material_anims,
        bone_vis_anims,
        bntx,
        external_files,
    })
}

fn read_model(r: &Reader, off: usize) -> Result<Model> {
    if r.data.get(off..off + 4) != Some(b"FMDL") {
        bail!("expected FMDL at {off:#x}");
    }
    let name_off = if r.major >= 9 { off + 8 } else { off + 0x10 };
    let name = r.string_at_ptr(name_off)?;
    let skel_off = r.u64(name_off + 16)? as usize;
    let fvtx_arr = r.u64(name_off + 24)? as usize;
    let fshp_arr = r.u64(name_off + 32)? as usize;
    let fshp_dic = r.u64(name_off + 40)? as usize;
    let fmat_arr = r.u64(name_off + 48)? as usize;
    let fmat_second = r.u64(name_off + 56)? as usize;
    let fmat_dic = if r.major >= 9 {
        let third = r.u64(name_off + 64)? as usize;
        if r.major == 9 && third != 0 {
            third
        } else {
            fmat_second
        }
    } else {
        fmat_second
    };
    let counts_off = if r.major >= 9 { off + 0x68 } else { off + 0x68 };
    let fvtx_count = r.u16(counts_off)? as usize;

    let skeleton = read_skeleton(r, skel_off)?;

    let mut vertex_buffers = Vec::with_capacity(fvtx_count);
    let fvtx_stride = if r.major >= 9 { 0x58 } else { 0x60 };
    for i in 0..fvtx_count {
        vertex_buffers.push(read_vertex_buffer(r, fvtx_arr + i * fvtx_stride)?);
    }

    let shape_keys = r.dict_keys(fshp_dic)?;
    let fshp_stride = if r.major >= 9 { 0x60 } else { 0x70 };
    let mut shapes = Vec::with_capacity(shape_keys.len());
    for i in 0..shape_keys.len() {
        shapes.push(read_shape(r, fshp_arr + i * fshp_stride)?);
    }

    let mat_keys = r.dict_keys(fmat_dic)?;
    let fmat_stride = if r.major >= 9 { 0xA0 } else { 0xB8 };
    let mut materials = Vec::with_capacity(mat_keys.len());
    for i in 0..mat_keys.len() {
        materials.push(read_material(r, fmat_arr + i * fmat_stride)?);
    }

    Ok(Model {
        name,
        skeleton,
        vertex_buffers,
        shapes,
        materials,
    })
}

fn read_skeleton(r: &Reader, off: usize) -> Result<Skeleton> {
    if off == 0 {
        return Ok(Skeleton::default());
    }
    if r.data.get(off..off + 4) != Some(b"FSKL") {
        bail!("expected FSKL at {off:#x}");
    }
    let mut p = if r.major >= 9 { off + 8 } else { off + 0x10 };
    let bone_dic = r.u64(p)? as usize;
    let bone_arr = r.u64(p + 8)? as usize;
    let palette_off = r.u64(p + 16)? as usize;
    let inv_off = r.u64(p + 24)? as usize;
    p += 40; // + user_ptr
    if r.major == 8 {
        p += 16;
    } else if r.major >= 9 {
        p += 8;
    }
    let flags = if r.major < 9 {
        let f = r.u32(p)?;
        p += 4;
        f
    } else {
        r.u32(off + 4)?
    };
    let _bone_count = r.u16(p)? as usize;
    let smooth_count = r.u16(p + 2)? as usize;
    let rigid_count = r.u16(p + 4)? as usize;

    let bone_names = r.dict_keys(bone_dic)?;
    let bone_stride = if r.major == 8 || r.major == 9 {
        0x60
    } else if r.major > 9 {
        0x58
    } else {
        0x50
    };

    let mut palette = Vec::with_capacity(smooth_count + rigid_count);
    if palette_off != 0 {
        for i in 0..(smooth_count + rigid_count) {
            palette.push(r.u16(palette_off + i * 2)?);
        }
    }
    let mut inv_mats = Vec::with_capacity(smooth_count);
    if inv_off != 0 {
        for i in 0..smooth_count {
            let mo = inv_off + i * 48;
            let mut m = [[0.0f32; 4]; 4];
            for row in 0..3 {
                for col in 0..4 {
                    m[row][col] = r.f32(mo + (row * 4 + col) * 4)?;
                }
            }
            m[3] = [0.0, 0.0, 0.0, 1.0];
            inv_mats.push(m);
        }
    }

    let mut bones = Vec::with_capacity(bone_names.len());
    for i in 0..bone_names.len() {
        let bo = bone_arr + i * bone_stride;
        let name = r.string_at_ptr(bo)?;
        let foff = if r.major == 8 || r.major == 9 {
            bo + 0x28
        } else if r.major > 9 {
            bo + 0x20
        } else {
            bo + 0x18
        };
        let _idx = r.u16(foff)?;
        let parent_raw = r.i16(foff + 2)?;
        let smooth_idx = r.i16(foff + 4)?;
        let rigid_idx = r.i16(foff + 6)?;
        let billboard_idx = r.i16(foff + 8)?;
        let _ud_cnt = r.u16(foff + 10)?;
        let bflags = r.u32(foff + 12)?;
        let scale = [r.f32(foff + 16)?, r.f32(foff + 20)?, r.f32(foff + 24)?];
        let rot_raw = [
            r.f32(foff + 28)?,
            r.f32(foff + 32)?,
            r.f32(foff + 36)?,
            r.f32(foff + 40)?,
        ];
        let translation = [r.f32(foff + 44)?, r.f32(foff + 48)?, r.f32(foff + 52)?];
        let rotation = if (bflags & (0b0111 << 12)) == (1 << 12) {
            BoneRotation::Euler([rot_raw[0], rot_raw[1], rot_raw[2]])
        } else {
            BoneRotation::Quaternion(rot_raw)
        };
        let inverse_bind = if smooth_idx >= 0 {
            inv_mats.get(smooth_idx as usize).copied()
        } else {
            None
        };
        bones.push(Bone {
            name,
            parent: if parent_raw >= 0 {
                Some(parent_raw as usize)
            } else {
                None
            },
            translation,
            rotation,
            scale,
            inverse_bind,
            visible: (bflags & 1) != 0,
            smooth_matrix_index: smooth_idx,
            rigid_matrix_index: rigid_idx,
            billboard_index: billboard_idx,
            flags: bflags,
        });
    }

    let mut smooth_bones = palette;
    let rigid_bones = if smooth_bones.len() >= smooth_count {
        smooth_bones.split_off(smooth_count)
    } else {
        Vec::new()
    };

    Ok(Skeleton {
        bones,
        smooth_bones,
        rigid_bones,
        flags,
    })
}

fn read_vertex_buffer(r: &Reader, off: usize) -> Result<VertexBuffer> {
    if r.data.get(off..off + 4) != Some(b"FVTX") {
        bail!("expected FVTX at {off:#x}");
    }
    let base = if r.major >= 9 { off + 8 } else { off + 0x10 };
    let attr_arr = r.u64(base)? as usize;
    let _attr_dic = r.u64(base + 8)? as usize;
    // base+16: mem_pool, base+24: unk, base+32: buffer_arr
    let size_arr = r.u64(base + 40)? as usize;
    let stride_arr = r.u64(base + 48)? as usize;
    // base+56: buffer_info_arr (u64)
    let buf_offset_in_pool = r.u32(base + 64)? as usize;
    let attr_count = r.u8(base + 68)? as usize;
    let buf_count = r.u8(base + 69)? as usize;
    // base+70: idx(u16)
    let vertex_count = r.u32(base + 72)?;
    let skin_count = r.u8(base + 76)?;

    // Compute each sub-buffer's byte range inside `r.buffer_base`.
    let mut sub_buffers: Vec<(usize, usize, usize)> = Vec::with_capacity(buf_count);
    let mut rel = buf_offset_in_pool;
    for b in 0..buf_count {
        let size = r.u32(size_arr + b * 16)? as usize;
        let stride = r.u32(stride_arr + b * 16)? as usize;
        // Switch FVTX aligns each sub-buffer on an 8-byte boundary.
        rel = (rel + 7) & !7;
        sub_buffers.push((r.buffer_base + rel, size, stride));
        rel += size;
    }

    let mut attributes = Vec::with_capacity(attr_count);
    for a in 0..attr_count {
        // Switch VertexAttrib is 16 bytes: name(u64), format_be(u16: [type, layout]), pad(u16), offset(u16), buf_idx(u16)
        let ao = attr_arr + a * 16;
        let aname = r.string_at_ptr(ao)?;
        let raw_fmt = u16::from_be_bytes([r.u8(ao + 8)?, r.u8(ao + 9)?]);
        let elem_off = r.u16(ao + 12)? as usize;
        let buf_idx = r.u16(ao + 14)? as usize;
        let fmt = SwitchAttribFormat::from_raw(raw_fmt)
            .unwrap_or_else(|| SwitchAttribFormat::default_for(&aname, skin_count));
        let (buf_start, buf_size, stride) = sub_buffers
            .get(buf_idx)
            .copied()
            .context("vertex attribute buffer index out of range")?;
        let slice = r
            .data
            .get(buf_start..buf_start + buf_size)
            .context("vertex buffer bytes out of range")?;
        let values = decode_switch_attribute(&aname, fmt, slice, vertex_count as usize, stride, elem_off);
        attributes.push(VertexAttribute {
            name: aname,
            format: fmt,
            values,
        });
    }

    Ok(VertexBuffer {
        vertex_count,
        skin_count,
        attributes,
    })
}

fn decode_switch_attribute(
    name: &str,
    fmt: SwitchAttribFormat,
    buf: &[u8],
    count: usize,
    stride: usize,
    offset: usize,
) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(count);
    let is_pos = name.starts_with("_p");
    for i in 0..count {
        let at = offset + i * stride;
        let mut v = [0.0f32, 0.0, 0.0, if is_pos { 1.0 } else { 0.0 }];
        if at + fmt.byte_size() > buf.len() {
            out.push(v);
            continue;
        }
        let s = &buf[at..at + fmt.byte_size()];
        match fmt {
            SwitchAttribFormat::R8Unorm => v[0] = s[0] as f32 / 255.0,
            SwitchAttribFormat::R8Snorm => v[0] = ((s[0] as i8) as f32 / 127.0).max(-1.0),
            SwitchAttribFormat::R8Uint => v[0] = s[0] as f32,
            SwitchAttribFormat::R8Sint => v[0] = (s[0] as i8) as f32,
            SwitchAttribFormat::R8G8Unorm => {
                v[0] = s[0] as f32 / 255.0;
                v[1] = s[1] as f32 / 255.0;
            }
            SwitchAttribFormat::R8G8Snorm => {
                v[0] = ((s[0] as i8) as f32 / 127.0).max(-1.0);
                v[1] = ((s[1] as i8) as f32 / 127.0).max(-1.0);
            }
            SwitchAttribFormat::R8G8Uint => {
                v[0] = s[0] as f32;
                v[1] = s[1] as f32;
            }
            SwitchAttribFormat::R8G8B8A8Unorm => {
                for c in 0..4 {
                    v[c] = s[c] as f32 / 255.0;
                }
            }
            SwitchAttribFormat::R8G8B8A8Snorm => {
                for c in 0..4 {
                    v[c] = ((s[c] as i8) as f32 / 127.0).max(-1.0);
                }
            }
            SwitchAttribFormat::R8G8B8A8Uint => {
                for c in 0..4 {
                    v[c] = s[c] as f32;
                }
            }
            SwitchAttribFormat::R10G10B10A2Snorm => {
                let w = u32::from_le_bytes(s.try_into().unwrap());
                let sx = |bits: u32, width: u32| -> i32 {
                    let sign = 1u32 << (width - 1);
                    let mask = (1u32 << width) - 1;
                    let b = bits & mask;
                    if (b & sign) != 0 {
                        (b | !mask) as i32
                    } else {
                        b as i32
                    }
                };
                v[0] = (sx(w, 10) as f32 / 511.0).max(-1.0);
                v[1] = (sx(w >> 10, 10) as f32 / 511.0).max(-1.0);
                v[2] = (sx(w >> 20, 10) as f32 / 511.0).max(-1.0);
                v[3] = sx(w >> 30, 2) as f32;
            }
            SwitchAttribFormat::R16Unorm => {
                v[0] = u16::from_le_bytes(s.try_into().unwrap()) as f32 / 65535.0;
            }
            SwitchAttribFormat::R16Uint => {
                v[0] = u16::from_le_bytes(s.try_into().unwrap()) as f32;
            }
            SwitchAttribFormat::R16Snorm => {
                let raw = i16::from_le_bytes(s.try_into().unwrap());
                v[0] = if name.starts_with("_i") {
                    raw as f32
                } else {
                    (raw as f32 / 32767.0).max(-1.0)
                };
            }
            SwitchAttribFormat::R16Float => {
                v[0] = half::f16::from_bits(u16::from_le_bytes(s.try_into().unwrap())).to_f32();
            }
            SwitchAttribFormat::R16G16Unorm => {
                for c in 0..2 {
                    v[c] = u16::from_le_bytes(s[c * 2..c * 2 + 2].try_into().unwrap()) as f32
                        / 65535.0;
                }
            }
            SwitchAttribFormat::R16G16Snorm => {
                for c in 0..2 {
                    v[c] = (i16::from_le_bytes(s[c * 2..c * 2 + 2].try_into().unwrap()) as f32
                        / 32767.0)
                        .max(-1.0);
                }
            }
            SwitchAttribFormat::R16G16Uint => {
                for c in 0..2 {
                    v[c] = u16::from_le_bytes(s[c * 2..c * 2 + 2].try_into().unwrap()) as f32;
                }
            }
            SwitchAttribFormat::R16G16Float => {
                for c in 0..2 {
                    v[c] = half::f16::from_bits(u16::from_le_bytes(
                        s[c * 2..c * 2 + 2].try_into().unwrap(),
                    ))
                    .to_f32();
                }
            }
            SwitchAttribFormat::R16G16B16A16Unorm => {
                for c in 0..4 {
                    v[c] = u16::from_le_bytes(s[c * 2..c * 2 + 2].try_into().unwrap()) as f32
                        / 65535.0;
                }
            }
            SwitchAttribFormat::R16G16B16A16Snorm => {
                for c in 0..4 {
                    v[c] = (i16::from_le_bytes(s[c * 2..c * 2 + 2].try_into().unwrap()) as f32
                        / 32767.0)
                        .max(-1.0);
                }
            }
            SwitchAttribFormat::R16G16B16A16Uint => {
                for c in 0..4 {
                    v[c] = u16::from_le_bytes(s[c * 2..c * 2 + 2].try_into().unwrap()) as f32;
                }
            }
            SwitchAttribFormat::R16G16B16A16Float => {
                for c in 0..4 {
                    v[c] = half::f16::from_bits(u16::from_le_bytes(
                        s[c * 2..c * 2 + 2].try_into().unwrap(),
                    ))
                    .to_f32();
                }
            }
            SwitchAttribFormat::R32Uint => {
                v[0] = u32::from_le_bytes(s.try_into().unwrap()) as f32;
            }
            SwitchAttribFormat::R32Float => {
                v[0] = f32::from_le_bytes(s.try_into().unwrap());
            }
            SwitchAttribFormat::R32G32Float => {
                v[0] = f32::from_le_bytes(s[0..4].try_into().unwrap());
                v[1] = f32::from_le_bytes(s[4..8].try_into().unwrap());
            }
            SwitchAttribFormat::R32G32B32Float => {
                v[0] = f32::from_le_bytes(s[0..4].try_into().unwrap());
                v[1] = f32::from_le_bytes(s[4..8].try_into().unwrap());
                v[2] = f32::from_le_bytes(s[8..12].try_into().unwrap());
            }
            SwitchAttribFormat::R32G32B32A32Float => {
                for c in 0..4 {
                    v[c] = f32::from_le_bytes(s[c * 4..c * 4 + 4].try_into().unwrap());
                }
            }
        }
        out.push(v);
    }
    out
}

fn read_shape(r: &Reader, off: usize) -> Result<Shape> {
    if r.data.get(off..off + 4) != Some(b"FSHP") {
        bail!("expected FSHP at {off:#x}");
    }
    let base = if r.major >= 9 { off + 8 } else { off + 0x10 };
    let name = r.string_at_ptr(base)?;
    // base+8: fvtx_ptr
    let mesh_arr = r.u64(base + 16)? as usize;
    let skin_list = r.u64(base + 24)? as usize;
    // base+32: key_shape_arr, +40: key_shape_dic, +48: bbox, +56: radii, +64: user_ptr
    let mut p = base + 72;
    if r.major < 9 {
        p += 4; // flags
    }
    let _idx = r.u16(p)?;
    let material_index = r.u16(p + 2)? as usize;
    let bone_index = r.u16(p + 4)? as usize;
    let vertex_buffer_index = r.u16(p + 6)? as usize;
    let skin_bone_count = r.u16(p + 8)? as usize;
    let skin_count = r.u8(p + 10)?;
    let mesh_count = r.u8(p + 11)? as usize;

    let mut skin_bone_indices = Vec::with_capacity(skin_bone_count);
    if skin_list != 0 {
        for i in 0..skin_bone_count {
            skin_bone_indices.push(r.u16(skin_list + i * 2)?);
        }
    }

    let mut lods = Vec::with_capacity(mesh_count);
    for i in 0..mesh_count {
        // Switch Mesh struct is 56 bytes (0x38)
        let mo = mesh_arr + i * 56;
        let size_info = r.u64(mo + 24)? as usize;
        let face_off = r.u32(mo + 32)? as usize;
        let prim_raw = r.u32(mo + 36)?;
        let fmt_raw = r.u32(mo + 40)?;
        let index_count = r.u32(mo + 44)? as usize;
        let first_vertex = r.u32(mo + 48)?;

        let primitive = match prim_raw {
            3 => PrimitiveType::Triangles,
            4 => PrimitiveType::TriangleStrip,
            other => PrimitiveType::Other(other),
        };
        let _buf_size = r.u32(size_info)? as usize;
        let start = r.buffer_base + face_off;
        let mut indices = Vec::with_capacity(index_count);
        match fmt_raw {
            0 => {
                for j in 0..index_count {
                    indices.push(r.u8(start + j)? as u32 + first_vertex);
                }
            }
            1 => {
                for j in 0..index_count {
                    indices.push(r.u16(start + j * 2)? as u32 + first_vertex);
                }
            }
            2 => {
                for j in 0..index_count {
                    indices.push(r.u32(start + j * 4)? + first_vertex);
                }
            }
            other => bail!("unknown switch index format {other}"),
        }
        lods.push(LodMesh { indices, primitive });
    }

    Ok(Shape {
        name,
        material_index,
        bone_index,
        vertex_buffer_index,
        skin_count,
        skin_bone_indices,
        lods,
    })
}

fn read_material(r: &Reader, off: usize) -> Result<Material> {
    if r.data.get(off..off + 4) != Some(b"FMAT") {
        bail!("expected FMAT at {off:#x}");
    }
    let base = if r.major >= 9 { off + 8 } else { off + 0x10 };
    let name = r.string_at_ptr(base)?;
    let ri_arr = r.u64(base + 8)? as usize;
    let ri_dic = r.u64(base + 16)? as usize;
    let sa_off = r.u64(base + 24)? as usize;
    // +32 runtime tex array
    let tex_names_off = r.u64(base + 40)? as usize;
    // +48 runtime sampler array
    let samp_arr = r.u64(base + 56)? as usize;
    let samp_dic = r.u64(base + 64)? as usize;
    let param_arr = r.u64(base + 72)? as usize;
    let param_dic = r.u64(base + 80)? as usize;
    let param_data = r.u64(base + 88)? as usize;
    let ud_arr = r.u64(base + 96)? as usize;
    let ud_dic = r.u64(base + 104)? as usize;
    // +112 volatile flags, +120 user ptr, +128 sampler slots, +136 tex slots
    let mut p = base + 144;
    let flags = if r.major < 9 {
        let f = r.u32(p)?;
        p += 4;
        f
    } else {
        r.u32(off + 4)?
    };
    let _idx = r.u16(p)?;
    let _ri_cnt = r.u16(p + 2)?;
    let tex_cnt = r.u8(p + 4)? as usize;
    let _samp_cnt = r.u8(p + 5)? as usize;
    let param_cnt = r.u16(p + 6)?;
    let _vol_cnt = r.u16(p + 8)?;
    let mut param_data_size = r.u16(p + 10)? as usize;

    // Render Infos (24 bytes each: name(8), data(8), count(2), type(1), pad(5))
    let ri_keys = r.dict_keys(ri_dic)?;
    let mut render_infos = Vec::with_capacity(ri_keys.len());
    for (i, rname) in ri_keys.into_iter().enumerate() {
        let ro = ri_arr + i * 24;
        let data_off = r.u64(ro + 8)? as usize;
        let count = r.u16(ro + 16)? as usize;
        let kind = r.u8(ro + 18)?;
        let value = match kind {
            0 => {
                let mut v = Vec::with_capacity(count);
                for j in 0..count {
                    v.push(r.i32(data_off + j * 4)?);
                }
                RenderInfoValue::Int(v)
            }
            1 => {
                let mut v = Vec::with_capacity(count);
                for j in 0..count {
                    v.push(r.f32(data_off + j * 4)?);
                }
                RenderInfoValue::Float(v)
            }
            _ => {
                let mut v = Vec::with_capacity(count);
                for j in 0..count {
                    v.push(r.string_at_ptr(data_off + j * 8)?);
                }
                RenderInfoValue::String(v)
            }
        };
        render_infos.push(RenderInfo { name: rname, value });
    }

    // ShaderAssign
    let shader_assign = if sa_off != 0 {
        let archive = r.string_at_ptr(sa_off)?;
        let model = r.string_at_ptr(sa_off + 8)?;
        let attr_arr = r.u64(sa_off + 16)? as usize;
        let attr_dic = r.u64(sa_off + 24)? as usize;
        let samp_a_arr = r.u64(sa_off + 32)? as usize;
        let samp_a_dic = r.u64(sa_off + 40)? as usize;
        let opt_arr = r.u64(sa_off + 48)? as usize;
        let opt_dic = r.u64(sa_off + 56)? as usize;

        let read_str_map = |arr: usize, dic: usize| -> Result<Vec<(String, String)>> {
            let keys = r.dict_keys(dic)?;
            let mut out = Vec::with_capacity(keys.len());
            for (i, k) in keys.into_iter().enumerate() {
                let v = if arr != 0 {
                    r.string_at_ptr(arr + i * 8)?
                } else {
                    String::new()
                };
                out.push((k, v));
            }
            Ok(out)
        };

        Some(ShaderAssign {
            archive,
            model,
            attributes: read_str_map(attr_arr, attr_dic)?,
            samplers: read_str_map(samp_a_arr, samp_a_dic)?,
            options: read_str_map(opt_arr, opt_dic)?,
        })
    } else {
        None
    };

    // Samplers (32 bytes each in Switch v5-v9)
    let samp_keys = r.dict_keys(samp_dic)?;
    let mut samplers = Vec::with_capacity(samp_keys.len());
    for (i, sname) in samp_keys.into_iter().enumerate() {
        let so = samp_arr + i * 32;
        let wrap_u = WrapMode::from_switch(r.u8(so)?);
        let wrap_v = WrapMode::from_switch(r.u8(so + 1)?);
        let wrap_w = WrapMode::from_switch(r.u8(so + 2)?);
        // Files saved by Joobitz 0.1.0 had the rest of the sampler misplaced, so use the defaults.
        let legacy = r.u8(so + 5)? == 0;
        let filter_bits = if legacy { 0x2A } else { r.u16(so + 6)? };
        let (min_lod, max_lod, lod_bias) = if legacy {
            (0.0, 13.0, 0.0)
        } else {
            (r.f32(so + 8)?, r.f32(so + 12)?, r.f32(so + 16)?)
        };
        samplers.push(Sampler {
            name: sname,
            wrap_u,
            wrap_v,
            wrap_w,
            filter_linear: ((filter_bits >> 2) & 3) != 1,
            mip_linear: (filter_bits & 3) == 2,
            filter_bits,
            compare: r.u8(so + 3)?,
            border: r.u8(so + 4)?,
            lod_bias,
            min_lod,
            max_lod,
            max_anisotropy: r.u8(so + 5)?.max(1),
        });
    }

    // Texture refs
    let t_count = tex_cnt.max(samplers.len());
    let mut texture_refs = Vec::with_capacity(t_count);
    if tex_names_off != 0 {
        for i in 0..t_count {
            texture_refs.push(r.string_at_ptr(tex_names_off + i * 8)?);
        }
    }

    // Shader Params (32 bytes each: pad(8), name(8), type(1), size(1), data_offset(2), unk(4), depend_idx(2), depended_idx(2), pad(4))
    let param_keys = r.dict_keys(param_dic)?;
    let mut params = Vec::with_capacity(param_keys.len());
    // The 0.1.0 Blender add-on left these counts and the visible flag at zero.
    let legacy_counts = r.major < 9 && param_cnt == 0 && !param_keys.is_empty();
    if legacy_counts {
        for i in 0..param_keys.len() {
            let po = param_arr + i * 32;
            param_data_size =
                param_data_size.max(r.u16(po + 18)? as usize + r.u8(po + 17)? as usize);
        }
    }
    let pblock = if param_data != 0 && param_data_size > 0 {
        r.data.get(param_data..param_data + param_data_size).unwrap_or(&[])
    } else {
        &[]
    };
    for (i, pname) in param_keys.into_iter().enumerate() {
        let po = param_arr + i * 32;
        let raw_type = r.u8(po + 16)?;
        let data_offset = r.u16(po + 18)?;
        let depend_index = r.u16(po + 24)?;
        let depended_index = r.u16(po + 26)?;
        if let Some(ptype) = ShaderParamType::from_raw(raw_type) {
            let value = decode_param_value(&ptype, pblock, data_offset as usize);
            params.push(ShaderParam {
                name: pname,
                param_type: ptype,
                value,
                data_offset,
                depend_index,
                depended_index,
            });
        }
    }

    // User data (64 bytes each in Switch)
    let ud_keys = r.dict_keys(ud_dic)?;
    let mut user_data = Vec::with_capacity(ud_keys.len());
    for (i, uname) in ud_keys.into_iter().enumerate() {
        let uo = ud_arr + i * 64;
        let data_off = r.u64(uo + 8)? as usize;
        let count = r.u32(uo + 16)? as usize;
        let kind = r.u8(uo + 20)?;
        let value = match kind {
            0 => {
                let mut v = Vec::with_capacity(count);
                for j in 0..count {
                    v.push(r.i32(data_off + j * 4)?);
                }
                UserDataValue::Int(v)
            }
            1 => {
                let mut v = Vec::with_capacity(count);
                for j in 0..count {
                    v.push(r.f32(data_off + j * 4)?);
                }
                UserDataValue::Float(v)
            }
            2 => {
                let mut v = Vec::with_capacity(count);
                for j in 0..count {
                    v.push(r.string_at_ptr(data_off + j * 8)?);
                }
                UserDataValue::String(v)
            }
            _ => {
                let bytes = r.data.get(data_off..data_off + count).unwrap_or(&[]).to_vec();
                UserDataValue::Bytes(bytes)
            }
        };
        user_data.push(UserData { name: uname, value });
    }

    Ok(Material {
        name,
        visible: (flags & 1) != 0 || legacy_counts,
        texture_refs,
        samplers,
        shader_assign,
        params,
        render_infos,
        user_data,
    })
}

fn decode_param_value(ptype: &ShaderParamType, block: &[u8], off: usize) -> ParamValue {
    let rf32 = |i: usize| -> f32 {
        block
            .get(off + i * 4..off + i * 4 + 4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .unwrap_or(0.0)
    };
    let ri32 = |i: usize| -> i32 {
        block
            .get(off + i * 4..off + i * 4 + 4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .unwrap_or(0)
    };
    let ru32 = |i: usize| -> u32 {
        block
            .get(off + i * 4..off + i * 4 + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .unwrap_or(0)
    };
    match ptype {
        ShaderParamType::Bool => ParamValue::Bool(vec![ru32(0) != 0]),
        ShaderParamType::Bool2 => ParamValue::Bool((0..2).map(|i| ru32(i) != 0).collect()),
        ShaderParamType::Bool3 => ParamValue::Bool((0..3).map(|i| ru32(i) != 0).collect()),
        ShaderParamType::Bool4 => ParamValue::Bool((0..4).map(|i| ru32(i) != 0).collect()),
        ShaderParamType::Int => ParamValue::Int(vec![ri32(0)]),
        ShaderParamType::Int2 => ParamValue::Int((0..2).map(ri32).collect()),
        ShaderParamType::Int3 => ParamValue::Int((0..3).map(ri32).collect()),
        ShaderParamType::Int4 => ParamValue::Int((0..4).map(ri32).collect()),
        ShaderParamType::UInt => ParamValue::UInt(vec![ru32(0)]),
        ShaderParamType::UInt2 => ParamValue::UInt((0..2).map(ru32).collect()),
        ShaderParamType::UInt3 => ParamValue::UInt((0..3).map(ru32).collect()),
        ShaderParamType::UInt4 => ParamValue::UInt((0..4).map(ru32).collect()),
        ShaderParamType::Srt2d => ParamValue::Srt2d([rf32(0), rf32(1), rf32(2), rf32(3), rf32(4)]),
        ShaderParamType::Srt3d => ParamValue::Srt3d([
            rf32(0), rf32(1), rf32(2), rf32(3), rf32(4), rf32(5), rf32(6), rf32(7), rf32(8),
        ]),
        ShaderParamType::TexSrt => ParamValue::TexSrt {
            mode: ru32(0),
            values: [rf32(1), rf32(2), rf32(3), rf32(4), rf32(5)],
        },
        ShaderParamType::TexSrtEx => ParamValue::TexSrtEx {
            mode: ru32(0),
            values: [rf32(1), rf32(2), rf32(3), rf32(4), rf32(5)],
            matrix_ptr: ru32(6),
        },
        other => {
            let n = other.byte_size() / 4;
            ParamValue::Float((0..n).map(rf32).collect())
        }
    }
}

fn read_skeletal_anim(r: &Reader, off: usize) -> Result<SkeletalAnim> {
    if r.data.get(off..off + 4) != Some(b"FSKA") {
        bail!("expected FSKA at {off:#x}");
    }
    let base = if r.major >= 9 { off + 8 } else { off + 0x10 };
    let name = r.string_at_ptr(base)?;
    // +8 path, +16 bind_skel, +24 bind_indices
    let bone_arr = r.u64(base + 32)? as usize;
    // +40 user_data, +48 user_dict
    let mut p = base + 56;
    let flags = if r.major < 9 {
        let f = r.u32(p)?;
        p += 4;
        f
    } else {
        r.u32(off + 4)?
    };
    let frame_count = r.u32(p)?;
    let _curve_count = r.u32(p + 4)?;
    let _baked_size = r.u32(p + 8)?;
    let bone_count = r.u16(p + 12)? as usize;

    let baked = (flags & 1) != 0;
    let looping = (flags & 4) != 0;
    let scale_mode = match (flags >> 8) & 3 {
        1 => ScaleMode::Standard,
        2 => ScaleMode::Maya,
        3 => ScaleMode::Softimage,
        _ => ScaleMode::None,
    };
    let rotation_mode = if ((flags >> 12) & 7) == 1 {
        RotationMode::Euler
    } else {
        RotationMode::Quaternion
    };

    let ba_stride = if r.major >= 9 { 0x38 } else { 0x28 };
    let mut bones = Vec::with_capacity(bone_count);
    for i in 0..bone_count {
        let bo = bone_arr + i * ba_stride;
        let bname = r.string_at_ptr(bo)?;
        let curve_arr = r.u64(bo + 8)? as usize;
        let base_data_off = r.u64(bo + 16)? as usize;
        let bflags = r.u32(bo + 24)?;
        let curve_cnt = r.u8(bo + 30)? as usize;

        let mut base_trs = BoneBase::default();
        if base_data_off != 0 {
            let mut cursor = base_data_off;
            if (bflags & (1 << 3)) != 0 {
                base_trs.scale = Some([r.f32(cursor)?, r.f32(cursor + 4)?, r.f32(cursor + 8)?]);
                cursor += 12;
            }
            if (bflags & (1 << 4)) != 0 {
                let rw = if rotation_mode == RotationMode::Euler {
                    0.0
                } else {
                    r.f32(cursor + 12)?
                };
                base_trs.rotation = Some([r.f32(cursor)?, r.f32(cursor + 4)?, r.f32(cursor + 8)?, rw]);
                cursor += 16;
            }
            if (bflags & (1 << 5)) != 0 {
                base_trs.translation =
                    Some([r.f32(cursor)?, r.f32(cursor + 4)?, r.f32(cursor + 8)?]);
            }
        }

        let mut curves = Vec::with_capacity(curve_cnt);
        for c in 0..curve_cnt {
            curves.push(read_anim_curve(r, curve_arr + c * 0x30)?);
        }

        bones.push(BoneAnim {
            name: bname,
            base: base_trs,
            segment_scale_compensate: (bflags & (1 << 23)) != 0,
            curves,
        });
    }

    Ok(SkeletalAnim {
        name,
        frame_count,
        looping,
        baked,
        rotation_mode,
        scale_mode,
        bones,
    })
}

fn read_anim_curve(r: &Reader, off: usize) -> Result<AnimCurve> {
    // Switch AnimCurve is 0x30 bytes:
    // +0x00 frame_arr(8), +0x08 key_arr(8), +0x10 flags(2), num_keys(2), target_offset(4),
    // +0x18 start_frame(4), end_frame(4), scale(4), offset(4), delta(4), pad(4)
    let frame_arr = r.u64(off)? as usize;
    let key_arr = r.u64(off + 8)? as usize;
    let flags = r.u16(off + 16)?;
    let num_keys = r.u16(off + 18)? as usize;
    let target_offset = r.u32(off + 20)?;
    let start_frame = r.f32(off + 24)?;
    let end_frame = r.f32(off + 28)?;
    let raw_scale = r.f32(off + 32)?;
    let raw_offset_u32 = r.u32(off + 36)?;
    let raw_offset = f32::from_bits(raw_offset_u32);
    let delta = r.f32(off + 40)?;

    let frame_type = flags & 0x03;
    let key_type = (flags >> 2) & 0x03;
    let curve_type = (flags >> 4) & 0x07;
    let pre_wrap = match (flags >> 8) & 0x03 {
        1 => CurveWrap::Repeat,
        2 => CurveWrap::Mirror,
        _ => CurveWrap::Clamp,
    };
    let post_wrap = match (flags >> 12) & 0x03 {
        1 => CurveWrap::Repeat,
        2 => CurveWrap::Mirror,
        _ => CurveWrap::Clamp,
    };

    let mut frames = Vec::with_capacity(num_keys);
    for i in 0..num_keys {
        let f = match frame_type {
            0 => r.f32(frame_arr + i * 4)?,
            1 => r.i16(frame_arr + i * 2)? as f32 / 32.0,
            _ => r.u8(frame_arr + i)? as f32,
        };
        frames.push(f);
    }

    let scale = if raw_scale > 0.0 { raw_scale } else { 1.0 };
    let (interpolation, elems) = match curve_type {
        0 => (CurveInterpolation::Hermite, 4usize),
        1 => (CurveInterpolation::Linear, 2usize),
        2 => (CurveInterpolation::Linear, 1usize),
        4 | 5 => (CurveInterpolation::StepInt, 1usize),
        6 | 7 => (CurveInterpolation::StepBool, 1usize),
        _ => (CurveInterpolation::Linear, 1usize),
    };

    let mut keys = Vec::with_capacity(num_keys);
    if interpolation == CurveInterpolation::StepBool {
        for i in 0..num_keys {
            let word = r.u32(key_arr + (i / 32) * 4)?;
            let bit = (word >> (i % 32)) & 1;
            keys.push([bit as f32, 0.0, 0.0, 0.0]);
        }
    } else if interpolation == CurveInterpolation::StepInt {
        let off_i = raw_offset_u32 as i32;
        for i in 0..num_keys {
            let raw = match key_type {
                0 => r.i32(key_arr + i * 4)?,
                1 => r.i16(key_arr + i * 2)? as i32,
                _ => r.i8(key_arr + i)? as i32,
            };
            keys.push([(raw.wrapping_add(off_i)) as f32, 0.0, 0.0, 0.0]);
        }
    } else {
        for i in 0..num_keys {
            let mut k = [0.0f32; 4];
            for e in 0..elems {
                let idx = i * elems + e;
                let raw = match key_type {
                    0 => r.f32(key_arr + idx * 4)?,
                    1 => r.i16(key_arr + idx * 2)? as f32,
                    _ => r.i8(key_arr + idx)? as f32,
                };
                k[e] = if e == 0 {
                    raw * scale + raw_offset
                } else {
                    raw * scale
                };
            }
            keys.push(k);
        }
    }

    Ok(AnimCurve {
        target_offset,
        interpolation,
        pre_wrap,
        post_wrap,
        start_frame,
        end_frame,
        delta,
        frames,
        keys,
    })
}

fn read_material_anim(r: &Reader, off: usize) -> Result<MaterialAnim> {
    if r.data.get(off..off + 4) != Some(b"FMAA") {
        bail!("expected FMAA at {off:#x}");
    }
    let name = r.string_at_ptr(off + 0x10)?;
    let mat_arr = r.u64(off + 0x30)? as usize;
    let mut tex_names_arr = r.u64(off + 0x40)? as usize;
    if tex_names_arr != 0 && r.u64(tex_names_arr)? == u64::MAX {
        tex_names_arr = r.u64(off + 0x38)? as usize; // saved by Joobitz 0.1.0
    }
    let flags = r.u32(off + 0x60)?;
    let mat_cnt = r.u16(off + 0x64)? as usize;
    let frame_count = r.u32(off + 0x68)?;
    let tex_cnt = r.u16(off + 0x76)? as usize;

    let mut texture_names = Vec::with_capacity(tex_cnt);
    if tex_names_arr != 0 {
        for i in 0..tex_cnt {
            texture_names.push(r.string_at_ptr(tex_names_arr + i * 8)?);
        }
    }

    let kind = if !texture_names.is_empty() || name.ends_with("_ftp") || name.ends_with("_tp") {
        MaterialAnimKind::TexturePattern
    } else if name.ends_with("_fcl") || name.ends_with("_cl") {
        MaterialAnimKind::Color
    } else if name.ends_with("_fts") || name.ends_with("_ts") {
        MaterialAnimKind::TexSrt
    } else if name.ends_with("_fvm") || name.ends_with("_vm") {
        MaterialAnimKind::Visibility
    } else {
        MaterialAnimKind::ShaderParam
    };

    let mut entries = Vec::with_capacity(mat_cnt);
    for i in 0..mat_cnt {
        // MaterialAnimData is 0x40 bytes in Switch v8
        let mo = mat_arr + i * 0x40;
        let mat_name = r.string_at_ptr(mo)?;
        let param_info_arr = r.u64(mo + 0x08)? as usize;
        let tp_info_arr = r.u64(mo + 0x10)? as usize;
        let curve_arr = r.u64(mo + 0x18)? as usize;
        let const_arr = r.u64(mo + 0x20)? as usize;
        let _param_curve_idx = r.u16(mo + 0x28)?;
        let _tp_curve_idx = r.u16(mo + 0x2A)?;
        let vis_curve_idx = r.u16(mo + 0x2C)?;
        let vis_const_idx = r.u16(mo + 0x2E)?;
        let _begin_vis_const = r.u16(mo + 0x30)?;
        let param_info_cnt = r.u16(mo + 0x32)? as usize;
        let tp_info_cnt = r.u16(mo + 0x34)? as usize;
        let const_cnt = r.u16(mo + 0x36)? as usize;
        let curve_cnt = r.u16(mo + 0x38)? as usize;

        let mut curves = Vec::with_capacity(curve_cnt);
        if curve_arr != 0 {
            for c in 0..curve_cnt {
                if let Ok(cv) = read_anim_curve(r, curve_arr + c * 0x30) {
                    curves.push(cv);
                }
            }
        }
        let mut constants = Vec::with_capacity(const_cnt);
        if const_arr != 0 {
            for k in 0..const_cnt {
                let off_u32 = r.u32(const_arr + k * 8)?;
                let val_u32 = r.u32(const_arr + k * 8 + 4)?;
                constants.push((off_u32, val_u32));
            }
        }

        let mut tex_patterns = Vec::with_capacity(tp_info_cnt);
        if tp_info_arr != 0 {
            for t in 0..tp_info_cnt {
                let to = tp_info_arr + t * 0x10;
                let sname = r.string_at_ptr(to)?;
                let c_idx = r.u16(to + 8)?;
                let b_const = r.u16(to + 10)?;
                let curve = if c_idx != u16::MAX {
                    curves.get(c_idx as usize).cloned()
                } else {
                    None
                };
                let constant_tex_index = if b_const != u16::MAX {
                    constants.get(b_const as usize).map(|&(_, v)| v as u16)
                } else {
                    None
                };
                tex_patterns.push(TexPatternTrack {
                    sampler_name: sname,
                    constant_tex_index,
                    curve,
                });
            }
        }

        let mut param_tracks = Vec::with_capacity(param_info_cnt);
        if param_info_arr != 0 {
            for pi in 0..param_info_cnt {
                let po = param_info_arr + pi * 0x18;
                let pname = r.string_at_ptr(po)?;
                let begin_curve = r.u16(po + 8)?;
                let float_c = r.u16(po + 10)? as usize;
                let int_c = r.u16(po + 12)? as usize;
                let begin_const = r.u16(po + 14)?;
                let const_c = r.u16(po + 16)?;
                let mut p_curves = Vec::new();
                if begin_curve != u16::MAX {
                    for j in 0..(float_c + int_c) {
                        if let Some(cv) = curves.get(begin_curve as usize + j) {
                            p_curves.push(cv.clone());
                        }
                    }
                }
                let mut p_consts = Vec::new();
                if begin_const != u16::MAX && const_c != u16::MAX {
                    for &(o, v) in constants.iter().skip(begin_const as usize).take(const_c as usize) {
                        p_consts.push((o, f32::from_bits(v)));
                    }
                }
                param_tracks.push(ShaderParamTrack {
                    param_name: pname,
                    base_offset: 0,
                    constants: p_consts,
                    curves: p_curves,
                });
            }
        }

        let visibility_curve = if vis_curve_idx != u16::MAX {
            curves.get(vis_curve_idx as usize).cloned()
        } else {
            None
        };
        let visibility_base = if vis_const_idx != u16::MAX {
            constants.get(vis_const_idx as usize).map(|&(_, v)| v != 0)
        } else {
            None
        };

        entries.push(MaterialAnimEntry {
            material_name: mat_name,
            tex_patterns,
            param_tracks,
            visibility_base,
            visibility_curve,
        });
    }

    Ok(MaterialAnim {
        name,
        frame_count,
        looping: (flags & 4) != 0,
        kind,
        texture_names,
        entries,
    })
}

fn read_bone_vis_anim(r: &Reader, off: usize) -> Result<BoneVisAnim> {
    if r.data.get(off..off + 4) != Some(b"FBVS") {
        bail!("expected FBVS at {off:#x}");
    }
    let name = r.string_at_ptr(off + 0x10)?;
    let curve_arr = r.u64(off + 0x30)? as usize;
    let base_arr = r.u64(off + 0x38)? as usize;
    let names_arr = r.u64(off + 0x40)? as usize;
    let flags = r.u16(off + 0x58)?;
    let frame_count = r.u32(off + 0x5C)?;
    let name_count = r.u16(off + 0x60)? as usize;
    let curve_count = r.u16(off + 0x62)? as usize;

    let mut bone_names = Vec::with_capacity(name_count);
    for i in 0..name_count {
        bone_names.push(r.string_at_ptr(names_arr + i * 8)?);
    }

    let mut base_values = Vec::with_capacity(name_count);
    for i in 0..name_count {
        let word = if base_arr != 0 {
            r.u32(base_arr + (i / 32) * 4)?
        } else {
            u32::MAX
        };
        base_values.push(((word >> (i % 32)) & 1) != 0);
    }

    let mut curves = Vec::with_capacity(curve_count);
    for c in 0..curve_count {
        curves.push(read_anim_curve(r, curve_arr + c * 0x30)?);
    }

    Ok(BoneVisAnim {
        name,
        frame_count,
        looping: (flags & 4) != 0,
        bone_names,
        base_values,
        curves,
    })
}
