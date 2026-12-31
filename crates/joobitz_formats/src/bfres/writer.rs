//! Complete Switch BFRES v8.1.1 binary writer with real Patricia Trie (`_DIC`),
//! 4096-byte aligned NVN GPU Buffer Pool (`BufferInfo` + `MemoryPool`), embedded `textures.bntx`,
//! FMDL / FSKL / FVTX / FSHP / FMAT / FSKA / FMAA / FBVS, and 5-section `_RLT` Relocation Table!

use super::*;
use crate::bntx::write_rlt;
use crate::patricia::build_res_dic;
use crate::sarc::align_up;
use anyhow::Result;
use std::collections::HashMap;

struct BfresBuilder {
    buf: Vec<u8>,
    sec0_ptrs: Vec<usize>,
    sec1_ptrs: Vec<usize>,
    sec3_ptrs: Vec<usize>,
    sec4_ptrs: Vec<usize>,
    strings: Vec<String>,
    str_map: HashMap<String, usize>,
    str_fixups: Vec<(usize, usize)>, // (ptr_pos, str_idx)
}

impl BfresBuilder {
    fn new() -> Self {
        let mut b = Self {
            buf: Vec::with_capacity(64 * 1024),
            sec0_ptrs: Vec::new(),
            sec1_ptrs: Vec::new(),
            sec3_ptrs: Vec::new(),
            sec4_ptrs: Vec::new(),
            strings: Vec::new(),
            str_map: HashMap::new(),
            str_fixups: Vec::new(),
        };
        b.intern("");
        b
    }

    fn intern(&mut self, s: &str) -> usize {
        if let Some(&idx) = self.str_map.get(s) {
            return idx;
        }
        let idx = self.strings.len();
        self.strings.push(s.to_string());
        self.str_map.insert(s.to_string(), idx);
        idx
    }

    fn pos(&self) -> usize {
        self.buf.len()
    }

    fn align(&mut self, a: usize) {
        let next = align_up(self.buf.len(), a);
        self.buf.resize(next, 0);
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn set_u16(&mut self, at: usize, v: u16) {
        self.buf[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn set_u32(&mut self, at: usize, v: u32) {
        self.buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn set_u64(&mut self, at: usize, v: u64) {
        self.buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn set_sec0_ptr(&mut self, at: usize, target: usize) {
        if target != 0 {
            self.set_u64(at, target as u64);
            self.sec0_ptrs.push(at);
        }
    }

    fn write_string_ptr(&mut self, s: &str) {
        let sidx = self.intern(s);
        let at = self.pos();
        self.u64(0);
        self.sec0_ptrs.push(at);
        self.str_fixups.push((at, sidx));
    }

    fn patch_string_ptr(&mut self, at: usize, s: &str) {
        let sidx = self.intern(s);
        self.sec0_ptrs.push(at);
        self.str_fixups.push((at, sidx));
    }

    fn write_dict(&mut self, keys: &[String]) -> usize {
        if keys.is_empty() {
            return 0;
        }
        self.align(8);
        let start = self.pos();
        let nodes = build_res_dic(keys);
        self.u32(0); // signature (Switch v8 uses 0)
        self.u32(keys.len() as u32);
        for node in nodes {
            self.i32(node.ref_bit);
            self.u16(node.idx_left);
            self.u16(node.idx_right);
            self.write_string_ptr(&node.key);
        }
        start
    }
}

struct EncodedShape {
    lods: Vec<(usize, usize, u32, u32, u32)>,
    bbox_center: [f32; 3],
    bbox_extent: [f32; 3],
    radius: f32,
}

struct EncodedVb {
    pool_rel_off: usize,
    sub_sizes: Vec<u32>,
    sub_strides: Vec<u32>,
    attr_layout: Vec<(String, SwitchAttribFormat, u16, u8)>,
}

pub fn write_bfres(file: &BfresFile) -> Result<Vec<u8>> {
    let mut b = BfresBuilder::new();

    // Prepare GPU buffers (section 1 = index buffers, section 2 = vertex buffers)
    let mut index_pool: Vec<u8> = Vec::new();
    let mut vertex_pool: Vec<u8> = Vec::new();

    let mut enc_models_vbs: Vec<Vec<EncodedVb>> = Vec::with_capacity(file.models.len());
    let mut enc_models_shps: Vec<Vec<EncodedShape>> = Vec::with_capacity(file.models.len());

    // First pack all index buffers into `index_pool`.
    for model in &file.models {
        let mut shps = Vec::with_capacity(model.shapes.len());
        for shape in &model.shapes {
            let mut lods = Vec::with_capacity(shape.lods.len());
            for lod in &shape.lods {
                let off = align_up(index_pool.len(), 8);
                index_pool.resize(off, 0);
                let max_idx = lod.indices.iter().copied().max().unwrap_or(0);
                let (fmt_raw, start_len) = (if max_idx > u16::MAX as u32 { 2u32 } else { 1u32 }, index_pool.len());
                if fmt_raw == 2 {
                    for &idx in &lod.indices {
                        index_pool.extend_from_slice(&idx.to_le_bytes());
                    }
                } else {
                    for &idx in &lod.indices {
                        index_pool.extend_from_slice(&(idx as u16).to_le_bytes());
                    }
                }
                let byte_len = index_pool.len() - start_len;
                let prim_raw = match lod.primitive {
                    PrimitiveType::Triangles => 3,
                    PrimitiveType::TriangleStrip => 4,
                    PrimitiveType::Other(v) => v,
                };
                lods.push((off, byte_len, prim_raw, fmt_raw, lod.indices.len() as u32));
            }
            // Compute AABB & bounding radius from vertex positions
            let (bbox_center, bbox_extent, radius) = compute_shape_bounds(model, shape);
            shps.push(EncodedShape {
                lods,
                bbox_center,
                bbox_extent,
                radius,
            });
        }
        enc_models_shps.push(shps);
    }

    let index_pool_aligned_len = align_up(index_pool.len(), 16);
    index_pool.resize(index_pool_aligned_len, 0);

    // Next pack all vertex buffers into `vertex_pool` (offsets are relative to start of `BufferInfo` = `index_pool.len() + ...`).
    for model in &file.models {
        let mut vbs = Vec::with_capacity(model.vertex_buffers.len());
        for vb in &model.vertex_buffers {
            let vb_start = align_up(vertex_pool.len(), 8);
            vertex_pool.resize(vb_start, 0);
            let pool_rel_off = index_pool.len() + vb_start;

            // Put each attribute in its own compact sub-buffer (8-byte aligned), matching Switch NVN alignment.
            let mut sub_sizes = Vec::with_capacity(vb.attributes.len());
            let mut sub_strides = Vec::with_capacity(vb.attributes.len());
            let mut attr_layout = Vec::with_capacity(vb.attributes.len());

            for (ai, attr) in vb.attributes.iter().enumerate() {
                let s_start = align_up(vertex_pool.len(), 8);
                vertex_pool.resize(s_start, 0);
                let stride = attr.format.byte_size();
                let vc = vb.vertex_count as usize;
                let bytes = encode_switch_attribute(&attr.name, attr.format, &attr.values, vc, stride);
                sub_sizes.push(bytes.len() as u32);
                sub_strides.push(stride as u32);
                attr_layout.push((attr.name.clone(), attr.format, 0u16, ai as u8));
                vertex_pool.extend_from_slice(&bytes);
            }
            vbs.push(EncodedVb {
                pool_rel_off,
                sub_sizes,
                sub_strides,
                attr_layout,
            });
        }
        enc_models_vbs.push(vbs);
    }

    // Prepare external files list (serialized BNTX + other external files).
    let mut all_externals: Vec<(String, Vec<u8>)> = Vec::new();
    if let Some(ref bntx) = file.bntx {
        all_externals.push(("textures.bntx".to_string(), bntx.to_bytes()?));
    }
    for (ename, data) in &file.external_files {
        all_externals.push((ename.clone(), data.clone()));
    }

    // ---- Switch BFRES v8.1.1 Header (0xD0 bytes) ----
    b.buf.resize(0xD0, 0);
    b.buf[0x00..0x08].copy_from_slice(b"FRES    ");
    let raw_ver = (8u32 << 16) | (1u32 << 8) | 1u32;
    b.set_u32(0x08, raw_ver);
    b.set_u16(0x0C, 0xFEFF);
    let has_blocks = !index_pool.is_empty() || !vertex_pool.is_empty() || !all_externals.is_empty();
    b.buf[0x0E] = if has_blocks { 12 } else { 3 }; // log2 of the file's alignment
    b.buf[0x0F] = 0;
    // 0x10 name_off (u32, patched after _STR)
    b.set_u16(0x14, 0); // flags
    b.set_u16(0x16, 0x00D0); // first block offset
    // 0x18 reloc_off (u32), 0x1C file_size (u32)

    b.patch_string_ptr(0x20, &file.name);
    // 0x28 model_arr, 0x30 model_dic
    // 0x38 ska_arr, 0x40 ska_dic
    // 0x48 fmaa_arr, 0x50 fmaa_dic
    // 0x58 fbvs_arr, 0x60 fbvs_dic
    // 0x68 fsha_arr, 0x70 fsha_dic
    // 0x78 fscn_arr, 0x80 fscn_dic
    // 0x88 mem_pool, 0x90 buf_info
    // 0x98 ext_arr, 0xA0 ext_dic
    // 0xA8 reserved, 0xB0 first string, 0xB8 string pool size, then the counts
    b.set_u16(0xBC, file.models.len() as u16);
    b.set_u16(0xBE, file.skeletal_anims.len() as u16);
    b.set_u16(0xC0, file.material_anims.len() as u16);
    b.set_u16(0xC2, file.bone_vis_anims.len() as u16);
    b.set_u16(0xC8, all_externals.len() as u16);

    // Track places that must be patched with `mem_pool_off` (sec3) and `buf_info` (sec1).
    let mut mem_pool_patch_sites: Vec<usize> = Vec::new();
    let has_gpu_buffers = !index_pool.is_empty() || !vertex_pool.is_empty();

    // ---- Write FMDL Array & Substructures ----
    let model_names: Vec<String> = file.models.iter().map(|m| m.name.clone()).collect();
    if !file.models.is_empty() {
        b.align(8);
        let model_arr_off = b.pos();
        b.set_sec0_ptr(0x28, model_arr_off);
        b.buf.resize(model_arr_off + file.models.len() * 0x78, 0);

        let model_dic_off = b.write_dict(&model_names);
        b.set_sec0_ptr(0x30, model_dic_off);

        for (mi, model) in file.models.iter().enumerate() {
            let mo = model_arr_off + mi * 0x78;
            b.buf[mo..mo + 4].copy_from_slice(b"FMDL");
            b.patch_string_ptr(mo + 0x10, &model.name);
            b.patch_string_ptr(mo + 0x18, "");

            // Skeleton
            let skel_off = write_skeleton(&mut b, &model.skeleton);
            b.set_sec0_ptr(mo + 0x20, skel_off);

            // Vertex Buffers (0x60 bytes each in Switch v8)
            let mut fvtx_offsets = Vec::with_capacity(model.vertex_buffers.len());
            if !model.vertex_buffers.is_empty() {
                b.align(8);
                let fvtx_arr = b.pos();
                b.set_sec0_ptr(mo + 0x28, fvtx_arr);
                b.buf.resize(fvtx_arr + model.vertex_buffers.len() * 0x60, 0);
                for (vi, vb) in model.vertex_buffers.iter().enumerate() {
                    let vo = fvtx_arr + vi * 0x60;
                    fvtx_offsets.push(vo);
                    write_vertex_buffer(
                        &mut b,
                        vo,
                        vi as u16,
                        vb,
                        &enc_models_vbs[mi][vi],
                        &mut mem_pool_patch_sites,
                    );
                }
            }

            // Shapes
            let shape_names: Vec<String> = model.shapes.iter().map(|s| s.name.clone()).collect();
            if !model.shapes.is_empty() {
                b.align(8);
                let fshp_arr = b.pos();
                b.set_sec0_ptr(mo + 0x30, fshp_arr);
                b.buf.resize(fshp_arr + model.shapes.len() * 0x70, 0);
                let fshp_dic = b.write_dict(&shape_names);
                b.set_sec0_ptr(mo + 0x38, fshp_dic);

                for (si, shape) in model.shapes.iter().enumerate() {
                    let so = fshp_arr + si * 0x70;
                    let fvtx_ptr = fvtx_offsets
                        .get(shape.vertex_buffer_index)
                        .copied()
                        .unwrap_or(0);
                    write_shape(
                        &mut b,
                        so,
                        si as u16,
                        shape,
                        fvtx_ptr,
                        &enc_models_shps[mi][si].lods,
                        enc_models_shps[mi][si].bbox_center,
                        enc_models_shps[mi][si].bbox_extent,
                        enc_models_shps[mi][si].radius,
                        &mut mem_pool_patch_sites,
                    );
                }
            }

            // Materials
            let mat_names: Vec<String> = model.materials.iter().map(|m| m.name.clone()).collect();
            if !model.materials.is_empty() {
                b.align(8);
                let fmat_arr = b.pos();
                b.set_sec0_ptr(mo + 0x40, fmat_arr);
                b.buf.resize(fmat_arr + model.materials.len() * 0xB8, 0);
                let fmat_dic = b.write_dict(&mat_names);
                b.set_sec0_ptr(mo + 0x48, fmat_dic);

                for (mati, mat) in model.materials.iter().enumerate() {
                    let mato = fmat_arr + mati * 0xB8;
                    write_material(&mut b, mato, mati as u16, mat);
                }
            }

            // Counts at +0x68
            let total_verts: u32 = model.vertex_buffers.iter().map(|v| v.vertex_count).sum();
            b.set_u16(mo + 0x68, model.vertex_buffers.len() as u16);
            b.set_u16(mo + 0x6A, model.shapes.len() as u16);
            b.set_u16(mo + 0x6C, model.materials.len() as u16);
            b.set_u16(mo + 0x6E, 0); // user data count
            b.set_u32(mo + 0x70, total_verts);
        }
    }

    // ---- Write FSKA Skeletal Animations ----
    if !file.skeletal_anims.is_empty() {
        b.align(8);
        let ska_arr = b.pos();
        b.set_sec0_ptr(0x38, ska_arr);
        b.buf.resize(ska_arr + file.skeletal_anims.len() * 0x60, 0);
        let ska_names: Vec<String> = file.skeletal_anims.iter().map(|a| a.name.clone()).collect();
        let ska_dic = b.write_dict(&ska_names);
        b.set_sec0_ptr(0x40, ska_dic);

        for (i, anim) in file.skeletal_anims.iter().enumerate() {
            write_skeletal_anim(&mut b, ska_arr + i * 0x60, anim);
        }
    }

    // ---- Write FMAA Material Animations ----
    if !file.material_anims.is_empty() {
        b.align(8);
        let fmaa_arr = b.pos();
        b.set_sec0_ptr(0x48, fmaa_arr);
        b.buf.resize(fmaa_arr + file.material_anims.len() * 0x78, 0);
        let fmaa_names: Vec<String> = file.material_anims.iter().map(|a| a.name.clone()).collect();
        let fmaa_dic = b.write_dict(&fmaa_names);
        b.set_sec0_ptr(0x50, fmaa_dic);

        for (i, anim) in file.material_anims.iter().enumerate() {
            write_material_anim(&mut b, fmaa_arr + i * 0x78, anim);
        }
    }

    // ---- Write FBVS Bone Visibility Animations ----
    if !file.bone_vis_anims.is_empty() {
        b.align(8);
        let fbvs_arr = b.pos();
        b.set_sec0_ptr(0x58, fbvs_arr);
        b.buf.resize(fbvs_arr + file.bone_vis_anims.len() * 0x68, 0);
        let fbvs_names: Vec<String> = file.bone_vis_anims.iter().map(|a| a.name.clone()).collect();
        let fbvs_dic = b.write_dict(&fbvs_names);
        b.set_sec0_ptr(0x60, fbvs_dic);

        for (i, anim) in file.bone_vis_anims.iter().enumerate() {
            write_bone_vis_anim(&mut b, fbvs_arr + i * 0x68, anim);
        }
    }

    // ---- BufferInfo struct (0x18 bytes in sec0) ----
    let buf_info_pos = if has_gpu_buffers {
        b.align(8);
        let p = b.pos();
        b.set_sec0_ptr(0x90, p);
        b.u32(0x22); // NVN flags: CpuCached | GpuCached | IndexBuffer | VertexBuffer
        b.u32(0); // size (patched below)
        b.u64(0); // buffer_offset (patched to sec1 start)
        b.u64(0); // reserved
        Some(p)
    } else {
        None
    };

    // ---- External File Table (16 bytes each in sec0, payloads in sec4) ----
    let mut ext_entry_offsets = Vec::with_capacity(all_externals.len());
    if !all_externals.is_empty() {
        b.align(8);
        let ext_arr = b.pos();
        b.set_sec0_ptr(0x98, ext_arr);
        for (i, (_, data)) in all_externals.iter().enumerate() {
            let eo = ext_arr + i * 16;
            ext_entry_offsets.push(eo);
            b.u64(0); // data offset (sec4)
            b.u64(data.len() as u64);
        }
        let ext_names: Vec<String> = all_externals.iter().map(|(n, _)| n.clone()).collect();
        let ext_dic = b.write_dict(&ext_names);
        b.set_sec0_ptr(0xA0, ext_dic);
    }

    // ---- Write `_STR` String Table ----
    b.align(8);
    let str_blk_off = b.pos();
    b.buf.extend_from_slice(b"_STR");
    b.u32(0); // next block
    b.u64(0); // block size
    b.u32(b.strings.len() as u32 - 1); // the empty string is not counted
    let str_table_content_off = b.pos();
    b.set_sec0_ptr(0xB0, str_table_content_off);

    let mut str_offsets = Vec::with_capacity(b.strings.len());
    let strings_clone = std::mem::take(&mut b.strings);
    for s in &strings_clone {
        b.align(2);
        str_offsets.push(b.pos());
        b.u16(s.len() as u16);
        b.buf.extend_from_slice(s.as_bytes());
        b.u8(0);
    }
    let str_blk_size = (b.pos() - str_blk_off) as u32;
    b.set_u64(str_blk_off + 8, str_blk_size as u64);
    b.set_u32(0xB8, (b.pos() - str_table_content_off) as u32);

    // Patch file name at header +0x10 (points to string chars, not length prefix)
    let file_name_idx = *b.str_map.get(&file.name).unwrap_or(&0);
    b.set_u32(0x10, (str_offsets[file_name_idx] + 2) as u32);

    // Patch all string pointers
    for (ptr_pos, sidx) in std::mem::take(&mut b.str_fixups) {
        b.set_u64(ptr_pos, str_offsets[sidx] as u64);
    }

    let sec0_size = b.pos();

    // ---- Section 1 & 2: GPU Index + Vertex Buffers (4096-byte aligned) ----
    let mut rlt_sections: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    rlt_sections.push((0, sec0_size, std::mem::take(&mut b.sec0_ptrs)));

    if has_gpu_buffers {
        b.align(0x1000);
        let sec1_start = b.pos();
        b.buf.extend_from_slice(&index_pool);
        let sec1_size = index_pool.len();

        let sec2_start = b.pos();
        b.buf.extend_from_slice(&vertex_pool);
        b.align(0x1000);
        let sec2_size = b.pos() - sec2_start;
        let total_buf_size = (b.pos() - sec1_start) as u32;

        if let Some(bi) = buf_info_pos {
            b.set_u32(bi + 4, total_buf_size);
            b.set_u64(bi + 8, sec1_start as u64);
            b.sec1_ptrs.push(bi + 8);
        }

        // Section 3: MemoryPool (0x120 bytes, 4096-byte aligned)
        let sec3_start = b.pos();
        b.buf.resize(sec3_start + 0x120, 0);
        b.set_u64(0x88, sec3_start as u64);
        b.sec3_ptrs.push(0x88);
        for site in mem_pool_patch_sites {
            b.set_u64(site, sec3_start as u64);
            b.sec3_ptrs.push(site);
        }

        rlt_sections.push((sec1_start, sec1_size, std::mem::take(&mut b.sec1_ptrs)));
        rlt_sections.push((sec2_start, sec2_size, Vec::new()));
        rlt_sections.push((sec3_start, 0x120, std::mem::take(&mut b.sec3_ptrs)));
    }

    // ---- Section 4: External Files (`textures.bntx`, 4096-byte aligned) ----
    if !all_externals.is_empty() {
        b.align(0x1000);
        let sec4_start = b.pos();
        for (i, (_, data)) in all_externals.iter().enumerate() {
            b.align(0x1000);
            let fstart = b.pos();
            b.buf.extend_from_slice(data);
            b.set_u64(ext_entry_offsets[i], fstart as u64);
            b.sec4_ptrs.push(ext_entry_offsets[i]);
        }
        b.align(0x1000);
        let sec4_size = b.pos() - sec4_start;
        rlt_sections.push((sec4_start, sec4_size, std::mem::take(&mut b.sec4_ptrs)));
    }

    // ---- `_RLT` Relocation Table ----
    b.align(8);
    let rlt_off = b.pos();
    b.set_u32(0x18, rlt_off as u32);
    let borrowed: Vec<(usize, usize, &[usize])> = rlt_sections
        .iter()
        .map(|(p, s, v)| (*p, *s, v.as_slice()))
        .collect();
    write_rlt(&mut b.buf, rlt_off, &borrowed);

    let total_size = b.pos() as u32;
    b.set_u32(0x1C, total_size);
    Ok(b.buf)
}

fn write_skeleton(b: &mut BfresBuilder, skel: &Skeleton) -> usize {
    b.align(8);
    let start = b.pos();
    // FSKL v8 header: 0x58 bytes (0x10 hdr + 5*8 ptrs + 16 pad + 4 flags + 6 counts + 6 pad)
    b.buf.resize(start + 0x58, 0);
    b.buf[start..start + 4].copy_from_slice(b"FSKL");

    let bone_names: Vec<String> = skel.bones.iter().map(|bn| bn.name.clone()).collect();
    let dic_off = b.write_dict(&bone_names);
    b.set_sec0_ptr(start + 0x10, dic_off);

    // Bone array (0x60 bytes each in Switch v8: 0x28 header + 0x38 fields)
    if !skel.bones.is_empty() {
        b.align(8);
        let arr_off = b.pos();
        b.set_sec0_ptr(start + 0x18, arr_off);
        for (i, bone) in skel.bones.iter().enumerate() {
            let bo = b.pos();
            b.buf.resize(bo + 0x60, 0);
            b.patch_string_ptr(bo, &bone.name);
            // +0x08 user_data, +0x10 user_dic, +0x18..0x28 v8 reserved
            let foff = bo + 0x28;
            b.set_u16(foff, i as u16);
            b.set_u16(foff + 2, bone.parent.map(|p| p as i16).unwrap_or(-1) as u16);
            b.set_u16(foff + 4, bone.smooth_matrix_index as u16);
            b.set_u16(foff + 6, bone.rigid_matrix_index as u16);
            b.set_u16(foff + 8, bone.billboard_index as u16);
            b.set_u16(foff + 10, 0);
            let mut flags = bone.flags;
            if bone.visible {
                flags |= 1;
            } else {
                flags &= !1;
            }
            match bone.rotation {
                BoneRotation::Euler(_) => flags = (flags & !(0b0111 << 12)) | (1 << 12),
                BoneRotation::Quaternion(_) => flags &= !(0b0111 << 12),
            }
            b.set_u32(foff + 12, flags);
            for (c, &s) in bone.scale.iter().enumerate() {
                b.set_u32(foff + 16 + c * 4, s.to_bits());
            }
            let r4 = match bone.rotation {
                BoneRotation::Euler([x, y, z]) => [x, y, z, 1.0],
                BoneRotation::Quaternion(q) => q,
            };
            for (c, &rv) in r4.iter().enumerate() {
                b.set_u32(foff + 28 + c * 4, rv.to_bits());
            }
            for (c, &t) in bone.translation.iter().enumerate() {
                b.set_u32(foff + 44 + c * 4, t.to_bits());
            }
        }
    }

    // Matrix palette
    let mut palette = skel.smooth_bones.clone();
    palette.extend_from_slice(&skel.rigid_bones);
    if !palette.is_empty() {
        b.align(8);
        let pal_off = b.pos();
        b.set_sec0_ptr(start + 0x20, pal_off);
        for &idx in &palette {
            b.u16(idx);
        }
    }

    // Inverse bind 3x4 matrices for smooth bones
    if !skel.smooth_bones.is_empty() {
        b.align(8);
        let inv_off = b.pos();
        b.set_sec0_ptr(start + 0x28, inv_off);
        let rest_world = anim::compute_rest_world_matrices(skel);
        for &bi in &skel.smooth_bones {
            let m = skel
                .bones
                .get(bi as usize)
                .and_then(|bn| bn.inverse_bind)
                .unwrap_or_else(|| {
                    let inv = rest_world
                        .get(bi as usize)
                        .copied()
                        .unwrap_or(glam::Mat4::IDENTITY)
                        .inverse()
                        .to_cols_array_2d();
                    [
                        [inv[0][0], inv[1][0], inv[2][0], inv[3][0]],
                        [inv[0][1], inv[1][1], inv[2][1], inv[3][1]],
                        [inv[0][2], inv[1][2], inv[2][2], inv[3][2]],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                });
            for row in 0..3 {
                for col in 0..4 {
                    b.f32(m[row][col]);
                }
            }
        }
    }

    // Header counts & flags at +0x48
    b.set_u32(start + 0x48, if skel.flags == 0 { 0x1200 } else { skel.flags });
    b.set_u16(start + 0x4C, skel.bones.len() as u16);
    b.set_u16(start + 0x4E, skel.smooth_bones.len() as u16);
    b.set_u16(start + 0x50, skel.rigid_bones.len() as u16);

    start
}

fn write_vertex_buffer(
    b: &mut BfresBuilder,
    vo: usize,
    idx: u16,
    vb: &VertexBuffer,
    enc: &EncodedVb,
    mem_pool_sites: &mut Vec<usize>,
) {
    b.buf[vo..vo + 4].copy_from_slice(b"FVTX");
    let base = vo + 0x10;

    // Attributes array (16 bytes each) + dictionary
    let attr_names: Vec<String> = enc.attr_layout.iter().map(|a| a.0.clone()).collect();
    if !enc.attr_layout.is_empty() {
        b.align(8);
        let attr_arr = b.pos();
        b.set_sec0_ptr(base, attr_arr);
        for (name, fmt, elem_off, buf_idx) in &enc.attr_layout {
            b.write_string_ptr(name);
            let fbytes = (*fmt as u16).to_be_bytes();
            b.u8(fbytes[0]);
            b.u8(fbytes[1]);
            b.u16(0);
            b.u16(*elem_off);
            b.u16(*buf_idx as u16);
        }
        let attr_dic = b.write_dict(&attr_names);
        b.set_sec0_ptr(base + 8, attr_dic);
    }

    // base + 16: memory pool pointer (patched to sec3)
    mem_pool_sites.push(base + 16);

    // Scratch the game fills in: a 0x48 byte buffer object (+24) and a pointer (+32) per buffer.
    let buf_cnt = enc.sub_sizes.len();
    if buf_cnt > 0 {
        b.align(8);
        let rt_bufs = b.pos();
        b.set_sec0_ptr(base + 24, rt_bufs);
        b.set_sec0_ptr(base + 32, rt_bufs + buf_cnt * 0x48);
        b.buf.resize(rt_bufs + buf_cnt * 0x50, 0);

        // base + 40: size_info array (16 bytes each: u32 size, 12 bytes pad)
        b.align(8);
        let size_arr = b.pos();
        b.set_sec0_ptr(base + 40, size_arr);
        for &sz in &enc.sub_sizes {
            b.u32(sz);
            b.u32(0);
            b.u64(0);
        }

        // base + 48: stride array (16 bytes each: u32 stride, 12 bytes pad)
        b.align(8);
        let stride_arr = b.pos();
        b.set_sec0_ptr(base + 48, stride_arr);
        for &st in &enc.sub_strides {
            b.u32(st);
            b.u32(0);
            b.u64(0);
        }
    }

    b.set_u32(base + 64, enc.pool_rel_off as u32);
    b.buf[base + 68] = enc.attr_layout.len() as u8;
    b.buf[base + 69] = buf_cnt as u8;
    b.set_u16(base + 70, idx);
    b.set_u32(base + 72, vb.vertex_count);
    b.set_u16(base + 76, vb.skin_count as u16);
    b.set_u16(base + 78, 8); // buffer alignment
}

#[allow(clippy::too_many_arguments)]
fn write_shape(
    b: &mut BfresBuilder,
    so: usize,
    idx: u16,
    shape: &Shape,
    fvtx_ptr: usize,
    lods: &[(usize, usize, u32, u32, u32)],
    bbox_center: [f32; 3],
    bbox_extent: [f32; 3],
    radius: f32,
    mem_pool_sites: &mut Vec<usize>,
) {
    b.buf[so..so + 4].copy_from_slice(b"FSHP");
    let base = so + 0x10;
    b.patch_string_ptr(base, &shape.name);
    b.set_sec0_ptr(base + 8, fvtx_ptr);

    // Meshes (56 bytes each)
    if !lods.is_empty() {
        b.align(8);
        let mesh_arr = b.pos();
        b.set_sec0_ptr(base + 16, mesh_arr);
        b.buf.resize(mesh_arr + lods.len() * 56, 0);

        for (i, &(face_off, byte_len, prim_raw, fmt_raw, idx_cnt)) in lods.iter().enumerate() {
            let mo = mesh_arr + i * 56;
            // SubMesh (1 entry: offset=0, count=idx_cnt)
            b.align(8);
            let sm_off = b.pos();
            b.u32(0);
            b.u32(idx_cnt);
            b.set_sec0_ptr(mo, sm_off);

            // mo + 8: memory pool (sec3)
            mem_pool_sites.push(mo + 8);

            // mo + 16: runtime buffer object (0x48 bytes)
            b.align(8);
            let rt_off = b.pos();
            b.buf.resize(rt_off + 0x48, 0);
            b.set_sec0_ptr(mo + 16, rt_off);

            // mo + 24: size_info (16 bytes: u32 byte_len, 12 pad)
            b.align(8);
            let sz_off = b.pos();
            b.u32(byte_len as u32);
            b.u32(0);
            b.u64(0);
            b.set_sec0_ptr(mo + 24, sz_off);

            b.set_u32(mo + 32, face_off as u32);
            b.set_u32(mo + 36, prim_raw);
            b.set_u32(mo + 40, fmt_raw);
            b.set_u32(mo + 44, idx_cnt);
            b.set_u32(mo + 48, 0); // first_vertex
            b.set_u16(mo + 52, 1); // sub_mesh_count
        }
    }

    // Skin bone index list
    if !shape.skin_bone_indices.is_empty() {
        b.align(8);
        let skin_off = b.pos();
        b.set_sec0_ptr(base + 24, skin_off);
        for &bi in &shape.skin_bone_indices {
            b.u16(bi);
        }
    }

    // Bounding boxes (per LOD: its submesh, then the total; center vec3 + extent vec3 = 24 bytes) & bounding radius (1 f32 per LOD)
    let box_cnt = lods.len().max(1);
    b.align(8);
    let bbox_off = b.pos();
    for _ in 0..box_cnt * 2 {
        for c in bbox_center {
            b.f32(c);
        }
        for e in bbox_extent {
            b.f32(e);
        }
    }
    b.set_sec0_ptr(base + 48, bbox_off);

    b.align(8);
    let rad_off = b.pos();
    for _ in 0..box_cnt {
        b.f32(radius);
    }
    b.set_sec0_ptr(base + 56, rad_off);

    // Header trailing fields at base + 72
    b.set_u32(base + 72, 0x02); // flags: HasBoundingBox
    b.set_u16(base + 76, idx);
    b.set_u16(base + 78, shape.material_index as u16);
    b.set_u16(base + 80, shape.bone_index as u16);
    b.set_u16(base + 82, shape.vertex_buffer_index as u16);
    b.set_u16(base + 84, shape.skin_bone_indices.len() as u16);
    b.buf[base + 86] = shape.skin_count;
    b.buf[base + 87] = lods.len() as u8;
    b.buf[base + 88] = 0; // key_shape_count
    b.buf[base + 89] = 0; // target_attrib_count
}

fn write_material(b: &mut BfresBuilder, mo: usize, idx: u16, mat: &Material) {
    b.buf[mo..mo + 4].copy_from_slice(b"FMAT");
    let base = mo + 0x10;
    b.patch_string_ptr(base, &mat.name);

    // Render Infos
    if !mat.render_infos.is_empty() {
        b.align(8);
        let ri_arr = b.pos();
        b.set_sec0_ptr(base + 8, ri_arr);
        b.buf.resize(ri_arr + mat.render_infos.len() * 24, 0);

        let ri_names: Vec<String> = mat.render_infos.iter().map(|r| r.name.clone()).collect();
        let ri_dic = b.write_dict(&ri_names);
        b.set_sec0_ptr(base + 16, ri_dic);

        for (i, ri) in mat.render_infos.iter().enumerate() {
            let ro = ri_arr + i * 24;
            b.patch_string_ptr(ro, &ri.name);
            b.align(8);
            let data_off = b.pos();
            let (cnt, kind) = match &ri.value {
                RenderInfoValue::Int(v) => {
                    for &x in v {
                        b.i32(x);
                    }
                    (v.len(), 0u8)
                }
                RenderInfoValue::Float(v) => {
                    for &x in v {
                        b.f32(x);
                    }
                    (v.len(), 1u8)
                }
                RenderInfoValue::String(v) => {
                    for s in v {
                        b.write_string_ptr(s);
                    }
                    (v.len(), 2u8)
                }
            };
            if cnt > 0 {
                b.set_sec0_ptr(ro + 8, data_off);
            }
            b.set_u16(ro + 16, cnt as u16);
            b.buf[ro + 18] = kind;
        }
    }

    // ShaderAssign (0x48 bytes)
    if let Some(ref sa) = mat.shader_assign {
        b.align(8);
        let sao = b.pos();
        b.set_sec0_ptr(base + 24, sao);
        b.buf.resize(sao + 0x48, 0);
        b.patch_string_ptr(sao, &sa.archive);
        b.patch_string_ptr(sao + 8, &sa.model);

        let write_str_map = |b: &mut BfresBuilder, pairs: &[(String, String)]| -> (usize, usize) {
            if pairs.is_empty() {
                return (0, 0);
            }
            b.align(8);
            let arr = b.pos();
            for (_, v) in pairs {
                b.write_string_ptr(v);
            }
            let keys: Vec<String> = pairs.iter().map(|(k, _)| k.clone()).collect();
            let dic = b.write_dict(&keys);
            (arr, dic)
        };

        let (aa, ad) = write_str_map(b, &sa.attributes);
        let (spa, spd) = write_str_map(b, &sa.samplers);
        let (oa, od) = write_str_map(b, &sa.options);
        b.set_sec0_ptr(sao + 16, aa);
        b.set_sec0_ptr(sao + 24, ad);
        b.set_sec0_ptr(sao + 32, spa);
        b.set_sec0_ptr(sao + 40, spd);
        b.set_sec0_ptr(sao + 48, oa);
        b.set_sec0_ptr(sao + 56, od);
        // +64: u32 revision
        b.buf[sao + 68] = sa.attributes.len() as u8;
        b.buf[sao + 69] = sa.samplers.len() as u8;
        b.set_u16(sao + 70, sa.options.len() as u16);
    }

    // Texture refs + runtime texture array
    let tex_count = mat.texture_refs.len().max(mat.samplers.len());
    if tex_count > 0 {
        b.align(8);
        let rt_tex = b.pos();
        b.buf.resize(rt_tex + tex_count * 8, 0);
        b.set_sec0_ptr(base + 32, rt_tex);

        b.align(8);
        let tex_names = b.pos();
        b.set_sec0_ptr(base + 40, tex_names);
        for i in 0..tex_count {
            let tname = mat.texture_refs.get(i).map(|s| s.as_str()).unwrap_or("");
            b.write_string_ptr(tname);
        }
    }

    // Samplers (32 bytes each) + runtime sampler array
    if !mat.samplers.is_empty() {
        b.align(8);
        let rt_samp = b.pos();
        b.buf.resize(rt_samp + mat.samplers.len() * 0x78, 0);
        b.set_sec0_ptr(base + 48, rt_samp);

        b.align(8);
        let samp_arr = b.pos();
        b.set_sec0_ptr(base + 56, samp_arr);
        for samp in &mat.samplers {
            let so = b.pos();
            b.buf.resize(so + 32, 0);
            b.buf[so] = samp.wrap_u.to_switch();
            b.buf[so + 1] = samp.wrap_v.to_switch();
            b.buf[so + 2] = samp.wrap_w.to_switch();
            b.buf[so + 3] = samp.compare;
            b.buf[so + 4] = samp.border;
            b.buf[so + 5] = samp.max_anisotropy.max(1);
            b.set_u16(so + 6, samp.packed_filter());
            b.set_u32(so + 8, samp.min_lod.to_bits());
            b.set_u32(so + 12, samp.max_lod.to_bits());
            b.set_u32(so + 16, samp.lod_bias.to_bits());
        }
        let samp_names: Vec<String> = mat.samplers.iter().map(|s| s.name.clone()).collect();
        let samp_dic = b.write_dict(&samp_names);
        b.set_sec0_ptr(base + 64, samp_dic);
    }

    // Shader Params + packed parameter data buffer
    let mut param_block: Vec<u8> = Vec::new();
    let mut param_offsets: Vec<u16> = Vec::with_capacity(mat.params.len());
    for p in &mat.params {
        let sz = p.param_type.byte_size();
        // Keep original data_offset if valid and non-overlapping, else append 4-byte aligned.
        let off = if (p.data_offset as usize) >= param_block.len() {
            let o = p.data_offset as usize;
            param_block.resize(o, 0);
            o
        } else {
            let o = align_up(param_block.len(), 4);
            param_block.resize(o, 0);
            o
        };
        param_offsets.push(off as u16);
        let start = param_block.len();
        encode_param_value(&p.param_type, &p.value, &mut param_block);
        if param_block.len() < start + sz {
            param_block.resize(start + sz, 0);
        }
    }
    let param_data_size = align_up(param_block.len(), 4);
    param_block.resize(param_data_size, 0);

    if !mat.params.is_empty() {
        b.align(8);
        let param_arr = b.pos();
        b.set_sec0_ptr(base + 72, param_arr);
        for (i, p) in mat.params.iter().enumerate() {
            let po = b.pos();
            b.buf.resize(po + 32, 0);
            // +0x00 runtime callback (8 zeros)
            b.patch_string_ptr(po + 8, &p.name);
            b.buf[po + 16] = p.param_type.to_raw();
            b.buf[po + 17] = p.param_type.byte_size() as u8;
            b.set_u16(po + 18, param_offsets[i]);
            b.set_u32(po + 20, u32::MAX); // uniform var offset
            b.set_u16(po + 24, p.depend_index);
            b.set_u16(po + 26, p.depended_index);
        }
        let param_names: Vec<String> = mat.params.iter().map(|p| p.name.clone()).collect();
        let param_dic = b.write_dict(&param_names);
        b.set_sec0_ptr(base + 80, param_dic);

        if !param_block.is_empty() {
            b.align(8);
            let pdata_off = b.pos();
            b.buf.extend_from_slice(&param_block);
            b.set_sec0_ptr(base + 88, pdata_off);
        }
    }

    // User Data (64 bytes each)
    if !mat.user_data.is_empty() {
        b.align(8);
        let ud_arr = b.pos();
        b.set_sec0_ptr(base + 96, ud_arr);
        b.buf.resize(ud_arr + mat.user_data.len() * 64, 0);
        let ud_names: Vec<String> = mat.user_data.iter().map(|u| u.name.clone()).collect();
        let ud_dic = b.write_dict(&ud_names);
        b.set_sec0_ptr(base + 104, ud_dic);

        for (i, ud) in mat.user_data.iter().enumerate() {
            let uo = ud_arr + i * 64;
            b.patch_string_ptr(uo, &ud.name);
            b.align(8);
            let data_off = b.pos();
            let (cnt, kind) = match &ud.value {
                UserDataValue::Int(v) => {
                    for &x in v {
                        b.i32(x);
                    }
                    (v.len(), 0u8)
                }
                UserDataValue::Float(v) => {
                    for &x in v {
                        b.f32(x);
                    }
                    (v.len(), 1u8)
                }
                UserDataValue::String(v) => {
                    for s in v {
                        b.write_string_ptr(s);
                    }
                    (v.len(), 2u8)
                }
                UserDataValue::Bytes(v) => {
                    b.buf.extend_from_slice(v);
                    (v.len(), 4u8)
                }
            };
            if cnt > 0 {
                b.set_sec0_ptr(uo + 8, data_off);
            }
            b.set_u32(uo + 16, cnt as u32);
            b.buf[uo + 20] = kind;
        }
    }

    // Volatile parameter flags (none set)
    if !mat.params.is_empty() {
        b.align(8);
        let vol = b.pos();
        b.buf.resize(vol + align_up(mat.params.len(), 8) / 8, 0);
        b.set_sec0_ptr(base + 112, vol);
    }

    // Descriptor slots for textures & samplers, unassigned until the game binds them
    for (at, n) in [(128, tex_count), (136, mat.samplers.len())] {
        if n > 0 {
            b.align(8);
            let slots = b.pos();
            b.buf.resize(slots + n * 8, 0xFF);
            b.set_sec0_ptr(base + at, slots);
        }
    }

    // Trailing FMAT flags & counts at base + 144
    b.set_u32(base + 144, if mat.visible { 1 } else { 0 });
    b.set_u16(base + 148, idx);
    b.set_u16(base + 150, mat.render_infos.len() as u16);
    b.buf[base + 152] = tex_count as u8;
    b.buf[base + 153] = mat.samplers.len() as u8;
    b.set_u16(base + 154, mat.params.len() as u16);
    b.set_u16(base + 156, 0); // volatile param count
    b.set_u16(base + 158, param_data_size as u16);
    b.set_u16(base + 162, mat.user_data.len() as u16);
}

fn encode_param_value(ptype: &ShaderParamType, val: &ParamValue, out: &mut Vec<u8>) {
    match val {
        ParamValue::Bool(v) => {
            for &b in v {
                out.extend_from_slice(&(if b { 1u32 } else { 0u32 }).to_le_bytes());
            }
        }
        ParamValue::Int(v) => {
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        ParamValue::UInt(v) => {
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        ParamValue::Float(v) => {
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        ParamValue::Srt2d(a) => {
            for &x in a {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        ParamValue::Srt3d(a) => {
            for &x in a {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        ParamValue::TexSrt { mode, values } => {
            out.extend_from_slice(&mode.to_le_bytes());
            for &x in values {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        ParamValue::TexSrtEx {
            mode,
            values,
            matrix_ptr,
        } => {
            out.extend_from_slice(&mode.to_le_bytes());
            for &x in values {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out.extend_from_slice(&matrix_ptr.to_le_bytes());
        }
    }
    let _ = ptype;
}

fn write_skeletal_anim(b: &mut BfresBuilder, so: usize, anim: &SkeletalAnim) {
    b.buf[so..so + 4].copy_from_slice(b"FSKA");
    let base = so + 0x10;
    b.patch_string_ptr(base, &anim.name);
    b.patch_string_ptr(base + 8, "");

    // Bind indices (one u16 = 0xFFFF per bone)
    if !anim.bones.is_empty() {
        b.align(8);
        let bind_off = b.pos();
        for _ in &anim.bones {
            b.u16(u16::MAX);
        }
        b.set_sec0_ptr(base + 24, bind_off);

        // BoneAnim array (0x28 bytes each in Switch v8)
        b.align(8);
        let ba_arr = b.pos();
        b.set_sec0_ptr(base + 32, ba_arr);
        b.buf.resize(ba_arr + anim.bones.len() * 0x28, 0);

        let mut total_curves = 0u32;
        for (i, ba) in anim.bones.iter().enumerate() {
            let bo = ba_arr + i * 0x28;
            b.patch_string_ptr(bo, &ba.name);

            if !ba.curves.is_empty() {
                b.align(8);
                let c_arr = b.pos();
                b.set_sec0_ptr(bo + 8, c_arr);
                b.buf.resize(c_arr + ba.curves.len() * 0x30, 0);
                for (ci, curve) in ba.curves.iter().enumerate() {
                    write_anim_curve(b, c_arr + ci * 0x30, curve);
                }
            }

            let mut bflags = 0u32;
            if ba.segment_scale_compensate {
                bflags |= 1 << 23;
            }
            // Write base TRS data if any component present
            if ba.base.scale.is_some()
                || ba.base.rotation.is_some()
                || ba.base.translation.is_some()
            {
                b.align(4);
                let bd_off = b.pos();
                if let Some(s) = ba.base.scale {
                    bflags |= 1 << 3;
                    for v in s {
                        b.f32(v);
                    }
                }
                if let Some(r) = ba.base.rotation {
                    bflags |= 1 << 4;
                    let w = if anim.rotation_mode == RotationMode::Euler { 1.0 } else { r[3] };
                    for v in [r[0], r[1], r[2], w] {
                        b.f32(v);
                    }
                }
                if let Some(t) = ba.base.translation {
                    bflags |= 1 << 5;
                    for v in t {
                        b.f32(v);
                    }
                }
                b.set_sec0_ptr(bo + 16, bd_off);
            }
            // Curve presence bits (6..15)
            for c in &ba.curves {
                match c.target_offset {
                    0x04 => bflags |= 1 << 6,
                    0x08 => bflags |= 1 << 7,
                    0x0C => bflags |= 1 << 8,
                    0x10 => bflags |= 1 << 13,
                    0x14 => bflags |= 1 << 14,
                    0x18 => bflags |= 1 << 15,
                    0x20 => bflags |= 1 << 9,
                    0x24 => bflags |= 1 << 10,
                    0x28 => bflags |= 1 << 11,
                    0x2C => bflags |= 1 << 12,
                    _ => {}
                }
            }
            if let Some([x, y, z]) = ba.base.scale
                && bflags & 0x1C0 == 0
                && x == y
                && y == z
            {
                bflags |= if x == 1.0 { 3 << 24 } else { 1 << 24 };
            }
            if let Some([x, y, z, _]) = ba.base.rotation
                && bflags & 0x1E00 == 0
                && x == 0.0
                && y == 0.0
                && z == 0.0
            {
                bflags |= 1 << 26;
            }
            if ba.base.translation == Some([0.0; 3]) && bflags & 0xE000 == 0 {
                bflags |= 1 << 27;
            }
            // The game finds base values and curves through these fields, not by scanning.
            let begin_base_translate = if ba.base.scale.is_some() { 3 } else { 0 }
                + if ba.base.rotation.is_some() { 4 } else { 0 };
            b.set_u32(bo + 24, bflags);
            b.buf[bo + 28] = 3; // begin_rotate
            b.buf[bo + 29] = 6; // begin_translate
            b.buf[bo + 30] = ba.curves.len() as u8;
            b.buf[bo + 31] = begin_base_translate;
            b.set_u32(bo + 32, total_curves);
            total_curves += ba.curves.len() as u32;
        }

        let mut flags = 0u32;
        if anim.baked {
            flags |= 1;
        }
        if anim.looping {
            flags |= 4;
        }
        let sc_bits: u32 = match anim.scale_mode {
            ScaleMode::None => 0,
            ScaleMode::Standard => 1,
            ScaleMode::Maya => 2,
            ScaleMode::Softimage => 3,
        };
        flags |= sc_bits << 8;
        let rot_bits: u32 = match anim.rotation_mode {
            RotationMode::Quaternion => 0,
            RotationMode::Euler => 1,
        };
        flags |= rot_bits << 12;

        // Baked size estimate (required by Switch runtime for curve evaluation scratch buffer)
        let baked_size = total_curves.saturating_mul((anim.frame_count + 8) * 4);
        b.set_u32(base + 56, flags);
        b.set_u32(base + 60, anim.frame_count);
        b.set_u32(base + 64, total_curves);
        b.set_u32(base + 68, baked_size);
        b.set_u16(base + 72, anim.bones.len() as u16);
        b.set_u16(base + 74, 0); // user_data_count
    } else {
        b.set_u32(base + 60, anim.frame_count);
    }
}

fn write_material_anim(b: &mut BfresBuilder, mo: usize, anim: &MaterialAnim) {
    b.buf[mo..mo + 4].copy_from_slice(b"FMAA");
    b.patch_string_ptr(mo + 0x10, &anim.name);
    b.patch_string_ptr(mo + 0x18, "");

    // Bind indices
    if !anim.entries.is_empty() {
        b.align(8);
        let bind_off = b.pos();
        for _ in &anim.entries {
            b.u16(u16::MAX);
        }
        b.set_sec0_ptr(mo + 0x28, bind_off);
    }

    // Texture views (+0x38), names (+0x40) & descriptor slots (+0x58)
    if !anim.texture_names.is_empty() {
        let n = anim.texture_names.len();
        b.align(8);
        let views = b.pos(); // texture views, filled in by the game
        b.buf.resize(views + n * 8, 0);
        b.set_sec0_ptr(mo + 0x38, views);

        let names = b.pos();
        for tn in &anim.texture_names {
            b.write_string_ptr(tn);
        }
        b.set_sec0_ptr(mo + 0x40, names);

        let slots = b.pos();
        b.buf.resize(slots + n * 8, 0xFF);
        b.set_sec0_ptr(mo + 0x58, slots);
    }

    let mut total_curves = 0u16;
    let mut total_param_infos = 0u16;
    let mut total_tp_infos = 0u16;

    if !anim.entries.is_empty() {
        b.align(8);
        let mat_arr = b.pos();
        b.set_sec0_ptr(mo + 0x30, mat_arr);
        b.buf.resize(mat_arr + anim.entries.len() * 0x40, 0);

        for (i, entry) in anim.entries.iter().enumerate() {
            let eo = mat_arr + i * 0x40;
            b.patch_string_ptr(eo, &entry.material_name);

            let mut all_curves: Vec<AnimCurve> = Vec::new();
            let mut all_consts: Vec<(u32, u32)> = Vec::new();

            // 1. ShaderParam tracks
            // Curve starts are counted over the whole animation, not per material.
            let param_curve_start = if !entry.param_tracks.is_empty() {
                total_curves
            } else {
                u16::MAX
            };
            let mut param_infos_encoded: Vec<(String, u16, u16, u16, u16)> = Vec::new();
            for pt in &entry.param_tracks {
                let begin_const = if pt.constants.is_empty() {
                    0
                } else {
                    let idx = all_consts.len() as u16;
                    for &(o, v) in &pt.constants {
                        all_consts.push((o, v.to_bits()));
                    }
                    idx
                };
                let begin_curve = if pt.curves.is_empty() {
                    u16::MAX
                } else {
                    let idx = all_curves.len() as u16;
                    all_curves.extend(pt.curves.iter().cloned());
                    idx
                };
                param_infos_encoded.push((
                    pt.param_name.clone(),
                    begin_curve,
                    pt.curves.len() as u16,
                    begin_const,
                    pt.constants.len() as u16,
                ));
            }

            // 2. TexturePattern tracks
            let tp_curve_start = if !entry.tex_patterns.is_empty() {
                total_curves + all_curves.len() as u16
            } else {
                u16::MAX
            };
            let mut tp_infos_encoded: Vec<(String, u16, u16)> = Vec::new();
            for tp in &entry.tex_patterns {
                let c_idx = if let Some(ref c) = tp.curve {
                    let idx = all_curves.len() as u16;
                    all_curves.push(c.clone());
                    idx
                } else {
                    u16::MAX
                };
                let b_const = if let Some(ci) = tp.constant_tex_index {
                    let idx = all_consts.len() as u16;
                    all_consts.push((0, ci as u32));
                    idx
                } else {
                    u16::MAX
                };
                tp_infos_encoded.push((tp.sampler_name.clone(), c_idx, b_const));
            }

            // 3. Material Visibility track
            let vis_curve_idx = if let Some(ref vc) = entry.visibility_curve {
                let idx = all_curves.len() as u16;
                all_curves.push(vc.clone());
                idx
            } else {
                u16::MAX
            };
            let vis_const_idx = if let Some(vb) = entry.visibility_base {
                let idx = all_consts.len() as u16;
                all_consts.push((0, if vb { 1 } else { 0 }));
                idx
            } else {
                u16::MAX
            };

            // Write ParamAnimInfos (0x18 bytes each)
            if !param_infos_encoded.is_empty() {
                b.align(8);
                let pi_off = b.pos();
                b.set_sec0_ptr(eo + 0x08, pi_off);
                for (pname, curve, curves, constant, constants) in &param_infos_encoded {
                    b.write_string_ptr(pname);
                    b.u16(*curve);
                    b.u16(*curves);
                    b.u16(0); // integer curves
                    b.u16(*constant);
                    b.u16(*constants);
                    b.u16(u16::MAX); // sub bind index
                    b.u32(0);
                }
            }

            // Write TexPatternAnimInfos (0x10 bytes each)
            if !tp_infos_encoded.is_empty() {
                b.align(8);
                let tp_off = b.pos();
                b.set_sec0_ptr(eo + 0x10, tp_off);
                for (sname, c_idx, b_const) in &tp_infos_encoded {
                    b.write_string_ptr(sname);
                    b.u16(*c_idx);
                    b.u16(*b_const);
                    b.u8(0xFF);
                    b.u8(0);
                    b.u16(0);
                }
            }

            // Write Curves
            if !all_curves.is_empty() {
                b.align(8);
                let c_arr = b.pos();
                b.set_sec0_ptr(eo + 0x18, c_arr);
                b.buf.resize(c_arr + all_curves.len() * 0x30, 0);
                for (ci, c) in all_curves.iter().enumerate() {
                    write_anim_curve(b, c_arr + ci * 0x30, c);
                }
            }

            // Write Constants (8 bytes each)
            if !all_consts.is_empty() {
                b.align(8);
                let k_arr = b.pos();
                b.set_sec0_ptr(eo + 0x20, k_arr);
                for &(o, v) in &all_consts {
                    b.u32(o);
                    b.u32(v);
                }
            }

            b.set_u16(eo + 0x28, param_curve_start);
            b.set_u16(eo + 0x2A, tp_curve_start);
            b.set_u16(eo + 0x2C, vis_curve_idx);
            b.set_u16(eo + 0x2E, vis_const_idx);
            b.set_u16(eo + 0x30, if vis_const_idx != u16::MAX { vis_const_idx } else { u16::MAX });
            b.set_u16(eo + 0x32, param_infos_encoded.len() as u16);
            b.set_u16(eo + 0x34, tp_infos_encoded.len() as u16);
            b.set_u16(eo + 0x36, all_consts.len() as u16);
            b.set_u16(eo + 0x38, all_curves.len() as u16);

            total_curves = total_curves.saturating_add(all_curves.len() as u16);
            total_param_infos = total_param_infos.saturating_add(param_infos_encoded.len() as u16);
            total_tp_infos = total_tp_infos.saturating_add(tp_infos_encoded.len() as u16);
        }
    }

    let flags: u32 = if anim.looping { 4 } else { 0 };
    let baked_size = (total_curves as u32).saturating_mul((anim.frame_count + 8) * 4).max(32);
    b.set_u32(mo + 0x60, flags);
    b.set_u16(mo + 0x64, anim.entries.len() as u16);
    b.set_u16(mo + 0x66, total_curves);
    b.set_u32(mo + 0x68, anim.frame_count);
    b.set_u32(mo + 0x6C, baked_size);
    b.set_u16(mo + 0x70, total_param_infos);
    b.set_u16(mo + 0x72, total_tp_infos);
    b.set_u16(mo + 0x74, 0); // user_data_count
    b.set_u16(mo + 0x76, anim.texture_names.len() as u16);
}

fn write_bone_vis_anim(b: &mut BfresBuilder, vo: usize, anim: &BoneVisAnim) {
    b.buf[vo..vo + 4].copy_from_slice(b"FBVS");
    b.patch_string_ptr(vo + 0x10, &anim.name);
    b.patch_string_ptr(vo + 0x18, "");

    if !anim.bone_names.is_empty() {
        // Bind indices
        b.align(8);
        let bind_off = b.pos();
        for _ in &anim.bone_names {
            b.u16(u16::MAX);
        }
        b.set_sec0_ptr(vo + 0x28, bind_off);

        // Curves
        if !anim.curves.is_empty() {
            b.align(8);
            let c_arr = b.pos();
            b.set_sec0_ptr(vo + 0x30, c_arr);
            b.buf.resize(c_arr + anim.curves.len() * 0x30, 0);
            for (ci, c) in anim.curves.iter().enumerate() {
                write_anim_curve(b, c_arr + ci * 0x30, c);
            }
        }

        // Base data (bit-packed u32 words)
        b.align(4);
        let base_off = b.pos();
        let word_cnt = (anim.bone_names.len() + 31) / 32;
        for w in 0..word_cnt {
            let mut word = 0u32;
            for bit in 0..32 {
                let idx = w * 32 + bit;
                if idx < anim.bone_names.len() {
                    let vis = anim.base_values.get(idx).copied().unwrap_or(true);
                    if vis {
                        word |= 1u32 << bit;
                    }
                }
            }
            b.u32(word);
        }
        b.set_sec0_ptr(vo + 0x38, base_off);

        // Bone names array
        b.align(8);
        let names_off = b.pos();
        for bn in &anim.bone_names {
            b.write_string_ptr(bn);
        }
        b.set_sec0_ptr(vo + 0x40, names_off);
    }

    let flags: u16 = if anim.looping { 4 } else { 0 };
    let baked_size = ((anim.curves.len() as u32) * (anim.frame_count.max(1) + 31) / 32 * 4).max(16);
    b.set_u16(vo + 0x58, flags);
    b.set_u16(vo + 0x5A, 0);
    b.set_u32(vo + 0x5C, anim.frame_count);
    b.set_u16(vo + 0x60, anim.bone_names.len() as u16);
    b.set_u16(vo + 0x62, anim.curves.len() as u16);
    b.set_u32(vo + 0x64, baked_size);
}

fn write_anim_curve(b: &mut BfresBuilder, co: usize, curve: &AnimCurve) {
    let n = curve.frames.len().min(curve.keys.len());
    // Frame array (f32 for lossless precision)
    b.align(4);
    let f_arr = b.pos();
    for i in 0..n {
        b.f32(curve.frames[i]);
    }
    if n > 0 {
        b.set_sec0_ptr(co, f_arr);
    }

    // Key array
    b.align(4);
    let k_arr = b.pos();
    let curve_type: u16 = match curve.interpolation {
        CurveInterpolation::Hermite => {
            for i in 0..n {
                for e in 0..4 {
                    b.f32(curve.keys[i][e]);
                }
            }
            0
        }
        CurveInterpolation::Linear => {
            for i in 0..n {
                b.f32(curve.keys[i][0]);
                b.f32(curve.keys[i][1]);
            }
            1
        }
        CurveInterpolation::StepInt => {
            for i in 0..n {
                b.i32(curve.keys[i][0].round() as i32);
            }
            4
        }
        CurveInterpolation::StepBool => {
            let word_cnt = (n + 31) / 32;
            for w in 0..word_cnt {
                let mut word = 0u32;
                for bit in 0..32 {
                    let idx = w * 32 + bit;
                    if idx < n && curve.keys[idx][0] >= 0.5 {
                        word |= 1u32 << bit;
                    }
                }
                b.u32(word);
            }
            6
        }
    };
    if n > 0 {
        b.set_sec0_ptr(co + 8, k_arr);
    }

    let pre: u16 = match curve.pre_wrap {
        CurveWrap::Clamp => 0,
        CurveWrap::Repeat => 1,
        CurveWrap::Mirror => 2,
    };
    let post: u16 = match curve.post_wrap {
        CurveWrap::Clamp => 0,
        CurveWrap::Repeat => 1,
        CurveWrap::Mirror => 2,
    };
    // frame_type = 0 (Single f32), key_type = 0 (Single f32 / i32 / u32)
    let flags: u16 = (curve_type << 4) | (pre << 8) | (post << 12);

    b.set_u16(co + 16, flags);
    b.set_u16(co + 18, n as u16);
    b.set_u32(co + 20, curve.target_offset);
    b.set_u32(co + 24, curve.start_frame.to_bits());
    b.set_u32(co + 28, curve.end_frame.to_bits());
    b.set_u32(co + 32, 1.0f32.to_bits()); // scale = 1
    b.set_u32(co + 36, 0u32); // offset = 0
    b.set_u32(co + 40, curve.delta.to_bits());
}

fn encode_switch_attribute(
    name: &str,
    fmt: SwitchAttribFormat,
    values: &[[f32; 4]],
    count: usize,
    stride: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; count * stride];
    for i in 0..count {
        let v = values.get(i).copied().unwrap_or([0.0; 4]);
        let dst = &mut out[i * stride..i * stride + fmt.byte_size()];
        match fmt {
            SwitchAttribFormat::R8Unorm => dst[0] = (v[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            SwitchAttribFormat::R8Snorm => {
                dst[0] = (v[0].clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
            }
            SwitchAttribFormat::R8Uint => dst[0] = v[0].clamp(0.0, 255.0).round() as u8,
            SwitchAttribFormat::R8Sint => dst[0] = v[0].clamp(-128.0, 127.0).round() as i8 as u8,
            SwitchAttribFormat::R8G8Unorm => {
                dst[0] = (v[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                dst[1] = (v[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            SwitchAttribFormat::R8G8Snorm => {
                dst[0] = (v[0].clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
                dst[1] = (v[1].clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
            }
            SwitchAttribFormat::R8G8Uint => {
                dst[0] = v[0].clamp(0.0, 255.0).round() as u8;
                dst[1] = v[1].clamp(0.0, 255.0).round() as u8;
            }
            SwitchAttribFormat::R8G8B8A8Unorm => {
                for c in 0..4 {
                    dst[c] = (v[c].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
            SwitchAttribFormat::R8G8B8A8Snorm => {
                for c in 0..4 {
                    dst[c] = (v[c].clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
                }
            }
            SwitchAttribFormat::R8G8B8A8Uint => {
                for c in 0..4 {
                    dst[c] = v[c].clamp(0.0, 255.0).round() as u8;
                }
            }
            SwitchAttribFormat::R10G10B10A2Snorm => {
                let pack10 = |x: f32| -> u32 {
                    ((x.clamp(-1.0, 1.0) * 511.0).round() as i32 as u32) & 0x3FF
                };
                let pack2 = |x: f32| -> u32 { (x.clamp(-2.0, 1.0).round() as i32 as u32) & 0x3 };
                let w = pack10(v[0])
                    | (pack10(v[1]) << 10)
                    | (pack10(v[2]) << 20)
                    | (pack2(v[3]) << 30);
                dst.copy_from_slice(&w.to_le_bytes());
            }
            SwitchAttribFormat::R16Unorm => {
                let u = (v[0].clamp(0.0, 1.0) * 65535.0).round() as u16;
                dst.copy_from_slice(&u.to_le_bytes());
            }
            SwitchAttribFormat::R16Uint => {
                let u = v[0].clamp(0.0, 65535.0).round() as u16;
                dst.copy_from_slice(&u.to_le_bytes());
            }
            SwitchAttribFormat::R16Snorm => {
                let s = if name.starts_with("_i") {
                    v[0].clamp(-32768.0, 32767.0).round() as i16
                } else {
                    (v[0].clamp(-1.0, 1.0) * 32767.0).round() as i16
                };
                dst.copy_from_slice(&s.to_le_bytes());
            }
            SwitchAttribFormat::R16Float => {
                let h = half::f16::from_f32(v[0]).to_bits();
                dst.copy_from_slice(&h.to_le_bytes());
            }
            SwitchAttribFormat::R16G16Unorm => {
                for c in 0..2 {
                    let u = (v[c].clamp(0.0, 1.0) * 65535.0).round() as u16;
                    dst[c * 2..c * 2 + 2].copy_from_slice(&u.to_le_bytes());
                }
            }
            SwitchAttribFormat::R16G16Snorm => {
                for c in 0..2 {
                    let s = (v[c].clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    dst[c * 2..c * 2 + 2].copy_from_slice(&s.to_le_bytes());
                }
            }
            SwitchAttribFormat::R16G16Uint => {
                for c in 0..2 {
                    let u = v[c].clamp(0.0, 65535.0).round() as u16;
                    dst[c * 2..c * 2 + 2].copy_from_slice(&u.to_le_bytes());
                }
            }
            SwitchAttribFormat::R16G16Float => {
                for c in 0..2 {
                    let h = half::f16::from_f32(v[c]).to_bits();
                    dst[c * 2..c * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            SwitchAttribFormat::R16G16B16A16Unorm => {
                for c in 0..4 {
                    let u = (v[c].clamp(0.0, 1.0) * 65535.0).round() as u16;
                    dst[c * 2..c * 2 + 2].copy_from_slice(&u.to_le_bytes());
                }
            }
            SwitchAttribFormat::R16G16B16A16Snorm => {
                for c in 0..4 {
                    let s = (v[c].clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    dst[c * 2..c * 2 + 2].copy_from_slice(&s.to_le_bytes());
                }
            }
            SwitchAttribFormat::R16G16B16A16Uint => {
                for c in 0..4 {
                    let u = v[c].clamp(0.0, 65535.0).round() as u16;
                    dst[c * 2..c * 2 + 2].copy_from_slice(&u.to_le_bytes());
                }
            }
            SwitchAttribFormat::R16G16B16A16Float => {
                for c in 0..4 {
                    let h = half::f16::from_f32(v[c]).to_bits();
                    dst[c * 2..c * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            SwitchAttribFormat::R32Uint => {
                dst.copy_from_slice(&(v[0].max(0.0).round() as u32).to_le_bytes());
            }
            SwitchAttribFormat::R32Float => {
                dst.copy_from_slice(&v[0].to_le_bytes());
            }
            SwitchAttribFormat::R32G32Float => {
                dst[0..4].copy_from_slice(&v[0].to_le_bytes());
                dst[4..8].copy_from_slice(&v[1].to_le_bytes());
            }
            SwitchAttribFormat::R32G32B32Float => {
                dst[0..4].copy_from_slice(&v[0].to_le_bytes());
                dst[4..8].copy_from_slice(&v[1].to_le_bytes());
                dst[8..12].copy_from_slice(&v[2].to_le_bytes());
            }
            SwitchAttribFormat::R32G32B32A32Float => {
                for c in 0..4 {
                    dst[c * 4..c * 4 + 4].copy_from_slice(&v[c].to_le_bytes());
                }
            }
        }
    }
    out
}

fn compute_shape_bounds(model: &Model, shape: &Shape) -> ([f32; 3], [f32; 3], f32) {
    let Some(vb) = model.vertex_buffers.get(shape.vertex_buffer_index) else {
        return ([0.0; 3], [1.0; 3], 1.0);
    };
    let Some(pos) = vb.attr("_p0") else {
        return ([0.0; 3], [1.0; 3], 1.0);
    };
    if pos.values.is_empty() {
        return ([0.0; 3], [1.0; 3], 1.0);
    }
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for v in &pos.values {
        for c in 0..3 {
            min[c] = min[c].min(v[c]);
            max[c] = max[c].max(v[c]);
        }
    }
    let center = [
        0.5 * (min[0] + max[0]),
        0.5 * (min[1] + max[1]),
        0.5 * (min[2] + max[2]),
    ];
    let extent = [
        0.5 * (max[0] - min[0]),
        0.5 * (max[1] - min[1]),
        0.5 * (max[2] - min[2]),
    ];
    // The game measures the radius from the model's origin, not from the box's center.
    let radius = (glam::Vec3::from(center).length() + glam::Vec3::from(extent).length()).max(0.01);
    (center, extent, radius)
}
