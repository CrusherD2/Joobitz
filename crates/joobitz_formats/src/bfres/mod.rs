//! Switch BFRES v8.1.1 full data model, reader, writer, animation evaluator, and skeleton fixer.

pub mod anim;
pub mod reader;
pub mod skeleton_fix;
pub mod writer;

use crate::bntx::BntxFile;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
    pub micro: u32,
}

impl Default for Version {
    fn default() -> Self {
        Self {
            major: 8,
            minor: 1,
            micro: 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BfresFile {
    pub name: String,
    pub version: Version,
    pub models: Vec<Model>,
    pub skeletal_anims: Vec<SkeletalAnim>,
    pub material_anims: Vec<MaterialAnim>,
    pub bone_vis_anims: Vec<BoneVisAnim>,
    /// Embedded `textures.bntx` decoded into an editable `BntxFile` when present.
    pub bntx: Option<BntxFile>,
    /// Any other embedded external files besides `textures.bntx`.
    pub external_files: Vec<(String, Vec<u8>)>,
}

impl Default for BfresFile {
    fn default() -> Self {
        Self {
            name: "output".to_string(),
            version: Version::default(),
            models: Vec::new(),
            skeletal_anims: Vec::new(),
            material_anims: Vec::new(),
            bone_vis_anims: Vec::new(),
            bntx: None,
            external_files: Vec::new(),
        }
    }
}

impl BfresFile {
    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        reader::read_bfres(bytes)
    }

    pub fn to_bytes(&self) -> anyhow::Result<Vec<u8>> {
        writer::write_bfres(self)
    }
}

#[derive(Debug, Clone)]
pub struct Model {
    pub name: String,
    pub skeleton: Skeleton,
    pub vertex_buffers: Vec<VertexBuffer>,
    pub shapes: Vec<Shape>,
    pub materials: Vec<Material>,
}

#[derive(Debug, Clone, Default)]
pub struct Skeleton {
    pub bones: Vec<Bone>,
    /// Smooth skinning matrix palette: `palette_idx -> bone_idx`.
    pub smooth_bones: Vec<u16>,
    /// Rigid skinning matrix palette (follows smooth palette): `palette_idx - smooth_len -> bone_idx`.
    pub rigid_bones: Vec<u16>,
    /// Skeleton flags (default: Maya scale + EulerXYZ rotation).
    pub flags: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BoneRotation {
    Euler([f32; 3]),
    Quaternion([f32; 4]),
}

#[derive(Debug, Clone)]
pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    pub translation: [f32; 3],
    pub rotation: BoneRotation,
    pub scale: [f32; 3],
    /// Row-major 4x4 inverse bind matrix (last row `[0,0,0,1]`).
    pub inverse_bind: Option<[[f32; 4]; 4]>,
    pub visible: bool,
    pub smooth_matrix_index: i16,
    pub rigid_matrix_index: i16,
    pub billboard_index: i16,
    pub flags: u32,
}

impl Bone {
    pub fn new(name: impl Into<String>, parent: Option<usize>) -> Self {
        Self {
            name: name.into(),
            parent,
            translation: [0.0, 0.0, 0.0],
            rotation: BoneRotation::Euler([0.0, 0.0, 0.0]),
            scale: [1.0, 1.0, 1.0],
            inverse_bind: None,
            visible: true,
            smooth_matrix_index: -1,
            rigid_matrix_index: -1,
            billboard_index: -1,
            flags: 0x1001, // Visible | EulerXYZ
        }
    }
}

/// Switch vertex attribute format code (exact NVN/BFRES v8 u16 values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SwitchAttribFormat {
    R8Unorm = 0x0102,
    R8Snorm = 0x0202,
    R8Uint = 0x0302,
    R8Sint = 0x0402,
    R8G8Unorm = 0x0109,
    R8G8Snorm = 0x0209,
    R8G8Uint = 0x0309,
    R8G8B8A8Unorm = 0x010B,
    R8G8B8A8Snorm = 0x020B,
    R8G8B8A8Uint = 0x030B,
    R10G10B10A2Snorm = 0x020E,
    R16Unorm = 0x010A,
    R16Uint = 0x020A,
    R16Snorm = 0x030A,
    R16Float = 0x050A,
    R16G16Unorm = 0x0112,
    R16G16Snorm = 0x0212,
    R16G16Uint = 0x0312,
    R16G16Float = 0x0512,
    R16G16B16A16Unorm = 0x0115,
    R16G16B16A16Snorm = 0x0215,
    R16G16B16A16Uint = 0x0315,
    R16G16B16A16Float = 0x0515,
    R32Uint = 0x0314,
    R32Float = 0x0516,
    R32G32Float = 0x0517,
    R32G32B32Float = 0x0518,
    R32G32B32A32Float = 0x0519,
}

impl SwitchAttribFormat {
    pub fn from_raw(code: u16) -> Option<Self> {
        Some(match code {
            0x0102 => Self::R8Unorm,
            0x0202 => Self::R8Snorm,
            0x0302 => Self::R8Uint,
            0x0402 => Self::R8Sint,
            0x0109 => Self::R8G8Unorm,
            0x0209 => Self::R8G8Snorm,
            0x0309 => Self::R8G8Uint,
            0x010B => Self::R8G8B8A8Unorm,
            0x020B => Self::R8G8B8A8Snorm,
            0x030B => Self::R8G8B8A8Uint,
            0x020E => Self::R10G10B10A2Snorm,
            0x010A => Self::R16Unorm,
            0x020A => Self::R16Uint,
            0x030A => Self::R16Snorm,
            0x050A => Self::R16Float,
            0x0112 => Self::R16G16Unorm,
            0x0212 => Self::R16G16Snorm,
            0x0312 => Self::R16G16Uint,
            0x0512 => Self::R16G16Float,
            0x0115 => Self::R16G16B16A16Unorm,
            0x0215 => Self::R16G16B16A16Snorm,
            0x0315 => Self::R16G16B16A16Uint,
            0x0515 => Self::R16G16B16A16Float,
            0x0314 => Self::R32Uint,
            0x0516 => Self::R32Float,
            0x0517 => Self::R32G32Float,
            0x0518 => Self::R32G32B32Float,
            0x0519 => Self::R32G32B32A32Float,
            _ => return None,
        })
    }

    pub fn byte_size(self) -> usize {
        match self {
            Self::R8Unorm | Self::R8Snorm | Self::R8Uint | Self::R8Sint => 1,
            Self::R8G8Unorm
            | Self::R8G8Snorm
            | Self::R8G8Uint
            | Self::R16Unorm
            | Self::R16Uint
            | Self::R16Snorm
            | Self::R16Float => 2,
            Self::R8G8B8A8Unorm
            | Self::R8G8B8A8Snorm
            | Self::R8G8B8A8Uint
            | Self::R10G10B10A2Snorm
            | Self::R16G16Unorm
            | Self::R16G16Snorm
            | Self::R16G16Uint
            | Self::R16G16Float
            | Self::R32Uint
            | Self::R32Float => 4,
            Self::R16G16B16A16Unorm
            | Self::R16G16B16A16Snorm
            | Self::R16G16B16A16Uint
            | Self::R16G16B16A16Float
            | Self::R32G32Float => 8,
            Self::R32G32B32Float => 12,
            Self::R32G32B32A32Float => 16,
        }
    }

    /// Standard NSMBU DX format for a given attribute semantic & skin count.
    pub fn default_for(name: &str, skin_count: u8) -> Self {
        match name {
            "_p0" => Self::R32G32B32Float,
            "_n0" => Self::R10G10B10A2Snorm,
            "_t0" | "_b0" => Self::R8G8B8A8Snorm,
            n if n.starts_with("_u") => Self::R32G32Float,
            n if n.starts_with("_c") => Self::R8G8B8A8Unorm,
            "_i0" => match skin_count {
                0 | 1 => Self::R8Uint,
                2 => Self::R8G8Uint,
                _ => Self::R8G8B8A8Uint,
            },
            "_w0" => match skin_count {
                0 | 1 => Self::R8Unorm,
                2 => Self::R8G8Unorm,
                _ => Self::R8G8B8A8Unorm,
            },
            _ => Self::R32G32B32A32Float,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VertexAttribute {
    pub name: String,
    pub format: SwitchAttribFormat,
    /// Decoded per-vertex `[x, y, z, w]` values.
    pub values: Vec<[f32; 4]>,
}

#[derive(Debug, Clone)]
pub struct VertexBuffer {
    pub vertex_count: u32,
    pub skin_count: u8,
    pub attributes: Vec<VertexAttribute>,
}

impl VertexBuffer {
    pub fn attr(&self, name: &str) -> Option<&VertexAttribute> {
        self.attributes.iter().find(|a| a.name == name)
    }

    pub fn attr_mut(&mut self, name: &str) -> Option<&mut VertexAttribute> {
        self.attributes.iter_mut().find(|a| a.name == name)
    }

    /// Ensures `_i0` / `_w0` formats and presence match `new_skin_count` (0..=4).
    /// This completely eliminates Switch-Toolbox's "skin count stuck at 1" bug!
    pub fn set_skin_count(&mut self, new_skin_count: u8) {
        let sc = new_skin_count.min(4);
        self.skin_count = sc;
        let vc = self.vertex_count as usize;
        if sc == 0 {
            self.attributes.retain(|a| a.name != "_i0" && a.name != "_w0");
            return;
        }
        // Ensure `_i0` exists with an appropriate format for `sc`
        let i_fmt = SwitchAttribFormat::default_for("_i0", sc);
        if let Some(a) = self.attr_mut("_i0") {
            a.format = i_fmt;
        } else {
            self.attributes.push(VertexAttribute {
                name: "_i0".to_string(),
                format: i_fmt,
                values: vec![[0.0; 4]; vc],
            });
        }
        if sc == 1 {
            // Rigid skinning (1 bone per vertex) only needs `_i0`, not `_w0`.
            self.attributes.retain(|a| a.name != "_w0");
        } else {
            let w_fmt = SwitchAttribFormat::default_for("_w0", sc);
            if let Some(a) = self.attr_mut("_w0") {
                a.format = w_fmt;
                // Normalize weights for active channels 0..sc
                for v in &mut a.values {
                    let mut sum = 0.0f32;
                    for c in 0..4 {
                        if c >= sc as usize {
                            v[c] = 0.0;
                        } else {
                            v[c] = v[c].max(0.0);
                            sum += v[c];
                        }
                    }
                    if sum > 1e-6 {
                        for c in 0..sc as usize {
                            v[c] /= sum;
                        }
                    } else {
                        v[0] = 1.0;
                    }
                }
            } else {
                self.attributes.push(VertexAttribute {
                    name: "_w0".to_string(),
                    format: w_fmt,
                    values: vec![[1.0, 0.0, 0.0, 0.0]; vc],
                });
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Shape {
    pub name: String,
    pub material_index: usize,
    pub bone_index: usize,
    pub vertex_buffer_index: usize,
    /// Editable max bone influences per vertex (0 = rigid to shape bone, 1 = rigid palette, 2..=4 = smooth skinning).
    pub skin_count: u8,
    pub skin_bone_indices: Vec<u16>,
    pub lods: Vec<LodMesh>,
}

#[derive(Debug, Clone)]
pub struct LodMesh {
    pub indices: Vec<u32>,
    pub primitive: PrimitiveType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrimitiveType {
    Triangles,
    TriangleStrip,
    Other(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WrapMode {
    Repeat = 0,
    Mirror = 1,
    Clamp = 2,
    Border = 3,
    MirrorOnce = 4,
}

impl WrapMode {
    pub fn from_switch(v: u8) -> Self {
        match v {
            0 => Self::Repeat,
            1 => Self::Mirror,
            2 => Self::Clamp,
            3 => Self::Border,
            _ => Self::MirrorOnce,
        }
    }
    pub fn to_switch(self) -> u8 {
        self as u8
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sampler {
    pub name: String,
    pub wrap_u: WrapMode,
    pub wrap_v: WrapMode,
    pub wrap_w: WrapMode,
    pub filter_linear: bool,
    pub mip_linear: bool,
    pub lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub max_anisotropy: u8,
    /// Filter bits as stored in the file, so modes the two flags above cannot express survive.
    #[serde(default = "default_filter_bits")]
    pub filter_bits: u16,
    #[serde(default)]
    pub compare: u8,
    #[serde(default)]
    pub border: u8,
}

fn default_filter_bits() -> u16 {
    0x2A
}

impl Sampler {
    pub fn packed_filter(&self) -> u16 {
        let mut bits = self.filter_bits;
        if self.mip_linear != ((bits & 3) == 2) {
            bits = (bits & !3) | if self.mip_linear { 2 } else { 1 };
        }
        if self.filter_linear != (((bits >> 2) & 3) != 1) {
            bits = (bits & 3) | if self.filter_linear { 0x28 } else { 0x14 };
        }
        bits
    }
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            name: "_a0".to_string(),
            wrap_u: WrapMode::Repeat,
            wrap_v: WrapMode::Repeat,
            wrap_w: WrapMode::Repeat,
            filter_linear: true,
            mip_linear: true,
            lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 13.0,
            max_anisotropy: 1,
            filter_bits: 0x2A,
            compare: 0,
            border: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderAssign {
    pub archive: String,
    pub model: String,
    pub options: Vec<(String, String)>,
    pub samplers: Vec<(String, String)>,
    pub attributes: Vec<(String, String)>,
}

impl ShaderAssign {
    pub fn get_option(&self, key: &str) -> Option<&str> {
        self.options
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn set_option(&mut self, key: impl Into<String>, value: impl Into<String>) {
        let key = key.into();
        let value = value.into();
        if let Some(entry) = self.options.iter_mut().find(|(k, _)| *k == key) {
            entry.1 = value;
        } else {
            self.options.push((key, value));
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ShaderParamType {
    Bool,
    Bool2,
    Bool3,
    Bool4,
    Int,
    Int2,
    Int3,
    Int4,
    UInt,
    UInt2,
    UInt3,
    UInt4,
    Float,
    Float2,
    Float3,
    Float4,
    Float2x2,
    Float2x3,
    Float2x4,
    Float3x2,
    Float3x3,
    Float3x4,
    Float4x2,
    Float4x3,
    Float4x4,
    Srt2d,
    Srt3d,
    TexSrt,
    TexSrtEx,
}

impl ShaderParamType {
    /// Raw ids 16, 20 and 24 are reserved by the format.
    pub fn from_raw(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Bool,
            1 => Self::Bool2,
            2 => Self::Bool3,
            3 => Self::Bool4,
            4 => Self::Int,
            5 => Self::Int2,
            6 => Self::Int3,
            7 => Self::Int4,
            8 => Self::UInt,
            9 => Self::UInt2,
            10 => Self::UInt3,
            11 => Self::UInt4,
            12 => Self::Float,
            13 => Self::Float2,
            14 => Self::Float3,
            15 => Self::Float4,
            17 => Self::Float2x2,
            18 => Self::Float2x3,
            19 => Self::Float2x4,
            21 => Self::Float3x2,
            22 => Self::Float3x3,
            23 => Self::Float3x4,
            25 => Self::Float4x2,
            26 => Self::Float4x3,
            27 => Self::Float4x4,
            28 => Self::Srt2d,
            29 => Self::Srt3d,
            30 => Self::TexSrt,
            31 => Self::TexSrtEx,
            _ => return None,
        })
    }

    pub fn to_raw(&self) -> u8 {
        match self {
            Self::Bool => 0,
            Self::Bool2 => 1,
            Self::Bool3 => 2,
            Self::Bool4 => 3,
            Self::Int => 4,
            Self::Int2 => 5,
            Self::Int3 => 6,
            Self::Int4 => 7,
            Self::UInt => 8,
            Self::UInt2 => 9,
            Self::UInt3 => 10,
            Self::UInt4 => 11,
            Self::Float => 12,
            Self::Float2 => 13,
            Self::Float3 => 14,
            Self::Float4 => 15,
            Self::Float2x2 => 17,
            Self::Float2x3 => 18,
            Self::Float2x4 => 19,
            Self::Float3x2 => 21,
            Self::Float3x3 => 22,
            Self::Float3x4 => 23,
            Self::Float4x2 => 25,
            Self::Float4x3 => 26,
            Self::Float4x4 => 27,
            Self::Srt2d => 28,
            Self::Srt3d => 29,
            Self::TexSrt => 30,
            Self::TexSrtEx => 31,
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Self::Bool => 4,
            Self::Bool2 => 8,
            Self::Bool3 => 12,
            Self::Bool4 => 16,
            Self::Int | Self::UInt | Self::Float => 4,
            Self::Int2 | Self::UInt2 | Self::Float2 => 8,
            Self::Int3 | Self::UInt3 | Self::Float3 => 12,
            Self::Int4 | Self::UInt4 | Self::Float4 | Self::Float2x2 => 16,
            Self::Float2x3 | Self::Float3x2 => 24,
            Self::Float2x4 | Self::Float4x2 => 32,
            Self::Float3x3 => 36,
            Self::Float3x4 | Self::Float4x3 => 48,
            Self::Float4x4 => 64,
            Self::Srt2d => 20,
            Self::Srt3d => 36,
            Self::TexSrt => 24,
            Self::TexSrtEx => 28,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ParamValue {
    Bool(Vec<bool>),
    Int(Vec<i32>),
    UInt(Vec<u32>),
    Float(Vec<f32>),
    Srt2d([f32; 5]),
    Srt3d([f32; 9]),
    TexSrt { mode: u32, values: [f32; 5] },
    TexSrtEx { mode: u32, values: [f32; 5], matrix_ptr: u32 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderParam {
    pub name: String,
    pub param_type: ShaderParamType,
    pub value: ParamValue,
    pub data_offset: u16,
    pub depend_index: u16,
    pub depended_index: u16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RenderInfoValue {
    Int(Vec<i32>),
    Float(Vec<f32>),
    String(Vec<String>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderInfo {
    pub name: String,
    pub value: RenderInfoValue,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum UserDataValue {
    Int(Vec<i32>),
    Float(Vec<f32>),
    String(Vec<String>),
    Bytes(Vec<u8>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserData {
    pub name: String,
    pub value: UserDataValue,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    pub visible: bool,
    pub texture_refs: Vec<String>,
    pub samplers: Vec<Sampler>,
    pub shader_assign: Option<ShaderAssign>,
    pub params: Vec<ShaderParam>,
    pub render_infos: Vec<RenderInfo>,
    pub user_data: Vec<UserData>,
}

impl Material {
    pub fn render_info_str(&self, key: &str) -> Option<&str> {
        self.render_infos.iter().find_map(|ri| {
            if ri.name == key {
                if let RenderInfoValue::String(ref v) = ri.value {
                    return v.first().map(|s| s.as_str());
                }
            }
            None
        })
    }

    pub fn set_render_info_str(&mut self, key: impl Into<String>, val: impl Into<String>) {
        let key = key.into();
        let val = val.into();
        if let Some(ri) = self.render_infos.iter_mut().find(|r| r.name == key) {
            ri.value = RenderInfoValue::String(vec![val]);
        } else {
            self.render_infos.push(RenderInfo {
                name: key,
                value: RenderInfoValue::String(vec![val]),
            });
        }
    }

    pub fn set_render_info_float(&mut self, key: impl Into<String>, val: f32) {
        let key = key.into();
        if let Some(ri) = self.render_infos.iter_mut().find(|r| r.name == key) {
            ri.value = RenderInfoValue::Float(vec![val]);
        } else {
            self.render_infos.push(RenderInfo {
                name: key,
                value: RenderInfoValue::Float(vec![val]),
            });
        }
    }

    /// Configures this material for NSMBU DX alpha-cutout masking (e.g. eyelashes, hair tips, foliage).
    pub fn apply_alpha_mask_preset(&mut self, alpha_ref: f32) {
        self.set_render_info_str("gsys_render_state_mode", "mask");
        self.set_render_info_str("gsys_alpha_test_enable", "true");
        self.set_render_info_str("gsys_alpha_test_func", "gequal");
        self.set_render_info_float("gsys_alpha_test_value", alpha_ref);
        if let Some(sa) = &mut self.shader_assign {
            sa.set_option("gsys_renderstate", "1");
            sa.set_option("gsys_alpha_test_enable", "1");
            sa.set_option("gsys_alpha_test_func", "6");
        }
    }

    /// Configures this material for NSMBU DX alpha-blended translucency.
    pub fn apply_translucent_preset(&mut self) {
        self.set_render_info_str("gsys_render_state_mode", "translucent");
        self.set_render_info_str("gsys_alpha_test_enable", "false");
        if let Some(sa) = &mut self.shader_assign {
            sa.set_option("gsys_renderstate", "2");
            sa.set_option("gsys_alpha_test_enable", "0");
            sa.set_option("material_alpha", "1");
        }
    }

    /// Configures this material as standard opaque.
    pub fn apply_opaque_preset(&mut self) {
        self.set_render_info_str("gsys_render_state_mode", "opaque");
        self.set_render_info_str("gsys_alpha_test_enable", "false");
        if let Some(sa) = &mut self.shader_assign {
            sa.set_option("gsys_renderstate", "0");
            sa.set_option("gsys_alpha_test_enable", "0");
        }
    }

    /// Creates a clean duplicate of this material with a new name (solves Switch-Toolbox's inability to add materials!).
    pub fn duplicate_as(&self, new_name: impl Into<String>) -> Self {
        let mut cloned = self.clone();
        cloned.name = new_name.into();
        cloned
    }
}

// ---- Animations ------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RotationMode {
    Euler,
    Quaternion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScaleMode {
    None,
    Standard,
    Maya,
    Softimage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CurveInterpolation {
    Hermite,
    Linear,
    StepInt,
    StepBool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CurveWrap {
    Clamp,
    Repeat,
    Mirror,
}

/// A decoded BFRES animation curve.
/// - For `Hermite`: each key holds `[c0, c1, c2, c3]` cubic polynomial coefficients over `[frame_i, frame_{i+1}]`.
/// - For `Linear`: each key holds `[value, delta, 0, 0]`.
/// - For `StepInt` / `StepBool`: each key holds `[value, 0, 0, 0]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimCurve {
    pub target_offset: u32,
    pub interpolation: CurveInterpolation,
    pub pre_wrap: CurveWrap,
    pub post_wrap: CurveWrap,
    pub start_frame: f32,
    pub end_frame: f32,
    pub delta: f32,
    pub frames: Vec<f32>,
    pub keys: Vec<[f32; 4]>,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct BoneBase {
    pub scale: Option<[f32; 3]>,
    pub rotation: Option<[f32; 4]>,
    pub translation: Option<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoneAnim {
    pub name: String,
    pub base: BoneBase,
    pub segment_scale_compensate: bool,
    pub curves: Vec<AnimCurve>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkeletalAnim {
    pub name: String,
    pub frame_count: u32,
    pub looping: bool,
    pub baked: bool,
    pub rotation_mode: RotationMode,
    pub scale_mode: ScaleMode,
    pub bones: Vec<BoneAnim>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaterialAnimKind {
    TexturePattern,
    ShaderParam,
    Color,
    TexSrt,
    Visibility,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TexPatternTrack {
    pub sampler_name: String,
    pub constant_tex_index: Option<u16>,
    pub curve: Option<AnimCurve>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderParamTrack {
    pub param_name: String,
    pub base_offset: u32,
    pub constants: Vec<(u32, f32)>,
    pub curves: Vec<AnimCurve>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialAnimEntry {
    pub material_name: String,
    pub tex_patterns: Vec<TexPatternTrack>,
    pub param_tracks: Vec<ShaderParamTrack>,
    /// Material visibility animation (base bool + optional StepBool curve!).
    pub visibility_base: Option<bool>,
    pub visibility_curve: Option<AnimCurve>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialAnim {
    pub name: String,
    pub frame_count: u32,
    pub looping: bool,
    pub kind: MaterialAnimKind,
    pub texture_names: Vec<String>,
    pub entries: Vec<MaterialAnimEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoneVisAnim {
    pub name: String,
    pub frame_count: u32,
    pub looping: bool,
    pub bone_names: Vec<String>,
    pub base_values: Vec<bool>,
    /// Each curve's `target_offset` is the index into `bone_names`.
    pub curves: Vec<AnimCurve>,
}
