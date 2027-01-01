//! wgpu 3D Viewport Renderer for NSMBU Deluxe BFRES models, Wii_UBER materials, textures,
//! skeletal/material/visibility animations, grid floor, and skeleton overlay.

use crate::camera::OrbitCamera;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use joobitz_formats::bfres::anim::{
    MaterialAnimEval, build_skinning_palette, compute_rest_world_matrices,
    evaluate_bone_vis_anim, evaluate_material_anim, evaluate_skeletal_anim,
};
use joobitz_formats::bfres::{
    BfresFile, BoneVisAnim, Material, MaterialAnim, Model, ParamValue, SkeletalAnim, Skeleton, WrapMode,
};
use joobitz_formats::exchange::triangulate_lod;
use std::collections::{HashMap, HashSet};
use wgpu::util::DeviceExt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadingMode {
    WiiUber = 0,
    Albedo = 1,
    Normals = 2,
    VertexColor = 3,
    Uvs = 4,
    BoneWeights = 5,
}

impl ShadingMode {
    pub const ALL: &'static [ShadingMode] = &[
        ShadingMode::WiiUber,
        ShadingMode::Albedo,
        ShadingMode::Normals,
        ShadingMode::VertexColor,
        ShadingMode::Uvs,
        ShadingMode::BoneWeights,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::WiiUber => "Wii_UBER Shaded",
            Self::Albedo => "Albedo",
            Self::Normals => "Normals",
            Self::VertexColor => "Vertex Colors",
            Self::Uvs => "UVs",
            Self::BoneWeights => "Bone Weights",
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv0: [f32; 2],
    color: [f32; 4],
    bone_indices: [u32; 4],
    bone_weights: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Stick {
    a: [f32; 3],
    radius: f32,
    b: [f32; 3],
    outline: f32,
    color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    view_mat: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    debug_params: [f32; 4],
    view_proj_inv: [[f32; 4]; 4],
    weight_bone: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniform {
    shape_world_mat: [[f32; 4]; 4],
    mat_color0: [f32; 4],
    tev_color0: [f32; 4],
    amb_color0: [f32; 4],
    selection_color: [f32; 4],
    render_params: [f32; 4],
    extra_params: [f32; 4],
    uv_srt: [f32; 4],
}

struct GpuTexture {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

struct GpuShape {
    shape_index: usize,
    material_index: usize,
    bone_index: usize,
    skin_count: u8,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

pub struct RenderOptions<'a> {
    pub shading: ShadingMode,
    pub show_grid: bool,
    pub show_skeleton: bool,
    pub show_bone_axes: bool,
    /// Size of the overlays' pixels, for high-DPI displays.
    pub pixels_per_point: f32,
    pub show_wireframe: bool,
    pub attach_head: bool,
    pub selected_model: usize,
    pub selected_shape: Option<usize>,
    /// The model of the selected shape and bone: `selected_model` or the head on it.
    pub selected_in: usize,
    /// Shapes that are left out, each with the model it is in.
    pub hidden_shapes: &'a HashSet<(usize, usize)>,
    pub selected_bone: Option<usize>,
    pub active_skeletal_anim: Option<&'a SkeletalAnim>,
    /// Shown at one frame each, under `active_material_anim`.
    pub looks: &'a [(&'a MaterialAnim, f32)],
    pub active_material_anim: Option<&'a MaterialAnim>,
    pub active_bone_vis_anim: Option<&'a BoneVisAnim>,
    pub anim_frame: f32,
}

/// Finds a paired head model (`*H_model`) and the attachment bone (`face_1`) on a body model (`*B_model`).
pub fn find_paired_head_model(bfres: &BfresFile, body_model_idx: usize) -> Option<(usize, usize)> {
    let body = bfres.models.get(body_model_idx)?;
    let attach_bone = body
        .skeleton
        .bones
        .iter()
        .position(|b| b.name == "face_1")
        .or_else(|| {
            body.skeleton
                .bones
                .iter()
                .position(|b| b.name.eq_ignore_ascii_case("head") || b.name.eq_ignore_ascii_case("neck"))
        })?;

    let target_name = if let Some(prefix) = body.name.strip_suffix("B_model") {
        format!("{prefix}H_model")
    } else if let Some(prefix) = body.name.strip_suffix("_body") {
        format!("{prefix}_head")
    } else if let Some(prefix) = body.name.strip_suffix("Body") {
        format!("{prefix}Head")
    } else {
        return None;
    };

    let head_idx = bfres.models.iter().position(|m| m.name == target_name)?;
    if head_idx == body_model_idx {
        return None;
    }
    Some((head_idx, attach_bone))
}

pub struct ViewportRenderer {
    opaque_pipeline: wgpu::RenderPipeline,
    opaque_cull_back_pipeline: wgpu::RenderPipeline,
    alpha_pipeline: wgpu::RenderPipeline,
    grid_pipeline: wgpu::RenderPipeline,
    stick_pipeline: wgpu::RenderPipeline,
    _cam_bgl: wgpu::BindGroupLayout,
    mat_bgl: wgpu::BindGroupLayout,
    cam_buf: wgpu::Buffer,
    head_cam_buf: wgpu::Buffer,
    bones_buf: wgpu::Buffer,
    head_bones_buf: wgpu::Buffer,
    cam_bg: wgpu::BindGroup,
    head_cam_bg: wgpu::BindGroup,
    samplers: HashMap<(u8, u8), wgpu::Sampler>,
    white_tex: GpuTexture,
    textures: HashMap<String, GpuTexture>,
    shapes: Vec<GpuShape>,
    loaded_model_index: usize,
    head_shapes: Vec<GpuShape>,
    loaded_head_model_index: Option<usize>,
    color_tex: Option<wgpu::Texture>,
    color_view: Option<wgpu::TextureView>,
    depth_tex: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    size: (u32, u32),
    pub clear_color: [f64; 3],
}

impl ViewportRenderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("joobitz_wii_uber_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mat_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh_pl"),
            bind_group_layouts: &[Some(&cam_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });

        let mesh_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x3,
                2 => Float32x2,
                3 => Float32x4,
                4 => Uint32x4,
                5 => Float32x4,
            ],
        };

        let make_mesh_pipeline =
            |blend: Option<wgpu::BlendState>, depth_write: bool, cull: Option<wgpu::Face>, label: &str| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&mesh_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        buffers: &[Some(mesh_vbuf_layout.clone())],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: cull,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(depth_write),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };

        let opaque_pipeline = make_mesh_pipeline(None, true, None, "wii_uber_opaque_both");
        let opaque_cull_back_pipeline =
            make_mesh_pipeline(None, true, Some(wgpu::Face::Back), "wii_uber_opaque_front");
        let alpha_pipeline = make_mesh_pipeline(
            Some(wgpu::BlendState::ALPHA_BLENDING),
            false,
            None,
            "wii_uber_alpha",
        );

        let overlay_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("overlay_pl"),
            bind_group_layouts: &[Some(&cam_bgl)],
            immediate_size: 0,
        });
        let make_overlay_pipeline =
            |label, vertex, fragment, buffers: &[_], topology, blend, depth_compare| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&overlay_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vertex),
                        buffers,
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fragment),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: Some(blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState { topology, ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(depth_compare),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };
        let grid_pipeline = make_overlay_pipeline(
            "grid_pipeline",
            "vs_grid",
            "fs_grid",
            &[],
            wgpu::PrimitiveTopology::TriangleList,
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            wgpu::CompareFunction::LessEqual,
        );
        // Not depth-tested, so the skeleton shows in front of the model.
        let stick_pipeline = make_overlay_pipeline(
            "stick_pipeline",
            "vs_stick",
            "fs_stick",
            &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Stick>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![
                    0 => Float32x3, 1 => Float32, 2 => Float32x3, 3 => Float32, 4 => Float32x3,
                ],
            })],
            wgpu::PrimitiveTopology::TriangleStrip,
            wgpu::BlendState::ALPHA_BLENDING,
            wgpu::CompareFunction::Always,
        );

        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cam_buf"),
            contents: bytemuck::bytes_of(&CameraUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let head_cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("head_cam_buf"),
            contents: bytemuck::bytes_of(&CameraUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let identity_bones = vec![Mat4::IDENTITY.to_cols_array_2d(); 256];
        let bones_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bones_buf"),
            contents: bytemuck::cast_slice(&identity_bones),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let head_bones_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("head_bones_buf"),
            contents: bytemuck::cast_slice(&identity_bones),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cam_bg"),
            layout: &cam_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bones_buf.as_entire_binding(),
                },
            ],
        });
        let head_cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("head_cam_bg"),
            layout: &cam_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: head_cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: head_bones_buf.as_entire_binding(),
                },
            ],
        });

        let mut samplers = HashMap::new();
        for (ku, au) in [
            (0u8, wgpu::AddressMode::Repeat),
            (1u8, wgpu::AddressMode::MirrorRepeat),
            (2u8, wgpu::AddressMode::ClampToEdge),
        ] {
            for (kv, av) in [
                (0u8, wgpu::AddressMode::Repeat),
                (1u8, wgpu::AddressMode::MirrorRepeat),
                (2u8, wgpu::AddressMode::ClampToEdge),
            ] {
                let s = device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("bfres_sampler"),
                    address_mode_u: au,
                    address_mode_v: av,
                    address_mode_w: wgpu::AddressMode::Repeat,
                    mag_filter: wgpu::FilterMode::Linear,
                    min_filter: wgpu::FilterMode::Linear,
                    mipmap_filter: wgpu::MipmapFilterMode::Linear,
                    ..Default::default()
                });
                samplers.insert((ku, kv), s);
            }
        }

        let white_tex = upload_rgba_tex(device, queue, "white", 1, 1, &[255, 255, 255, 255]);

        Self {
            opaque_pipeline,
            opaque_cull_back_pipeline,
            alpha_pipeline,
            grid_pipeline,
            stick_pipeline,
            _cam_bgl: cam_bgl,
            mat_bgl,
            cam_buf,
            head_cam_buf,
            bones_buf,
            head_bones_buf,
            cam_bg,
            head_cam_bg,
            samplers,
            white_tex,
            textures: HashMap::new(),
            shapes: Vec::new(),
            loaded_model_index: usize::MAX,
            head_shapes: Vec::new(),
            loaded_head_model_index: None,
            color_tex: None,
            color_view: None,
            depth_tex: None,
            depth_view: None,
            size: (0, 0),
            clear_color: [0.145, 0.153, 0.176],
        }
    }

    /// Drops everything uploaded for a model.
    pub fn clear(&mut self) {
        self.textures.clear();
        self.shapes.clear();
        self.head_shapes.clear();
        self.loaded_model_index = usize::MAX;
        self.loaded_head_model_index = None;
    }

    pub fn upload_textures(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bfres: &BfresFile) {
        self.textures.clear();
        if let Some(ref bntx) = bfres.bntx {
            for tex in &bntx.textures {
                if let Ok(rgba) = tex.decode_rgba8() {
                    let gpu = upload_rgba_tex(
                        device,
                        queue,
                        &tex.name,
                        rgba.width(),
                        rgba.height(),
                        rgba.as_raw(),
                    );
                    self.textures.insert(tex.name.clone(), gpu);
                }
            }
        }
    }

    pub fn upload_model(&mut self, device: &wgpu::Device, model: &Model, model_index: usize) -> (Vec3, Vec3) {
        self.loaded_model_index = model_index;
        self.head_shapes.clear();
        self.loaded_head_model_index = None;
        let (shapes, bb_min, bb_max) = build_gpu_shapes(device, model, Mat4::IDENTITY);
        self.shapes = shapes;
        (bb_min, bb_max)
    }

    pub fn upload_model_with_head(
        &mut self,
        device: &wgpu::Device,
        bfres: &BfresFile,
        model_index: usize,
        attach_head: bool,
    ) -> (Vec3, Vec3) {
        let Some(model) = bfres.models.get(model_index) else {
            self.shapes.clear();
            self.head_shapes.clear();
            self.loaded_model_index = usize::MAX;
            self.loaded_head_model_index = None;
            return (Vec3::new(-5.0, 0.0, -5.0), Vec3::new(5.0, 20.0, 5.0));
        };
        let (mut bb_min, mut bb_max) = self.upload_model(device, model, model_index);
        if attach_head {
            if let Some((head_idx, attach_bone)) = find_paired_head_model(bfres, model_index) {
                let body_rest = compute_rest_world_matrices(&model.skeleton);
                let attach_mat = body_rest.get(attach_bone).copied().unwrap_or(Mat4::IDENTITY);
                if let Some(head_model) = bfres.models.get(head_idx) {
                    let (h_shapes, h_min, h_max) = build_gpu_shapes(device, head_model, attach_mat);
                    self.head_shapes = h_shapes;
                    self.loaded_head_model_index = Some(head_idx);
                    if h_min.is_finite() && h_max.is_finite() {
                        bb_min = bb_min.min(h_min);
                        bb_max = bb_max.max(h_max);
                    }
                }
            }
        }
        (bb_min, bb_max)
    }

    pub fn ensure_target(&mut self, device: &wgpu::Device, width: u32, height: u32, format: wgpu::TextureFormat) -> bool {
        let w = width.max(1);
        let h = height.max(1);
        if self.size == (w, h) && self.color_view.is_some() {
            return false;
        }
        self.size = (w, h);
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&Default::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());
        self.color_tex = Some(color_tex);
        self.color_view = Some(color_view);
        self.depth_tex = Some(depth_tex);
        self.depth_view = Some(depth_view);
        true
    }

    /// Whether the model covers this pixel in the picture last drawn. See-through parts don't count.
    pub fn is_model_at(&self, device: &wgpu::Device, queue: &wgpu::Queue, x: u32, y: u32) -> bool {
        let Some(depth) = &self.depth_tex else { return false };
        let (width, height) = self.size;
        if x >= width || y >= height {
            return false;
        }
        // A depth texture can only be copied whole.
        let row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("depth_readback"),
            size: u64::from(row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: depth,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);
        let at = u64::from(y) * u64::from(row) + u64::from(x) * 4;
        // Mapped ranges start at multiples of 8.
        let start = at & !7;
        let slice = buffer.slice(start..start + 8);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        if device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
            return false;
        }
        let Ok(bytes) = slice.get_mapped_range() else { return false };
        let at = (at - start) as usize;
        f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) < 1.0
    }

    pub fn color_view(&self) -> Option<&wgpu::TextureView> {
        self.color_view.as_ref()
    }

    pub fn color_texture(&self) -> Option<&wgpu::Texture> {
        self.color_tex.as_ref()
    }

    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &OrbitCamera,
        bfres: Option<&BfresFile>,
        opts: &RenderOptions,
    ) {
        let model = bfres.and_then(|b| b.models.get(opts.selected_model));
        let paired_head = if opts.attach_head {
            bfres.and_then(|b| find_paired_head_model(b, opts.selected_model))
        } else {
            None
        };
        if let Some(b) = bfres {
            let need_head_idx = paired_head.map(|(hi, _)| hi);
            if self.loaded_model_index != opts.selected_model || self.loaded_head_model_index != need_head_idx {
                self.upload_model_with_head(device, b, opts.selected_model, opts.attach_head);
            }
        }

        let (Some(color_view), Some(depth_view)) = (&self.color_view, &self.depth_view) else {
            return;
        };
        let aspect = self.size.0 as f32 / self.size.1.max(1) as f32;
        let view_mat = camera.view_matrix();
        let view_proj = camera.proj_matrix(aspect) * view_mat;

        // Compute bone transforms (animated or rest pose)
        let mut bone_palette = vec![Mat4::IDENTITY.to_cols_array_2d(); 256];
        let mut world_bones: Vec<Mat4> = Vec::new();
        let mut bone_vis_map: HashMap<String, bool> = HashMap::new();
        let mut mat_anim_eval = MaterialAnimEval::default();

        if let Some(m) = model {
            world_bones = if let Some(ska) = opts.active_skeletal_anim {
                evaluate_skeletal_anim(&m.skeleton, ska, opts.anim_frame)
            } else {
                compute_rest_world_matrices(&m.skeleton)
            };
            let pal = build_skinning_palette(&m.skeleton, &world_bones);
            for (i, mat) in pal.iter().enumerate().take(256) {
                bone_palette[i] = mat.to_cols_array_2d();
            }
            // For skin_count == 0 shapes, store direct world matrices if palette is shorter
            if pal.is_empty() {
                for (i, mat) in world_bones.iter().enumerate().take(256) {
                    bone_palette[i] = mat.to_cols_array_2d();
                }
            }
            if let Some(fvis) = opts.active_bone_vis_anim {
                bone_vis_map = evaluate_bone_vis_anim(fvis, opts.anim_frame);
            }
            for (anim, frame) in opts.looks.iter().copied().chain(opts.active_material_anim.map(|a| (a, opts.anim_frame))) {
                let eval = evaluate_material_anim(anim, frame);
                mat_anim_eval.texture_overrides.extend(eval.texture_overrides);
                mat_anim_eval.material_visibility.extend(eval.material_visibility);
            }
        }

        queue.write_buffer(&self.bones_buf, 0, bytemuck::cast_slice(&bone_palette));

        // The head's own bones, where the body holds it.
        let attached = paired_head.and_then(|(head, bone)| Some((bfres?.models.get(head)?, bone)));
        let head_world: Vec<Mat4> = attached.map_or_else(Vec::new, |(head, bone)| {
            let mount = world_bones.get(bone).copied().unwrap_or(Mat4::IDENTITY);
            compute_rest_world_matrices(&head.skeleton).iter().map(|&world| mount * world).collect()
        });
        let selected_bone = opts.selected_bone.filter(|_| opts.selected_in == opts.selected_model);
        let selected_shape = opts.selected_shape.filter(|_| opts.selected_in == opts.selected_model);
        let in_head = paired_head.is_some_and(|(head, _)| opts.selected_in == head);
        let selected_head_bone = opts.selected_bone.filter(|_| in_head);
        let selected_head_shape = opts.selected_shape.filter(|_| in_head);

        let cam_u = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            view_mat: view_mat.to_cols_array_2d(),
            camera_pos: camera.eye().extend(1.0).to_array(),
            debug_params: [
                opts.shading as i32 as f32,
                0.0,
                self.size.0 as f32,
                self.size.1 as f32,
            ],
            view_proj_inv: view_proj.inverse().to_cols_array_2d(),
            weight_bone: model.map_or(NO_WEIGHT_BONE, |m| weight_bone(&m.skeleton, selected_bone)),
        };
        queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_u));
        // The head has bones of its own. Of the body's, all it can follow is the one it is mounted on.
        let mounted = paired_head.is_some_and(|(_, bone)| selected_bone == Some(bone));
        let head_weight = match attached {
            _ if mounted => [-1.0, -1.0, -1.0, 1.0],
            Some((head, _)) => weight_bone(&head.skeleton, selected_head_bone),
            None => NO_WEIGHT_BONE,
        };
        let head_cam_u = CameraUniform { weight_bone: head_weight, ..cam_u };
        queue.write_buffer(&self.head_cam_buf, 0, bytemuck::bytes_of(&head_cam_u));

        let mut sticks = Vec::new();
        if opts.show_skeleton && let Some(m) = model {
            sticks = skeleton_sticks(m, &world_bones, camera, opts, selected_bone);
            if let Some((head, _)) = attached {
                // Its first joint is at the same place as one of the body's. The selected one goes on top.
                let own = skeleton_sticks(head, &head_world, camera, opts, selected_head_bone);
                let place = if selected_head_bone.is_some() { sticks.len() } else { 0 };
                sticks.splice(place..place, own);
            }
        }
        let sticks_vb = (!sticks.is_empty()).then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("skeleton_sticks"),
                contents: bytemuck::cast_slice(&sticks),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });

        // Pre-create per-shape material bind groups (true = uses head_cam_bg)
        let mut opaque_draws: Vec<(&GpuShape, wgpu::BindGroup, bool, bool)> = Vec::new();
        let mut alpha_draws: Vec<(&GpuShape, wgpu::BindGroup, bool)> = Vec::new();

        if let Some(m) = model {
            for shp in &self.shapes {
                if opts.hidden_shapes.contains(&(opts.selected_model, shp.shape_index)) {
                    continue;
                }
                // Respect BoneVisAnim (`FBVS`)
                if let Some(bn) = m.skeleton.bones.get(shp.bone_index) {
                    if let Some(&vis) = bone_vis_map.get(&bn.name) {
                        if !vis {
                            continue;
                        }
                    }
                }
                let mat = m.materials.get(shp.material_index);
                if let Some(mt) = mat {
                    if !mt.visible {
                        continue;
                    }
                    if let Some(&vis) = mat_anim_eval.material_visibility.get(&mt.name) {
                        if !vis {
                            continue;
                        }
                    }
                }

                let shape_world = world_bones
                    .get(shp.bone_index)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                let (mat_u, tex_view, sampler_key, is_translucent, cull_back) =
                    build_material_state(
                        mat,
                        shp,
                        shape_world,
                        &self.textures,
                        &self.white_tex,
                        &mat_anim_eval,
                        selected_shape,
                    );
                let sampler = self
                    .samplers
                    .get(&sampler_key)
                    .or_else(|| self.samplers.get(&(0, 0)))
                    .unwrap();
                let mbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mat_u"),
                    contents: bytemuck::bytes_of(&mat_u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let mbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mat_bg"),
                    layout: &self.mat_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: mbuf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(tex_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                });
                if is_translucent {
                    alpha_draws.push((shp, mbg, false));
                } else {
                    opaque_draws.push((shp, mbg, cull_back, false));
                }
            }
        }

        // Attached Head Model (mounted onto body's `face_1` bone — tracks live animations!)
        if let (Some((head_idx, attach_bone)), Some(b)) = (paired_head, bfres) {
            if let Some(hm) = b.models.get(head_idx) {
                let attach_mat = world_bones
                    .get(attach_bone)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                let h_pal = build_skinning_palette(&hm.skeleton, &head_world);
                let mut h_palette = vec![attach_mat.to_cols_array_2d(); 256];
                for (i, mat) in h_pal.iter().enumerate().take(256) {
                    h_palette[i] = mat.to_cols_array_2d();
                }
                queue.write_buffer(&self.head_bones_buf, 0, bytemuck::cast_slice(&h_palette));

                for shp in &self.head_shapes {
                    if opts.hidden_shapes.contains(&(head_idx, shp.shape_index)) {
                        continue;
                    }
                    let mat = hm.materials.get(shp.material_index);
                    if let Some(mt) = mat {
                        if !mt.visible {
                            continue;
                        }
                        if let Some(&vis) = mat_anim_eval.material_visibility.get(&mt.name) {
                            if !vis {
                                continue;
                            }
                        }
                    }
                    let shape_world = head_world
                        .get(shp.bone_index)
                        .copied()
                        .unwrap_or(attach_mat);
                    let (mat_u, tex_view, sampler_key, is_translucent, cull_back) =
                        build_material_state(
                            mat,
                            shp,
                            shape_world,
                            &self.textures,
                            &self.white_tex,
                            &mat_anim_eval,
                            selected_head_shape,
                        );
                    let sampler = self
                        .samplers
                        .get(&sampler_key)
                        .or_else(|| self.samplers.get(&(0, 0)))
                        .unwrap();
                    let mbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("head_mat_u"),
                        contents: bytemuck::bytes_of(&mat_u),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let mbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("head_mat_bg"),
                        layout: &self.mat_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: mbuf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(tex_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(sampler),
                            },
                        ],
                    });
                    if is_translucent {
                        alpha_draws.push((shp, mbg, true));
                    } else {
                        opaque_draws.push((shp, mbg, cull_back, true));
                    }
                }
            }
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("joobitz_viewport_enc"),
        });

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("joobitz_viewport_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: self.clear_color[0],
                            g: self.clear_color[1],
                            b: self.clear_color[2],
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // Opaque + Alpha-Mask pass (respecting material front/both culling)
            for (shp, bg, cull_back, is_head) in &opaque_draws {
                if *cull_back {
                    rpass.set_pipeline(&self.opaque_cull_back_pipeline);
                } else {
                    rpass.set_pipeline(&self.opaque_pipeline);
                }
                rpass.set_bind_group(0, if *is_head { &self.head_cam_bg } else { &self.cam_bg }, &[]);
                rpass.set_bind_group(1, bg, &[]);
                rpass.set_vertex_buffer(0, shp.vertex_buffer.slice(..));
                rpass.set_index_buffer(shp.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..shp.index_count, 0, 0..1);
            }

            // After the opaque shapes, so it blends over nothing but the background.
            if opts.show_grid {
                rpass.set_pipeline(&self.grid_pipeline);
                rpass.set_bind_group(0, &self.cam_bg, &[]);
                rpass.draw(0..3, 0..1);
            }

            // Translucent pass
            rpass.set_pipeline(&self.alpha_pipeline);
            for (shp, bg, is_head) in &alpha_draws {
                rpass.set_bind_group(0, if *is_head { &self.head_cam_bg } else { &self.cam_bg }, &[]);
                rpass.set_bind_group(1, bg, &[]);
                rpass.set_vertex_buffer(0, shp.vertex_buffer.slice(..));
                rpass.set_index_buffer(shp.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..shp.index_count, 0, 0..1);
            }

            if let Some(vb) = &sticks_vb {
                rpass.set_pipeline(&self.stick_pipeline);
                rpass.set_bind_group(0, &self.cam_bg, &[]);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.draw(0..4, 0..sticks.len() as u32);
            }
        }

        queue.submit(std::iter::once(encoder.finish()));
    }
}

const NO_WEIGHT_BONE: [f32; 4] = [-1.0, -1.0, -1.0, 0.0];

/// How shapes refer to a bone, for the shader. Rigid shapes name the bone itself. Skinned vertices
/// name a place in the palette, which holds the smooth bones and then the rigid ones.
fn weight_bone(skeleton: &Skeleton, bone: Option<usize>) -> [f32; 4] {
    let Some(bone) = bone else { return NO_WEIGHT_BONE };
    let place = |bones: &[u16]| bones.iter().position(|&b| b as usize == bone);
    let smooth = place(&skeleton.smooth_bones);
    let rigid = place(&skeleton.rigid_bones).map(|i| i + skeleton.smooth_bones.len());
    let number = |i: Option<usize>| i.map_or(-1.0, |i| i as f32);
    [bone as f32, number(smooth), number(rigid), 0.0]
}

fn build_gpu_shapes(device: &wgpu::Device, model: &Model, prefix_mat: Mat4) -> (Vec<GpuShape>, Vec3, Vec3) {
    let mut shapes = Vec::new();
    let mut bb_min = Vec3::splat(f32::INFINITY);
    let mut bb_max = Vec3::splat(f32::NEG_INFINITY);

    let rest_world = compute_rest_world_matrices(&model.skeleton);
    let rest_palette = build_skinning_palette(&model.skeleton, &rest_world);

    for (si, shape) in model.shapes.iter().enumerate() {
        let Some(vb) = model.vertex_buffers.get(shape.vertex_buffer_index) else {
            continue;
        };
        let vc = vb.vertex_count as usize;
        let pos = vb.attr("_p0");
        let nrm = vb.attr("_n0");
        let uv0 = vb.attr("_u0");
        let col = vb.attr("_c0");
        let bi = vb.attr("_i0");
        let bw = vb.attr("_w0");

        let shape_wm = prefix_mat
            * rest_world
                .get(shape.bone_index)
                .copied()
                .unwrap_or(Mat4::IDENTITY);

        let mut verts = Vec::with_capacity(vc);
        for i in 0..vc {
            let p = pos.and_then(|a| a.values.get(i)).copied().unwrap_or([0.0; 4]);
            let p3 = Vec3::new(p[0], p[1], p[2]);
            let n = nrm
                .and_then(|a| a.values.get(i))
                .copied()
                .unwrap_or([0.0, 1.0, 0.0, 0.0]);
            let u = uv0.and_then(|a| a.values.get(i)).copied().unwrap_or([0.0; 4]);
            let c = col
                .and_then(|a| a.values.get(i))
                .copied()
                .unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let idx_f = bi.and_then(|a| a.values.get(i)).copied().unwrap_or([0.0; 4]);
            let w_f = bw
                .and_then(|a| a.values.get(i))
                .copied()
                .unwrap_or([1.0, 0.0, 0.0, 0.0]);
            let b_idx = [
                idx_f[0].max(0.0).round() as u32,
                idx_f[1].max(0.0).round() as u32,
                idx_f[2].max(0.0).round() as u32,
                idx_f[3].max(0.0).round() as u32,
            ];

            let wp = if shape.skin_count == 0 {
                shape_wm.transform_point3(p3)
            } else if shape.skin_count == 1 {
                (prefix_mat
                    * rest_palette
                        .get(b_idx[0] as usize)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY))
                .transform_point3(p3)
            } else {
                prefix_mat.transform_point3(p3)
            };
            if wp.is_finite() {
                bb_min = bb_min.min(wp);
                bb_max = bb_max.max(wp);
            }

            verts.push(MeshVertex {
                pos: [p[0], p[1], p[2]],
                normal: [n[0], n[1], n[2]],
                uv0: [u[0], u[1]],
                color: c,
                bone_indices: b_idx,
                bone_weights: w_f,
            });
        }

        let indices = shape
            .lods
            .first()
            .map(triangulate_lod)
            .unwrap_or_default();
        if verts.is_empty() || indices.is_empty() {
            continue;
        }

        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&shape.name),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&shape.name),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        shapes.push(GpuShape {
            shape_index: si,
            material_index: shape.material_index,
            bone_index: shape.bone_index,
            skin_count: shape.skin_count,
            vertex_buffer: vbuf,
            index_buffer: ibuf,
            index_count: indices.len() as u32,
        });
    }

    if !bb_min.is_finite() {
        (shapes, Vec3::new(-5.0, 0.0, -5.0), Vec3::new(5.0, 20.0, 5.0))
    } else {
        (shapes, bb_min, bb_max)
    }
}

fn wrap_to_key(w: WrapMode) -> u8 {
    match w {
        WrapMode::Repeat => 0,
        WrapMode::Mirror | WrapMode::MirrorOnce => 1,
        WrapMode::Clamp | WrapMode::Border => 2,
    }
}

fn build_material_state<'a>(
    mat: Option<&Material>,
    shp: &GpuShape,
    shape_world: Mat4,
    textures: &'a HashMap<String, GpuTexture>,
    white: &'a GpuTexture,
    mat_anim: &MaterialAnimEval,
    selected_shape: Option<usize>,
) -> (MaterialUniform, &'a wgpu::TextureView, (u8, u8), bool, bool) {
    let mut mat_color0 = [1.0f32; 4];
    let mut tev_color0 = [1.0f32; 4];
    let mut amb_color0 = [1.0f32; 4];
    let mut render_mode = 0.0f32; // 0=opaque, 1=mask, 2=translucent
    let mut alpha_ref = 0.5f32;
    let mut spec_power = 0.5f32; // Wii_UBER spec/lm_02p intensity (default 0.5 on player mats)
    let mut enable_vtx_alpha = 0.0f32;
    let mut material_alpha = 1.0f32;
    let mut uv_srt = [1.0f32, 1.0, 0.0, 0.0];
    let mut tex_view = &white.view;
    let mut has_albedo = 0.0f32;
    let mut sampler_key = (0u8, 0u8);
    let mut cull_back = false;

    if let Some(m) = mat {
        // Resolve albedo texture (`_a0` or first texture_ref), applying FMAA `_ftp` texture overrides!
        let albedo_idx = m
            .samplers
            .iter()
            .position(|s| s.name == "_a0" || s.name == "tex_map0")
            .unwrap_or(0);
        if let Some(samp) = m.samplers.get(albedo_idx) {
            sampler_key = (wrap_to_key(samp.wrap_u), wrap_to_key(samp.wrap_v));
        }
        let sampler_name = m
            .samplers
            .get(albedo_idx)
            .map(|s| s.name.as_str())
            .unwrap_or("_a0");
        let tex_name = mat_anim
            .texture_overrides
            .get(&(m.name.clone(), sampler_name.to_string()))
            .or_else(|| m.texture_refs.get(albedo_idx))
            .or_else(|| m.texture_refs.first());

        if let Some(tn) = tex_name {
            if let Some(gpu_t) = textures.get(tn) {
                tex_view = &gpu_t.view;
                has_albedo = 1.0;
            }
        }

        // Backface culling from render_info
        cull_back = m.render_info_str("gsys_render_state_display_face") == Some("front");

        // Render mode from RenderInfos or ShaderOptions
        match m.render_info_str("gsys_render_state_mode") {
            Some("mask") => render_mode = 1.0,
            Some("translucent") => render_mode = 2.0,
            _ => {}
        }
        if let Some(ref sa) = m.shader_assign {
            if sa.get_option("gsys_renderstate") == Some("1")
                || sa.get_option("gsys_alpha_test_enable") == Some("1")
            {
                render_mode = 1.0;
            } else if sa.get_option("gsys_renderstate") == Some("2") {
                render_mode = 2.0;
            }
            if sa.get_option("enable_vertex_alpha") == Some("1") {
                enable_vtx_alpha = 1.0;
            }
        }

        // Shader params (ignore all-zero defaults so white-default TEV channels don't black out models)
        let non_zero_rgb = |v: &[f32]| v.len() >= 3 && (v[0] > 0.001 || v[1] > 0.001 || v[2] > 0.001);
        for p in &m.params {
            match (p.name.as_str(), &p.value) {
                ("mat_color0", ParamValue::Float(v)) if non_zero_rgb(v) => {
                    mat_color0 = [v[0], v[1], v[2], v.get(3).copied().unwrap_or(1.0)];
                }
                ("tev_color0", ParamValue::Float(v)) if non_zero_rgb(v) => {
                    tev_color0 = [v[0], v[1], v[2], v.get(3).copied().unwrap_or(1.0)];
                }
                ("amb_color0", ParamValue::Float(v)) if non_zero_rgb(v) => {
                    amb_color0 = [v[0], v[1], v[2], v.get(3).copied().unwrap_or(1.0)];
                }
                ("spec_power", ParamValue::Float(v)) if !v.is_empty() => {
                    spec_power = v[0].clamp(0.0, 2.0);
                }
                ("material_alpha", ParamValue::Float(v)) if !v.is_empty() => {
                    material_alpha = v[0].clamp(0.0, 1.0);
                }
                ("gsys_alpha_test_ref_value", ParamValue::Float(v)) if !v.is_empty() => {
                    alpha_ref = v[0].clamp(0.0, 1.0);
                }
                ("texmtx0", ParamValue::TexSrt { values, .. })
                | ("texmtx0", ParamValue::TexSrtEx { values, .. }) => {
                    uv_srt = [
                        if values[0].abs() > 1e-4 { values[0] } else { 1.0 },
                        if values[1].abs() > 1e-4 { values[1] } else { 1.0 },
                        values[3],
                        values[4],
                    ];
                }
                _ => {}
            }
        }
    }

    let sel_color = if selected_shape == Some(shp.shape_index) {
        [0.30, 0.55, 1.0, 0.22]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    };

    let uniform = MaterialUniform {
        shape_world_mat: shape_world.to_cols_array_2d(),
        mat_color0,
        tev_color0,
        amb_color0,
        selection_color: sel_color,
        render_params: [render_mode, alpha_ref, spec_power, shp.skin_count as f32],
        extra_params: [shp.bone_index as f32, has_albedo, enable_vtx_alpha, material_alpha],
        uv_srt,
    };

    (uniform, tex_view, sampler_key, render_mode == 2.0, cull_back)
}

fn upload_rgba_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    w: u32,
    h: u32,
    rgba: &[u8],
) -> GpuTexture {
    let size = wgpu::Extent3d {
        width: w.max(1),
        height: h.max(1),
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * w.max(1)),
            rows_per_image: Some(h.max(1)),
        },
        size,
    );
    let view = texture.create_view(&Default::default());
    GpuTexture {
        _texture: texture,
        view,
    }
}

/// The skeleton as sticks between joints, then the joints on top, nearest last.
fn skeleton_sticks(
    model: &Model,
    world: &[Mat4],
    camera: &OrbitCamera,
    opts: &RenderOptions,
    selected: Option<usize>,
) -> Vec<Stick> {
    const BONE: [f32; 3] = [0.85, 0.85, 0.85];
    const SELECTED: [f32; 3] = [0.30, 0.55, 1.0];
    let px = opts.pixels_per_point.max(0.5);
    let color = |i| if selected == Some(i) { SELECTED } else { BONE };
    let stick = |a: Vec3, b: Vec3, radius: f32, color| Stick {
        a: a.to_array(),
        radius: radius * px,
        b: b.to_array(),
        outline: px,
        color,
    };
    let head = |i: usize| world[i].w_axis.truncate();
    let bones = &model.skeleton.bones[..model.skeleton.bones.len().min(world.len())];
    let eye = camera.eye();

    let mut sticks: Vec<Stick> = bones
        .iter()
        .enumerate()
        .filter_map(|(i, bone)| {
            let parent = bone.parent.filter(|&p| p < bones.len())?;
            Some(stick(head(parent), head(i), 1.0, color(parent)))
        })
        .collect();
    let mut order: Vec<usize> = (0..bones.len()).collect();
    order.sort_by(|&a, &b| head(b).distance_squared(eye).total_cmp(&head(a).distance_squared(eye)));
    for i in order {
        let joint = head(i);
        if opts.show_bone_axes {
            let length = joint.distance(eye) * 0.022;
            let axes = [world[i].x_axis, world[i].y_axis, world[i].z_axis];
            for (axis, color) in axes.iter().zip([[0.91, 0.30, 0.30], [0.31, 0.78, 0.31], [0.27, 0.51, 1.0]]) {
                let tip = joint + axis.truncate().normalize_or_zero() * length;
                sticks.push(stick(joint, tip, 0.75, color));
            }
        }
        let radius = if selected == Some(i) { 4.5 } else { 3.0 };
        sticks.push(stick(joint, joint, radius, color(i)));
    }
    sticks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_belong_to_the_selected_bone() {
        // As in the game's files: the palette skips bones without weights and changes their order.
        let skeleton = Skeleton { smooth_bones: vec![2, 4], rigid_bones: vec![1, 4], ..Default::default() };
        assert_eq!(weight_bone(&skeleton, Some(2)), [2.0, 0.0, -1.0, 0.0]);
        assert_eq!(weight_bone(&skeleton, Some(1)), [1.0, -1.0, 2.0, 0.0]);
        assert_eq!(weight_bone(&skeleton, Some(4)), [4.0, 1.0, 3.0, 0.0]);
        assert_eq!(weight_bone(&skeleton, Some(0)), [0.0, -1.0, -1.0, 0.0], "not the bone at that place");
        assert_eq!(weight_bone(&skeleton, None), NO_WEIGHT_BONE);
    }
}
