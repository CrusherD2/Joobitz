// NSMBU Deluxe Wii_UBER WGSL shader — matched to Reluxe's in-game lighting
// (p_default.baglenv + lm_Siro_Kougen.bagllmap: lm_01p & lm_02p sphere-map lighting,
// unorm color pipeline matching RedPro2NXRender UseSRGB = false).

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_mat: mat4x4<f32>,
    camera_pos: vec4<f32>,
    // x = shading_mode (0=Wii_UBER, 1=Albedo, 2=Normals, 3=VertColor, 4=UV, 5=Weights),
    // y unused, zw = viewport size in pixels
    debug_params: vec4<f32>,
    view_proj_inv: mat4x4<f32>,
    // The bone whose weights are shown: x = its index, y and z = its smooth and rigid places in
    // the palette (-1 if none), w = 1 when everything follows it
    weight_bone: vec4<f32>,
};

struct MaterialUniform {
    shape_world_mat: mat4x4<f32>,
    mat_color0: vec4<f32>,
    tev_color0: vec4<f32>,
    amb_color0: vec4<f32>,
    selection_color: vec4<f32>,
    // x = render_mode (0=opaque, 1=mask, 2=translucent), y = alpha_ref, z = spec_power (intensity), w = skin_count
    render_params: vec4<f32>,
    // x = shape_bone_index, y = has_albedo_tex, z = enable_vertex_alpha, w = material_alpha
    extra_params: vec4<f32>,
    // UV SRT: xy = scale, zw = translate
    uv_srt: vec4<f32>,
};

struct BonePalette {
    matrices: array<mat4x4<f32>, 256>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<storage, read> bones: BonePalette;

@group(1) @binding(0) var<uniform> mat: MaterialUniform;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var albedo_sampler: sampler;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv0: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) bone_indices: vec4<u32>,
    @location(5) bone_weights: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv0: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) bone_heat: f32,
};

fn shows_weight_of(palette_index: u32) -> bool {
    let i = i32(palette_index);
    return i == i32(cam.weight_bone.y) || i == i32(cam.weight_bone.z);
}

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    let sc = i32(mat.render_params.w);
    var skin_mat = mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    );
    var heat = 0.0;

    if (sc == 0) {
        // Rigidly attached to shape.bone_index (world matrix passed in shape_world_mat)
        skin_mat = mat.shape_world_mat;
        if (i32(mat.extra_params.x) == i32(cam.weight_bone.x)) {
            heat = 1.0;
        }
    } else if (sc == 1) {
        // Single-bone palette entry (world * inv_bind for smooth, world for rigid)
        let bi = min(v.bone_indices.x, 255u);
        skin_mat = bones.matrices[bi];
        if (shows_weight_of(bi)) {
            heat = 1.0;
        }
    } else {
        // Multi-bone smooth skinning (2..=4 influences)
        let i0 = min(v.bone_indices.x, 255u);
        let i1 = min(v.bone_indices.y, 255u);
        let i2 = min(v.bone_indices.z, 255u);
        let i3 = min(v.bone_indices.w, 255u);
        let w = v.bone_weights;
        let wsum = w.x + w.y + w.z + w.w;
        if (wsum > 0.0001) {
            let nw = w / wsum;
            skin_mat = bones.matrices[i0] * nw.x
                     + bones.matrices[i1] * nw.y
                     + bones.matrices[i2] * nw.z
                     + bones.matrices[i3] * nw.w;
            if (shows_weight_of(i0)) { heat += nw.x; }
            if (shows_weight_of(i1)) { heat += nw.y; }
            if (shows_weight_of(i2)) { heat += nw.z; }
            if (shows_weight_of(i3)) { heat += nw.w; }
        }
    }

    heat = max(heat, cam.weight_bone.w);

    let wp = skin_mat * vec4<f32>(v.pos, 1.0);
    let nmat = mat3x3<f32>(skin_mat[0].xyz, skin_mat[1].xyz, skin_mat[2].xyz);
    let raw_n = nmat * v.normal;
    let wn = select(vec3<f32>(0.0, 1.0, 0.0), normalize(raw_n), length(raw_n) > 1e-5);

    var out: VertexOut;
    out.clip_pos = cam.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = wn;
    out.uv0 = v.uv0 * mat.uv_srt.xy + mat.uv_srt.zw;
    out.color = v.color;
    out.bone_heat = heat;
    return out;
}

fn weight_heatmap(w: f32) -> vec3<f32> {
    let t = clamp(w, 0.0, 1.0);
    if (t < 0.001) {
        return vec3<f32>(0.10, 0.12, 0.18);
    }
    let blue = vec3<f32>(0.15, 0.40, 0.95);
    let green = vec3<f32>(0.15, 0.85, 0.35);
    let yellow = vec3<f32>(0.98, 0.85, 0.15);
    let red = vec3<f32>(0.98, 0.20, 0.15);
    if (t < 0.33) {
        return mix(blue, green, t / 0.33);
    } else if (t < 0.66) {
        return mix(green, yellow, (t - 0.33) / 0.33);
    }
    return mix(yellow, red, (t - 0.66) / 0.34);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let mode = i32(cam.debug_params.x);
    let tex_col = select(
        vec4<f32>(0.82, 0.84, 0.88, 1.0),
        textureSample(albedo_tex, albedo_sampler, in.uv0),
        mat.extra_params.y > 0.5,
    );

    var alpha = tex_col.a * mat.extra_params.w;
    if (mat.extra_params.z > 0.5) {
        alpha *= in.color.a;
    }

    let render_mode = i32(mat.render_params.x);
    if (render_mode == 1 && alpha < mat.render_params.y) {
        discard;
    }

    if (mode == 1) {
        return vec4<f32>(tex_col.rgb, select(1.0, alpha, render_mode == 2));
    }
    if (mode == 2) {
        let n = normalize(in.world_normal) * 0.5 + 0.5;
        return vec4<f32>(n, 1.0);
    }
    if (mode == 3) {
        return vec4<f32>(in.color.rgb, 1.0);
    }
    if (mode == 4) {
        return vec4<f32>(fract(in.uv0.x), fract(in.uv0.y), 0.25, 1.0);
    }
    if (mode == 5) {
        return vec4<f32>(weight_heatmap(in.bone_heat), 1.0);
    }

    // ---- Authentic NSMBU Deluxe / Reluxe Wii_UBER Player Shading ----
    // View-space normal for AGL sphere-map lightmaps (lm_01p & lm_02p) via cView:
    let view_rot = mat3x3<f32>(cam.view_mat[0].xyz, cam.view_mat[1].xyz, cam.view_mat[2].xyz);
    let nv_raw = view_rot * normalize(in.world_normal);
    let Nv = select(vec3<f32>(0.0, 0.0, 1.0), normalize(nv_raw), length(nv_raw) > 1e-5);

    // lm_01p (from Reluxe env_pack.szs -> p_default.baglenv + lm_Siro_Kougen.bagllmap):
    //   DL_p_01: Direction = [-0.25, -0.5, -1.0], Half-Lambert (pow = 1.0),
    //   DiffuseColor = [1.0, 1.0, 1.0], BacksideColor = [0.375, 0.25, 0.25]
    let L1 = normalize(vec3<f32>(0.25, 0.50, 1.00));
    let hl1 = clamp(dot(Nv, L1) * 0.5 + 0.5, 0.0, 1.0);
    let lm_01p = mix(vec3<f32>(0.375, 0.25, 0.25), vec3<f32>(1.0, 1.0, 1.0), hl1);

    // lm_02p (from Reluxe env_pack.szs -> lm_Siro_Kougen.bagllmap):
    //   DL_p_02: Direction = [-0.5, -0.5, -1.0], pow = 8.0, effect = 0.25, DiffuseColor = [0.25, 0.25, 0.25]
    //   RimLight (DL_p_02): rim_width = 0.75, rim_pow = 1.5, rim_effect = 0.25
    //   DL_p_03: Direction = [0.125, 0.625, -0.5], pow = 6.0, DiffuseColor = [0.125, 0.125, 0.0]
    let L2 = normalize(vec3<f32>(0.50, 0.50, 1.00));
    let L3 = normalize(vec3<f32>(-0.125, -0.625, 0.50));
    let spec_l2 = pow(max(dot(Nv, L2), 0.0), 8.0) * 0.25;
    let bounce_l3 = pow(max(dot(Nv, L3), 0.0), 6.0) * vec3<f32>(0.125, 0.125, 0.0);

    let rim_edge = clamp((1.0 - max(Nv.z, 0.0)) / 0.75, 0.0, 1.0);
    let rim_dir = clamp(dot(Nv, L2) * 0.5 + 0.5, 0.0, 1.0);
    let rim = pow(rim_edge, 1.5) * 0.25 * rim_dir;

    let spec_intensity = clamp(mat.render_params.z, 0.0, 2.0);
    let lm_02p = (vec3<f32>(spec_l2 + rim) + bounce_l3) * spec_intensity;

    // Wii_UBER TEV combine (in unorm display space, matching UseSRGB = false!)
    let albedo = tex_col.rgb * mat.mat_color0.rgb * mat.tev_color0.rgb * in.color.rgb;
    let shaded = clamp(albedo * lm_01p * mat.amb_color0.rgb + lm_02p, vec3<f32>(0.0), vec3<f32>(1.0));

    let final_rgb = mix(shaded, mat.selection_color.rgb, mat.selection_color.a);
    let final_a = select(1.0, alpha, render_mode == 2);
    return vec4<f32>(final_rgb, final_a);
}

// ---- Floor grid ----
// An endless grid on the ground, drawn as one full-screen triangle. Ported from ssbh_wgpu's
// floor_grid.wgsl, after http://asliceofrendering.com/scene%20helper/2020/01/05/InfiniteGrid/

struct GridOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) near_point: vec3<f32>,
    @location(1) far_point: vec3<f32>,
};

struct GridFragment {
    @builtin(frag_depth) depth: f32,
    @location(0) color: vec4<f32>,
};

fn unproject(x: f32, y: f32, z: f32) -> vec3<f32> {
    let p = cam.view_proj_inv * vec4<f32>(x, y, z, 1.0);
    return p.xyz / p.w;
}

@vertex
fn vs_grid(@builtin(vertex_index) index: u32) -> GridOut {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    var out: GridOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.near_point = unproject(x, y, 0.0);
    out.far_point = unproject(x, y, 1.0);
    return out;
}

const FINE_LINE: f32 = 0.16;
const MAJOR_LINE: f32 = 0.34;

// Coverage of grid lines spaced `cell` apart, about one pixel wide.
fn grid_lines(xz: vec2<f32>, cell: f32, world_deriv: vec2<f32>) -> f32 {
    let lines = abs(fract(xz / cell - 0.5) - 0.5) * cell / world_deriv;
    return 1.0 - min(min(lines.x, lines.y), 1.0);
}

@fragment
fn fs_grid(in: GridOut) -> GridFragment {
    let t = -in.near_point.y / (in.far_point.y - in.near_point.y);
    let position = in.near_point + t * (in.far_point - in.near_point);
    let clip = cam.view_proj * vec4<f32>(position, 1.0);
    let raw_deriv = fwidth(position.xz);
    let world_deriv = max(raw_deriv, vec2<f32>(1e-6));

    var out: GridFragment;
    out.color = vec4<f32>(0.0);
    out.depth = clamp(clip.z / clip.w, 0.0, 1.0);
    if (t <= 0.0 || t >= 1.0) {
        return out;
    }

    // Fade with distance relative to the camera's height, so the grid reaches farther when looking
    // down and fades sooner at grazing angles.
    let height = max(abs(cam.camera_pos.y), 20.0);
    let depth_fade = 1.0 - smoothstep(height * 8.0, height * 40.0, length(position - cam.camera_pos.xyz));

    // Power-of-ten cells picked from the world size of a pixel, so lines stay 16 pixels apart or more.
    let lod = log(length(world_deriv) * 16.0) / log(10.0);
    let cell = pow(10.0, floor(lod));
    let fade = fract(lod);
    let level0 = grid_lines(position.xz, cell, world_deriv) * FINE_LINE * (1.0 - fade);
    let level1 = grid_lines(position.xz, cell * 10.0, world_deriv) * mix(MAJOR_LINE, FINE_LINE, fade);
    let level2 = grid_lines(position.xz, cell * 100.0, world_deriv) * MAJOR_LINE;
    var color = vec3<f32>(1.0);
    var alpha = max(max(level0, level1), level2) * depth_fade * (1.0 - t);

    let axis_width = world_deriv * 1.5;
    let on_x = 1.0 - min(abs(position.z) / axis_width.y, 1.0);
    let on_z = 1.0 - min(abs(position.x) / axis_width.x, 1.0);
    if (on_x > 0.0) {
        color = vec3<f32>(0.91, 0.30, 0.30);
        alpha = max(alpha, on_x * 0.9 * depth_fade);
    }
    if (on_z > 0.0) {
        color = vec3<f32>(0.27, 0.51, 1.0);
        alpha = max(alpha, on_z * 0.9 * depth_fade);
    }
    out.color = vec4<f32>(color * alpha, alpha);
    return out;
}

// ---- Skeleton overlay ----
// Each instance is a round-ended stick from `a` to `b` with a constant width in pixels. A joint is
// a stick of no length, shaded as a ball.

struct StickIn {
    @location(0) a: vec3<f32>,
    @location(1) radius: f32,
    @location(2) b: vec3<f32>,
    @location(3) outline: f32,
    @location(4) color: vec3<f32>,
};

struct StickOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) size: vec3<f32>, // length, radius, outline
    @location(2) @interpolate(flat) color: vec3<f32>,
};

@vertex
fn vs_stick(@builtin(vertex_index) index: u32, stick: StickIn) -> StickOut {
    var out: StickOut;
    var a = cam.view_proj * vec4<f32>(stick.a, 1.0);
    var b = cam.view_proj * vec4<f32>(stick.b, 1.0);
    // Cut the part behind the camera off.
    let near = 0.01;
    if (a.w < near && b.w < near) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    if (a.w < near) {
        a = mix(a, b, (near - a.w) / (b.w - a.w));
    } else if (b.w < near) {
        b = mix(b, a, (near - b.w) / (a.w - b.w));
    }
    let half_size = cam.debug_params.zw * 0.5;
    let pa = a.xy / a.w * half_size;
    let pb = b.xy / b.w * half_size;
    let len = length(pb - pa);
    let along = select(vec2<f32>(1.0, 0.0), (pb - pa) / max(len, 1e-6), len > 1e-3);
    let side = vec2<f32>(-along.y, along.x);
    let reach = stick.radius + stick.outline + 1.0;
    out.local = vec2<f32>(
        select(-reach, len + reach, (index & 1u) == 1u),
        select(-reach, reach, (index & 2u) == 2u),
    );
    let pixel = pa + along * out.local.x + side * out.local.y;
    out.clip_pos = vec4<f32>(pixel / half_size, 0.0, 1.0);
    out.size = vec3<f32>(len, stick.radius, stick.outline);
    out.color = stick.color;
    return out;
}

@fragment
fn fs_stick(in: StickOut) -> @location(0) vec4<f32> {
    let radius = in.size.y;
    let d = length(vec2<f32>(in.local.x - clamp(in.local.x, 0.0, in.size.x), in.local.y));
    let fill = clamp(radius + 0.5 - d, 0.0, 1.0);
    let alpha = clamp(radius + in.size.z + 0.5 - d, 0.0, 1.0);
    let ball = mix(0.6, 1.0, sqrt(max(1.0 - d * d / (radius * radius), 0.0)));
    let color = in.color * select(1.0, ball, in.size.x < 0.5);
    return vec4<f32>(mix(vec3<f32>(0.06, 0.06, 0.08), color, fill), alpha * mix(0.75, 1.0, fill));
}
