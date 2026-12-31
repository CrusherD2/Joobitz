// NSMBU Deluxe Wii_UBER WGSL shader — matched to Reluxe's in-game lighting
// (p_default.baglenv + lm_Siro_Kougen.bagllmap: lm_01p & lm_02p sphere-map lighting,
// unorm color pipeline matching RedPro2NXRender UseSRGB = false).

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_mat: mat4x4<f32>,
    camera_pos: vec4<f32>,
    // x = shading_mode (0=Wii_UBER, 1=Albedo, 2=Normals, 3=VertColor, 4=UV, 5=Weights),
    // y = highlight_bone_index (-1 if none), z = unused, w = unused
    debug_params: vec4<f32>,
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
    let hi = i32(cam.debug_params.y);

    if (sc == 0) {
        // Rigidly attached to shape.bone_index (world matrix passed in shape_world_mat)
        skin_mat = mat.shape_world_mat;
        if (hi >= 0 && i32(mat.extra_params.x) == hi) {
            heat = 1.0;
        }
    } else if (sc == 1) {
        // Single-bone palette entry (world * inv_bind for smooth, world for rigid)
        let bi = min(v.bone_indices.x, 255u);
        skin_mat = bones.matrices[bi];
        if (hi >= 0 && i32(bi) == hi) {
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
            if (hi >= 0) {
                if (i32(i0) == hi) { heat += nw.x; }
                if (i32(i1) == hi) { heat += nw.y; }
                if (i32(i2) == hi) { heat += nw.z; }
                if (i32(i3) == hi) { heat += nw.w; }
            }
        }
    }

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

// ---- Simple 3D Line Shader (Grid + Skeleton Bones) ----

struct LineVertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(v: LineVertexIn) -> LineVertexOut {
    var out: LineVertexOut;
    out.clip_pos = cam.view_proj * vec4<f32>(v.pos, 1.0);
    out.color = v.color;
    return out;
}

@fragment
fn fs_line(in: LineVertexOut) -> @location(0) vec4<f32> {
    return in.color;
}
