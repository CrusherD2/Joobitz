//! Renders a model to a PNG without opening a window.
use joobitz_formats::NsmbuPackage;
use joobitz_render::{OrbitCamera, RenderOptions, ShadingMode, ViewportRenderer};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

fn block_on<F: Future>(mut fut: F) -> F::Output {
    fn clone(_: *const ()) -> RawWaker {
        RawWaker::new(std::ptr::null(), &VTABLE)
    }
    fn noop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
    let mut cx = Context::from_waker(&waker);
    let mut fut = unsafe { Pin::new_unchecked(&mut fut) };
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, index, out, rest @ ..] = args.as_slice() else {
        eprintln!(
            "usage: render_preview <model.szs> <model index> <out.png> [yaw=0.35] [pitch=0.18] [zoom=1] \
             [skeleton=1] [axes=1] [weights=bone name] [fov=40] [anim=file.szs:name:frame]"
        );
        return;
    };
    let option = |name: &str| rest.iter().find_map(|a| a.strip_prefix(name)?.strip_prefix('='));
    let number = |name: &str, default: f32| option(name).map_or(default, |v| v.parse().expect("a number"));
    let index: usize = index.parse().expect("a model index");
    let pkg = NsmbuPackage::open_file(std::path::Path::new(model)).expect("open model");
    let anim = option("anim").map(|spec| {
        let mut parts = spec.rsplitn(3, ':');
        let frame: f32 = parts.next().unwrap().parse().expect("a frame");
        let name = parts.next().expect("an animation name").to_string();
        let file = NsmbuPackage::open_file(std::path::Path::new(parts.next().expect("a file"))).expect("open animation");
        let anim = file.bfres.skeletal_anims.into_iter().find(|a| a.name == name).expect("no such animation");
        (anim, frame)
    });

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&Default::default())).expect("a graphics adapter");
    let (device, queue) = block_on(adapter.request_device(&Default::default())).expect("a device");
    let (device, queue) = (&device, &queue);

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (w, h) = (960u32, 640u32);
    let mut renderer = ViewportRenderer::new(device, queue, format);
    renderer.ensure_target(device, w, h, format);
    renderer.upload_textures(device, queue, &pkg.bfres);
    let (min, max) = renderer.upload_model_with_head(device, &pkg.bfres, index, true);
    let mut camera = OrbitCamera::default();
    camera.fov_y_rad = number("fov", joobitz_render::DEFAULT_FOV).to_radians();
    camera.frame_bounds(min, max);
    camera.yaw = number("yaw", 0.35);
    camera.pitch = number("pitch", 0.18);
    camera.distance /= number("zoom", 1.0);

    let bones = &pkg.bfres.models[index].skeleton.bones;
    let bone = option("weights").map(|name| bones.iter().position(|b| b.name == name).expect("no such bone"));
    let opts = RenderOptions {
        shading: if bone.is_some() { ShadingMode::BoneWeights } else { ShadingMode::WiiUber },
        show_grid: true,
        show_skeleton: option("skeleton").is_some(),
        show_bone_axes: option("axes").is_some(),
        pixels_per_point: 1.0,
        show_wireframe: false,
        attach_head: true,
        selected_model: index,
        selected_shape: None,
        selected_in: index,
        selected_bone: bone,
        active_skeletal_anim: anim.as_ref().map(|a| &a.0),
        looks: &[],
        hidden_shapes: &Default::default(),
        active_material_anim: None,
        active_bone_vis_anim: None,
        anim_frame: anim.as_ref().map_or(0.0, |a| a.1),
    };
    renderer.render(device, queue, &camera, Some(&pkg.bfres), &opts);

    // Copy texture to staging buffer
    let padded_row = ((w * 4 + 255) / 256) * 256;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded_row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    let tex = renderer.color_texture().expect("color texture");
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(enc.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().unwrap().unwrap();

    let data = slice.get_mapped_range().unwrap();
    let mut img = image::RgbaImage::new(w, h);
    for y in 0..h {
        let row = &data[(y * padded_row) as usize..(y * padded_row + w * 4) as usize];
        for x in 0..w {
            let i = (x * 4) as usize;
            img.put_pixel(x, y, image::Rgba([row[i], row[i + 1], row[i + 2], 255]));
        }
    }
    drop(data);
    staging.unmap();
    img.save(out).expect("save png");
}
