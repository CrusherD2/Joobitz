use joobitz_formats::NsmbuPackage;
use joobitz_render::{OrbitCamera, RenderOptions, ShadingMode, ViewportRenderer};
use std::future::Future;
use std::path::PathBuf;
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

fn render_model_to_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    szs_path: &PathBuf,
    model_idx: usize,
    out_png: &PathBuf,
) {
    let pkg = NsmbuPackage::open_file(szs_path).expect("open szs");
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let w = 640u32;
    let h = 480u32;

    let mut renderer = ViewportRenderer::new(device, queue, format);
    renderer.ensure_target(device, w, h, format);
    renderer.upload_textures(device, queue, &pkg.bfres);
    let (bmin, bmax) = renderer.upload_model_with_head(device, &pkg.bfres, model_idx, true);

    let mut cam = OrbitCamera::default();
    cam.frame_bounds(bmin, bmax);
    // 3/4 front-right view so we see face, limbs, and lighting clearly
    cam.yaw = 0.35;
    cam.pitch = 0.18;

    let opts = RenderOptions {
        shading: ShadingMode::WiiUber,
        show_grid: true,
        show_skeleton: false,
        show_wireframe: false,
        attach_head: true,
        selected_model: model_idx,
        selected_shape: None,
        selected_bone: None,
        active_skeletal_anim: None,
        active_material_anim: None,
        active_bone_vis_anim: None,
        anim_frame: 0.0,
    };
    renderer.render(device, queue, &cam, Some(&pkg.bfres), &opts);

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
    img.save(out_png).expect("save png");
}

#[test]
fn render_wario_and_mario_previews() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("Eriiz modpack shit")
        .join("Slotted Models (MOD)");
    let wario = root.join("WarioMdl.Nin_NX_NVN.szs");
    let mario = root.join("MarioSlotMdl.Nin_NX_NVN.szs");
    if !wario.exists() || !mario.exists() {
        return;
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = match block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) {
        Ok(a) => a,
        Err(_) => return,
    };
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();

    let out_dir = PathBuf::from(
        r"C:\Users\Cesar\.t3\userdata\providers\antigravity\ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32\antigravity-acp\brain\0c45eb7c-0991-4f85-b991-9fcdcb8e43fd\scratch",
    );
    let _ = std::fs::create_dir_all(&out_dir);
    render_model_to_png(&device, &queue, &wario, 0, &out_dir.join("preview_wario_body.png"));
    render_model_to_png(&device, &queue, &wario, 1, &out_dir.join("preview_wario_head.png"));
    render_model_to_png(&device, &queue, &mario, 0, &out_dir.join("preview_mario_body.png"));
}
