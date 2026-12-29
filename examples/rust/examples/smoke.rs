use pahoe::{
    image_usage, Device, Filter, Grid, HandleType, ImageDesc, ImageFormat, Pod, ResourceDesc,
    Result, SamplerDesc,
};
use std::mem::{size_of, size_of_val};
use std::os::fd::AsRawFd;

const SCALE_SOURCE: &str = r#"
[[vk::binding(0, 0)]] StructuredBuffer<float> x_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;
struct Params { uint n; float scale; };
[[vk::push_constant]] ConstantBuffer<Params> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void scale_kernel(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    out_buf[i] = x_buf[i] * pc.scale;
}
"#;

const IMAGE_KERNEL_SOURCE: &str = r#"
[[vk::binding(0, 0)]] Texture2D<float4> src_tex;
[[vk::binding(1, 0)]] SamplerState src_sampler;
[[vk::binding(2, 0)]] RWTexture2D<float4> dst_tex;
[shader("compute")] [numthreads(8, 8, 1)]
void image_scale(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    float2 uv = (float2(tid.xy) + 0.5) / 8.0;
    dst_tex[tid.xy] = src_tex.SampleLevel(src_sampler, uv, 0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct ScaleParams {
    n: u32,
    scale: f32,
}

unsafe impl Pod for ScaleParams {}

fn run() -> Result<()> {
    println!("pahoe Rust SDK {}", pahoe::ffi::PAHOE_VERSION_STRING);
    if Device::count() < 1 {
        eprintln!("No Vulkan compute device available");
        std::process::exit(2);
    }

    let dev = Device::new(0)?;
    let ver = dev.api_version();
    println!(
        "device: {} (Vulkan {}.{}.{})",
        dev.name(),
        (ver >> 22) & 0x7F,
        (ver >> 12) & 0x3FF,
        ver & 0xFFF
    );

    // 1. SSBO compute kernel with push constants
    let input = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let scale = 2.5f32;
    let in_buf = dev.upload(&input)?;
    let out_buf = dev.create_buffer(size_of_val(&input) as u64)?;
    let kern = dev.compile_kernel(
        "rs_smoke",
        SCALE_SOURCE,
        "scale_kernel",
        2,
        size_of::<ScaleParams>() as u32,
    )?;
    let pc = ScaleParams {
        n: input.len() as u32,
        scale,
    };
    kern.dispatch_push(
        &[(&in_buf).into(), (&out_buf).into()],
        &pc,
        Grid::linear(input.len() as u64, 64),
    )?;
    dev.flush()?;
    let output = out_buf.to_vec::<f32>()?;
    for (i, (got, x)) in output.iter().zip(input.iter()).enumerate() {
        let expected = x * scale;
        assert!(
            (got - expected).abs() <= 1e-5,
            "mismatch at {i}: got {got}, expected {expected}"
        );
    }

    // 2. M0 external image export/import roundtrip (OwnedFd closes automatically)
    let img_desc = ImageDesc {
        width: 8,
        height: 8,
        format: ImageFormat::Rgba8Unorm,
        usage: image_usage::DEFAULT,
        ..Default::default()
    };
    assert_ne!(dev.query_image_support(&img_desc)?.supported, 0);
    let mut img = dev.create_image(&img_desc)?;
    let pixels: Vec<u8> = (0..(8 * 8 * 4))
        .map(|i| ((i * 37 + 11) & 0xFF) as u8)
        .collect();
    let img_in = dev.upload(&pixels)?;
    img.copy_from(&img_in, 0, 0)?;
    let exported = img.export_external(HandleType::Auto)?;
    let imported = dev.import_image(&exported)?;
    let mut img_out = dev.create_buffer(pixels.len() as u64)?;
    imported.copy_to(&mut img_out, 0, 0)?;
    assert_eq!(img_out.to_vec::<u8>()?, pixels);

    // 3. M1 image/sampler kernel (Texture2D + SamplerState -> RWTexture2D)
    let (w, h) = (8u32, 8u32);
    let src_pixels: Vec<u8> = (0..(w * h * 4))
        .map(|i| ((i * 53 + 7) & 0xFF) as u8)
        .collect();
    let mut src_img = dev.create_image(&ImageDesc {
        width: w,
        height: h,
        format: ImageFormat::Rgba8Unorm,
        usage: image_usage::TRANSFER_SRC | image_usage::TRANSFER_DST | image_usage::SAMPLED,
        ..Default::default()
    })?;
    let dst_img = dev.create_image(&ImageDesc {
        width: w,
        height: h,
        format: ImageFormat::Rgba32Sfloat,
        usage: image_usage::TRANSFER_SRC | image_usage::TRANSFER_DST | image_usage::STORAGE,
        ..Default::default()
    })?;
    let sampler = dev.create_sampler(&SamplerDesc {
        mag_filter: Filter::Nearest,
        min_filter: Filter::Nearest,
        ..Default::default()
    })?;
    let k_in = dev.upload(&src_pixels)?;
    let mut k_out = dev.create_buffer((w * h * 4 * 4) as u64)?;
    src_img.copy_from(&k_in, 0, 0)?;
    let img_kern = dev.compile_kernel_ex(
        "rs_smoke_img",
        IMAGE_KERNEL_SOURCE,
        "image_scale",
        &[
            ResourceDesc::sampled_image(0),
            ResourceDesc::sampler(1),
            ResourceDesc::storage_image(2),
        ],
        0,
    )?;
    img_kern.dispatch(
        &[(&src_img).into(), (&sampler).into(), (&dst_img).into()],
        None,
        Grid::new(1, 1, 1),
    )?;
    dev.flush()?;
    dst_img.copy_to(&mut k_out, 0, 0)?;
    let sampled = k_out.to_vec::<f32>()?;
    for (i, (got, &px)) in sampled.iter().zip(src_pixels.iter()).enumerate() {
        let expected = (px as f32) / 255.0;
        assert!(
            (got - expected).abs() <= 2e-5,
            "image kernel mismatch at {i}: got {got}, expected {expected}"
        );
    }
    println!("pahoe_rs_image_kernel OK");

    // 4. Capability-gated external buffer + SYNC_FD semaphore roundtrip
    let caps = dev.external_memory_caps()?;
    if caps.default_handle_type >= 0 {
        let htype = match caps.default_handle_type {
            pahoe::ffi::PAHOE_EXT_HANDLE_DMA_BUF => HandleType::DmaBuf,
            pahoe::ffi::PAHOE_EXT_HANDLE_OPAQUE_FD => HandleType::OpaqueFd,
            _ => HandleType::Auto,
        };
        let vals = [1.0f32, 2.0, 3.0, 4.0];
        let mut ext = dev.create_external_buffer(size_of_val(&vals) as u64, htype)?;
        ext.upload(&vals)?;
        let handle = ext.export_external(htype, false)?;
        let imp = dev.import_external_buffer(handle.fd.as_raw_fd(), handle.size, handle.handle_type)?;
        assert_eq!(imp.to_vec::<f32>()?, vals);
    }
    if caps.semaphore_sync_fd_export != 0 && caps.semaphore_sync_fd_import != 0 {
        let (mut sig, _) = dev.create_external_semaphore(false, 0, HandleType::SyncFd)?;
        dev.flush_sync(None, 0, Some(&sig), 0, false)?;
        let sync_fd = sig.export_sync_fd()?;
        let waiter = dev.import_external_semaphore(
            false,
            HandleType::SyncFd,
            sync_fd.as_ref().map(AsRawFd::as_raw_fd),
        )?;
        dev.flush_sync(Some(&waiter), 0, None, 0, true)?;
    }

    println!("pahoe_rs_smoke OK ({} float32 elements)", input.len());
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("FAIL: {err}");
        std::process::exit(1);
    }
}
