//! Host acceleration structures (`psvi_vk::accel`): a non-opaque triangle BLAS in a TLAS
//! instance, traced by a ray-query compute shader. Runs on lavapipe
//! (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`) or, with `PSVI_ALLOW_REAL_GPU=1`, on
//! the real GPU; skips without either, without glslc, or on a device without ray queries.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::*;
use psvi_vk::accel::{self, IDENTITY};
use psvi_vk::{
    Batch, Buffer, BufferDesc, CommandPool, ComputePipeline, Context, ContextConfig, DeviceOptions,
    DevicePolicy, Layout, MemoryClass, vk,
};

/// As `common::gpu_context_with` with ray queries requested; validation when the layer is
/// installed (without it the test still runs, and says so).
fn rq_context(test: &str) -> Option<Context> {
    let real = real_gpu();
    let icd = std::env::var("VK_DRIVER_FILES").unwrap_or_default();
    if !real && !icd.contains("lvp_icd") {
        eprintln!("SKIP {test}: set VK_DRIVER_FILES={LAVAPIPE_ICD} (lavapipe) or PSVI_ALLOW_REAL_GPU=1 (real GPU)");
        return None;
    }
    let options = DeviceOptions { ray_query: true, ..DeviceOptions::default() };
    let config = |validation: bool| ContextConfig {
        app_name: format!("psvi-vk-test-{test}"),
        policy: if real { DevicePolicy::RealGpuIfAllowed } else { DevicePolicy::CpuOnly },
        validation,
        print_validation: validation,
        sync_validation: validation,
    };
    let ctx = match Context::with_options(&config(true), &options) {
        Ok(c) => c,
        Err(e) if format!("{e}").contains("not available") => {
            eprintln!("{test}: validation layer not installed, running without it ({e})");
            Context::with_options(&config(false), &options).expect("test context")
        }
        Err(e) => panic!("test context: {e}"),
    };
    if !real {
        assert!(ctx.caps().is_cpu, "selected device must be a CPU device");
    }
    if !ctx.caps().enabled.ray_query || ctx.acceleration_structure().is_none() {
        eprintln!("SKIP {test}: {} offers no acceleration structures / ray queries", ctx.caps().device_name);
        return None;
    }
    eprintln!("{test}: device {} ({})", ctx.caps().device_name, ctx.caps().device_type);
    Some(ctx)
}

#[test]
fn ray_query_hits_a_non_opaque_triangle_through_a_tlas() {
    let Some(ctx) = rq_context("accel") else { return };
    let Some(cs) = spirv(shader!("rq_hit.comp"), "accel") else { return };
    let mut pool = CommandPool::new(&ctx, "accel").unwrap();
    let blas = accel::build_triangle_blas(&ctx, &mut pool, "tri", &[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]], false)
        .unwrap();
    // moved to z = -1 (row-major 3x4: the translation is the fourth column)
    let mut moved = IDENTITY;
    moved.matrix[11] = -1.0;
    let inst = accel::instance(&blas, moved, 7, 0xff, 0, vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE);
    let tlas = accel::build_tlas(&ctx, &mut pool, "top", &[inst]).unwrap();
    assert_ne!(tlas.address(), 0);

    let out = Buffer::new(
        &ctx,
        &BufferDesc {
            name: "rq.out",
            size: 32,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            class: MemoryClass::Readback,
        },
    )
    .unwrap();
    let layout = Arc::new(Layout::new(&ctx, "rq.layout", 16, vk::ShaderStageFlags::COMPUTE).unwrap());
    let pipe = ComputePipeline::new(&ctx, layout.clone(), "rq_hit", cs).unwrap();
    let mut push = Vec::new();
    push.extend_from_slice(&tlas.address().to_le_bytes());
    push.extend_from_slice(&out.device_address().unwrap().to_le_bytes());
    let mut r = pool.begin_primary().unwrap();
    r.bind_compute(&pipe);
    r.push_constants(&layout, 0, &push).unwrap();
    r.dispatch(1, 1, 1).unwrap();
    let list = r.finish().unwrap();
    let v = ctx.queue().submit(Batch::new().with(list)).unwrap();
    ctx.queue().wait(v, Some(Duration::from_secs(30))).unwrap();

    let bytes = out.read(0, 32).unwrap();
    let word = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
    let codes: Vec<u32> = (0..4).map(word).collect();
    let ts: Vec<f32> = (4..8).map(|i| f32::from_bits(word(i))).collect();
    // hit: 1 + custom index 7 * 16 + primitive 0 * 256; t = 5 - (-1) = 6
    assert_eq!(codes, vec![113, 113, 113, 0], "hit codes (t: {ts:?})");
    for t in &ts[..3] {
        assert!((t - 6.0).abs() < 1e-4, "t {ts:?}");
    }
    assert_eq!(ts[3], -1.0);
    if ctx.validation().error_count() > 0 {
        panic!("validation errors: {:#?}", ctx.validation().messages());
    }
}
