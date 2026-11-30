//! Where do host-memory images count? Creates optimal-tiling images with
//! `Image::new_host_memory` (or device-local with `--device`), clears each one on the GPU, and
//! prints `VK_EXT_memory_budget` per heap before, after creation and after the clears.
//!
//! `PSVI_ALLOW_REAL_GPU=1 cargo run --release -p psvi-vk --example host_image_budget -- [MiB] [--device]`

use std::time::Duration;

use psvi_vk::{
    Batch, CommandPool, Context, ContextConfig, DevicePolicy, Image, ImageBarrier, ImageDesc,
    MemoryDependency, vk,
};

fn heaps(ctx: &Context, label: &str) {
    let b = ctx.memory_budget();
    println!("{label}:");
    for (i, h) in b.heaps.iter().enumerate() {
        println!(
            "  heap {i} device_local={} size={} MiB budget={} MiB usage={} MiB",
            h.device_local,
            h.size >> 20,
            h.budget >> 20,
            h.usage >> 20
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mib: u64 = args.iter().find_map(|a| a.parse().ok()).unwrap_or(1024);
    let device = args.iter().any(|a| a == "--device");
    if std::env::var("PSVI_ALLOW_REAL_GPU").as_deref() != Ok("1") {
        eprintln!("set PSVI_ALLOW_REAL_GPU=1");
        std::process::exit(2);
    }
    let ctx = Context::new(&ContextConfig {
        policy: DevicePolicy::RealGpuIfAllowed,
        ..ContextConfig::default()
    })
    .expect("context");
    println!("device: {}", ctx.caps().device_name);
    heaps(&ctx, "start");
    // 2048x2048 RGBA8 = 16 MiB each.
    let n = (mib / 16).max(1);
    let mut images = Vec::new();
    for i in 0..n {
        let d = ImageDesc::new_2d(
            "budget-probe",
            vk::Format::R8G8B8A8_UNORM,
            2048,
            2048,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        );
        let im = if device { Image::new(&ctx, &d) } else { Image::new_host_memory(&ctx, &d) };
        match im {
            Ok(im) => images.push(im),
            Err(e) => {
                println!("image {i}: {e}");
                break;
            }
        }
    }
    println!("{} images ({} MiB), {}", images.len(), images.len() * 16, if device { "device-local" } else { "host memory" });
    heaps(&ctx, "after create");
    let mut pool = CommandPool::new(&ctx, "budget-probe").expect("pool");
    let dep = MemoryDependency {
        src_stage: vk::PipelineStageFlags2::NONE,
        src_access: vk::AccessFlags2::NONE,
        dst_stage: vk::PipelineStageFlags2::CLEAR,
        dst_access: vk::AccessFlags2::TRANSFER_WRITE,
    };
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let mut last = 0;
    for chunk in images.chunks(16) {
        let mut rec = pool.begin_primary().expect("begin");
        let bars: Vec<_> = chunk
            .iter()
            .map(|im| ImageBarrier::new(im, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, dep))
            .collect();
        rec.barrier(&[], &[], &bars).expect("barrier");
        for im in chunk {
            rec.clear_color_image(
                im,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ClearColorValue { float32: [0.5; 4] },
                &[range],
            )
            .expect("clear");
        }
        let mut b = Batch::new();
        b.push(rec.finish().expect("finish"));
        last = ctx.queue().submit(b).expect("submit");
    }
    ctx.queue().wait(last, Some(Duration::from_secs(60))).expect("wait");
    heaps(&ctx, "after clears");
    std::thread::sleep(Duration::from_secs(2));
    heaps(&ctx, "2 s later");
}
