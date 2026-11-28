//! CPU-side cost of the wrapper on lavapipe (NOT GPU numbers):
//! `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo run --release -p psvi-vk --example vk_bench`
//! - per-submit overhead of `SubmitQueue::submit` (one empty primary);
//! - secondary-buffer recording cost per draw in a synthetic 10k-draw frame on 1/4/8 threads.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use psvi_vk::{
    Batch, CommandPool, Context, ContextConfig, DevicePolicy, GraphicsDesc, GraphicsPipeline,
    Layout, LoadOp, MirrorBuffer, OffscreenTarget, RenderingInheritance, vk,
};

const SPV_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tri.vert.spv"));
const SPV_FS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flat.frag.spv"));
const FMT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const EXTENT: vk::Extent2D = vk::Extent2D {
    width: 64,
    height: 64,
};

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    if !std::env::var("VK_DRIVER_FILES")
        .unwrap_or_default()
        .contains("lvp_icd")
    {
        eprintln!(
            "refusing to run: set VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json (lavapipe only)"
        );
        std::process::exit(2);
    }
    if SPV_VS.is_empty() {
        eprintln!("shaders not compiled (glslc missing)");
        std::process::exit(2);
    }
    let ctx = Context::new(&ContextConfig {
        policy: DevicePolicy::CpuOnly,
        validation: false,
        ..ContextConfig::default()
    })
    .expect("lavapipe context");
    assert!(ctx.caps().is_cpu);
    println!(
        "device: {} ({}), validation off",
        ctx.caps().device_name,
        ctx.caps().device_type
    );

    // --- per-submit overhead ---
    let mut pool = CommandPool::new(&ctx, "bench.submit").unwrap();
    let n = 5000;
    let mut rec_ns = Vec::with_capacity(n);
    let mut sub_ns = Vec::with_capacity(n);
    let mut last = 0;
    for _ in 0..n {
        let t0 = Instant::now();
        let list = pool.begin_primary().unwrap().finish().unwrap();
        let t1 = Instant::now();
        last = ctx.queue().submit(Batch::new().with(list)).unwrap();
        let t2 = Instant::now();
        rec_ns.push((t1 - t0).as_nanos() as f64);
        sub_ns.push((t2 - t1).as_nanos() as f64);
    }
    ctx.queue()
        .wait(last, Some(Duration::from_secs(60)))
        .unwrap();
    println!(
        "submit (1 empty primary): median {:.2} us, mean {:.2} us; begin+finish empty primary: median {:.2} us  [{n} submits, pool {:?}]",
        median(&mut sub_ns.clone()) / 1e3,
        sub_ns.iter().sum::<f64>() / n as f64 / 1e3,
        median(&mut rec_ns) / 1e3,
        pool.stats()
    );

    // --- 10k-draw frame, secondary recording ---
    let layout =
        Arc::new(Layout::new(&ctx, "bench.layout", 16, vk::ShaderStageFlags::VERTEX).unwrap());
    let pipe = GraphicsPipeline::new(
        &ctx,
        layout,
        &GraphicsDesc {
            name: "bench.tri",
            vertex_spirv: SPV_VS,
            fragment_spirv: SPV_FS,
            color_formats: &[FMT],
        },
    )
    .unwrap();
    let mut mirror = MirrorBuffer::new(&ctx, "bench.verts", 0, 4096).unwrap();
    let tri: Vec<u8> = [-0.1f32, -0.1, 0.1, -0.1, 0.0, 0.1]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    mirror.write(0, &tri).unwrap();
    let addr = mirror.device_base();
    let target = OffscreenTarget::new(&ctx, "bench.rt", FMT, EXTENT).unwrap();
    let inh = RenderingInheritance::color(FMT);
    const DRAWS: usize = 10_000;

    for &per_secondary in &[100usize, 500] {
        for &threads in &[1usize, 4, 8] {
            let secondaries = DRAWS / per_secondary;
            let mut pools: Vec<Mutex<CommandPool>> = (0..threads)
                .map(|t| Mutex::new(CommandPool::new(&ctx, &format!("bench.w{t}")).unwrap()))
                .collect();
            let mut walls = Vec::new();
            let mut cpu_per_draw = Vec::new();
            for frame in 0..12 {
                let next = AtomicUsize::new(0);
                let out: Mutex<Vec<(usize, psvi_vk::CommandList)>> =
                    Mutex::new(Vec::with_capacity(secondaries));
                let busy = Mutex::new(Duration::ZERO);
                let barrier = Barrier::new(threads + 1);
                let start = std::thread::scope(|s| {
                    for pool in &pools {
                        let (next, out, busy, barrier, pipe, inh) =
                            (&next, &out, &busy, &barrier, &pipe, &inh);
                        s.spawn(move || {
                            let mut pool = pool.lock().unwrap();
                            let mut push = [0u8; 16];
                            push[..8].copy_from_slice(&addr.to_le_bytes());
                            let mut mine = Vec::new();
                            barrier.wait();
                            let t0 = Instant::now();
                            loop {
                                let i = next.fetch_add(1, Ordering::Relaxed);
                                if i >= secondaries {
                                    break;
                                }
                                let mut r = pool.begin_secondary(inh).unwrap();
                                r.set_viewport_scissor(EXTENT);
                                r.bind_graphics(pipe);
                                for d in 0..per_secondary {
                                    push[8..12].copy_from_slice(
                                        &((i * per_secondary + d) as u32 | 0xff00_0000)
                                            .to_le_bytes(),
                                    );
                                    r.push_constants(pipe.layout(), 0, &push).unwrap();
                                    r.draw(3, 1, 0, 0).unwrap();
                                }
                                mine.push((i, r.finish().unwrap()));
                            }
                            let dt = t0.elapsed();
                            *busy.lock().unwrap() += dt;
                            out.lock().unwrap().extend(mine);
                        });
                    }
                    barrier.wait();
                    Instant::now()
                });
                let wall = start.elapsed();
                let mut lists = out.into_inner().unwrap();
                lists.sort_by_key(|x| x.0);
                // Execute the frame so buffers are retired and recycled.
                let mut r = pool.begin_primary().unwrap();
                r.transition_images(&[target.to_attachment_from_undefined()]);
                r.begin_rendering(&[target.attachment(LoadOp::Clear([0.0; 4]))], EXTENT, true);
                r.execute(lists.into_iter().map(|x| x.1).collect()).unwrap();
                r.end_rendering();
                let v = ctx
                    .queue()
                    .submit(Batch::new().with(r.finish().unwrap()))
                    .unwrap();
                ctx.queue().wait(v, Some(Duration::from_secs(120))).unwrap();
                if frame >= 2 {
                    walls.push(wall.as_nanos() as f64 / DRAWS as f64);
                    cpu_per_draw.push(busy.into_inner().unwrap().as_nanos() as f64 / DRAWS as f64);
                }
            }
            let allocated: u64 = pools
                .iter_mut()
                .map(|p| p.get_mut().unwrap().stats().allocated)
                .sum();
            println!(
                "10k draws, {per_secondary} draws/secondary, {threads} thread(s): wall {:.0} ns/draw (frame {:.2} ms), thread CPU {:.0} ns/draw; buffers allocated {allocated}",
                median(&mut walls.clone()),
                median(&mut walls) * DRAWS as f64 / 1e6,
                median(&mut cpu_per_draw),
            );
        }
    }
}
