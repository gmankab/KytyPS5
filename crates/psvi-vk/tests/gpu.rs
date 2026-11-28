//! GPU tests on lavapipe with validation. Run with
//! `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p psvi-vk`.
//! Without that variable every test here skips (and no Vulkan instance is created).

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::*;
use psvi_sync::{GuestSyncSink, LabelTable, LabelTableConfig, LabelWrite, ReorderBuffer};
use psvi_vk::indirect::{self, DrawIndirect, IndirectLimits, IndirectViolation};
use psvi_vk::{
    Batch, Breadcrumbs, Buffer, BufferDesc, CommandPool, ComputePipeline, Context, GraphicsDesc,
    GraphicsPipeline, Layout, LoadOp, MemoryClass, MemoryDependency, MirrorBuffer, OffscreenTarget,
    RenderingInheritance, TimestampPool, VkError, compare, vk,
};

const W: u32 = 64;
const H: u32 = 64;
const FMT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const EXTENT: vk::Extent2D = vk::Extent2D {
    width: W,
    height: H,
};
const WAIT: Option<Duration> = Some(Duration::from_secs(30));
/// Orders transfer writes after earlier transfer writes (write-after-write on the same buffer).
const COPY_AFTER_COPY: MemoryDependency = MemoryDependency {
    src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    src_access: vk::AccessFlags2::TRANSFER_WRITE,
    dst_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
};

fn tri_pipeline(ctx: &Context) -> Option<GraphicsPipeline> {
    let vs = spirv(shader!("tri.vert"), "tri")?;
    let fs = spirv(shader!("flat.frag"), "tri")?;
    let layout =
        Arc::new(Layout::new(ctx, "tri.layout", 16, vk::ShaderStageFlags::VERTEX).unwrap());
    Some(
        GraphicsPipeline::new(
            ctx,
            layout,
            &GraphicsDesc {
                name: "tri",
                vertex_spirv: vs,
                fragment_spirv: fs,
                color_formats: &[FMT],
            },
        )
        .unwrap(),
    )
}

fn push_tri(addr: u64, color: u32) -> [u8; 16] {
    let mut p = [0u8; 16];
    p[..8].copy_from_slice(&addr.to_le_bytes());
    p[8..12].copy_from_slice(&color.to_le_bytes());
    p
}

fn assert_images_equal(got: &[u8], want: &[u8], what: &str) {
    let r = compare::compare_rgba8(got, want, W, H).unwrap();
    if !r.identical {
        let dir = std::env::temp_dir();
        let _ = std::fs::write(
            dir.join(format!("psvi-{what}-got.ppm")),
            compare::encode_ppm(got, W, H),
        );
        let _ = std::fs::write(
            dir.join(format!("psvi-{what}-want.ppm")),
            compare::encode_ppm(want, W, H),
        );
    }
    assert!(r.identical, "{what}: {r:?}");
}

#[test]
fn device_creation_and_capability_report() {
    let Some(ctx) = gpu_context("caps") else {
        return;
    };
    let caps = ctx.caps();
    assert!(caps.is_cpu);
    assert!(psvi_vk::caps::missing_required(&caps.enabled).is_empty());
    let report = caps.report();
    for f in &report {
        if f.required {
            assert!(f.enabled, "required feature {} not enabled", f.name);
        }
    }
    let json = serde_json::to_string_pretty(caps).unwrap();
    eprintln!("{json}");
    for f in report {
        eprintln!(
            "{:<36} req={:<5} avail={:<5} on={:<5} {}",
            f.name, f.required, f.available, f.enabled, f.reason
        );
    }
    assert!(caps.limits.max_push_constants_size >= 128);
    assert_clean(&ctx);
}

#[test]
fn secondaries_on_four_threads_in_sequence_order() {
    let Some(ctx) = gpu_context("reorder") else {
        return;
    };
    let Some(pipe) = tri_pipeline(&ctx) else {
        return;
    };
    const N: usize = 24;
    let tris = gen_tris(N, W as i32, H as i32, 0x5eed);
    let colors: Vec<[u8; 4]> = (0..N)
        .map(|i| {
            [
                (i * 37 % 256) as u8,
                (i * 91 % 256) as u8,
                (255 - i * 10) as u8,
                255,
            ]
        })
        .collect();
    let mut mirror = MirrorBuffer::new(&ctx, "verts", 0x1_0000_0000, 4096).unwrap();
    for (i, t) in tris.iter().enumerate() {
        mirror
            .write(0x1_0000_0000 + 24 * i as u64, &tri_ndc_bytes(t, W, H))
            .unwrap();
    }
    let target = OffscreenTarget::new(&ctx, "rt", FMT, EXTENT).unwrap();
    let rb: ReorderBuffer<psvi_vk::CommandList> = ReorderBuffer::new(0, 8);
    let next = AtomicUsize::new(0);
    let inh = RenderingInheritance::color(FMT);
    std::thread::scope(|s| {
        for w in 0..4 {
            let (ctx, rb, next, inh, pipe, mirror, colors) =
                (&ctx, &rb, &next, &inh, &pipe, &mirror, &colors);
            s.spawn(move || {
                let mut pool = CommandPool::new(ctx, &format!("worker{w}")).unwrap();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= N {
                        break;
                    }
                    let mut r = pool.begin_secondary(inh).unwrap();
                    r.set_viewport_scissor(EXTENT);
                    r.bind_graphics(pipe);
                    let addr = mirror
                        .device_address_of(0x1_0000_0000 + 24 * i as u64, 24)
                        .unwrap();
                    r.push_constants(pipe.layout(), 0, &push_tri(addr, pack_color(colors[i])))
                        .unwrap();
                    r.draw(3, 1, 0, 0);
                    let list = r.finish().unwrap();
                    if rb.insert(i as u64, list).is_err() {
                        panic!("insert {i}");
                    }
                }
                // The pool is dropped here, before the GPU ran its buffers: destruction is
                // deferred on the timeline (release token).
            });
        }
        // Submit thread: take strictly in sequence order.
        let mut lists = Vec::new();
        for _ in 0..N {
            lists.push(rb.take().unwrap());
        }
        let mut pool = CommandPool::new(&ctx, "submit").unwrap();
        let mut r = pool.begin_primary().unwrap();
        r.begin_label("frame", [1.0, 0.0, 0.0, 1.0]);
        r.transition_images(&[target.to_attachment_from_undefined()]);
        r.begin_rendering(
            &[target.attachment(LoadOp::Clear([0.0, 0.0, 0.0, 1.0]))],
            EXTENT,
            true,
        );
        r.execute(lists).unwrap();
        r.end_rendering();
        r.end_label();
        let list = r.finish().unwrap();
        let v = ctx.queue().submit(Batch::new().with(list)).unwrap();
        ctx.queue().wait(v, WAIT).unwrap();
        let got = target
            .readback(&ctx, &mut pool, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .unwrap();
        let want = golden(
            W,
            H,
            [0, 0, 0, 255],
            &tris
                .iter()
                .copied()
                .zip(colors.iter().copied())
                .collect::<Vec<_>>(),
        );
        assert_images_equal(&got, &want, "reorder");
        // Different order would give a different image (the test is order-sensitive).
        let shuffled: Vec<_> = tris
            .iter()
            .copied()
            .zip(colors.iter().copied())
            .rev()
            .collect();
        assert!(
            !compare::compare_rgba8(&got, &golden(W, H, [0, 0, 0, 255], &shuffled), W, H)
                .unwrap()
                .identical
        );
    });
    assert_clean(&ctx);
}

#[test]
fn compute_writes_indirect_args_consumed_by_draw() {
    let Some(ctx) = gpu_context("indirect") else {
        return;
    };
    let Some(pipe) = tri_pipeline(&ctx) else {
        return;
    };
    let Some(cs) = spirv(shader!("gen_args.comp"), "indirect") else {
        return;
    };
    let clayout =
        Arc::new(Layout::new(&ctx, "gen.layout", 24, vk::ShaderStageFlags::COMPUTE).unwrap());
    let generator = ComputePipeline::new(&ctx, clayout, "gen_args", cs).unwrap();
    let tris = gen_tris(3, W as i32, H as i32, 77);
    let base = 0x2000_0000u64;
    let mut mirror = MirrorBuffer::new(&ctx, "verts", base, 1024).unwrap();
    for (i, t) in tris.iter().enumerate() {
        mirror
            .write(base + 24 * i as u64, &tri_ndc_bytes(t, W, H))
            .unwrap();
    }
    let args = Buffer::new(
        &ctx,
        &BufferDesc {
            name: "args",
            size: 256,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC,
            class: MemoryClass::GpuOnly,
        },
    )
    .unwrap();
    let check = Buffer::new(
        &ctx,
        &BufferDesc {
            name: "args.check",
            size: 256,
            usage: vk::BufferUsageFlags::TRANSFER_DST,
            class: MemoryClass::Readback,
        },
    )
    .unwrap();
    let target = OffscreenTarget::new(&ctx, "rt", FMT, EXTENT).unwrap();
    let vertex_capacity = 9u64;
    let limits = IndirectLimits {
        vertex_capacity: Some(vertex_capacity),
        ..IndirectLimits::from_caps(ctx.caps())
    };
    let color = [200u8, 100, 50, 255];

    // The CPU guard on the request that parameterises the GPU-written records.
    let request = |vertex_count: u32, draws: u32| -> Result<(), IndirectViolation> {
        for i in 0..draws {
            indirect::validate_draw(
                &DrawIndirect {
                    vertex_count,
                    instance_count: 1,
                    first_vertex: i * vertex_count,
                    first_instance: 0,
                },
                &limits,
            )?;
        }
        Ok(())
    };

    // Guarded variant: an out-of-range record is rejected before anything is recorded.
    let before = ctx.queue().timeline().last_submitted();
    let bad = request(1_000_000, 3);
    assert!(
        matches!(
            bad,
            Err(IndirectViolation::CountTooLarge { .. })
                | Err(IndirectViolation::RangeOutOfBounds { .. })
        ),
        "{bad:?}"
    );
    assert!(matches!(
        request(4, 3),
        Err(IndirectViolation::RangeOutOfBounds { .. })
    ));
    assert_eq!(
        ctx.queue().timeline().last_submitted(),
        before,
        "nothing submitted for a rejected request"
    );
    // The indirect call itself is guarded too.
    let mut pool = CommandPool::new(&ctx, "main").unwrap();
    {
        let mut r = pool.begin_primary().unwrap();
        assert!(matches!(
            r.draw_indirect(&args, 256, 1, 16),
            Err(VkError::Indirect(IndirectViolation::BufferRange { .. }))
        ));
        assert!(matches!(
            r.draw_indirect(&args, 0, 3, 8),
            Err(VkError::Indirect(IndirectViolation::BadStride { .. }))
        ));
        assert!(r.dispatch(u32::MAX, 1, 1).is_err());
        // Dropped unfinished: the buffer goes back to the pool.
    }

    // Good variant.
    request(3, 3).unwrap();
    let mut pc = [0u8; 24];
    pc[..8].copy_from_slice(&args.device_address().unwrap().to_le_bytes());
    pc[8..12].copy_from_slice(&3u32.to_le_bytes());
    pc[12..16].copy_from_slice(&(vertex_capacity as u32).to_le_bytes());
    pc[16..20].copy_from_slice(&3u32.to_le_bytes());
    let mut r = pool.begin_primary().unwrap();
    r.bind_compute(&generator);
    r.push_constants(generator.layout(), 0, &pc).unwrap();
    r.dispatch(3, 1, 1).unwrap();
    r.memory_barrier(MemoryDependency {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
        dst_stage: vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COPY,
        dst_access: vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::TRANSFER_READ,
    });
    r.copy_buffer(&args, 0, &check, 0, 48).unwrap();
    r.transition_images(&[target.to_attachment_from_undefined()]);
    r.begin_rendering(
        &[target.attachment(LoadOp::Clear([0.0, 0.0, 0.0, 1.0]))],
        EXTENT,
        false,
    );
    r.set_viewport_scissor(EXTENT);
    r.bind_graphics(&pipe);
    r.push_constants(
        pipe.layout(),
        0,
        &push_tri(mirror.device_base(), pack_color(color)),
    )
    .unwrap();
    r.draw_indirect(&args, 0, 3, 16).unwrap();
    r.end_rendering();
    r.memory_barrier(MemoryDependency {
        src_stage: vk::PipelineStageFlags2::COPY,
        src_access: vk::AccessFlags2::TRANSFER_WRITE,
        dst_stage: vk::PipelineStageFlags2::HOST,
        dst_access: vk::AccessFlags2::HOST_READ,
    });
    let v = ctx
        .queue()
        .submit(Batch::new().with(r.finish().unwrap()))
        .unwrap();
    ctx.queue().wait(v, WAIT).unwrap();
    // Diagnostic readback of the GPU-written records: they pass the same guard.
    let recs =
        indirect::validate_draw_buffer(&check.read(0, 48).unwrap(), 0, 3, 16, &limits).unwrap();
    assert_eq!(
        recs[2],
        DrawIndirect {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0
        }
    );
    let got = target
        .readback(&ctx, &mut pool, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .unwrap();
    let want = golden(
        W,
        H,
        [0, 0, 0, 255],
        &tris.iter().map(|t| (*t, color)).collect::<Vec<_>>(),
    );
    assert_images_equal(&got, &want, "indirect");
    assert_clean(&ctx);
}

struct RecordingSink(Arc<Mutex<Vec<(u64, u64)>>>);
impl GuestSyncSink for RecordingSink {
    fn write_label(&mut self, a: u64, v: u64) {
        self.0.lock().unwrap().push((a, v));
    }
}

#[test]
fn timeline_driven_label_writes_wake_parked_waiters() {
    let Some(ctx) = gpu_context("labels") else {
        return;
    };
    const LABEL: u64 = 0x1000;
    let table = Arc::new(LabelTable::new(LabelTableConfig::default()));
    let writes = Arc::new(Mutex::new(Vec::new()));
    let work = Buffer::new(
        &ctx,
        &BufferDesc {
            name: "work",
            size: 1 << 16,
            usage: vk::BufferUsageFlags::TRANSFER_DST,
            class: MemoryClass::GpuOnly,
        },
    )
    .unwrap();
    std::thread::scope(|s| {
        let timeline = Arc::clone(ctx.queue().timeline());
        let (t2, w2) = (Arc::clone(&table), Arc::clone(&writes));
        let completer = s.spawn(move || t2.run_completion(&*timeline, &mut RecordingSink(w2)));
        let waiters: Vec<_> = [1u64, 10, 50, 99, 100]
            .into_iter()
            .map(|target| {
                let t = Arc::clone(&table);
                s.spawn(move || (target, t.wait_label(LABEL, target)))
            })
            .collect();
        let mut pool = CommandPool::new(&ctx, "labels").unwrap();
        for i in 1..=100u64 {
            let mut r = pool.begin_primary().unwrap();
            r.memory_barrier(COPY_AFTER_COPY);
            r.fill_buffer(&work, 0, 1 << 16, i as u32).unwrap();
            let list = r.finish().unwrap();
            ctx.queue()
                .submit_with_labels(
                    Batch::new().with(list),
                    &[LabelWrite {
                        address: LABEL,
                        value: i,
                    }],
                    &table,
                )
                .unwrap();
        }
        for w in waiters {
            let (target, got) = w.join().unwrap();
            let got = got.unwrap();
            assert!(psvi_sync::label_reached(got, target), "{got} < {target}");
        }
        table.shutdown();
        completer.join().unwrap().unwrap();
        let pool_stats = pool.stats();
        eprintln!("pool: {pool_stats:?}");
    });
    let w = writes.lock().unwrap();
    assert!(
        w.windows(2).all(|p| p[0].1 < p[1].1),
        "label writes must be strictly increasing"
    );
    assert_eq!(w.last(), Some(&(LABEL, 100)));
    let st = table.stats();
    eprintln!("labels: {st:?}");
    assert_eq!(st.scheduled, 100);
    assert_eq!(st.written + st.coalesced, 100);
    assert_clean(&ctx);
}

#[test]
fn timestamps_and_breadcrumbs() {
    let Some(ctx) = gpu_context("timestamps") else {
        return;
    };
    let ts = TimestampPool::new(&ctx, "ts", 4).unwrap();
    let crumbs = Breadcrumbs::new(&ctx, "crumbs").unwrap();
    let id = crumbs.register("fill-work");
    let work = Buffer::new(
        &ctx,
        &BufferDesc {
            name: "work",
            size: 8 << 20,
            usage: vk::BufferUsageFlags::TRANSFER_DST,
            class: MemoryClass::GpuOnly,
        },
    )
    .unwrap();
    let mut pool = CommandPool::new(&ctx, "ts").unwrap();
    for round in 0..2u32 {
        ts.reset(0, 2).unwrap();
        let mut r = pool.begin_primary().unwrap();
        r.write_timestamp(&ts, 0, vk::PipelineStageFlags2::TOP_OF_PIPE)
            .unwrap();
        let seq = crumbs.begin(&mut r, id).unwrap();
        for k in 0..4 {
            r.memory_barrier(COPY_AFTER_COPY);
            r.fill_buffer(&work, 0, 8 << 20, k + round).unwrap();
        }
        crumbs.end(&mut r, id, seq).unwrap();
        r.write_timestamp(&ts, 1, vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
            .unwrap();
        assert!(
            r.write_timestamp(&ts, 4, vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .is_err()
        );
        let v = ctx
            .queue()
            .submit(Batch::new().with(r.finish().unwrap()))
            .unwrap();
        ctx.queue().wait(v, WAIT).unwrap();
        let region = ts
            .region(0)
            .unwrap()
            .expect("timestamps available after completion");
        eprintln!(
            "round {round}: GPU time {:.3} ms (lavapipe CPU emulation)",
            region.nanoseconds / 1e6
        );
        assert!(region.end_ticks >= region.begin_ticks);
        assert!(region.nanoseconds > 0.0 && region.nanoseconds < 10e9);
        let state = crumbs.read().unwrap();
        assert_eq!(state.last_begun, (seq, id));
        assert_eq!(state.last_ended, (seq, id));
        assert_eq!(state.ended_name.as_deref(), Some("fill-work"));
    }
    assert!(
        ts.results(3, 1).unwrap()[0].is_none(),
        "unwritten slot is unavailable"
    );
    assert_clean(&ctx);
}

#[test]
fn mirror_buffer_round_trip() {
    let Some(ctx) = gpu_context("mirror") else {
        return;
    };
    let base = 0x9_0000_0000u64;
    let mut m = MirrorBuffer::new(&ctx, "mirror", base, 1 << 20).unwrap();
    let pattern: Vec<u8> = (0..4096u32).map(|i| (i * 7 + 3) as u8).collect();
    m.write(base + 0x1000, &pattern).unwrap();
    assert_eq!(m.read(base + 0x1000, 4096).unwrap(), pattern);
    // Bounds.
    assert!(m.write(base - 1, &[0]).is_err());
    assert!(m.write(base + (1 << 20) - 2, &[0; 4]).is_err());
    assert!(m.write(u64::MAX, &[0; 4]).is_err());
    assert!(m.device_address_of(base + (1 << 20), 1).is_err());
    assert_eq!(
        m.device_address_of(base + 0x1000, 16).unwrap(),
        m.device_base() + 0x1000
    );
    // GPU copies guest 0x1000 -> 0x8000 inside the mirror; the CPU sees the result.
    let mut pool = CommandPool::new(&ctx, "mirror").unwrap();
    let mut r = pool.begin_primary().unwrap();
    let src = m.buffer_offset_of(base + 0x1000, 4096).unwrap();
    let dst = m.buffer_offset_of(base + 0x8000, 4096).unwrap();
    r.copy_buffer(m.buffer(), src, m.buffer(), dst, 4096)
        .unwrap();
    assert!(
        r.copy_buffer(m.buffer(), src, m.buffer(), (1 << 20) - 100, 4096)
            .is_err()
    );
    r.memory_barrier(MemoryDependency {
        src_stage: vk::PipelineStageFlags2::COPY,
        src_access: vk::AccessFlags2::TRANSFER_WRITE,
        dst_stage: vk::PipelineStageFlags2::HOST,
        dst_access: vk::AccessFlags2::HOST_READ,
    });
    let v = ctx
        .queue()
        .submit(Batch::new().with(r.finish().unwrap()))
        .unwrap();
    ctx.queue().wait(v, WAIT).unwrap();
    assert_eq!(m.read(base + 0x8000, 4096).unwrap(), pattern);
    assert_eq!(m.bytes_written(), 4096);
    assert_clean(&ctx);
}

#[test]
fn command_buffers_are_recycled_only_after_completion() {
    let Some(ctx) = gpu_context("recycle") else {
        return;
    };
    let mut pool = CommandPool::new(&ctx, "recycle").unwrap();
    let mut last = 0;
    for _ in 0..200 {
        let r = pool.begin_primary().unwrap();
        last = ctx
            .queue()
            .submit(Batch::new().with(r.finish().unwrap()))
            .unwrap();
    }
    ctx.queue().wait(last, WAIT).unwrap();
    let st = pool.stats();
    eprintln!("{st:?}");
    // Buffers were reused: far fewer allocated than recorded.
    assert!(st.allocated < 200, "{st:?}");
    // Secondary submitted directly is refused.
    let r = pool
        .begin_secondary(&RenderingInheritance::color(FMT))
        .unwrap();
    let l = r.finish().unwrap();
    assert!(matches!(
        ctx.queue().submit(Batch::new().with(l)),
        Err(VkError::Misuse(_))
    ));
    assert_clean(&ctx);
}

#[test]
fn validation_errors_are_detected() {
    let Some(ctx) = gpu_context("validation") else {
        return;
    };
    let mut pool = CommandPool::new(&ctx, "invalid").unwrap();
    {
        let mut r = pool.begin_primary().unwrap();
        // A draw outside any rendering instance, no pipeline bound: invalid usage.
        r.draw(3, 1, 0, 0);
    }
    assert!(
        ctx.validation().error_count() > 0,
        "the validation layer must be active and reporting"
    );
}
