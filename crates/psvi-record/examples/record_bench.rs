//! CPU cost of the RECORD stage per draw and dispatch, on a synthetic frame shaped like the
//! measured one (psvi-plan's `FrameProfile::bench`: ~97 passes, ~5.4k draws, ~4.4k dispatches),
//! recorded on 1/4/6 threads into real command buffers of the chosen device (record only, not
//! submitted), plus a raw-`ash` baseline of the bare per-draw calls and a heap-allocation count.
//!
//! Run (release, no validation):
//!   PSVI_ALLOW_REAL_GPU=1 PSVI_RECORD_NO_VALIDATION=1 cargo run --release -p psvi-record --example record_bench
#![allow(unsafe_code)]

#[path = "../tests/common/mod.rs"]
mod common;

use std::alloc::{GlobalAlloc, Layout as ALayout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use ash::vk;
use common::*;
use psvi_plan::model::{OpKind, Range, Usage};
use psvi_plan::synth::{FrameProfile, synth_frame};
use psvi_plan::{Config, Plan, Planner};
use psvi_record::input::*;
use psvi_record::resources::{BufferEntry, ImageEntry, ResourceTable, SubView, ViewEntry};
use psvi_record::{FrameIn, RecordConfig, RecordStage};
use psvi_vk::{Buffer, BufferDesc, Image, ImageDesc, ImageView, MemoryClass, ViewDesc};

/// Counts heap allocations (measurement only).
struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
// SAFETY: forwards to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: ALayout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: ALayout) {
        // SAFETY: forwarded.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: ALayout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded.
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static GLOBAL: Counting = Counting;

const BIG: u64 = 64 << 20;

fn main() {
    let Some(ctx) = context("psvi-record-bench") else {
        return;
    };
    let dev = pipeline_device(&ctx, HEAP);
    let m = Modules::new(&dev);
    // Pipelines: 4 colour counts x depth, plus compute.
    let mut pipes = Vec::new();
    for colors in 1..=4u8 {
        for depth in [false, true] {
            pipes.push(Arc::new(
                build(&dev, &m, Pipe::Bench { colors, depth }, true).unwrap(),
            ));
        }
    }
    pipes.push(Arc::new(build(&dev, &m, Pipe::BenchCompute, true).unwrap()));
    let src = FixedSource(pipes);

    // Frame: synthetic plan input (bench profile), planned in steady state.
    let profile = FrameProfile::bench();
    let mut planner = Planner::new(Config::default());
    let mut plan = Plan::default();
    let first = synth_frame(&profile, 1, 0, true);
    planner.plan(&first, &mut plan).unwrap();
    let pin = synth_frame(&profile, 1, 1, false);
    planner.plan(&pin, &mut plan).unwrap();
    eprintln!(
        "plan: {} ops, {} draws, {} dispatches, {} passes, {} nodes, {} batches, {} barrier cmds",
        pin.ops.len(),
        plan.stats.draws,
        plan.stats.dispatches,
        plan.stats.passes,
        plan.nodes.len(),
        plan.batches.len(),
        plan.stats.barrier_cmds
    );

    // Resources: a few real objects behind every synthetic id.
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST;
    let big = Buffer::new(
        &ctx,
        &BufferDesc {
            name: "big",
            size: BIG,
            usage,
            class: MemoryClass::GpuOnly,
        },
    )
    .unwrap();
    let mut res = ResourceTable::new();
    let mut imgs = Vec::new();
    let mut views = Vec::new();
    let mut image = |res: &mut ResourceTable,
                     id: u32,
                     fmt: vk::Format,
                     usage: vk::ImageUsageFlags,
                     asp: u8,
                     mips: u32| {
        let im = Arc::new(
            Image::new(
                &ctx,
                &ImageDesc::new_2d("img", fmt, 64, 64, usage).mips(mips),
            )
            .unwrap(),
        );
        let mut subs = Vec::new();
        for mip in 0..mips {
            let r = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(asp)),
                base_mip_level: mip,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let v = ImageView::new(
                &ctx,
                &im,
                &ViewDesc {
                    range: Some(r),
                    ..Default::default()
                },
            )
            .unwrap();
            subs.push(SubView {
                mip: mip as u8,
                layer_base: 0,
                layer_count: 1,
                view: v.raw(),
            });
            views.push(v);
        }
        res.set_image(
            id,
            ImageEntry {
                raw: im.raw(),
                format: fmt,
                extent: vk::Extent3D {
                    width: 64,
                    height: 64,
                    depth: 1,
                },
                mips: mips as u8,
                layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                aspects: asp,
                views: subs,
            },
        );
        imgs.push(im);
    };
    let cu = vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::TRANSFER_SRC;
    for id in 0..100 {
        image(&mut res, id, vk::Format::R8G8B8A8_UNORM, cu, 1, 6);
    }
    for id in 100..116 {
        image(
            &mut res,
            id,
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST,
            2,
            1,
        );
    }
    image(
        &mut res,
        999,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        1,
        1,
    );
    let tex = res.image(999).unwrap().clone();
    for id in 1000..4000 {
        res.set_image(id, tex.clone());
    }
    let be = BufferEntry {
        raw: big.raw(),
        size: BIG,
        host_readable: false,
        guarded: false,
    };
    for id in 10_000..32_000 {
        res.set_buffer(id, be);
    }
    for id in 100_000..110_000 {
        res.set_buffer(id, be);
    }
    for id in 200_000..202_000 {
        res.set_buffer(id, be);
    }
    res.set_view(
        0,
        ViewEntry {
            raw: tex.views[0].view,
            image: 999,
        },
    );
    let sampler = psvi_vk::Sampler::new(&ctx, "s", &psvi_vk::SamplerDesc::default()).unwrap();
    res.set_sampler(0, sampler.raw());
    // Heap set.
    let d = ctx.raw_device();
    let layout = dev.image_heap_layout(HEAP).unwrap();
    let sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::SAMPLED_IMAGE,
        descriptor_count: HEAP,
    }];
    // SAFETY: valid device; locals alive; destroyed at the end after the device is idle.
    let heap_pool = unsafe {
        d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                .max_sets(1)
                .pool_sizes(&sizes),
            None,
        )
        .unwrap()
    };
    // SAFETY: as above.
    let set = unsafe {
        d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(heap_pool)
                .set_layouts(&[layout]),
        )
        .unwrap()[0]
    };
    res.image_heap = Some(set);

    let rin = record_input(&pin);
    let gpu_ops = plan.stats.draws + plan.stats.dispatches;
    let thread_set: Vec<usize> = std::env::var("BENCH_THREADS")
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|_| vec![1, 4, 6]);
    let frames: usize = std::env::var("BENCH_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30)
        .max(12);
    for threads in thread_set {
        let mut stage = RecordStage::new(
            &ctx,
            RecordConfig {
                threads,
                split_draws: 256,
                breadcrumbs: false,
                timing: false,
                submit: false,
            },
        )
        .unwrap();
        let mut walls = Vec::new();
        let mut works = Vec::new();
        let mut allocs = Vec::new();
        let mut last = None;
        for _ in 0..frames {
            let a0 = ALLOCS.load(Ordering::Relaxed);
            let rep = stage
                .run(
                    &FrameIn {
                        plan_input: &pin,
                        plan: &plan,
                        input: &rin,
                        resources: &res,
                        source: &src,
                        host: None,
                        labels: None,
                    },
                    None,
                )
                .unwrap();
            allocs.push(ALLOCS.load(Ordering::Relaxed) - a0);
            walls.push(rep.wall_ns);
            works.push(rep.worker_ns);
            last = Some(rep);
        }
        let rep = last.unwrap();
        let med = |v: &mut Vec<u64>| {
            let t = &mut v[10..];
            t.sort_unstable();
            t[t.len() / 2]
        };
        let wall = med(&mut walls);
        let work = med(&mut works);
        let al = med(&mut allocs);
        println!(
            "threads {threads}: wall {:.2} ms/frame ({:.0} ns/op wall), worker CPU {:.2} ms ({:.0} ns/op), {} jobs, {} split passes, allocs/frame {al} ({:.3}/op), rejected {}, pushes {} (+{} deduped), state groups {} (+{} deduped), vk calls {}",
            wall as f64 / 1e6,
            wall as f64 / f64::from(gpu_ops),
            work as f64 / 1e6,
            work as f64 / f64::from(gpu_ops),
            rep.jobs,
            rep.split_passes,
            al as f64 / f64::from(gpu_ops),
            rep.ops.rejected_total(),
            rep.ops.descriptor_pushes,
            rep.ops.descriptor_pushes_deduped,
            rep.ops.state_groups,
            rep.ops.state_deduped,
            rep.ops.vk_calls
        );
    }
    raw_baseline(&ctx, &src, &res, &rin, &pin);
    ctx.queue()
        .wait(ctx.queue().timeline().last_submitted(), None)
        .unwrap();
    // SAFETY: device idle; nothing uses the pool.
    unsafe { d.destroy_descriptor_pool(heap_pool, None) };
    drop(views);
}

/// The record input for a synthetic plan input: per draw 9 descriptors (8 buffers + sampler)
/// at per-draw offsets (the translated shaders' constants move every draw), per-draw push data,
/// a few shared state blocks, 76% indirect draws, direct/indirect dispatches.
fn record_input(pin: &psvi_plan::PlanInput) -> RecordInput {
    let mut r = RecordInput::default();
    for k in 0..9u64 {
        r.pipelines.push(k);
    }
    r.viewports.push(Viewport {
        x: 0.0,
        y: 0.0,
        width: 64.0,
        height: 64.0,
        min_depth: 0.0,
        max_depth: 1.0,
    });
    r.scissors.push(Rect {
        x: 0,
        y: 0,
        width: 64,
        height: 64,
    });
    for s in 0..8u32 {
        r.states.push(DrawState {
            viewports: Span { start: 0, len: 1 },
            depth_test: s & 1 != 0,
            depth_write: s & 2 != 0,
            cull_mode: (s & 4 != 0) as u8 * 2,
            depth_compare: 3,
            ..Default::default()
        });
    }
    let mut n = 0u64;
    let desc_span = |r: &mut RecordInput, n: u64, fs: bool| {
        let start = r.descs.len() as u32;
        let base = (n * 4096) % (BIG - 65536);
        for k in 0..4u16 {
            r.descs.push(Desc {
                binding: 0,
                element: k,
                kind: DescKind::Buffer {
                    res: 100_000,
                    offset: base + u64::from(k) * 256,
                    range: 256,
                },
            });
        }
        if fs {
            for k in 0..4u16 {
                r.descs.push(Desc {
                    binding: 58,
                    element: k,
                    kind: DescKind::Buffer {
                        res: 100_000,
                        offset: base + 1024 + u64::from(k) * 256,
                        range: 256,
                    },
                });
            }
            r.descs.push(Desc {
                binding: 109,
                element: 0,
                kind: DescKind::Sampler { sampler: 0 },
            });
        }
        Span {
            start,
            len: r.descs.len() as u32 - start,
        }
    };
    for op in &pin.ops {
        let acc = pin.op_accesses(op);
        let indirect = acc
            .iter()
            .find(|a| a.usage == Usage::Indirect)
            .map(|a| a.res);
        let rec = match op.kind {
            OpKind::Draw { target, .. } => {
                let t = &pin.targets[target as usize];
                let colors = t.color.iter().filter(|c| c.is_some()).count().clamp(1, 4) as u64;
                let pipeline = ((colors - 1) * 2 + u64::from(t.depth.is_some())) as u32;
                n += 1;
                let descs = desc_span(&mut r, n, true);
                let push = Span {
                    start: r.push.len() as u32,
                    len: 8,
                };
                r.push.extend_from_slice(&[n as u32, 1, 2, 3, 4, 5, 6, 7]);
                let args = match indirect {
                    Some(res) => DrawArgs::Indirect {
                        res,
                        offset: (n % 1024) * 16,
                        count: 1,
                        stride: 16,
                        indexed: false,
                    },
                    None => DrawArgs::Direct {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                };
                RecOp::Draw(Draw {
                    pipeline,
                    state: ((n / 7) % 8) as u32,
                    descs,
                    push,
                    push_offset: 0,
                    vertex: Span::EMPTY,
                    index: None,
                    args,
                    program: 0,
                })
            }
            OpKind::Dispatch { .. } => {
                n += 1;
                let descs = desc_span(&mut r, n, false);
                let push = Span {
                    start: r.push.len() as u32,
                    len: 4,
                };
                r.push.extend_from_slice(&[n as u32, 1, 2, 3]);
                let args = match indirect {
                    Some(res) => DispatchArgs::Indirect {
                        res,
                        offset: (n % 1024) * 16,
                    },
                    None => DispatchArgs::Direct { x: 4, y: 1, z: 1 },
                };
                RecOp::Dispatch(Dispatch {
                    pipeline: 8,
                    descs,
                    push,
                    push_offset: 0,
                    args,
                    program: 0,
                })
            }
            OpKind::Copy => {
                let s = acc.iter().find(|a| a.usage == Usage::TransferSrc);
                let d = acc.iter().find(|a| a.usage == Usage::TransferDst);
                match (s, d) {
                    (Some(s), Some(d))
                        if matches!(s.range, Range::Buffer { .. })
                            && matches!(d.range, Range::Buffer { .. }) =>
                    {
                        RecOp::Copy(Copy {
                            src: s.res,
                            dst: d.res,
                            region: CopyRegion::Buffer {
                                src_offset: 0,
                                dst_offset: 65536,
                                size: 4096,
                            },
                        })
                    }
                    _ => RecOp::None,
                }
            }
            OpKind::Clear { .. } => match acc.first() {
                Some(a) => match a.range {
                    Range::Image(ir) => RecOp::Clear(Clear {
                        res: a.res,
                        value: if ir.aspects & 1 != 0 {
                            ClearValue::ColorF32([0.0; 4])
                        } else {
                            ClearValue::DepthStencil {
                                depth: 1.0,
                                stencil: 0,
                            }
                        },
                        aspects: ir.aspects,
                        mip_base: ir.mip_base,
                        mip_count: ir.mip_count,
                        layer_base: ir.layer_base,
                        layer_count: ir.layer_count,
                        offset: 0,
                        size: 0,
                    }),
                    _ => RecOp::None,
                },
                None => RecOp::None,
            },
            OpKind::Sync(
                psvi_plan::model::SyncKind::Label { value, .. }
                | psvi_plan::model::SyncKind::Drain { value },
            ) => RecOp::Label {
                address: 0x1000,
                value,
            },
            _ => RecOp::None,
        };
        r.ops.push(rec);
    }
    r
}

/// The bare calls a draw needs, straight through `ash` on one thread, into one command buffer
/// inside one rendering instance: bind (once), push 9 descriptors, push constants, indirect
/// draw. No checks, no deduplication, no lookups: the floor the stage is compared with.
fn raw_baseline(
    ctx: &psvi_vk::Context,
    src: &FixedSource,
    res: &ResourceTable,
    rin: &RecordInput,
    pin: &psvi_plan::PlanInput,
) {
    use psvi_record::pipelines::AsBound;
    let p = src.0[2].bound(); // 2 colours, no depth
    let d = ctx.raw_device();
    let pd = ctx.push_descriptor().unwrap();
    let mut pool = psvi_vk::CommandPool::new(ctx, "raw").unwrap();
    let inh = psvi_vk::RenderingInheritance {
        color_formats: vec![vk::Format::R8G8B8A8_UNORM; 2],
        depth_format: vk::Format::UNDEFINED,
        stencil_format: vk::Format::UNDEFINED,
        samples: vk::SampleCountFlags::TYPE_1,
    };
    let draws: Vec<&Draw> = rin
        .ops
        .iter()
        .filter_map(|o| {
            if let RecOp::Draw(d) = o {
                Some(d)
            } else {
                None
            }
        })
        .collect();
    let big = res.buffer(100_000).unwrap().raw;
    let mut best = u64::MAX;
    for _ in 0..20 {
        let rec = pool.begin_secondary(&inh).unwrap();
        let cb = rec.raw();
        let t = Instant::now();
        // SAFETY: cb is recording on this thread; every handle is alive; ranges valid (same
        // input the stage validated).
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p.raw);
            for dr in &draws {
                let descs = dr.descs.get(&rin.descs).unwrap();
                let mut bi = [vk::DescriptorBufferInfo::default(); 9];
                let mut ii = [vk::DescriptorImageInfo::default(); 9];
                let mut w = [vk::WriteDescriptorSet::default(); 9];
                for (k, de) in descs.iter().enumerate() {
                    match de.kind {
                        DescKind::Buffer { offset, range, .. } => {
                            bi[k] = vk::DescriptorBufferInfo {
                                buffer: big,
                                offset,
                                range,
                            };
                        }
                        DescKind::Sampler { sampler } => {
                            ii[k].sampler = res.sampler(sampler).unwrap()
                        }
                        _ => {}
                    }
                }
                for (k, de) in descs.iter().enumerate() {
                    let x = vk::WriteDescriptorSet::default()
                        .dst_binding(u32::from(de.binding))
                        .dst_array_element(u32::from(de.element));
                    w[k] = if matches!(de.kind, DescKind::Sampler { .. }) {
                        x.descriptor_type(vk::DescriptorType::SAMPLER)
                            .image_info(std::slice::from_ref(&ii[k]))
                    } else {
                        x.descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(std::slice::from_ref(&bi[k]))
                    };
                }
                pd.cmd_push_descriptor_set(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    p.layout,
                    0,
                    &w[..descs.len()],
                );
                let words = dr.push.get(&rin.push).unwrap();
                let mut b = [0u8; 32];
                for (i, x) in words.iter().enumerate() {
                    b[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
                }
                d.cmd_push_constants(cb, p.layout, p.push_stages, 0, &b);
                match dr.args {
                    DrawArgs::Indirect { offset, .. } => {
                        d.cmd_draw_indirect(cb, big, offset, 1, 16)
                    }
                    _ => d.cmd_draw(cb, 3, 1, 0, 0),
                }
            }
        }
        best = best.min(t.elapsed().as_nanos() as u64);
        drop(rec.finish().unwrap());
    }
    let _ = pin;
    println!(
        "raw ash baseline (1 thread, push 9 descriptors + push constants + draw per draw, no state/checks): {:.0} ns/draw over {} draws",
        best as f64 / draws.len() as f64,
        draws.len()
    );
}
