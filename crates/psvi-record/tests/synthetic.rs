//! plan -> record -> submit on a real device (lavapipe with `VK_DRIVER_FILES`, the real GPU with
//! `PSVI_ALLOW_REAL_GPU=1`), read back and compared with CPU goldens. No title data.
//!
//! The frame: uploads through the class-A mirror buffer (colours into a device buffer, a 4x4
//! texture into an image of the image heap), a compute group writing indirect draw arguments,
//! a 104-draw pass with depth (direct, indexed, quad-list through the shared quad index buffer,
//! GPU-written and host-written indirect, a textured draw through the heap) split into chunks
//! recorded on 4 threads, a second pass with a folded clear, readback copies, and label writes
//! observed through the label table when their batch completes.
#![allow(unsafe_code)]
// Publishing one range is the point of these calls.
#![allow(clippy::single_range_in_vec_init)]
// The label sink of this test predates psvi_host::GuestSync.
#![allow(deprecated)]

mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use ash::vk;
use common::*;
use psvi_plan::model::{AccessKind, DepthUse, ImageRange, OpKind, Usage, aspect};
use psvi_plan::{Checker, Config, Plan, Planner, WildcardOrdering};
use psvi_record::check::HostBuffers;
use psvi_record::input::*;
use psvi_record::resources::{BufferEntry, ImageEntry, ResourceTable, SubView, ViewEntry};
use psvi_record::{FrameIn, RecordConfig, RecordStage};
use psvi_sync::{CompletionSource, GuestSyncSink, LabelTable, LabelTableConfig};
use psvi_vk::{Buffer, BufferDesc, Context, Image, ImageDesc, ImageView, MemoryClass, ViewDesc};

const MIRROR: u32 = 1;
const RECTS: u32 = 2;
const COLORS: u32 = 3;
const ARGS: u32 = 4;
const TEX: u32 = 5;
const IDX: u32 = 6;
const HARGS: u32 = 7;
const RT0: u32 = 10;
const RT1: u32 = 11;
const DEPTH: u32 = 12;
const RB0: u32 = 20;
const RB1: u32 = 21;

const MIRROR_BASE: u64 = 0x10_0000;
const COLOR_OFF: u64 = 0;
const TEX_OFF: u64 = 256;
const LABEL_ADDR: u64 = 0xE000;

struct Mem(Vec<u8>);
impl psvi_host::GuestMemory for Mem {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), psvi_host::MemError> {
        let o = addr
            .checked_sub(MIRROR_BASE)
            .ok_or(psvi_host::MemError::Unmapped { addr })? as usize;
        let s = self
            .0
            .get(o..o + out.len())
            .ok_or(psvi_host::MemError::Unmapped { addr })?;
        out.copy_from_slice(s);
        Ok(())
    }
}

/// Host copy of the host-written indirect buffer (indirect record validation).
struct HostArgs(Vec<u8>);
impl HostBuffers for HostArgs {
    fn read(&self, res: u32, offset: u64, out: &mut [u8]) -> bool {
        if res != HARGS {
            return false;
        }
        let o = offset as usize;
        match self.0.get(o..o + out.len()) {
            Some(s) => {
                out.copy_from_slice(s);
                true
            }
            None => false,
        }
    }
}

struct Timeline(Arc<psvi_vk::Timeline>);
impl CompletionSource for Timeline {
    type Error = psvi_vk::VkError;
    fn completed(&self) -> Result<u64, psvi_vk::VkError> {
        self.0.completed()
    }
    fn wait_for(&self, value: u64) -> Result<u64, psvi_vk::VkError> {
        self.0.wait(value, None)
    }
}

#[derive(Default)]
struct Sink(Arc<Mutex<Vec<(u64, u64)>>>);
impl GuestSyncSink for Sink {
    fn write_label(&mut self, address: u64, value: u64) {
        self.0.lock().unwrap().push((address, value));
    }
}

/// GPU objects of the scene.
struct Scene {
    _bufs: Vec<Buffer>,
    rb: [Buffer; 2],
    _mirror: psvi_cache::buffers::ClassAMirror,
    _imgs: Vec<Arc<Image>>,
    _views: Vec<ImageView>,
    _sampler: psvi_vk::Sampler,
    heap_pool: vk::DescriptorPool,
    res: ResourceTable,
    host_args: HostArgs,
}

fn buffer(
    ctx: &Context,
    name: &str,
    size: u64,
    usage: vk::BufferUsageFlags,
    class: MemoryClass,
    data: &[u8],
) -> Buffer {
    let mut b = Buffer::new(
        ctx,
        &BufferDesc {
            name,
            size,
            usage,
            class,
        },
    )
    .unwrap();
    if !data.is_empty() {
        b.write(0, data).unwrap();
    }
    b
}

fn words(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Colour palette (exact in unorm8).
fn palette() -> Vec<[f32; 4]> {
    (0..16u32)
        .map(|i| {
            [
                ((i * 37 + 11) % 256) as f32 / 255.0,
                ((i * 91 + 7) % 256) as f32 / 255.0,
                ((i * 53 + 101) % 256) as f32 / 255.0,
                1.0,
            ]
        })
        .collect()
}

fn texel(x: u32, y: u32) -> [u8; 4] {
    [(x * 60 + 10) as u8, (y * 60 + 20) as u8, 200, 255]
}

fn make_scene(
    ctx: &Context,
    dev: &Arc<psvi_pipeline::device::PipelineDevice>,
    rects: &[PxRect],
) -> Scene {
    let mut res = ResourceTable::new();
    let st = vk::BufferUsageFlags::STORAGE_BUFFER;
    let rect_bytes = floats(&rects.iter().flat_map(|r| r.to_vec4()).collect::<Vec<_>>());
    let b_rects = buffer(
        ctx,
        "rects",
        rect_bytes.len() as u64,
        st,
        MemoryClass::Upload,
        &rect_bytes,
    );
    let b_colors = buffer(
        ctx,
        "colors",
        256,
        st | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::GpuOnly,
        &[],
    );
    let b_args = buffer(
        ctx,
        "args",
        64,
        st | vk::BufferUsageFlags::INDIRECT_BUFFER,
        MemoryClass::GpuOnly,
        &[],
    );
    let idx: Vec<u8> = [0u16, 1, 2, 3, 4, 5]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let b_idx = buffer(
        ctx,
        "idx",
        12,
        vk::BufferUsageFlags::INDEX_BUFFER,
        MemoryClass::Upload,
        &idx,
    );
    let quad: Vec<u32> = (0..64u32)
        .flat_map(|q| [0, 1, 2, 0, 2, 3].map(|k| 4 * q + k))
        .collect();
    let b_quad = buffer(
        ctx,
        "quad",
        (quad.len() * 4) as u64,
        vk::BufferUsageFlags::INDEX_BUFFER,
        MemoryClass::Upload,
        &words(&quad),
    );
    // Host-written indirect args: vertex_count 6, 1 instance, first_vertex 0, first_instance 0.
    let hargs = words(&[6, 1, 0, 0]);
    let b_hargs = buffer(
        ctx,
        "hargs",
        16,
        vk::BufferUsageFlags::INDIRECT_BUFFER,
        MemoryClass::Upload,
        &hargs,
    );
    let usage_rb = vk::BufferUsageFlags::TRANSFER_DST;
    let rb0 = buffer(
        ctx,
        "rb0",
        u64::from(W * H * 4),
        usage_rb,
        MemoryClass::Readback,
        &[],
    );
    let rb1 = buffer(
        ctx,
        "rb1",
        u64::from(W * H * 4),
        usage_rb,
        MemoryClass::Readback,
        &[],
    );

    // Guest memory of the per-frame pool: colours, then the texture.
    let mut mem = vec![0u8; 4096];
    let pal = palette();
    mem[COLOR_OFF as usize..COLOR_OFF as usize + 256]
        .copy_from_slice(&floats(&pal.iter().flatten().copied().collect::<Vec<_>>()));
    for y in 0..4 {
        for x in 0..4 {
            let o = TEX_OFF as usize + ((y * 4 + x) * 4) as usize;
            mem[o..o + 4].copy_from_slice(&texel(x, y));
        }
    }
    let mut mirror = psvi_cache::buffers::ClassAMirror::new(ctx, MIRROR_BASE, 4096).unwrap();
    mirror
        .publish(&Mem(mem), &[MIRROR_BASE..MIRROR_BASE + 4096])
        .unwrap();

    let e = |b: &Buffer, host| BufferEntry {
        raw: b.raw(),
        size: b.size(),
        host_readable: host,
        guarded: false,
    };
    res.set_buffer(
        MIRROR,
        BufferEntry {
            raw: mirror.buffer().buffer().raw(),
            size: 4096,
            host_readable: true,
            guarded: false,
        },
    );
    res.set_buffer(RECTS, e(&b_rects, true));
    res.set_buffer(COLORS, e(&b_colors, false));
    // The test's compute group writes fixed, bounded arguments: it stands in for the indirect
    // guard, so the buffer is marked as a guard buffer (record accepts GPU-written records only
    // from those).
    res.set_buffer(
        ARGS,
        BufferEntry {
            guarded: true,
            ..e(&b_args, false)
        },
    );
    res.set_buffer(IDX, e(&b_idx, true));
    res.set_buffer(HARGS, e(&b_hargs, true));
    res.set_buffer(RB0, e(&rb0, false));
    res.set_buffer(RB1, e(&rb1, false));
    res.quad_indices = Some((b_quad.raw(), 64));

    let color_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST;
    let mut imgs = Vec::new();
    let mut views = Vec::new();
    let mut add_image = |res: &mut ResourceTable,
                         id: u32,
                         name: &str,
                         fmt: vk::Format,
                         w: u32,
                         h: u32,
                         usage: vk::ImageUsageFlags,
                         asp: u8| {
        let im = Arc::new(Image::new(ctx, &ImageDesc::new_2d(name, fmt, w, h, usage)).unwrap());
        let v = ImageView::new(ctx, &im, &ViewDesc::default()).unwrap();
        res.set_image(
            id,
            ImageEntry {
                raw: im.raw(),
                format: fmt,
                extent: vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                },
                mips: 1,
                layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                aspects: asp,
                views: vec![SubView {
                    mip: 0,
                    layer_base: 0,
                    layer_count: 1,
                    view: v.raw(),
                }],
            },
        );
        let raw = v.raw();
        imgs.push(im);
        views.push(v);
        raw
    };
    add_image(
        &mut res,
        RT0,
        "rt0",
        vk::Format::R8G8B8A8_UNORM,
        W,
        H,
        color_usage,
        aspect::COLOR,
    );
    add_image(
        &mut res,
        RT1,
        "rt1",
        vk::Format::R8G8B8A8_UNORM,
        W,
        H,
        color_usage,
        aspect::COLOR,
    );
    add_image(
        &mut res,
        DEPTH,
        "depth",
        vk::Format::D32_SFLOAT,
        W,
        H,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
        aspect::DEPTH,
    );
    let tex_view = add_image(
        &mut res,
        TEX,
        "tex",
        vk::Format::R8G8B8A8_UNORM,
        4,
        4,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        aspect::COLOR,
    );
    res.set_view(
        0,
        ViewEntry {
            raw: tex_view,
            image: TEX,
        },
    );

    let sampler = psvi_vk::Sampler::new(
        ctx,
        "nearest",
        &psvi_vk::SamplerDesc {
            mag_filter: vk::Filter::NEAREST,
            min_filter: vk::Filter::NEAREST,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST,
            ..Default::default()
        },
    )
    .unwrap();
    res.set_sampler(0, sampler.raw());

    // Image heap (set 1): one update-after-bind set, slot 0 = the texture.
    let d = ctx.raw_device();
    let layout = dev.image_heap_layout(HEAP).unwrap();
    let sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::SAMPLED_IMAGE,
        descriptor_count: HEAP,
    }];
    let pci = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
        .max_sets(1)
        .pool_sizes(&sizes);
    // SAFETY: valid device; locals alive for the calls; the set is written before any use.
    let (heap_pool, set) = unsafe {
        let pool = d.create_descriptor_pool(&pci, None).unwrap();
        let layouts = [layout];
        let set = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )
            .unwrap()[0];
        let ii = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: tex_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let w = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .dst_array_element(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&ii)];
        d.update_descriptor_sets(&w, &[]);
        (pool, set)
    };
    res.image_heap = Some(set);

    Scene {
        _bufs: vec![b_rects, b_colors, b_args, b_idx, b_quad, b_hargs],
        rb: [rb0, rb1],
        _mirror: mirror,
        _imgs: imgs,
        _views: views,
        _sampler: sampler,
        heap_pool,
        res,
        host_args: HostArgs(hargs),
    }
}

impl Scene {
    fn destroy(&self, ctx: &Context) {
        // SAFETY: the device is idle (every batch waited for) when tests call this.
        unsafe {
            ctx.raw_device()
                .destroy_descriptor_pool(self.heap_pool, None)
        };
    }
}

/// Pipeline keys used by the frame builder.
const K_RECT_D: u64 = 0;
const K_TEX_D: u64 = 1;
const K_CS: u64 = 2;
const K_RECT: u64 = 3;
const K_SLOW: u64 = 4;
const PIPES: [Pipe; 5] = [
    Pipe::Rect { depth: true },
    Pipe::Tex { depth: true },
    Pipe::Compute,
    Pipe::Rect { depth: false },
    Pipe::Rect { depth: true },
];

/// Draw description for the golden.
struct DrawG {
    rect: usize,
    color: usize,
    depth: f32,
}

/// Builds the frame. Returns the builder, the draws on RT0 (golden order) and on RT1.
fn build_frame(
    rects: &[PxRect],
    n_draws: usize,
    slow_every: usize,
) -> (Builder, Vec<DrawG>, Vec<DrawG>) {
    let mut b = Builder::default();
    let pre = shader_pre();
    let frag = shader_frag();
    let t0 = b.target(RT0, Some(DEPTH));
    let t1 = b.target(RT1, None);
    for r in [RT0, RT1, DEPTH, TEX] {
        b.define(r);
    }
    // Uploads through the mirror: colours -> device buffer, texture -> image.
    b.copy(
        &[
            buf(MIRROR, AccessKind::Read, Usage::TransferSrc, 0, true, 4096),
            buf(COLORS, AccessKind::Write, Usage::TransferDst, 0, false, 256),
        ],
        Copy {
            src: MIRROR,
            dst: COLORS,
            region: CopyRegion::Buffer {
                src_offset: COLOR_OFF,
                dst_offset: 0,
                size: 256,
            },
        },
    );
    b.copy(
        &[
            buf(MIRROR, AccessKind::Read, Usage::TransferSrc, 0, true, 4096),
            img(
                TEX,
                ImageRange::color(0, 1),
                AccessKind::Write,
                Usage::TransferDst,
                0,
            ),
        ],
        Copy {
            src: MIRROR,
            dst: TEX,
            region: CopyRegion::BufferToImage {
                buffer_offset: TEX_OFF,
                row_length: 0,
                aspect: aspect::COLOR,
                mip: 0,
                layer: 0,
                layers: 1,
                offset: [0; 3],
                extent: [4, 4, 1],
            },
        },
    );
    // Compute group: indirect args for one 6-vertex draw.
    let p_cs = b.pipeline(K_CS);
    let d_args = b.descs(&[Desc {
        binding: 0,
        element: 0,
        kind: DescKind::Buffer {
            res: ARGS,
            offset: 0,
            range: 64,
        },
    }]);
    let push_cs = b.push_words(&[6, 0]);
    b.op(
        OpKind::Dispatch { indirect: false },
        &[buf(ARGS, AccessKind::Write, Usage::Storage, 0, false, 64)],
        RecOp::Dispatch(Dispatch {
            pipeline: p_cs,
            descs: d_args,
            push: push_cs,
            push_offset: 0,
            args: DispatchArgs::Direct { x: 1, y: 1, z: 1 },
            program: 0xc0,
        }),
    );
    // Pass 1: clears (folded) then draws.
    b.clear_color(RT0, [0.0, 0.0, 0.0, 1.0]);
    b.clear_depth(DEPTH, 1.0);
    let p_rect = b.pipeline(K_RECT_D);
    let p_slow = b.pipeline(K_SLOW);
    let p_tex = b.pipeline(K_TEX_D);
    let s_d = b.state(true);
    let descs = b.descs(&[
        Desc {
            binding: 0,
            element: 0,
            kind: DescKind::Buffer {
                res: RECTS,
                offset: 0,
                range: (rects.len() * 16) as u64,
            },
        },
        Desc {
            binding: 58,
            element: 0,
            kind: DescKind::Buffer {
                res: COLORS,
                offset: 0,
                range: 256,
            },
        },
    ]);
    let descs_tex = b.descs(&[
        Desc {
            binding: 0,
            element: 0,
            kind: DescKind::Buffer {
                res: RECTS,
                offset: 0,
                range: (rects.len() * 16) as u64,
            },
        },
        Desc {
            binding: 58,
            element: 0,
            kind: DescKind::Buffer {
                res: COLORS,
                offset: 0,
                range: 256,
            },
        },
        Desc {
            binding: 109,
            element: 0,
            kind: DescKind::Sampler { sampler: 0 },
        },
    ]);
    let base_acc = |extra: &[psvi_plan::model::Access]| {
        let mut v = vec![
            buf(
                RECTS,
                AccessKind::Read,
                Usage::Storage,
                pre,
                true,
                (rects.len() * 16) as u64,
            ),
            buf(COLORS, AccessKind::Read, Usage::Storage, frag, false, 256),
        ];
        v.extend_from_slice(extra);
        v
    };
    let mut lcg = Lcg(7);
    let mut g0 = Vec::new();
    for i in 0..n_draws {
        let rect = i % (rects.len() - 8);
        let color = lcg.below(16) as usize;
        let depth = 0.05 + 0.9 * (lcg.below(1000) as f32 / 1000.0) + i as f32 * 1e-5;
        let mode = u32::from(i == 50);
        let push = b.push_words(&[rect as u32, color as u32, depth.to_bits(), mode]);
        let (args, index, acc) = match i {
            50 => (
                DrawArgs::Quads {
                    vertex_count: 4,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                None,
                base_acc(&[]),
            ),
            70 => (
                DrawArgs::Indexed {
                    index_count: 6,
                    instance_count: 1,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                },
                Some(IndexBuffer {
                    res: IDX,
                    offset: 0,
                    index_size: 2,
                }),
                base_acc(&[buf(IDX, AccessKind::Read, Usage::Index, 0, true, 12)]),
            ),
            90 => (
                DrawArgs::Indirect {
                    res: HARGS,
                    offset: 0,
                    count: 1,
                    stride: 16,
                    indexed: false,
                },
                None,
                base_acc(&[buf(HARGS, AccessKind::Read, Usage::Indirect, 0, true, 16)]),
            ),
            _ => (
                DrawArgs::Direct {
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                None,
                base_acc(&[]),
            ),
        };
        let pipeline = if slow_every > 0 && i % slow_every == 3 {
            p_slow
        } else {
            p_rect
        };
        b.op(
            OpKind::Draw {
                target: t0,
                depth: DepthUse::ReadWrite,
            },
            &acc,
            RecOp::Draw(Draw {
                pipeline,
                state: s_d,
                descs,
                push,
                push_offset: 0,
                vertex: Span::EMPTY,
                index,
                args,
                program: 0xd0 + pipeline as u64,
            }),
        );
        g0.push(DrawG { rect, color, depth });
        let _ = pipeline;
    }
    // GPU-written indirect draw (args from the compute group).
    let ir = rects.len() - 2;
    let push = b.push_words(&[ir as u32, 5, 0.01f32.to_bits(), 0]);
    b.op(
        OpKind::Draw {
            target: t0,
            depth: DepthUse::ReadWrite,
        },
        &base_acc(&[buf(ARGS, AccessKind::Read, Usage::Indirect, 0, false, 64)]),
        RecOp::Draw(Draw {
            pipeline: p_rect,
            state: s_d,
            descs,
            push,
            push_offset: 0,
            vertex: Span::EMPTY,
            index: None,
            args: DrawArgs::Indirect {
                res: ARGS,
                offset: 0,
                count: 1,
                stride: 16,
                indexed: false,
            },
            program: 0xd1,
        }),
    );
    g0.push(DrawG {
        rect: ir,
        color: 5,
        depth: 0.01,
    });
    // Textured draw through the image heap at the texture's 4x4 rect.
    let tr = rects.len() - 1;
    let r = rects[tr];
    let push = b.push_words(&[
        tr as u32,
        0,
        0.0f32.to_bits(),
        0,
        0,
        r.x0 as i32 as u32,
        r.y0 as i32 as u32,
    ]);
    b.op(
        OpKind::Draw {
            target: t0,
            depth: DepthUse::ReadWrite,
        },
        &base_acc(&[img(
            TEX,
            ImageRange::color(0, 1),
            AccessKind::Read,
            Usage::Sampled,
            frag,
        )]),
        RecOp::Draw(Draw {
            pipeline: p_tex,
            state: s_d,
            descs: descs_tex,
            push,
            push_offset: 0,
            vertex: Span::EMPTY,
            index: None,
            args: DrawArgs::Direct {
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            program: 0xd2,
        }),
    );
    g0.push(DrawG {
        rect: tr,
        color: 0,
        depth: 0.0,
    });
    b.label(LABEL_ADDR, 0x0100_0000_0000_0001);
    // Pass 2: RT1 with a folded clear.
    b.clear_color(RT1, [0.0, 0.0, 1.0, 1.0]);
    let p_rect2 = b.pipeline(K_RECT);
    let s_n = b.state(false);
    let mut g1 = Vec::new();
    for i in 0..5 {
        let rect = (i * 7) % (rects.len() - 8);
        let push = b.push_words(&[rect as u32, (i + 3) as u32, 0.5f32.to_bits(), 0]);
        b.op(
            OpKind::Draw {
                target: t1,
                depth: DepthUse::None,
            },
            &base_acc(&[]),
            RecOp::Draw(Draw {
                pipeline: p_rect2,
                state: s_n,
                descs,
                push,
                push_offset: 0,
                vertex: Span::EMPTY,
                index: None,
                args: DrawArgs::Direct {
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                program: 0xd3,
            }),
        );
        g1.push(DrawG {
            rect,
            color: i + 3,
            depth: 0.5,
        });
    }
    // Readbacks.
    let n = u64::from(W * H * 4);
    for (rt, rb) in [(RT0, RB0), (RT1, RB1)] {
        b.copy(
            &[
                img(
                    rt,
                    ImageRange::color(0, 1),
                    AccessKind::Read,
                    Usage::TransferSrc,
                    0,
                ),
                buf(rb, AccessKind::Write, Usage::TransferDst, 0, false, n),
            ],
            Copy {
                src: rt,
                dst: rb,
                region: CopyRegion::ImageToBuffer {
                    buffer_offset: 0,
                    row_length: 0,
                    aspect: aspect::COLOR,
                    mip: 0,
                    layer: 0,
                    layers: 1,
                    offset: [0; 3],
                    extent: [W, H, 1],
                },
            },
        );
    }
    b.label(LABEL_ADDR, 0x0100_0000_0000_0002);
    (b, g0, g1)
}

fn rects() -> Vec<PxRect> {
    let mut l = Lcg(42);
    let mut v: Vec<PxRect> = (0..40)
        .map(|_| {
            let x0 = l.below(56);
            let y0 = l.below(56);
            PxRect {
                x0,
                y0,
                x1: (x0 + 4 + l.below(20)).min(W),
                y1: (y0 + 4 + l.below(20)).min(H),
            }
        })
        .collect();
    v.push(PxRect {
        x0: 30,
        y0: 2,
        x1: 38,
        y1: 6,
    }); // indirect (len-2)
    v.push(PxRect {
        x0: 56,
        y0: 56,
        x1: 60,
        y1: 60,
    }); // textured (len-1)
    v
}

fn goldens(
    rects: &[PxRect],
    g0: &[DrawG],
    g1: &[DrawG],
    skipped: impl Fn(usize) -> bool,
) -> (Golden, Golden) {
    let pal = palette();
    let mut a = Golden::new([0, 0, 0, 255]);
    let n = g0.len();
    for (i, d) in g0.iter().enumerate() {
        if skipped(i) {
            continue;
        }
        if i == n - 1 {
            let r = rects[d.rect];
            a.rect(r, Some(d.depth), |x, y| texel(x - r.x0, y - r.y0));
        } else {
            let c = unorm(pal[d.color]);
            a.rect(rects[d.rect], Some(d.depth), |_, _| c);
        }
    }
    let mut b = Golden::new([0, 0, 255, 255]);
    for d in g1 {
        let c = unorm(pal[d.color]);
        b.rect(rects[d.rect], None, |_, _| c);
    }
    (a, b)
}

fn plan(b: &Builder) -> Plan {
    let mut planner = Planner::new(Config {
        cut_label_min_ops: 1,
        cut_force_ops: 1,
        ..Config::default()
    });
    let mut p = Plan::default();
    planner.plan(&b.pin, &mut p).unwrap();
    Checker::new(WildcardOrdering::TitleSyncPoints)
        .check(&b.pin, &p)
        .expect("plan is safe");
    p
}

fn diff_count(a: &[u8], b: &[u8]) -> usize {
    let mut n = 0;
    for (i, (x, y)) in a.chunks(4).zip(b.chunks(4)).enumerate() {
        if x != y {
            if n < 8 {
                eprintln!(
                    "  px ({}, {}): got {x:?} want {y:?}",
                    i as u32 % W,
                    i as u32 / W
                );
            }
            n += 1;
        }
    }
    n
}

fn host_visible(ctx: &Context, pool: &mut psvi_vk::CommandPool) {
    let mut r = pool.begin_primary().unwrap();
    r.memory_barrier(psvi_vk::MemoryDependency {
        src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_stage: vk::PipelineStageFlags2::HOST,
        dst_access: vk::AccessFlags2::HOST_READ,
    });
    let v = ctx
        .queue()
        .submit(psvi_vk::Batch::new().with(r.finish().unwrap()))
        .unwrap();
    ctx.queue().wait(v, Some(Duration::from_secs(30))).unwrap();
}

#[test]
fn frame_plan_record_submit_matches_golden() {
    let Some(ctx) = context("psvi-record-synthetic") else {
        return;
    };
    let dev = pipeline_device(&ctx, HEAP);
    let m = Modules::new(&dev);
    let src = FixedSource(
        PIPES
            .iter()
            .map(|p| Arc::new(build(&dev, &m, *p, true).unwrap()))
            .collect(),
    );
    let rects = rects();
    let scene = make_scene(&ctx, &dev, &rects);
    let (b, g0, g1) = build_frame(&rects, 100, 0);
    let p = plan(&b);
    eprintln!(
        "plan: {} nodes, {} passes, {} batches, {} barrier cmds",
        p.nodes.len(),
        p.passes.len(),
        p.batches.len(),
        p.stats.barrier_cmds
    );
    assert!(p.batches.len() >= 2, "labels cut batches");

    let table = Arc::new(LabelTable::new(LabelTableConfig::default()));
    let sink = Sink::default();
    let writes = sink.0.clone();
    let comp = {
        let t = table.clone();
        let src = Timeline(ctx.queue().timeline().clone());
        let mut sink = sink;
        std::thread::spawn(move || t.run_completion(&src, &mut sink))
    };

    let mut stage = RecordStage::new(
        &ctx,
        RecordConfig {
            threads: 4,
            split_draws: 25,
            breadcrumbs: true,
            timing: true,
            submit: true,
        },
    )
    .unwrap();
    let timer = stage.timing_pool(&p).unwrap();
    let rep = stage
        .run(
            &FrameIn {
                plan_input: &b.pin,
                plan: &p,
                input: &b.rin,
                resources: &scene.res,
                source: &src,
                host: Some(&scene.host_args),
                labels: Some(&TableSink(&table)),
            },
            Some(&timer),
        )
        .unwrap();
    eprintln!("{rep:?}");
    let last = *rep.batch_values.last().unwrap();
    ctx.queue()
        .wait(last, Some(Duration::from_secs(30)))
        .unwrap();
    // The label of the last batch is observed through the table once the batch completed.
    let v = table.wait_label(LABEL_ADDR, 0x0100_0000_0000_0002).unwrap();
    assert_eq!(v, 0x0100_0000_0000_0002);
    let mut pool = psvi_vk::CommandPool::new(&ctx, "test").unwrap();
    host_visible(&ctx, &mut pool);

    assert_eq!(
        rep.ops.rejected_total(),
        0,
        "rejected: {:?}",
        rep.ops.rejected
    );
    assert_eq!(rep.ops.draws, 107);
    assert_eq!(rep.ops.dispatches, 1);
    assert!(rep.split_passes >= 1, "the 102-draw pass is split");
    assert_eq!(rep.ops.indirect_host_validated, 1);
    assert_eq!(rep.ops.indirect_gpu_written, 1);
    assert!(
        rep.ops.descriptor_pushes_deduped > 90,
        "set 0 pushed once per pipeline/chunk"
    );
    assert!(rep.ops.state_deduped > 90);

    let timing = psvi_record::FrameTiming {
        pool: timer,
        nodes: RecordStage::timing_nodes(&b.rin, &b.pin, &p),
    };
    let times = timing
        .read(f64::from(ctx.caps().limits.timestamp_period_ns))
        .unwrap();
    assert!(
        times.iter().all(Option::is_some),
        "every node has its GPU region"
    );
    assert!(!timing.resolved().unwrap().is_empty());
    let crumbs = stage.breadcrumbs().unwrap().read().unwrap();
    assert_eq!(
        crumbs.last_begun.0, crumbs.last_ended.0,
        "all nodes finished: {crumbs:?}"
    );

    let (ga, gb) = goldens(&rects, &g0, &g1, |_| false);
    let a = scene.rb[0].read(0, u64::from(W * H * 4)).unwrap();
    let c = scene.rb[1].read(0, u64::from(W * H * 4)).unwrap();
    let cmp = psvi_vk::compare::compare_rgba8(&a, &ga.rgba, W, H).unwrap();
    eprintln!("RT0: {cmp:?}");
    assert_eq!(
        diff_count(&a, &ga.rgba),
        0,
        "RT0 differs from the CPU golden"
    );
    assert_eq!(
        diff_count(&c, &gb.rgba),
        0,
        "RT1 differs from the CPU golden"
    );

    table.shutdown();
    let _ = comp.join();
    let w = writes.lock().unwrap().clone();
    assert!(
        w.iter()
            .any(|&(a, v)| a == LABEL_ADDR && v == 0x0100_0000_0000_0002),
        "{w:?}"
    );
    drop(stage);
    ctx.queue()
        .wait(
            ctx.queue().timeline().last_submitted(),
            Some(Duration::from_secs(30)),
        )
        .unwrap();
    scene.destroy(&ctx);
    after_gpu_check(&ctx);
}

// ------------------------------------------------------------------ first-seen policies

/// A compiler over the harness pipelines; key `K_SLOW` takes `slow` for its optimised build.
struct TestCompiler {
    dev: Arc<psvi_pipeline::device::PipelineDevice>,
    m: Modules,
    slow: Duration,
}

impl psvi_compile::service::Compiler for TestCompiler {
    type Request = u64;
    type Output = Built;
    fn compile(
        &self,
        req: &u64,
        mode: psvi_compile::service::BuildMode,
    ) -> Result<Built, psvi_compile::service::SafeLaneReason> {
        let optimized = mode == psvi_compile::service::BuildMode::Optimized;
        if *req == K_SLOW && optimized {
            std::thread::sleep(self.slow);
        }
        let p = PIPES.get(*req as usize).ok_or(
            psvi_compile::service::SafeLaneReason::MissingModule("key".into()),
        )?;
        build(&self.dev, &self.m, *p, optimized)
            .map_err(psvi_compile::service::SafeLaneReason::Driver)
    }
    fn has_fast_mode(&self) -> bool {
        true
    }
}

#[test]
fn first_seen_policies() {
    use psvi_compile::service::{FirstSeenPolicy, Service, ServiceConfig};
    let Some(ctx) = context("psvi-record-policies") else {
        return;
    };
    let dev = pipeline_device(&ctx, HEAP);
    let rects = rects();
    let scene = make_scene(&ctx, &dev, &rects);
    let (b, g0, g1) = build_frame(&rects, 20, 5);
    let p = plan(&b);
    let mut pool = psvi_vk::CommandPool::new(&ctx, "test").unwrap();
    for policy in [
        FirstSeenPolicy::Wait,
        FirstSeenPolicy::FastLink,
        FirstSeenPolicy::Skip,
    ] {
        let service = Service::new(
            TestCompiler {
                dev: dev.clone(),
                m: Modules::new(&dev),
                slow: Duration::from_millis(400),
            },
            ServiceConfig { workers: 2, policy },
        );
        // Every pipeline but the slow one is warm (registered earlier); the slow one is first
        // seen by the frame.
        for k in 0..PIPES.len() as u64 {
            if k != K_SLOW {
                let _ = service
                    .request(k, psvi_compile::service::Priority::Registered)
                    .wait();
            }
        }
        let src = psvi_record::pipelines::ServiceSource {
            service: &service,
            requests: (0..PIPES.len() as u64).collect(),
        };
        let mut stage = RecordStage::new(
            &ctx,
            RecordConfig {
                threads: 4,
                split_draws: 8,
                breadcrumbs: false,
                timing: false,
                submit: true,
            },
        )
        .unwrap();
        let rep = stage
            .run(
                &FrameIn {
                    plan_input: &b.pin,
                    plan: &p,
                    input: &b.rin,
                    resources: &scene.res,
                    source: &src,
                    host: Some(&scene.host_args),
                    labels: None,
                },
                None,
            )
            .unwrap();
        ctx.queue()
            .wait(
                *rep.batch_values.last().unwrap(),
                Some(Duration::from_secs(30)),
            )
            .unwrap();
        host_visible(&ctx, &mut pool);
        let skipped = |i: usize| policy == FirstSeenPolicy::Skip && i < 20 && i % 5 == 3;
        let (ga, gb) = goldens(&rects, &g0, &g1, skipped);
        let a = scene.rb[0].read(0, u64::from(W * H * 4)).unwrap();
        let c = scene.rb[1].read(0, u64::from(W * H * 4)).unwrap();
        let skips = rep.ops.rejected[psvi_record::check::Reject::PipelineSkipped as usize];
        eprintln!(
            "{policy:?}: draws {} skipped {} wait {:.1} ms, diff RT0 {} RT1 {}",
            rep.ops.draws,
            skips,
            rep.pipeline_wait_ns as f64 / 1e6,
            diff_count(&a, &ga.rgba),
            diff_count(&c, &gb.rgba)
        );
        match policy {
            FirstSeenPolicy::Skip => assert_eq!(skips, 4, "the slow pipeline's draws are skipped"),
            FirstSeenPolicy::Wait => {
                assert_eq!(skips, 0);
                assert!(
                    rep.pipeline_wait_ns >= 300_000_000,
                    "waited for the slow build"
                );
            }
            FirstSeenPolicy::FastLink => {
                // No upper bound on the wait: wall-clock limits fail on loaded machines; the
                // fast link shows as no skipped draw with identical output (checked below).
                assert_eq!(skips, 0);
            }
        }
        assert_eq!(diff_count(&a, &ga.rgba), 0, "{policy:?}: RT0 differs");
        assert_eq!(diff_count(&c, &gb.rgba), 0, "{policy:?}: RT1 differs");
        drop(stage);
        ctx.queue()
            .wait(
                ctx.queue().timeline().last_submitted(),
                Some(Duration::from_secs(30)),
            )
            .unwrap();
        drop(src);
        drop(service);
    }
    scene.destroy(&ctx);
    after_gpu_check(&ctx);
}

/// psvi-sync's label table as record's label sink (test glue; the backend owns labels).
struct TableSink<'a>(&'a LabelTable);
impl psvi_record::LabelSink for TableSink<'_> {
    fn schedule(&self, value: u64, address: u64, label: u64) -> Result<(), String> {
        self.0
            .schedule(
                value,
                psvi_sync::LabelWrite {
                    address,
                    value: label,
                },
            )
            .map_err(|e| e.to_string())
    }
}
