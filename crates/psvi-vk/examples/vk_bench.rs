//! CPU cost of the wrapper against raw `ash` on the same command buffers (recording only; the
//! big synthetic frame is never submitted).
//!
//! lavapipe: `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo run --release -p psvi-vk --example vk_bench`
//! real GPU: `PSVI_ALLOW_REAL_GPU=1 cargo run --release -p psvi-vk --example vk_bench`
//!
//! Options: `--passes N` (100), `--draws N` per pass (5000), `--dispatches N` (4000),
//! `--frames N` measured frames (2, after one warm-up), `--threads a,b,c` (1,4,6),
//! `--submits N` (5000), `--submit-only`, `--submit` (also execute every recorded frame, two
//! frames in flight, so command buffers recycle through the timeline as in the record stage;
//! the draws use a vertex shader without memory access and are trivially safe).
//!
//! - per-submit cost of `SubmitQueue::submit` (one empty primary, and eight), trivially safe;
//! - a synthetic frame: `passes` render passes of `draws` draws, each recorded into one
//!   secondary (bind pipeline every 5 draws, 16 bytes of push constants and a push-descriptor
//!   update of 8 descriptors per draw), plus `dispatches` dispatches in primaries of 100 (push
//!   descriptor update of 2 descriptors and push constants per dispatch, bind every 5), recorded
//!   on 1/4/6 threads, once through the wrapper and once as raw `ash` calls on the same
//!   recorders. The difference is the wrapper's own cost.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use psvi_vk::{
    Batch, BindingDesc, Buffer, BufferDesc, CommandList, CommandPool, ComputePipeline, Context,
    ContextConfig, Descriptor, DescriptorSetLayout, DevicePolicy, GraphicsPipeline,
    GraphicsPipelineDesc, Image, ImageDesc, ImageView, Layout, MemoryClass, RenderingInheritance,
    Sampler, SamplerDesc, SetLayoutKind, ShaderModule, ShaderStage, ViewDesc, vk,
};

const SPV_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/safe.vert.spv"));
const SPV_FS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flat.frag.spv"));
const SPV_CS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fill.comp.spv"));
const FMT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const EXTENT: vk::Extent2D = vk::Extent2D {
    width: 64,
    height: 64,
};
const DISPATCH_CHUNK: usize = 100;

/// User-space instructions retired by the calling thread (perf counter; `None` when the
/// kernel refuses). Load-independent, so the wrapper's cost is visible on a busy machine.
#[cfg(target_os = "linux")]
struct InstrCounter(i32);

#[cfg(target_os = "linux")]
impl InstrCounter {
    fn new() -> Option<Self> {
        let mut attr = [0u8; 128];
        attr[4..8].copy_from_slice(&128u32.to_ne_bytes()); // size
        attr[8..16].copy_from_slice(&1u64.to_ne_bytes()); // PERF_COUNT_HW_INSTRUCTIONS
        attr[40..48].copy_from_slice(&((1u64 << 5) | (1u64 << 6)).to_ne_bytes()); // exclude kernel, hv
        // SAFETY: perf_event_open with a zero-filled, correctly sized attribute block for this
        // thread (pid 0, any CPU); the returned descriptor is owned by the counter.
        let fd =
            unsafe { libc::syscall(libc::SYS_perf_event_open, attr.as_ptr(), 0, -1, -1, 0u64) };
        (fd >= 0).then_some(Self(fd as i32))
    }
    fn read(&self) -> u64 {
        let mut v = 0u64;
        // SAFETY: reading 8 bytes into a u64 from our own perf descriptor.
        let n = unsafe { libc::read(self.0, (&raw mut v).cast(), 8) };
        if n == 8 { v } else { 0 }
    }
}

#[cfg(target_os = "linux")]
impl Drop for InstrCounter {
    fn drop(&mut self) {
        // SAFETY: closing our own descriptor once.
        unsafe { libc::close(self.0) };
    }
}

#[cfg(not(target_os = "linux"))]
struct InstrCounter;

#[cfg(not(target_os = "linux"))]
impl InstrCounter {
    fn new() -> Option<Self> {
        None
    }
    fn read(&self) -> u64 {
        0
    }
}

/// Per-thread resource usage: user/system time, minor faults, voluntary/involuntary switches.
#[derive(Clone, Copy, Default)]
struct Usage {
    user_us: f64,
    sys_us: f64,
    minflt: f64,
    vcsw: f64,
    ivcsw: f64,
}

#[cfg(target_os = "linux")]
fn thread_usage() -> Usage {
    // SAFETY: getrusage fills a zeroed rusage struct for the calling thread.
    let mut r: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: valid pointer to a local.
    unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut r) };
    let us = |t: libc::timeval| t.tv_sec as f64 * 1e6 + t.tv_usec as f64;
    Usage {
        user_us: us(r.ru_utime),
        sys_us: us(r.ru_stime),
        minflt: r.ru_minflt as f64,
        vcsw: r.ru_nvcsw as f64,
        ivcsw: r.ru_nivcsw as f64,
    }
}

#[cfg(not(target_os = "linux"))]
fn thread_usage() -> Usage {
    Usage::default()
}

impl Usage {
    fn minus(self, o: Usage) -> Usage {
        Usage {
            user_us: self.user_us - o.user_us,
            sys_us: self.sys_us - o.sys_us,
            minflt: self.minflt - o.minflt,
            vcsw: self.vcsw - o.vcsw,
            ivcsw: self.ivcsw - o.ivcsw,
        }
    }
    fn plus(self, o: Usage) -> Usage {
        Usage {
            user_us: self.user_us + o.user_us,
            sys_us: self.sys_us + o.sys_us,
            minflt: self.minflt + o.minflt,
            vcsw: self.vcsw + o.vcsw,
            ivcsw: self.ivcsw + o.ivcsw,
        }
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

struct Opts {
    passes: usize,
    draws: usize,
    dispatches: usize,
    frames: usize,
    threads: Vec<usize>,
    submits: usize,
    submit_only: bool,
    submit: bool,
    modes: Vec<Mode>,
}

fn opts() -> Opts {
    let mut o = Opts {
        passes: 100,
        draws: 5000,
        dispatches: 4000,
        frames: 2,
        threads: vec![1, 4, 6],
        submits: 5000,
        submit_only: false,
        submit: false,
        modes: vec![
            Mode::Raw,
            Mode::Wrapper,
            Mode::Raw,
            Mode::Wrapper,
            Mode::Raw,
            Mode::Wrapper,
        ],
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        let n = || v.parse::<usize>().expect("number");
        match args[i].as_str() {
            "--passes" => o.passes = n(),
            "--draws" => o.draws = n(),
            "--dispatches" => o.dispatches = n(),
            "--frames" => o.frames = n(),
            "--submits" => o.submits = n(),
            "--threads" => {
                o.threads = v.split(',').map(|x| x.parse().expect("threads")).collect();
            }
            // One mode only (for `perf stat` instruction counts per mode).
            "--mode" => {
                o.modes = vec![match v.as_str() {
                    "raw" => Mode::Raw,
                    "wrapper" => Mode::Wrapper,
                    m => panic!("mode {m}"),
                }];
            }
            "--submit" => {
                o.submit = true;
                i += 1;
                continue;
            }
            "--submit-only" => {
                o.submit_only = true;
                i += 1;
                continue;
            }
            a => panic!("unknown option {a}"),
        }
        i += 2;
    }
    o
}

/// Resources every recording thread reads.
struct Scene {
    layout: Arc<Layout>,
    pipes: Vec<GraphicsPipeline>,
    clayout: Arc<Layout>,
    cpipes: Vec<ComputePipeline>,
    ubo: Buffer,
    ssbo: Buffer,
    view: ImageView,
    sampler: Sampler,
    align: u64,
    target: Arc<Image>,
    target_view: ImageView,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Wrapper,
    Raw,
}

fn scene(ctx: &Context) -> Scene {
    let g = vk::ShaderStageFlags::ALL_GRAPHICS;
    let b = |i, t| BindingDesc::new(i, t, g);
    use vk::DescriptorType as T;
    let set = Arc::new(
        DescriptorSetLayout::new(
            ctx,
            "bench.set",
            SetLayoutKind::Push,
            &[
                b(0, T::COMBINED_IMAGE_SAMPLER),
                b(1, T::COMBINED_IMAGE_SAMPLER),
                b(2, T::UNIFORM_BUFFER),
                b(3, T::UNIFORM_BUFFER),
                b(4, T::UNIFORM_BUFFER),
                b(5, T::STORAGE_BUFFER),
                b(6, T::STORAGE_BUFFER),
                b(7, T::STORAGE_BUFFER),
            ],
        )
        .unwrap(),
    );
    let layout = Arc::new(
        Layout::with_sets(
            ctx,
            "bench.layout",
            &[set],
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::VERTEX,
                offset: 0,
                size: 16,
            }],
        )
        .unwrap(),
    );
    let vs = ShaderModule::new(ctx, "vs", SPV_VS).unwrap();
    let fs = ShaderModule::new(ctx, "fs", SPV_FS).unwrap();
    let stages = [ShaderStage::vertex(&vs), ShaderStage::fragment(&fs)];
    let pipes = (0..4)
        .map(|i| {
            let mut d = GraphicsPipelineDesc::new("bench.tri", &stages, &[FMT]);
            d.raster.cull_mode = if i % 2 == 0 {
                vk::CullModeFlags::NONE
            } else {
                vk::CullModeFlags::BACK
            };
            d.raster.front_face = if i < 2 {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                vk::FrontFace::CLOCKWISE
            };
            GraphicsPipeline::with_desc(ctx, Arc::clone(&layout), &d).unwrap()
        })
        .collect();
    let c = vk::ShaderStageFlags::COMPUTE;
    let cset = Arc::new(
        DescriptorSetLayout::new(
            ctx,
            "bench.cset",
            SetLayoutKind::Push,
            &[
                BindingDesc::new(0, T::STORAGE_BUFFER, c),
                BindingDesc::new(1, T::UNIFORM_BUFFER, c),
            ],
        )
        .unwrap(),
    );
    let clayout = Arc::new(
        Layout::with_sets(
            ctx,
            "bench.clayout",
            &[cset],
            &[vk::PushConstantRange {
                stage_flags: c,
                offset: 0,
                size: 8,
            }],
        )
        .unwrap(),
    );
    let cpipes = (0..2)
        .map(|_| ComputePipeline::new(ctx, Arc::clone(&clayout), "bench.fill", SPV_CS).unwrap())
        .collect();
    let align = ctx
        .caps()
        .limits
        .min_uniform_buffer_offset_alignment
        .max(ctx.caps().limits.min_storage_buffer_offset_alignment)
        .max(256);
    let mk = |name, usage| {
        Buffer::new(
            ctx,
            &BufferDesc {
                name,
                size: align * 64,
                usage,
                class: MemoryClass::GpuOnly,
            },
        )
        .unwrap()
    };
    let img = Arc::new(
        Image::new(
            ctx,
            &ImageDesc::new_2d("bench.tex", FMT, 4, 4, vk::ImageUsageFlags::SAMPLED),
        )
        .unwrap(),
    );
    let target = Arc::new(
        Image::new(
            ctx,
            &ImageDesc::new_2d(
                "bench.rt",
                FMT,
                EXTENT.width,
                EXTENT.height,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
            ),
        )
        .unwrap(),
    );
    Scene {
        layout,
        pipes,
        clayout,
        cpipes,
        ubo: mk("bench.ubo", vk::BufferUsageFlags::UNIFORM_BUFFER),
        ssbo: mk("bench.ssbo", vk::BufferUsageFlags::STORAGE_BUFFER),
        view: ImageView::new(ctx, &img, &ViewDesc::default()).unwrap(),
        sampler: Sampler::new(ctx, "bench.smp", &SamplerDesc::linear()).unwrap(),
        align,
        target_view: ImageView::new(ctx, &target, &ViewDesc::default()).unwrap(),
        target,
    }
}

/// Records one render pass of `draws` draws into a secondary.
fn record_pass(
    ctx: &Context,
    pool: &mut CommandPool,
    inh: &RenderingInheritance,
    s: &Scene,
    pass: usize,
    draws: usize,
    mode: Mode,
) -> CommandList {
    let mut r = pool.begin_secondary(inh).unwrap();
    r.set_viewport_scissor(EXTENT);
    let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    let g = vk::PipelineBindPoint::GRAPHICS;
    let mut push = [0u8; 16];
    match mode {
        Mode::Wrapper => {
            for d in 0..draws {
                let k = pass * draws + d;
                if d % 5 == 0 {
                    r.bind_graphics(&s.pipes[(k / 5) % s.pipes.len()]);
                }
                push[8..12].copy_from_slice(&(k as u32).to_le_bytes());
                r.push_constants(&s.layout, 0, &push).unwrap();
                let o = (k as u64 % 16) * s.align;
                r.push_descriptors(
                    g,
                    &s.layout,
                    0,
                    &[
                        Descriptor::combined(0, &s.view, ro, &s.sampler),
                        Descriptor::combined(1, &s.view, ro, &s.sampler),
                        Descriptor::uniform(2, &s.ubo, o, 256),
                        Descriptor::uniform(3, &s.ubo, o + s.align, 256),
                        Descriptor::uniform(4, &s.ubo, o + 2 * s.align, 256),
                        Descriptor::storage(5, &s.ssbo, o, 256),
                        Descriptor::storage(6, &s.ssbo, o + s.align, 256),
                        Descriptor::storage(7, &s.ssbo, o + 2 * s.align, 1024),
                    ],
                )
                .unwrap();
                r.draw(3, 1, 0, 0).unwrap();
            }
        }
        Mode::Raw => {
            let cb = r.raw();
            let dev = ctx.raw_device();
            let pd = ctx.push_descriptor().unwrap();
            let lay = s.layout.raw();
            let (view, smp, ubo, ssbo) = (s.view.raw(), s.sampler.raw(), s.ubo.raw(), s.ssbo.raw());
            for d in 0..draws {
                let k = pass * draws + d;
                // SAFETY (all calls in this block): recording secondary inside rendering;
                // handles are live objects of the scene; ranges are inside the buffers.
                unsafe {
                    if d % 5 == 0 {
                        dev.cmd_bind_pipeline(cb, g, s.pipes[(k / 5) % s.pipes.len()].raw());
                    }
                    push[8..12].copy_from_slice(&(k as u32).to_le_bytes());
                    dev.cmd_push_constants(cb, lay, vk::ShaderStageFlags::VERTEX, 0, &push);
                    let o = (k as u64 % 16) * s.align;
                    let ii = [vk::DescriptorImageInfo {
                        sampler: smp,
                        image_view: view,
                        image_layout: ro,
                    }; 2];
                    let bi = [
                        vk::DescriptorBufferInfo {
                            buffer: ubo,
                            offset: o,
                            range: 256,
                        },
                        vk::DescriptorBufferInfo {
                            buffer: ubo,
                            offset: o + s.align,
                            range: 256,
                        },
                        vk::DescriptorBufferInfo {
                            buffer: ubo,
                            offset: o + 2 * s.align,
                            range: 256,
                        },
                        vk::DescriptorBufferInfo {
                            buffer: ssbo,
                            offset: o,
                            range: 256,
                        },
                        vk::DescriptorBufferInfo {
                            buffer: ssbo,
                            offset: o + s.align,
                            range: 256,
                        },
                        vk::DescriptorBufferInfo {
                            buffer: ssbo,
                            offset: o + 2 * s.align,
                            range: 1024,
                        },
                    ];
                    let w = |b: u32| vk::WriteDescriptorSet::default().dst_binding(b);
                    let cis = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
                    let ub = vk::DescriptorType::UNIFORM_BUFFER;
                    let sb = vk::DescriptorType::STORAGE_BUFFER;
                    let writes = [
                        w(0).descriptor_type(cis).image_info(&ii[0..1]),
                        w(1).descriptor_type(cis).image_info(&ii[1..2]),
                        w(2).descriptor_type(ub).buffer_info(&bi[0..1]),
                        w(3).descriptor_type(ub).buffer_info(&bi[1..2]),
                        w(4).descriptor_type(ub).buffer_info(&bi[2..3]),
                        w(5).descriptor_type(sb).buffer_info(&bi[3..4]),
                        w(6).descriptor_type(sb).buffer_info(&bi[4..5]),
                        w(7).descriptor_type(sb).buffer_info(&bi[5..6]),
                    ];
                    pd.cmd_push_descriptor_set(cb, g, lay, 0, &writes);
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                }
            }
        }
    }
    r.finish().unwrap()
}

/// Records `n` dispatches into a primary.
fn record_dispatches(
    ctx: &Context,
    pool: &mut CommandPool,
    s: &Scene,
    chunk: usize,
    n: usize,
    mode: Mode,
) -> CommandList {
    let mut r = pool.begin_primary().unwrap();
    let c = vk::PipelineBindPoint::COMPUTE;
    let mut push = [0u8; 8];
    match mode {
        Mode::Wrapper => {
            for d in 0..n {
                let k = chunk * n + d;
                if d % 5 == 0 {
                    r.bind_compute(&s.cpipes[(k / 5) % s.cpipes.len()]);
                }
                let o = (k as u64 % 16) * s.align;
                r.push_descriptors(
                    c,
                    &s.clayout,
                    0,
                    &[
                        Descriptor::storage(0, &s.ssbo, o, 1024),
                        Descriptor::uniform(1, &s.ubo, o, 256),
                    ],
                )
                .unwrap();
                push[..4].copy_from_slice(&(k as u32).to_le_bytes());
                push[4..].copy_from_slice(&64u32.to_le_bytes());
                r.push_constants(&s.clayout, 0, &push).unwrap();
                r.dispatch(1, 1, 1).unwrap();
            }
        }
        Mode::Raw => {
            let cb = r.raw();
            let dev = ctx.raw_device();
            let pd = ctx.push_descriptor().unwrap();
            let lay = s.clayout.raw();
            for d in 0..n {
                let k = chunk * n + d;
                // SAFETY (all calls in this block): recording primary outside rendering; live
                // handles; ranges inside the buffers.
                unsafe {
                    if d % 5 == 0 {
                        dev.cmd_bind_pipeline(cb, c, s.cpipes[(k / 5) % s.cpipes.len()].raw());
                    }
                    let o = (k as u64 % 16) * s.align;
                    let bi = [
                        vk::DescriptorBufferInfo {
                            buffer: s.ssbo.raw(),
                            offset: o,
                            range: 1024,
                        },
                        vk::DescriptorBufferInfo {
                            buffer: s.ubo.raw(),
                            offset: o,
                            range: 256,
                        },
                    ];
                    let writes = [
                        vk::WriteDescriptorSet::default()
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&bi[0..1]),
                        vk::WriteDescriptorSet::default()
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(&bi[1..2]),
                    ];
                    pd.cmd_push_descriptor_set(cb, c, lay, 0, &writes);
                    push[..4].copy_from_slice(&(k as u32).to_le_bytes());
                    push[4..].copy_from_slice(&64u32.to_le_bytes());
                    dev.cmd_push_constants(cb, lay, vk::ShaderStageFlags::COMPUTE, 0, &push);
                    dev.cmd_dispatch(cb, 1, 1, 1);
                }
            }
        }
    }
    r.finish().unwrap()
}

enum Job {
    Pass(usize),
    Dispatches(usize),
}

struct FrameTimes {
    wall_ns: f64,
    draw_cpu_ns: f64,
    dispatch_cpu_ns: f64,
    draw_instr: f64,
    dispatch_instr: f64,
    usage: Usage,
}

/// Executes recorded frames: one primary per frame (a rendering instance per pass executing
/// its secondary) plus the dispatch primaries; two frames in flight.
struct Submitter {
    pool: CommandPool,
    in_flight: std::collections::VecDeque<u64>,
    submit_ns: Vec<f64>,
}

impl Submitter {
    fn execute(
        &mut self,
        ctx: &Context,
        s: &Scene,
        lists: Vec<(usize, CommandList)>,
        passes: usize,
    ) {
        while self.in_flight.len() >= 2 {
            let v = self.in_flight.pop_front().unwrap();
            ctx.queue().wait(v, Some(Duration::from_secs(60))).unwrap();
        }
        let mut r = self.pool.begin_primary().unwrap();
        let mut compute = Vec::new();
        let mut secondaries = Vec::with_capacity(1);
        for (i, l) in lists {
            if i < passes {
                r.barrier(
                    &[],
                    &[],
                    &[psvi_vk::ImageBarrier::new(
                        &s.target,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        psvi_vk::MemoryDependency {
                            src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                            src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                            dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                            dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                        },
                    )],
                )
                .unwrap();
                let colors = [psvi_vk::RenderingAttachment::color(
                    &s.target_view,
                    psvi_vk::AttachmentLoad::DontCare,
                )];
                r.begin_rendering_with(&psvi_vk::RenderingDesc::new(EXTENT, &colors).secondaries())
                    .unwrap();
                secondaries.push(l);
                r.execute_from(&mut secondaries).unwrap();
                r.end_rendering();
            } else {
                compute.push(l);
            }
        }
        let mut b = Batch::new().with(r.finish().unwrap());
        for l in compute {
            b.push(l);
        }
        let t0 = Instant::now();
        let v = ctx.queue().submit(b).unwrap();
        self.submit_ns.push(t0.elapsed().as_nanos() as f64);
        self.in_flight.push_back(v);
    }

    fn drain(&mut self, ctx: &Context) {
        while let Some(v) = self.in_flight.pop_front() {
            ctx.queue().wait(v, Some(Duration::from_secs(60))).unwrap();
        }
    }
}

fn frame(
    ctx: &Context,
    pools: &[Mutex<CommandPool>],
    s: &Scene,
    o: &Opts,
    mode: Mode,
    submit: Option<&mut Submitter>,
) -> FrameTimes {
    let inh = RenderingInheritance::color(FMT);
    let chunks = o.dispatches.div_ceil(DISPATCH_CHUNK);
    let jobs: Vec<Job> = (0..o.passes)
        .map(Job::Pass)
        .chain((0..chunks).map(Job::Dispatches))
        .collect();
    let next = AtomicUsize::new(0);
    let draw_ns = Mutex::new(0f64);
    let disp_ns = Mutex::new(0f64);
    let draw_in = Mutex::new(0f64);
    let disp_in = Mutex::new(0f64);
    let barrier = Barrier::new(pools.len() + 1);
    let lists: Mutex<Vec<(usize, CommandList)>> = Mutex::new(Vec::new());
    let usage = Mutex::new(Usage::default());
    let start = std::thread::scope(|sc| {
        for pool in pools {
            let (next, jobs, draw_ns, disp_ns, barrier, inh, lists, draw_in, disp_in, usage) = (
                &next, &jobs, &draw_ns, &disp_ns, &barrier, &inh, &lists, &draw_in, &disp_in,
                &usage,
            );
            sc.spawn(move || {
                let mut pool = pool.lock().unwrap();
                let mut mine = Vec::new();
                let (mut dn, mut pn) = (0f64, 0f64);
                let (mut di, mut pi) = (0f64, 0f64);
                let counter = InstrCounter::new();
                barrier.wait();
                let u0 = thread_usage();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    let i0 = counter.as_ref().map_or(0, InstrCounter::read);
                    let t0 = Instant::now();
                    match *job {
                        Job::Pass(p) => {
                            mine.push((i, record_pass(ctx, &mut pool, inh, s, p, o.draws, mode)));
                            dn += t0.elapsed().as_nanos() as f64;
                            di += (counter.as_ref().map_or(0, InstrCounter::read) - i0) as f64;
                        }
                        Job::Dispatches(c) => {
                            let n = DISPATCH_CHUNK.min(o.dispatches - c * DISPATCH_CHUNK);
                            mine.push((i, record_dispatches(ctx, &mut pool, s, c, n, mode)));
                            pn += t0.elapsed().as_nanos() as f64;
                            pi += (counter.as_ref().map_or(0, InstrCounter::read) - i0) as f64;
                        }
                    }
                }
                let du = thread_usage().minus(u0);
                {
                    let mut u = usage.lock().unwrap();
                    *u = u.plus(du);
                }
                *draw_ns.lock().unwrap() += dn;
                *disp_ns.lock().unwrap() += pn;
                *draw_in.lock().unwrap() += di;
                *disp_in.lock().unwrap() += pi;
                // Unsubmitted lists go straight back to their pools when dropped.
                lists.lock().unwrap().extend(mine);
            });
        }
        barrier.wait();
        Instant::now()
    });
    let wall = start.elapsed();
    let mut lists = lists.into_inner().unwrap();
    if let Some(sub) = submit {
        lists.sort_by_key(|x| x.0);
        sub.execute(ctx, s, lists, o.passes);
    }
    FrameTimes {
        usage: usage.into_inner().unwrap(),
        wall_ns: wall.as_nanos() as f64,
        draw_cpu_ns: draw_ns.into_inner().unwrap() / (o.passes * o.draws) as f64,
        dispatch_cpu_ns: if o.dispatches > 0 {
            disp_ns.into_inner().unwrap() / o.dispatches as f64
        } else {
            0.0
        },
        draw_instr: draw_in.into_inner().unwrap() / (o.passes * o.draws).max(1) as f64,
        dispatch_instr: disp_in.into_inner().unwrap() / o.dispatches.max(1) as f64,
    }
}

fn rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| {
            s.split_whitespace()
                .nth(1)
                .and_then(|x| x.parse::<f64>().ok())
        })
        .map_or(0.0, |pages| pages * 4096.0 / (1024.0 * 1024.0))
}

fn submit_bench(ctx: &Context, n: usize) {
    let mut pool = CommandPool::new(ctx, "bench.submit").unwrap();
    for lists in [1usize, 8] {
        let mut rec_ns = Vec::with_capacity(n);
        let mut sub_ns = Vec::with_capacity(n);
        let mut last = 0;
        for _ in 0..n {
            let t0 = Instant::now();
            let mut b = Batch::new();
            for _ in 0..lists {
                b.push(pool.begin_primary().unwrap().finish().unwrap());
            }
            let t1 = Instant::now();
            last = ctx.queue().submit(b).unwrap();
            let t2 = Instant::now();
            rec_ns.push((t1 - t0).as_nanos() as f64);
            sub_ns.push((t2 - t1).as_nanos() as f64);
        }
        ctx.queue()
            .wait(last, Some(Duration::from_secs(60)))
            .unwrap();
        println!(
            "submit ({lists} empty primar{}): median {:.2} us, mean {:.2} us; begin+finish: median {:.2} us  [{n} submits, pool {:?}]",
            if lists == 1 { "y" } else { "ies" },
            median(&mut sub_ns.clone()) / 1e3,
            sub_ns.iter().sum::<f64>() / n as f64 / 1e3,
            median(&mut rec_ns) / 1e3,
            pool.stats()
        );
    }
}

fn main() {
    let o = opts();
    let real = std::env::var("PSVI_ALLOW_REAL_GPU").is_ok_and(|v| v == "1");
    if !real
        && !std::env::var("VK_DRIVER_FILES")
            .unwrap_or_default()
            .contains("lvp_icd")
    {
        eprintln!(
            "refusing to run: set VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json (lavapipe) or PSVI_ALLOW_REAL_GPU=1"
        );
        std::process::exit(2);
    }
    if SPV_VS.is_empty() || SPV_CS.is_empty() {
        eprintln!("shaders not compiled (glslc missing)");
        std::process::exit(2);
    }
    let ctx = Context::new(&ContextConfig {
        policy: if real {
            DevicePolicy::RealGpuIfAllowed
        } else {
            DevicePolicy::CpuOnly
        },
        validation: false,
        ..ContextConfig::default()
    })
    .expect("context");
    println!(
        "device: {} ({}), validation off, debug markers {}",
        ctx.caps().device_name,
        ctx.caps().device_type,
        if cfg!(debug_assertions) { "on" } else { "off" }
    );
    submit_bench(&ctx, o.submits);
    if o.submit_only {
        return;
    }
    let s = scene(&ctx);
    println!(
        "frame: {} passes x {} draws (bind every 5, 16 B push constants, 8 push descriptors per draw) + {} dispatches (2 push descriptors, 8 B push constants, bind every 5); recording only",
        o.passes, o.draws, o.dispatches
    );
    for &threads in &o.threads {
        let pools: Vec<Mutex<CommandPool>> = (0..threads)
            .map(|t| Mutex::new(CommandPool::new(&ctx, &format!("bench.w{t}")).unwrap()))
            .collect();
        let mut res = Vec::new();
        let mut sub = o.submit.then(|| Submitter {
            pool: CommandPool::new(&ctx, "bench.primary").unwrap(),
            in_flight: std::collections::VecDeque::new(),
            submit_ns: Vec::new(),
        });
        let mut usage_by_mode: Vec<(Mode, Usage, usize)> = Vec::new();
        // Alternating rounds; the minimum per mode is reported (the machine is shared, so the
        // minimum is the least disturbed measurement).
        for &mode in &o.modes {
            let mut walls = Vec::new();
            let mut draws = Vec::new();
            let mut disps = Vec::new();
            let mut ins = (0f64, 0f64);
            let mut usage = Usage::default();
            for f in 0..=o.frames {
                let t = frame(&ctx, &pools, &s, &o, mode, sub.as_mut());
                if f > 0 {
                    usage = usage.plus(t.usage);
                    walls.push(t.wall_ns);
                    draws.push(t.draw_cpu_ns);
                    disps.push(t.dispatch_cpu_ns);
                    ins = (t.draw_instr, t.dispatch_instr);
                }
            }
            usage_by_mode.push((mode, usage, o.frames));
            let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
            res.push((mode, min(&walls), min(&draws), min(&disps), ins.0, ins.1));
        }
        let best = |m: Mode, i: usize| {
            res.iter()
                .filter(|r| r.0 == m)
                .map(|r| [r.1, r.2, r.3, r.4, r.5][i])
                .fold(f64::NAN, f64::min)
        };
        let (rw, rd, rp) = (best(Mode::Raw, 0), best(Mode::Raw, 1), best(Mode::Raw, 2));
        let (ww, wd, wp) = (
            best(Mode::Wrapper, 0),
            best(Mode::Wrapper, 1),
            best(Mode::Wrapper, 2),
        );
        println!(
            "{threads} thread(s): per draw raw {rd:.1} ns, wrapper {wd:.1} ns ({:+.1}%); per dispatch raw {rp:.1} ns, wrapper {wp:.1} ns ({:+.1}%); frame wall raw {:.1} ms, wrapper {:.1} ms; RSS {:.0} MiB",
            (wd / rd - 1.0) * 100.0,
            (wp / rp - 1.0) * 100.0,
            rw / 1e6,
            ww / 1e6,
            rss_mib()
        );
        if let Some(sb) = sub.as_mut() {
            sb.drain(&ctx);
        }
        let ops = (o.passes * o.draws + o.dispatches) as f64;
        for m in [Mode::Raw, Mode::Wrapper] {
            let (n, u) = usage_by_mode
                .iter()
                .filter(|x| x.0 == m)
                .fold((0usize, Usage::default()), |a, x| {
                    (a.0 + x.2, a.1.plus(x.1))
                });
            if n == 0 {
                continue;
            }
            let per = |v: f64| v / n as f64;
            println!(
                "    {:?} threads' rusage per frame: user {:.1} ms, sys {:.1} ms ({:.0}% sys), {:.0} minor faults, {:.0} voluntary / {:.0} involuntary switches; CPU per op {:.0} ns",
                m,
                per(u.user_us) / 1e3,
                per(u.sys_us) / 1e3,
                u.sys_us / (u.user_us + u.sys_us).max(1.0) * 100.0,
                per(u.minflt),
                per(u.vcsw),
                per(u.ivcsw),
                per(u.user_us + u.sys_us) * 1e3 / ops
            );
        }
        if let Some(sb) = &sub {
            let mut v = sb.submit_ns.clone();
            if !v.is_empty() {
                println!(
                    "    frame submit ({} lists): median {:.1} us; pools {:?}",
                    o.dispatches.div_ceil(DISPATCH_CHUNK) + 1,
                    median(&mut v) / 1e3,
                    pools
                        .iter()
                        .map(|p| p.lock().unwrap().stats())
                        .collect::<Vec<_>>()
                );
            }
        }
        let (ri, rpi, wi, wpi) = (
            best(Mode::Raw, 3),
            best(Mode::Raw, 4),
            best(Mode::Wrapper, 3),
            best(Mode::Wrapper, 4),
        );
        if ri > 0.0 || wi > 0.0 {
            println!(
                "    user instructions of the recording threads: per draw raw {ri:.0}, wrapper {wi:.0} ({:+.0}, {:+.1}%); per dispatch raw {rpi:.0}, wrapper {wpi:.0} ({:+.0}, {:+.1}%)",
                wi - ri,
                (wi / ri - 1.0) * 100.0,
                wpi - rpi,
                (wpi / rpi - 1.0) * 100.0
            );
        }
    }
}
