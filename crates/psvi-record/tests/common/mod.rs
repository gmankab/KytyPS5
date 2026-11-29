//! Synthetic harness: no title data. Small GLSL shaders that follow the translated shaders'
//! binding scheme (set 0 = per-stage-group bindings `kind + 58 * group`, set 1 = image heap,
//! 128-byte push block), compiled with glslang at test time, turned into pipelines by
//! psvi-pipeline on the psvi-vk device, and a builder that emits the plan input and the record
//! input in lockstep.
#![allow(dead_code, unsafe_code)]

use std::process::Command;
use std::sync::Arc;

use ash::vk;
use psvi_pipeline::device::{DeviceInfo, PipelineDevice};
use psvi_pipeline::key::GraphicsPipelineKey;
use psvi_pipeline::layout::{self as pl, LayoutLimits, ModuleFacts, PipelineLayoutDesc, Stage};
use psvi_pipeline::vk as pvk;
use psvi_plan::PlanInput;
use psvi_plan::model::{
    Access, AccessKind, Attachment, ImageRange, Layout, OpKind, Range, SyncKind, TargetSet, Usage,
    access_flags, aspect, shader,
};
use psvi_record::input::*;
use psvi_record::pipelines::BoundPipeline;
use psvi_vk::{Context, ContextConfig, DevicePolicy};

// ------------------------------------------------------------------ device

pub fn real_gpu() -> bool {
    std::env::var("PSVI_ALLOW_REAL_GPU").is_ok_and(|v| v == "1")
}

/// Kernel-log check around real-GPU runs (worker rules): returns the offending lines.
pub fn kernel_log_hits() -> Vec<String> {
    let Ok(out) = Command::new("journalctl")
        .args(["-k", "--since", "-2 min", "--no-pager"])
        .output()
    else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| {
            let l = l.to_ascii_lowercase();
            (l.contains("ring") && l.contains("timeout"))
                || l.contains("gpu reset")
                || l.contains("wedged")
        })
        .map(str::to_string)
        .collect()
}

pub fn context(name: &str) -> Option<Context> {
    if real_gpu() {
        let hits = kernel_log_hits();
        assert!(
            hits.is_empty(),
            "kernel log reports GPU trouble before the test: {hits:?}"
        );
    }
    let cfg = ContextConfig {
        app_name: name.into(),
        policy: if real_gpu() {
            DevicePolicy::RealGpuIfAllowed
        } else {
            DevicePolicy::CpuOnly
        },
        validation: std::env::var("PSVI_RECORD_NO_VALIDATION").is_err(),
        print_validation: true,
        sync_validation: std::env::var("PSVI_RECORD_SYNC_VALIDATION").is_ok(),
    };
    match Context::new(&cfg) {
        Ok(c) => {
            eprintln!(
                "device: {} ({})",
                c.caps().device_name,
                c.caps().driver_name
            );
            Some(c)
        }
        Err(e) => {
            eprintln!("SKIP: no Vulkan device: {e}");
            None
        }
    }
}

pub fn after_gpu_check(ctx: &Context) {
    let errs = ctx.validation().error_count();
    if real_gpu() {
        let hits = kernel_log_hits();
        assert!(
            hits.is_empty(),
            "kernel log reports GPU trouble after the test: {hits:?}"
        );
    }
    assert_eq!(
        errs,
        0,
        "validation errors: {:#?}",
        ctx.validation().messages()
    );
}

pub fn pipeline_device(ctx: &Context, heap_capacity: u32) -> Arc<PipelineDevice> {
    let caps = ctx.caps();
    let mut limits = LayoutLimits::unlimited(caps.limits.max_push_descriptors);
    limits.image_heap_capacity = heap_capacity;
    let info = DeviceInfo {
        device_name: caps.device_name.clone(),
        driver_name: caps.driver_name.clone(),
        is_cpu: false,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        pipeline_cache_uuid: [0; 16],
        limits,
        subgroup_size: caps.limits.subgroup_size,
        min_subgroup_size: caps.limits.min_subgroup_size,
        max_subgroup_size: caps.limits.max_subgroup_size,
        required_subgroup_size_stages: 0,
        compute_subgroup_size_control: false,
        fragment_subgroup_size_control: false,
        provoking_vertex_last: false,
        attachment_feedback_loop: false,
        depth_clip_control: false,
        depth_clip_enable: false,
        depth_clamp: false,
        mesh_shader: false,
        graphics_pipeline_library: false,
        gpl_fast_linking: false,
        maintenance5: false,
        max_compute_shared_memory: 32768,
    };
    // SAFETY: the context's device outlives every pipeline object of the tests (the context is
    // dropped last); it enables what these small shaders use.
    unsafe { PipelineDevice::from_external(ctx.raw_device().clone(), info) }
}

// ------------------------------------------------------------------ shaders

pub fn glsl(name: &str, stage: &str, src: &str) -> Vec<u32> {
    let dir = std::env::temp_dir().join(format!("psvi-record-shaders-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let inp = dir.join(format!("{name}.{stage}"));
    let out = dir.join(format!("{name}.{stage}.spv"));
    std::fs::write(&inp, src).unwrap();
    let st = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3", "-o"])
        .arg(&out)
        .arg(&inp)
        .output()
        .expect("glslangValidator (package glslang) is needed for these tests");
    assert!(
        st.status.success(),
        "glslang {name}: {}",
        String::from_utf8_lossy(&st.stdout)
    );
    let b = std::fs::read(&out).unwrap();
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Push block (words): rect, color, depth bits, mode (0: 6-vertex list, 1: quad), tex, ox, oy.
const PUSH: &str = "layout(push_constant) uniform P { uint rect; uint color; float depth; uint mode; uint tex; int ox; int oy; } pc;";

pub fn vs_src() -> String {
    format!(
        "#version 450\n{PUSH}\n\
layout(set=0, binding=0, std430) readonly buffer R {{ vec4 rects[]; }};\n\
void main() {{\n\
  vec4 r = rects[pc.rect];\n\
  uint v = pc.mode == 1u ? uint(gl_VertexIndex) % 4u : uint(gl_VertexIndex) % 6u;\n\
  vec2 c;\n\
  if (pc.mode == 1u) {{ c = (v == 0u) ? r.xy : (v == 1u) ? r.zy : (v == 2u) ? r.zw : r.xw; }}\n\
  else {{ c = (v == 0u) ? r.xy : (v == 1u) ? r.zy : (v == 2u) ? r.zw : (v == 3u) ? r.xy : (v == 4u) ? r.zw : r.xw; }}\n\
  gl_Position = vec4(c / 32.0 - 1.0, pc.depth, 1.0);\n\
}}\n"
    )
}

pub fn fs_src() -> String {
    format!(
        "#version 450\n{PUSH}\n\
layout(set=0, binding=58, std430) readonly buffer C {{ vec4 colors[]; }};\n\
layout(location=0) out vec4 o;\n\
void main() {{ o = colors[pc.color]; }}\n"
    )
}

pub fn fs_tex_src(heap: u32) -> String {
    format!(
        "#version 450\n{PUSH}\n\
layout(set=0, binding=58, std430) readonly buffer C {{ vec4 colors[]; }};\n\
layout(set=0, binding=109) uniform sampler smp;\n\
layout(set=1, binding=0) uniform texture2D heap[{heap}];\n\
layout(location=0) out vec4 o;\n\
void main() {{ o = texelFetch(sampler2D(heap[pc.tex], smp), ivec2(gl_FragCoord.xy) - ivec2(pc.ox, pc.oy), 0); }}\n"
    )
}

pub fn cs_src() -> String {
    "#version 450\nlayout(local_size_x = 1) in;\n\
layout(push_constant) uniform P { uint vcount; uint first; } pc;\n\
layout(set=0, binding=0, std430) buffer A { uint args[]; };\n\
void main() { args[0] = pc.vcount; args[1] = 1u; args[2] = pc.first; args[3] = 0u; }\n"
        .to_string()
}

fn facts(id: u64, stage: Stage, kinds: &[(u32, u32)], heap: bool) -> ModuleFacts {
    let mut counts = vec![0u32; pl::BINDING_KIND_COUNT];
    let mut mask = 0u64;
    for &(k, n) in kinds {
        counts[k as usize] = n;
        mask |= 1 << k;
    }
    ModuleFacts {
        module_id: id,
        shader_hash: id,
        stage,
        wave_size: 0,
        descriptor_counts: counts,
        descriptor_mask: mask,
        info_flags: if heap {
            pl::info_bits::USES_IMAGE_HEAP
        } else {
            0
        },
        mesh_task: false,
        vertex_fetch_components: Vec::new(),
        param_export_mask: 0,
        rect_parameter_count: 0,
        push_data_start_dword: 0,
        shader_data_dwords: 0,
    }
}

/// The modules of the harness.
pub struct Modules {
    pub bvs: Arc<pvk::ShaderModule>,
    pub bfs: Arc<pvk::ShaderModule>,
    pub bcs: Arc<pvk::ShaderModule>,
    pub vs: Arc<pvk::ShaderModule>,
    pub fs: Arc<pvk::ShaderModule>,
    pub fs_tex: Arc<pvk::ShaderModule>,
    pub cs: Arc<pvk::ShaderModule>,
}

pub const HEAP: u32 = 16;

impl Modules {
    pub fn new(dev: &Arc<PipelineDevice>) -> Modules {
        let m = |id, st, kinds: &[(u32, u32)], heap, words: Vec<u32>| {
            Arc::new(pvk::ShaderModule::new(dev, &words, facts(id, st, kinds, heap)).unwrap())
        };
        Modules {
            bvs: m(
                11,
                Stage::Vertex,
                &[(pl::KIND_BUFFERS, 4)],
                false,
                glsl("bench", "vert", &bench_vs()),
            ),
            bfs: m(
                12,
                Stage::Pixel,
                &[(pl::KIND_BUFFERS, 4), (pl::KIND_SAMPLERS, 1)],
                true,
                glsl("bench", "frag", &bench_fs(HEAP)),
            ),
            bcs: m(
                13,
                Stage::Compute,
                &[(pl::KIND_BUFFERS, 4)],
                false,
                glsl("bench", "comp", &bench_cs()),
            ),
            vs: m(
                1,
                Stage::Vertex,
                &[(pl::KIND_BUFFERS, 1)],
                false,
                glsl("rect", "vert", &vs_src()),
            ),
            fs: m(
                2,
                Stage::Pixel,
                &[(pl::KIND_BUFFERS, 1)],
                false,
                glsl("color", "frag", &fs_src()),
            ),
            fs_tex: m(
                3,
                Stage::Pixel,
                &[(pl::KIND_BUFFERS, 1), (pl::KIND_SAMPLERS, 1)],
                true,
                glsl("tex", "frag", &fs_tex_src(HEAP)),
            ),
            cs: m(
                4,
                Stage::Compute,
                &[(pl::KIND_BUFFERS, 1)],
                false,
                glsl("args", "comp", &cs_src()),
            ),
        }
    }
}

/// A built pipeline (keeps its Vulkan objects).
pub struct Built {
    pub p: pvk::Pipeline,
}

impl psvi_record::pipelines::AsBound for Built {
    fn bound(&self) -> BoundPipeline {
        let d = &self.p.layout.desc;
        BoundPipeline {
            raw: self.p.raw(),
            layout: self.p.layout.raw(),
            bind_point: self.p.bind_point,
            push_stages: vk::ShaderStageFlags::from_raw(d.push_stages),
            set0_push: d.push_descriptor,
            uses_heap: d.uses_image_heap,
            set0_layout: self.p.layout.set0(),
        }
    }
}

/// What to build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pipe {
    /// Colour rects; `depth`: the pass has the depth target.
    Rect {
        depth: bool,
    },
    Tex {
        depth: bool,
    },
    Compute,
    /// Benchmark shaders: 4 buffers per stage, a sampler and the heap; `colors` targets.
    Bench {
        colors: u8,
        depth: bool,
    },
    BenchCompute,
}

/// Benchmark vertex shader: 4 storage buffers (the translator's buffer array shape).
pub fn bench_vs() -> String {
    format!(
        "#version 450\n{PUSH}\nlayout(set=0, binding=0, std430) readonly buffer R {{ vec4 v[]; }} rb[4];\n\
void main() {{ gl_Position = rb[0].v[gl_VertexIndex] + rb[1].v[0] + rb[2].v[0] + rb[3].v[0]; }}\n"
    )
}

pub fn bench_fs(heap: u32) -> String {
    format!(
        "#version 450\n{PUSH}\nlayout(set=0, binding=58, std430) readonly buffer C {{ vec4 v[]; }} cb[4];\n\
layout(set=0, binding=109) uniform sampler smp;\nlayout(set=1, binding=0) uniform texture2D heap[{heap}];\n\
layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; layout(location=2) out vec4 o2; layout(location=3) out vec4 o3;\n\
void main() {{ vec4 c = cb[0].v[pc.color] + cb[1].v[0] + cb[2].v[0] + cb[3].v[0] + texture(sampler2D(heap[pc.tex], smp), gl_FragCoord.xy); o0 = c; o1 = c; o2 = c; o3 = c; }}\n"
    )
}

pub fn bench_cs() -> String {
    "#version 450\nlayout(local_size_x = 64) in;\nlayout(set=0, binding=0, std430) buffer A { vec4 v[]; } b[4];\n\
void main() { b[0].v[gl_GlobalInvocationID.x] = b[1].v[0] + b[2].v[0] + b[3].v[0]; }\n".to_string()
}

pub fn build(
    dev: &Arc<PipelineDevice>,
    m: &Modules,
    p: Pipe,
    optimize: bool,
) -> Result<Built, String> {
    let limits = dev.info().limits;
    match p {
        Pipe::Compute => {
            let desc =
                PipelineLayoutDesc::build(&[&m.cs.facts], &limits).map_err(|e| e.to_string())?;
            let l = Arc::new(pvk::Layout::new(dev, desc).map_err(|e| e.to_string())?);
            let (p, _) = pvk::create_compute(dev, &l, &m.cs, vk::PipelineCache::null(), optimize)
                .map_err(|e| e.to_string())?;
            Ok(Built { p })
        }
        Pipe::BenchCompute => {
            let desc =
                PipelineLayoutDesc::build(&[&m.bcs.facts], &limits).map_err(|e| e.to_string())?;
            let l = Arc::new(pvk::Layout::new(dev, desc).map_err(|e| e.to_string())?);
            let (p, _) = pvk::create_compute(dev, &l, &m.bcs, vk::PipelineCache::null(), optimize)
                .map_err(|e| e.to_string())?;
            Ok(Built { p })
        }
        Pipe::Bench { colors, depth } => {
            let desc = PipelineLayoutDesc::build(&[&m.bvs.facts, &m.bfs.facts], &limits)
                .map_err(|e| e.to_string())?;
            let l = Arc::new(pvk::Layout::new(dev, desc).map_err(|e| e.to_string())?);
            let mut key = GraphicsPipelineKey {
                stage_ids: [m.bvs.facts.module_id, 0, 0, m.bfs.facts.module_id],
                ..Default::default()
            };
            for c in 0..colors as usize {
                key.rendering.color_formats[c] = vk::Format::R8G8B8A8_UNORM.as_raw();
                key.static_params.color_mask[c] = 0xf;
            }
            key.rendering.color_count = u32::from(colors);
            if depth {
                key.rendering.depth_format = vk::Format::D32_SFLOAT.as_raw();
            }
            key.static_params.topology = vk::PrimitiveTopology::TRIANGLE_LIST.as_raw();
            let (p, _) = pvk::create_graphics(
                dev,
                &l,
                &key,
                [Some(&m.bvs), None, None, Some(&m.bfs)],
                &[],
                vk::PipelineCache::null(),
                optimize,
            )
            .map_err(|e| e.to_string())?;
            Ok(Built { p })
        }
        Pipe::Rect { depth } | Pipe::Tex { depth } => {
            let fs = if matches!(p, Pipe::Tex { .. }) {
                &m.fs_tex
            } else {
                &m.fs
            };
            let desc = PipelineLayoutDesc::build(&[&m.vs.facts, &fs.facts], &limits)
                .map_err(|e| e.to_string())?;
            let l = Arc::new(pvk::Layout::new(dev, desc).map_err(|e| e.to_string())?);
            let mut key = GraphicsPipelineKey {
                stage_ids: [m.vs.facts.module_id, 0, 0, fs.facts.module_id],
                ..Default::default()
            };
            key.rendering.color_formats[0] = vk::Format::R8G8B8A8_UNORM.as_raw();
            key.rendering.color_count = 1;
            if depth {
                key.rendering.depth_format = vk::Format::D32_SFLOAT.as_raw();
            }
            key.static_params.topology = vk::PrimitiveTopology::TRIANGLE_LIST.as_raw();
            key.static_params.color_mask[0] = 0xf;
            let (p, _) = pvk::create_graphics(
                dev,
                &l,
                &key,
                [Some(&m.vs), None, None, Some(fs)],
                &[],
                vk::PipelineCache::null(),
                optimize,
            )
            .map_err(|e| e.to_string())?;
            Ok(Built { p })
        }
    }
}

/// A fixed set of ready pipelines (key = index).
pub struct FixedSource(pub Vec<Arc<Built>>);

impl psvi_record::pipelines::PipelineSource for FixedSource {
    fn resolve(
        &self,
        key: PipelineKey,
    ) -> (
        psvi_record::pipelines::Slot,
        Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) {
        use psvi_record::pipelines::AsBound;
        match self.0.get(key as usize) {
            Some(b) => (
                psvi_record::pipelines::Slot::Ready(b.bound()),
                Some(b.clone() as Arc<dyn std::any::Any + Send + Sync>),
            ),
            None => (psvi_record::pipelines::Slot::SafeLane, None),
        }
    }
}

// ------------------------------------------------------------------ frame builder

pub const W: u32 = 64;
pub const H: u32 = 64;

/// Builds the plan input and the record input op by op.
#[derive(Default)]
pub struct Builder {
    pub pin: PlanInput,
    pub rin: RecordInput,
}

pub fn buf(res: u32, kind: AccessKind, usage: Usage, sh: u8, cpu: bool, len: u64) -> Access {
    Access {
        res,
        range: Range::Buffer { offset: 0, len },
        kind,
        usage,
        shader: sh,
        flags: if cpu { access_flags::CPU_ONLY } else { 0 },
    }
}

pub fn img(res: u32, r: ImageRange, kind: AccessKind, usage: Usage, sh: u8) -> Access {
    Access {
        res,
        range: Range::Image(r),
        kind,
        usage,
        shader: sh,
        flags: 0,
    }
}

impl Builder {
    pub fn target(&mut self, color: u32, depth: Option<u32>) -> u32 {
        let mut t = TargetSet::default();
        t.color[0] = Some(Attachment {
            res: color,
            range: ImageRange::color(0, 1),
            resolve: None,
        });
        t.depth = depth.map(|d| Attachment {
            res: d,
            range: ImageRange::depth(),
            resolve: None,
        });
        self.pin.targets.push(t);
        (self.pin.targets.len() - 1) as u32
    }
    pub fn define(&mut self, res: u32) {
        self.pin.push(
            OpKind::Define {
                res,
                layout: Layout::Undefined,
                init: false,
            },
            0,
            None,
            &[],
        );
        self.rin.ops.push(RecOp::None);
    }
    pub fn op(&mut self, kind: OpKind, acc: &[Access], r: RecOp) -> u32 {
        self.pin.push(kind, 0, None, acc);
        self.rin.ops.push(r);
        (self.rin.ops.len() - 1) as u32
    }
    pub fn label(&mut self, address: u64, value: u64) {
        self.op(
            OpKind::Sync(SyncKind::Label {
                value,
                urgent: true,
            }),
            &[],
            RecOp::Label { address, value },
        );
    }
    pub fn clear_color(&mut self, res: u32, c: [f32; 4]) {
        let r = ImageRange::color(0, 1);
        self.op(
            OpKind::Clear { value: 0 },
            &[img(res, r, AccessKind::Write, Usage::TransferDst, 0)],
            RecOp::Clear(Clear {
                res,
                value: ClearValue::ColorF32(c),
                aspects: aspect::COLOR,
                mip_base: 0,
                mip_count: 1,
                layer_base: 0,
                layer_count: 1,
                offset: 0,
                size: 0,
            }),
        );
    }
    pub fn clear_depth(&mut self, res: u32, d: f32) {
        self.op(
            OpKind::Clear { value: 1 },
            &[img(
                res,
                ImageRange::depth(),
                AccessKind::Write,
                Usage::TransferDst,
                0,
            )],
            RecOp::Clear(Clear {
                res,
                value: ClearValue::DepthStencil {
                    depth: d,
                    stencil: 0,
                },
                aspects: aspect::DEPTH,
                mip_base: 0,
                mip_count: 1,
                layer_base: 0,
                layer_count: 1,
                offset: 0,
                size: 0,
            }),
        );
    }
    pub fn copy(&mut self, acc: &[Access], c: Copy) {
        self.op(OpKind::Copy, acc, RecOp::Copy(c));
    }
    pub fn state(&mut self, depth: bool) -> u32 {
        if self.rin.viewports.is_empty() {
            self.rin.viewports.push(Viewport {
                x: 0.0,
                y: 0.0,
                width: W as f32,
                height: H as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            });
            self.rin.scissors.push(Rect {
                x: 0,
                y: 0,
                width: W,
                height: H,
            });
        }
        let s = DrawState {
            viewports: Span { start: 0, len: 1 },
            depth_test: depth,
            depth_write: depth,
            depth_compare: vk::CompareOp::LESS.as_raw() as u8,
            ..Default::default()
        };
        self.rin.states.push(s);
        (self.rin.states.len() - 1) as u32
    }
    pub fn descs(&mut self, d: &[Desc]) -> Span {
        let s = Span {
            start: self.rin.descs.len() as u32,
            len: d.len() as u32,
        };
        self.rin.descs.extend_from_slice(d);
        s
    }
    pub fn push_words(&mut self, w: &[u32]) -> Span {
        let s = Span {
            start: self.rin.push.len() as u32,
            len: w.len() as u32,
        };
        self.rin.push.extend_from_slice(w);
        s
    }
    pub fn pipeline(&mut self, key: PipelineKey) -> u32 {
        self.rin.pipelines.push(key);
        (self.rin.pipelines.len() - 1) as u32
    }
}

// ------------------------------------------------------------------ CPU golden

/// A rect in pixels `[x0, x1) x [y0, y1)`.
#[derive(Clone, Copy, Debug)]
pub struct PxRect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl PxRect {
    pub fn to_vec4(self) -> [f32; 4] {
        [
            self.x0 as f32,
            self.y0 as f32,
            self.x1 as f32,
            self.y1 as f32,
        ]
    }
}

/// RGBA8 image with optional depth buffer.
pub struct Golden {
    pub rgba: Vec<u8>,
    pub depth: Vec<f32>,
}

impl Golden {
    pub fn new(clear: [u8; 4]) -> Golden {
        Golden {
            rgba: clear.repeat((W * H) as usize),
            depth: vec![1.0; (W * H) as usize],
        }
    }
    pub fn rect(&mut self, r: PxRect, depth: Option<f32>, color: impl Fn(u32, u32) -> [u8; 4]) {
        for y in r.y0..r.y1.min(H) {
            for x in r.x0..r.x1.min(W) {
                let i = (y * W + x) as usize;
                if let Some(d) = depth {
                    if d >= self.depth[i] {
                        continue;
                    }
                    self.depth[i] = d;
                }
                self.rgba[i * 4..i * 4 + 4].copy_from_slice(&color(x, y));
            }
        }
    }
}

pub fn unorm(c: [f32; 4]) -> [u8; 4] {
    c.map(|v| (v * 255.0).round() as u8)
}

/// Deterministic small generator.
pub struct Lcg(pub u64);
impl Lcg {
    pub fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    pub fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

pub fn shader_pre() -> u8 {
    shader::PRE_RASTER
}
pub fn shader_frag() -> u8 {
    shader::FRAGMENT
}

/// psvi-compile's service as a pipeline source (test glue; hosts have their own): key `k` is
/// request `requests[k]`; the service applies its first-seen policy.
pub struct ServiceSource<'s, C: psvi_compile::service::Compiler>
where
    C::Output: psvi_record::pipelines::AsBound,
{
    pub service: &'s psvi_compile::service::Service<C>,
    pub requests: Vec<C::Request>,
}

impl<C: psvi_compile::service::Compiler> psvi_record::pipelines::PipelineSource
    for ServiceSource<'_, C>
where
    C::Output: psvi_record::pipelines::AsBound,
{
    fn resolve(
        &self,
        key: u64,
    ) -> (
        psvi_record::pipelines::Slot,
        Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    ) {
        use psvi_compile::service::DrawDecision;
        use psvi_record::pipelines::{AsBound, Slot};
        let Some(req) = self.requests.get(key as usize) else {
            return (Slot::SafeLane, None);
        };
        match self.service.for_draw(req.clone()) {
            DrawDecision::Use(p) => {
                let b = p.bound();
                (
                    Slot::Ready(b),
                    Some(p as std::sync::Arc<dyn std::any::Any + Send + Sync>),
                )
            }
            DrawDecision::Skip => (Slot::Skip, None),
            DrawDecision::SafeLane(_) => (Slot::SafeLane, None),
        }
    }
}
