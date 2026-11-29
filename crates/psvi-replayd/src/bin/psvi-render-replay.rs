//! Offline replay of a reference capture through the SHARED rendering path
//! (`psvi_backend::render::Renderer`), for equivalence with the offline harness and for
//! measurements.
//!
//! `psvi-render-replay --trace <dir> --oracle <dir> [--capture <dir>] (--frame F | --pass N)
//! [--compare 1,4,5] [--unit pass|frame] [--out <dir>] [--no-gpu] [--no-validation]`
//!
//! Inputs: the same scan + resolve drive the harness uses (psvi-firstpix `drive`, late memory
//! for GPU-dependent walks, no image heap), the shader store from `PSVI_SHADER_STORE`. Every op
//! goes through the renderer; the harness-only parts stay here: the module-equality refusal
//! against the reference (GPU rule 1), seeds (frame mode: the capture's GPU state at the window
//! start; single-pass mode: earlier golden pass images), readbacks compared with the golden
//! pass images (byte equality plus the harness's metrics).
//!
//! GPU (`PSVI_ALLOW_REAL_GPU=1`; run under `flock ~/.psvi-gpu.lock`): kernel log checked before
//! and after, validation on unless `--no-validation`, pre-submit log `<out>/presubmit.log`,
//! VRAM checked after every unit (stop above 12 GiB).

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ash::vk;
use psvi_backend::render::{
    DeviceConfig, DeviceHalf, GpuDependentPolicy, LowerConfig, ModuleSource, OpIn, PipelineDesc,
    PipelineRequests, RegFacts, Renderer, SeedImage, Seeds,
};
use psvi_compile::service::{BuildMode, Compiler};
use psvi_compile::store::{BuiltPipeline, DriverCacheConfig, PipelineRequest, StoreCompiler};
use psvi_pipeline::bind_facts::{BindFacts, BufferFact, ImageFact, SamplerFact};
use psvi_record::bind::GuestRead;
use psvi_record::lower::DbRegs;
use psvi_record::pipelines::{PipelineSource, Slot, bound_from_built};
use psvi_trace::Trace;
use psvi_trace::gold::{Aspect, DataStatus, GoldenTarget, ImageQuery, PassKind, Role};

const USAGE: &str = "usage: psvi-render-replay --trace <dir> --oracle <dir> [--capture <dir>] (--frame F [--last N] | --pass N) [--compare 1,4,5] [--unit pass|frame] [--out <dir>] [--no-gpu] [--no-validation]";
const VRAM_REFUSE: u64 = 12 << 30;

struct Mem<'a, 'c>(&'a psvi_guestmap::GuestMap<'c>);
impl GuestRead for Mem<'_, '_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        self.0.read(addr, out)
    }
}

/// Binding facts from the shader store (the translator's module views).
struct StoreFacts<'s> {
    store: &'s psvi_shader::Store,
    cache: RefCell<HashMap<u64, Option<Arc<BindFacts>>>>,
}

fn facts_of(id: u64, m: &psvi_shader::Module) -> Option<BindFacts> {
    let i = m.info().ok()?;
    Some(BindFacts {
        module_id: id,
        shader_hash: i.shader_hash,
        stage: i.stage,
        user_data_base: i.user_data_base,
        info_flags: i.info_flags,
        has_address_writes: i.has_address_writes != 0,
        mesh_task: i.mesh_task != 0,
        vertex_offset_sgpr: i.vertex_offset_sgpr,
        instance_offset_sgpr: i.instance_offset_sgpr,
        descriptor_counts: i.descriptor_counts.to_vec(),
        descriptor_mask: i.descriptor_mask,
        push_data_start_dword: i.push_data_start_dword,
        memory_offset_dword: i.memory_offset_dword,
        shader_data_dwords: i.shader_data_dwords,
        buffers: m
            .buffers()
            .iter()
            .map(|b| BufferFact {
                descriptor_index: b.descriptor_index,
                flags: b.flags,
                max_byte_extent: b.max_byte_extent,
                packed_stride: b.packed_stride,
                indirect_root: b.indirect_root,
            })
            .collect(),
        images: m
            .images()
            .iter()
            .map(|x| ImageFact {
                descriptor_index: x.descriptor_index,
                binding_kind: x.binding_kind,
                resource_class: x.resource_class,
                numeric_class: x.numeric_class,
                dimension: x.dimension,
                mip_mode: x.mip_mode,
                mip_count: x.mip_count,
                flags: x.flags,
            })
            .collect(),
        samplers: m
            .samplers()
            .iter()
            .map(|s| SamplerFact {
                snapshot_index: s.snapshot_index,
                flags: s.flags,
            })
            .collect(),
        user_data_registers: m.user_data_registers().to_vec(),
        rect: m
            .rect_parameters()
            .iter()
            .map(|r| (r.input_location, r.output_location, r.flat != 0))
            .collect(),
    })
}

impl ModuleSource for StoreFacts<'_> {
    fn facts(&self, id: u64) -> Option<Arc<BindFacts>> {
        if let Some(f) = self.cache.borrow().get(&id) {
            return f.clone();
        }
        let f = self
            .store
            .find_module(id)
            .ok()
            .and_then(|i| self.store.load_module(i).ok())
            .and_then(|m| facts_of(id, &m))
            .map(Arc::new);
        self.cache.borrow_mut().insert(id, f.clone());
        f
    }
}

/// Pipelines: descriptions interned to keys; built through psvi-compile's store compiler on
/// first resolve (policy Wait: identical output).
struct Pipes {
    reqs: Mutex<Vec<PipelineRequest>>,
    compiler: Option<Mutex<StoreCompiler>>,
    built: Mutex<HashMap<u64, Arc<BuiltPipeline>>>,
    failed: Mutex<Vec<String>>,
}

impl PipelineRequests for Pipes {
    fn request(&self, d: &PipelineDesc) -> u64 {
        let r = match d {
            PipelineDesc::Graphics { key, rect } => {
                psvi_firstpix::pipes::graphics_request(**key, rect)
            }
            PipelineDesc::Compute { module_id } => {
                psvi_firstpix::pipes::compute_request(*module_id)
            }
        };
        let mut v = self.reqs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = v.iter().position(|x| *x == r) {
            return i as u64;
        }
        v.push(r);
        v.len() as u64 - 1
    }
}

impl PipelineSource for Pipes {
    fn resolve(&self, key: u64) -> (Slot, Option<Arc<dyn std::any::Any + Send + Sync>>) {
        if let Some(b) = self.built.lock().ok().and_then(|m| m.get(&key).cloned()) {
            return (Slot::Ready(bound_from_built(&b)), Some(b));
        }
        let Some(req) = self
            .reqs
            .lock()
            .ok()
            .and_then(|v| v.get(key as usize).cloned())
        else {
            return (Slot::SafeLane, None);
        };
        let Some(c) = &self.compiler else {
            return (Slot::SafeLane, None);
        };
        let r = c.lock().map_err(|_| "poisoned".to_string()).and_then(|c| {
            c.compile(&req, BuildMode::Optimized)
                .map_err(|e| format!("{e:?}"))
        });
        match r {
            Ok(b) => {
                let b = Arc::new(b);
                if let Ok(mut m) = self.built.lock() {
                    m.insert(key, Arc::clone(&b));
                }
                (Slot::Ready(bound_from_built(&b)), Some(b))
            }
            Err(e) => {
                if let Ok(mut f) = self.failed.lock() {
                    f.push(format!("pipeline {key}: {e}"));
                }
                (Slot::SafeLane, None)
            }
        }
    }
}

/// Seeds from the trace: frame mode = GPU state at the window start; single-pass mode also the
/// latest earlier golden pass image.
struct TraceSeeds<'t> {
    trace: &'t Trace,
    /// (chain pass number, target) of every golden target of the run.
    targets: Vec<(u32, GoldenTarget)>,
    frame_mode: bool,
    first_pass: u32,
}

impl Seeds for TraceSeeds<'_> {
    fn texture(&self, address: u64, width: u32, height: u32) -> Option<SeedImage> {
        let gold = self.trace.gold();
        if !self.frame_mode {
            for p in gold
                .passes()
                .iter()
                .rev()
                .filter(|p| p.pass < self.first_pass && p.kind == PassKind::Pass)
            {
                if let Some(t) = p.targets.iter().find(|t| {
                    t.guest_address == address
                        && t.layout.width == width
                        && t.layout.height == height
                        && t.status == DataStatus::Ok
                        && t.data.is_some()
                        && t.aspect != Aspect::Stencil
                }) && let Some(b) = self.trace.golden_bytes(&t.data)
                {
                    println!(
                        "  seed: texture {address:#x} {width}x{height} from golden pass {} (vk {})",
                        p.pass, t.format
                    );
                    return Some(SeedImage {
                        format: vk::Format::from_raw(t.format as i32),
                        extent: [width, height, 1],
                        layers: 1,
                        volume: false,
                        levels: vec![(0, 1, [width, height, 1], b.to_vec())],
                    });
                }
            }
        }
        let q = ImageQuery {
            width: Some(width),
            height: Some(height),
            ..Default::default()
        };
        for m in gold.lookup(address, &q) {
            if !m.mismatches.is_empty() {
                continue;
            }
            let img = &gold.gpu_images()[m.index];
            let f = vk::Format::from_raw(img.backing.format as i32);
            let asp = if psvi_backend::render::tex::format_aspects(f) == psvi_record::aspect::COLOR
            {
                Aspect::Color
            } else {
                Aspect::Depth
            };
            let mut levels = Vec::new();
            for l in 0..img.backing.levels.max(1) {
                let Some(s) = img.subresource(asp, l, 0) else {
                    break;
                };
                if s.status != DataStatus::Ok {
                    break;
                }
                let Some(b) = self.trace.gpu_state_bytes(&s.data) else {
                    break;
                };
                levels.push((
                    s.layout.base_layer,
                    s.layout.layers.max(1),
                    [s.layout.width, s.layout.height, s.layout.depth.max(1)],
                    b.to_vec(),
                ));
            }
            if levels.is_empty() {
                continue;
            }
            return Some(SeedImage {
                format: f,
                extent: [
                    img.backing.width,
                    img.backing.height,
                    img.backing.depth.max(1),
                ],
                layers: img.backing.layers.max(1),
                volume: img.backing.image_type == 2,
                levels,
            });
        }
        None
    }

    fn target_start(&self, address: u64, width: u32, height: u32, aspect: u8) -> Option<Vec<u8>> {
        let want = if aspect == psvi_record::aspect::STENCIL {
            Aspect::Stencil
        } else if aspect == psvi_record::aspect::DEPTH {
            Aspect::Depth
        } else {
            Aspect::Color
        };
        let (pass, t) = self.targets.iter().find(|(_, t)| {
            t.guest_address == address
                && t.layout.width == width
                && t.layout.height == height
                && t.aspect == want
        })?;
        let (src, tex) = psvi_firstpix::gold::start(self.trace, *pass, t, self.frame_mode);
        println!(
            "  seed: target {address:#x} {width}x{height} aspect {aspect}: start {src:?} ({} bytes)",
            tex.as_ref().map_or(0, |t| t.bytes.len())
        );
        if let (Some(d), Some(t)) = (std::env::var_os("PSVI_RENDER_DUMP_SEEDS"), &tex) {
            let _ = std::fs::write(
                std::path::Path::new(&d).join(format!("start-{address:x}-{aspect}.raw")),
                t.bytes,
            );
        }
        // Undefined starts are zero (the renderer clears to zero).
        tex.map(|t| t.bytes.to_vec())
    }
}

fn plan_aspect(a: Aspect) -> u8 {
    match a {
        Aspect::Depth => psvi_record::aspect::DEPTH,
        Aspect::Stencil => psvi_record::aspect::STENCIL,
        _ => psvi_record::aspect::COLOR,
    }
}

#[allow(clippy::too_many_lines)]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |n: &str| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let flag = |n: &str| args.iter().any(|a| a == n);
    let (Some(trace_dir), Some(oracle_dir)) = (
        arg("--trace").map(PathBuf::from),
        arg("--oracle").map(PathBuf::from),
    ) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let fail = |w: &str, e: String| {
        eprintln!("{w}: {e}");
        ExitCode::FAILURE
    };
    let trace = match Trace::open(&trace_dir) {
        Ok(t) => t,
        Err(e) => return fail("trace", e.to_string()),
    };
    let frame: Option<u32> = arg("--frame").and_then(|v| v.parse().ok());
    let single: Option<u32> = arg("--pass").and_then(|v| v.parse().ok());
    let last_pass: u32 = arg("--last")
        .and_then(|v| v.parse().ok())
        .unwrap_or(u32::MAX);
    let chain: Vec<psvi_trace::gold::GoldenPass> = trace
        .gold()
        .passes()
        .iter()
        .filter(|p| {
            p.kind == PassKind::Pass
                && p.pass <= last_pass
                && match (frame, single) {
                    (Some(f), _) => p.frame == f,
                    (None, Some(n)) => p.pass == n,
                    _ => false,
                }
        })
        .cloned()
        .collect();
    if chain.is_empty() {
        eprintln!("{USAGE}\nno golden passes selected");
        return ExitCode::from(2);
    }
    let compare: Vec<u32> = match arg("--compare") {
        Some(s) => s.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        None => chain.iter().map(|c| c.pass).collect(),
    };
    let per_frame = arg("--unit").as_deref() == Some("frame");
    let no_gpu = flag("--no-gpu");
    let out = arg("--out").map(PathBuf::from);
    if let Some(o) = &out {
        let _ = std::fs::create_dir_all(o);
    }
    let cap_dir = arg("--capture")
        .map(PathBuf::from)
        .or_else(|| oracle_dir.parent().map(PathBuf::from));
    let Some(cap_dir) = cap_dir else {
        eprintln!("--capture needed");
        return ExitCode::from(2);
    };
    let Some(store_dir) = std::env::var_os("PSVI_SHADER_STORE").map(PathBuf::from) else {
        eprintln!("set PSVI_SHADER_STORE");
        return ExitCode::from(2);
    };
    if !psvi_shader::available() {
        eprintln!("psvi-shader built against the stub: set KYTY_SHADER_LIB_DIR at build time");
        return ExitCode::from(2);
    }
    let _ = psvi_shader::init(false, true);
    let cap = match psvi_capture::Capture::open(&cap_dir) {
        Ok(c) => c,
        Err(e) => return fail("capture", e.to_string()),
    };
    let oracle = match psvi_oracle::OracleDump::open(&oracle_dir) {
        Ok(o) => o,
        Err(e) => return fail("oracle", e.to_string()),
    };
    let programs = match psvi_resolve::programs::Programs::open(&store_dir) {
        Ok(p) => p,
        Err(e) => return fail("store", e.to_string()),
    };
    let ops_range = chain[0].ops().start..chain[chain.len() - 1].ops().end;
    println!(
        "render-replay: {} golden passes {}..={} (oracle ops {}..{}), unit per {}, {}",
        chain.len(),
        chain[0].pass,
        chain[chain.len() - 1].pass,
        ops_range.start,
        ops_range.end,
        if per_frame { "frame" } else { "pass" },
        if no_gpu {
            "dry run (no device)"
        } else {
            "device"
        }
    );
    // ---- the harness's drive (scan + resolve, late memory; no image heap) ----
    let t = Instant::now();
    let driven = match psvi_firstpix::drive::drive(
        &cap,
        &oracle.ops,
        ops_range.clone(),
        &programs,
        true,
        None,
        true,
    ) {
        Ok(d) => d,
        Err(e) => return fail("drive", e.to_string()),
    };
    let drive_s = t.elapsed().as_secs_f64();
    println!(
        "drive: {:.1} s, {} ops resolved in the window",
        drive_s,
        driven.ops.len()
    );
    let mem = Mem(&driven.map);
    let facts = StoreFacts {
        store: programs.store(),
        cache: RefCell::new(HashMap::new()),
    };
    let mut targets = Vec::new();
    for c in &chain {
        for t in psvi_firstpix::gold::targets(c) {
            targets.push((c.pass, t));
        }
    }
    let seeds = TraceSeeds {
        trace: &trace,
        targets: targets.clone(),
        frame_mode: frame.is_some(),
        first_pass: chain[0].pass,
    };

    // ---- device ----
    let ctx = if no_gpu {
        None
    } else {
        let h = psvi_firstpix::safety::kernel_hits();
        if !h.is_empty() {
            return fail(
                "kernel log",
                format!("GPU trouble before the run, not starting: {h:?}"),
            );
        }
        match psvi_vk::Context::with_options(
            &psvi_vk::ContextConfig {
                app_name: "psvi-render-replay".into(),
                policy: psvi_vk::DevicePolicy::RealGpuIfAllowed,
                validation: !flag("--no-validation"),
                print_validation: true,
                sync_validation: false,
            },
            &psvi_vk::DeviceOptions {
                robust_buffer_access2: true,
                robust_image_access2: true,
                ..Default::default()
            },
        ) {
            Ok(c) => {
                if c.caps().is_cpu {
                    return fail(
                        "device",
                        "a CPU device was selected (PSVI_ALLOW_REAL_GPU=1?)".into(),
                    );
                }
                println!(
                    "device: {} ({})",
                    c.caps().device_name,
                    c.caps().driver_name
                );
                Some(c)
            }
            Err(e) => return fail("vulkan", e.to_string()),
        }
    };
    let heap_cap = programs
        .store()
        .info()
        .map(|i| i.profile.image_heap_capacity)
        .unwrap_or(psvi_pipeline::layout::IMAGE_HEAP_CAPACITY);

    let run = |pdev: Option<&Arc<psvi_pipeline::device::PipelineDevice>>| -> Result<bool, String> {
        let compiler = match pdev {
            Some(d) => {
                let store = psvi_shader::Store::open(
                    &psvi_shader::files::store_file(&store_dir).ok_or("no .shaders file")?,
                )
                .map_err(|e| format!("store: {e}"))?;
                Some(Mutex::new(
                    StoreCompiler::new(Arc::clone(d), store, DriverCacheConfig::default())
                        .map_err(|e| format!("store compiler: {e}"))?,
                ))
            }
            None => None,
        };
        let pipes = Pipes {
            reqs: Mutex::new(Vec::new()),
            compiler,
            built: Mutex::new(HashMap::new()),
            failed: Mutex::new(Vec::new()),
        };
        let device = match &ctx {
            Some(c) => Some(
                DeviceHalf::new(
                    c,
                    DeviceConfig {
                        arena_bytes: std::env::var("PSVI_RENDER_ARENA_MIB")
                            .ok()
                            .and_then(|v| v.parse::<u64>().ok())
                            .unwrap_or(2048)
                            << 20,
                        presubmit_log: out.as_ref().map(|o| o.join("presubmit.log")),
                        record: psvi_record::RecordConfig {
                            threads: 4,
                            split_draws: 256,
                            breadcrumbs: true,
                            timing: false,
                            submit: true,
                        },
                        ..Default::default()
                    },
                )
                .map_err(|e| e.to_string())?,
            ),
            None => None,
        };
        let mut r = Renderer::new(
            LowerConfig {
                gpu_dependent: GpuDependentPolicy::Render,
                heap: false,
                target_max_age: 8,
            },
            device,
        );
        r.begin_frame(frame.unwrap_or(0));
        // Depth-block facts of every draw of the window (the harness sees all ops at once).
        for po in &driven.ops {
            if let (psvi_ir::Op::Draw(_), Some(f)) = (&po.op, po.regs.as_ref()) {
                r.lower.hint_depth_block(&DbRegs::from_cx(|o| f.cx(o)));
            }
        }
        let chain_of = |ord: u64| chain.iter().position(|c| c.ops().contains(&ord));
        let mut all_ok = true;
        let mut refused_ops = 0u32;
        let mut module_refusals = 0u32;
        let mut pending_cmp: Vec<(u32, GoldenTarget, u32)> = Vec::new();
        let t_cpu = Instant::now();
        for (ci, c) in chain.iter().enumerate() {
            let (mut p_ops, mut p_ref, mut p_first) = (0u32, 0u32, None::<String>);
            for po in driven
                .ops
                .iter()
                .filter(|po| chain_of(po.ordinal) == Some(ci))
            {
                let (Some(seg), Some(_)) = (&po.contract, &po.resolved) else {
                    continue;
                };
                let Some(rop) = seg.ops.iter().find(|o| o.kind.is_shader_work()) else {
                    continue;
                };
                if std::env::var_os("PSVI_RENDER_CMP_LEGACY").is_some()
                    && let (Some(lr), Some(w)) = (&po.resolved, rop.kind.shader_work())
                {
                    for sb in w.stages.get(&seg.stages) {
                        let v = psvi_record::bind::StageView::of(seg, sb);
                        let Some(l) = lr.stages.iter().find(|x| x.slot == sb.slot) else {
                            println!("  cmp op {} slot {}: no legacy stage", po.ordinal, sb.slot);
                            continue;
                        };
                        let lb: Vec<_> = l
                            .buffers
                            .iter()
                            .map(|b| (b.vsharp, b.range.address, b.range.bytes))
                            .collect();
                        let cb: Vec<_> = v
                            .buffers
                            .iter()
                            .map(|b| (b.vsharp, b.range.address, b.range.bytes))
                            .collect();
                        let li: Vec<_> =
                            l.images.iter().map(|b| (b.tsharp, b.dword_count)).collect();
                        let ci: Vec<_> =
                            v.images.iter().map(|b| (b.tsharp, b.dword_count)).collect();
                        println!(
                            "  cmp op {} slot {}: user_data {} buffers {} images {} samplers {} srt {} vres {} module {:?}/{:?}",
                            po.ordinal,
                            sb.slot,
                            l.user_data == v.user_data,
                            lb == cb,
                            li == ci,
                            l.samplers == v.samplers,
                            l.flat_srt == v.flat_srt,
                            l.vertex_resources == v.vertex_resources,
                            l.module_id,
                            sb.module.module_id
                        );
                    }
                }
                let regs = po.regs.as_ref().map(|f| RegFacts {
                    db: DbRegs::from_cx(|o| f.cx(o)),
                    index_offset: f.uc(psvi_record::lower::GE_INDX_OFFSET),
                    prim_type: f.uc(0x242) & 0x3f,
                });
                let inp = OpIn {
                    tag: po.ordinal,
                    seg,
                    op: rop,
                    scan: &po.op,
                    regs: regs.unwrap_or_default(),
                    fill: po.uniform_fill,
                };
                // GPU rule 1: a stage whose module differs from the reference's is refused.
                let orec = &oracle.ops[po.ordinal as usize];
                let w = rop.kind.shader_work().copied();
                let mismatch = w.and_then(|w| {
                    w.stages.get(&seg.stages).iter().find_map(|sb| {
                        let i = usize::from(sb.slot.min(3));
                        let sl = &orec.slots[i];
                        let m = sb.module.module_id.unwrap_or(0);
                        (sl.present() && sl.module_id != 0 && m != 0 && m != sl.module_id).then(
                            || format!("slot {i}: {m:016x} vs reference {:016x}", sl.module_id),
                        )
                    })
                });
                let res = match mismatch {
                    Some(why) => {
                        module_refusals += 1;
                        Err(r.lower.refuse_host(&inp, format!("module mismatch {why}")))
                    }
                    None => r.push(&inp, &mem, &facts, &pipes, &seeds),
                };
                p_ops += 1;
                if let Err(e) = &res {
                    p_ref += 1;
                    if p_first.is_none() {
                        p_first = Some(format!("op {}: {e}", po.ordinal));
                    }
                }
                if let Err(e) = res {
                    refused_ops += 1;
                    if refused_ops <= 30 {
                        println!("  pass {} op {}: refused: {e}", c.pass, po.ordinal);
                    }
                }
            }
            println!(
                "  pass {}: {} ops, {} refused{}",
                c.pass,
                p_ops,
                p_ref,
                p_first.map_or(String::new(), |f| format!(" (first: {f})"))
            );
            let last = ci + 1 == chain.len();
            if compare.contains(&c.pass) {
                for t in psvi_firstpix::gold::targets(c) {
                    let color = t.role == Role::Color;
                    let fmt = vk::Format::from_raw(t.view_format as i32);
                    let ti = if color {
                        r.lower
                            .find_target(
                                t.guest_address,
                                t.layout.width,
                                t.layout.height,
                                Some(fmt),
                            )
                            .or_else(|| {
                                r.lower.find_target(
                                    t.guest_address,
                                    t.layout.width,
                                    t.layout.height,
                                    Some(vk::Format::from_raw(t.format as i32)),
                                )
                            })
                    } else {
                        r.lower
                            .find_target(t.guest_address, t.layout.width, t.layout.height, None)
                    };
                    match ti {
                        Some(ti) => {
                            r.lower.readback(ti, plan_aspect(t.aspect));
                            pending_cmp.push((c.pass, t, ti));
                        }
                        None => println!(
                            "  pass {} {}{} {}: not rendered by the shared path (no target)",
                            c.pass,
                            t.role.name(),
                            t.slot,
                            t.aspect.name()
                        ),
                    }
                }
            }
            if per_frame && !last {
                continue;
            }
            let label = format!(
                "pass {} (chain {ci}) oracle ops {}..={}",
                c.pass, c.first_op, c.last_op
            );
            let rep = r.flush(&seeds, &pipes, &label).map_err(|e| e.to_string())?;
            if let Some(c) = &ctx {
                let vram = c.memory_budget().device_local_usage();
                if vram > VRAM_REFUSE {
                    return Err(format!("VRAM {} MiB over the limit: stopping", vram >> 20));
                }
                let h = psvi_firstpix::safety::kernel_hits();
                if !h.is_empty() {
                    return Err(format!(
                        "kernel log reports GPU trouble after {label}: {h:?}"
                    ));
                }
            }
            if let Some(rep) = rep {
                for (pass, t, ti) in pending_cmp.drain(..) {
                    let Some((_, _, got)) = rep
                        .readbacks
                        .iter()
                        .find(|(x, a, _)| *x == ti && *a == plan_aspect(t.aspect))
                    else {
                        continue;
                    };
                    let Some(want) = psvi_firstpix::gold::expected(&trace, &t) else {
                        continue;
                    };
                    let n = want.bytes.len().min(got.len());
                    let same = got.len() >= want.bytes.len() && got[..n] == want.bytes[..n];
                    let diff = got[..n]
                        .iter()
                        .zip(&want.bytes[..n])
                        .filter(|(a, b)| a != b)
                        .count();
                    all_ok &= same;
                    println!(
                        "  pass {pass} {}{} {}: {} ({} of {} bytes differ from golden)",
                        t.role.name(),
                        t.slot,
                        t.aspect.name(),
                        if same { "IDENTICAL" } else { "DIFFERENT" },
                        diff,
                        n
                    );
                    // The harness's own metrics on our bytes (same tolerance policy and lines).
                    let pcfg = psvi_firstpix::frame::RunConfig {
                        pass,
                        out: None,
                        real_gpu: true,
                        validation: false,
                        resolve_prefix: true,
                        tolerance: None,
                        from: None,
                        repeat: 0,
                        bda_pages: Vec::new(),
                        frame,
                        spirv_override: None,
                        list_modules: false,
                        oracle_key: false,
                        no_gpu: false,
                        late_memory: true,
                    };
                    if let Ok(cr) =
                        psvi_firstpix::report::compare_target(&pcfg, &t, got, &want, None, false)
                    {
                        for l in cr.lines.iter().take(2) {
                            println!("    {l}");
                        }
                    }
                    if let Some(o) = &out {
                        let _ = std::fs::write(
                            o.join(format!(
                                "pass{pass:03}-{}{}-{}.raw",
                                t.role.name(),
                                t.slot,
                                t.aspect.name()
                            )),
                            &got[..n],
                        );
                        let _ = std::fs::write(
                            o.join(format!(
                                "pass{pass:03}-{}{}-{}.golden.raw",
                                t.role.name(),
                                t.slot,
                                t.aspect.name()
                            )),
                            want.bytes,
                        );
                        println!(
                            "    target vk format {} (view {}), {}x{}",
                            t.format, t.view_format, t.layout.width, t.layout.height
                        );
                    }
                }
            } else {
                pending_cmp.clear();
            }
        }
        let cpu_s = t_cpu.elapsed().as_secs_f64();
        let s = &r.stats;
        let ops = s.rendered_ops.max(1) as f64;
        println!(
            "refused ops: {refused_ops} ({module_refusals} module mismatches); renderer refusals {:?}",
            r.lower.stats.refused
        );
        for e in r.lower.stats.examples.iter().take(12) {
            println!("  refusal: {e}");
        }
        println!(
            "SHARED PATH: {} units, {} plan ops, {} rendered ops, {} HTile clears; {} submits, {} command buffers, {} passes, {} nodes, {} barrier commands",
            s.units,
            s.plan_ops,
            s.rendered_ops,
            s.htile_clears,
            s.submits,
            s.cmd_buffers,
            s.passes,
            s.nodes,
            s.barrier_cmds
        );
        println!(
            "CPU ns/op: lower {:.0}, unit build {:.0}, device setup {:.0}, plan {:.0}, record+submit {:.0}; wall {:.2} s",
            s.lower_ns as f64 / ops,
            s.build_ns as f64 / ops,
            s.setup_ns as f64 / ops,
            s.plan_ns as f64 / ops,
            s.record_ns as f64 / ops,
            cpu_s
        );
        println!("arena: {} KiB", r.lower.arena.bytes.len() / 1024);
        for f in pipes
            .failed
            .lock()
            .map(|f| f.clone())
            .unwrap_or_default()
            .iter()
            .take(10)
        {
            println!("  {f}");
        }
        drop(r);
        drop(pipes);
        if let Some(c) = &ctx {
            let v = c.queue().timeline().last_submitted();
            let _ = c.queue().wait(v, Some(std::time::Duration::from_secs(20)));
            let _ = c.queue().timeline().collect();
        }
        Ok(all_ok)
    };
    let result = match &ctx {
        Some(c) => {
            let info = psvi_record::device::device_info(c, heap_cap);
            let (r, end) = psvi_record::device::with_pipeline_device(c, info, |d| run(Some(d)));
            if end == psvi_record::device::ScopeEnd::Leaked {
                println!("note: pipeline device wrapper leaked");
            }
            println!("validation errors: {}", c.validation().error_count());
            r
        }
        None => run(None),
    };
    drop(ctx);
    if !no_gpu {
        let h = psvi_firstpix::safety::kernel_hits();
        if !h.is_empty() {
            eprintln!("kernel log reports GPU trouble after the run: {h:?}");
            return ExitCode::FAILURE;
        }
        println!("kernel log clean");
    }
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => fail("run", e),
    }
}
