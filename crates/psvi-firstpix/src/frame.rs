//! One golden pass through PSVI: drive (scan + resolve) -> modules -> descriptors -> pipelines
//! -> plan -> record -> submit -> readback -> compare.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use psvi_capture::Capture;
use psvi_ir::{DispatchKind, DrawKind, Op};
use psvi_plan::model::{
    Access, AccessKind, Attachment, DepthUse, ImageRange, Layout, OpKind, Range, TargetSet, Usage,
    access_flags, aspect, shader,
};
use psvi_plan::{Config as PlanConfig, Plan, PlanInput, Planner};
use psvi_record::device::{ScopeEnd, device_info, with_pipeline_device};
use psvi_record::guard::{GuardJob, SLOT_BYTES};
use psvi_record::input::{
    Copy, CopyRegion, DescKind, Dispatch, DispatchArgs, Draw, DrawArgs, ImageUseLayout, RecOp,
    RecordInput, Span,
};
use psvi_record::pipelines::{BoundPipeline, PipelineSource, Slot, bound_from_built};
use psvi_record::resources::{BufferEntry, ImageEntry, ResourceTable, SubView, ViewEntry};
use psvi_record::{FrameIn, RecordConfig, RecordStage};
use psvi_resolve::output::OpClass;
use psvi_resolve::programs::Programs;
use psvi_trace::Trace;
use psvi_trace::gold::{Aspect, Role};
use psvi_vk::{
    Buffer, BufferDesc, Context, ContextConfig, DevicePolicy, Image, ImageDesc, ImageView,
    MemoryClass, ViewDesc,
};

use crate::bind::{self, ARENA, Arena, FAULT_BUFFER, GuestRead, PAGE_TABLE};
use crate::gold::{self, StartSource};
use crate::modules::Modules;
use crate::pipes::{self, Pipes};
use crate::report::{self, TargetResult};
use crate::tex::{Deferred, Region, TexSource, Textures};
use crate::{Error, safety};

/// Run settings.
#[derive(Clone, Debug)]
pub struct RunConfig {
    pub pass: u32,
    pub out: Option<PathBuf>,
    pub real_gpu: bool,
    pub validation: bool,
    /// Resolve every earlier op of the frame too (resolve's persistent state sees them).
    pub resolve_prefix: bool,
    /// Tolerance preset name (psvi-verify), `None` = per format class.
    pub tolerance: Option<String>,
    /// Execute every op from this earlier golden pass of the same frame on (each into its own
    /// pass's targets), so inputs written by ops that leave no golden image (storage writes of
    /// dispatches, copies) are produced by PSVI instead of taken from the window-start state.
    pub from: Option<u32>,
    /// Timing runs after the verified run (0 = none): the frame is submitted again this many
    /// times with per-node GPU timestamps; the first is dropped, the median reported.
    pub repeat: usize,
    /// Guest pages (16 KiB) read by device address that an earlier run reported as page-table
    /// faults: copied into the arena and mapped (the reference maps such pages after their
    /// fault, for later frames). Written by every run to `<out>/page-faults.txt`.
    pub bda_pages: Vec<u64>,
    /// Whole-frame mode: `from`..=`pass` are all passes of this frame; only the frame-start GPU
    /// state and guest memory are inputs, every pass is compared, passes that cannot run are
    /// skipped and their targets taken from golden (counted as assisted).
    pub frame: Option<u32>,
    /// Opt-in SPIR-V replacements: `<dir>/<module id:016x>.spv` replaces the stored SPIR-V of
    /// that module when its interface matches (CLI `--spirv-override`, env
    /// `PSVI_SPIRV_OVERRIDE_DIR`). Unset: the translator's output.
    pub spirv_override: Option<PathBuf>,
    /// Write `<out>/modules.tsv`: (pass, op, stage slot, program hash, module id) of every op
    /// rendered.
    pub list_modules: bool,
    /// Diagnostic: take each draw's graphics pipeline key from the store by the oracle's key
    /// hash instead of building it from resolve's draw state (counted as oracle-assisted).
    pub oracle_key: bool,
    /// CPU preparation only: no device is created (pipeline-key report, skip reasons,
    /// dependency analysis).
    pub no_gpu: bool,
    /// GPU-dependent walks are resolved again over the capture's memory at the frame end and
    /// rendered with that result (harness shortcut, counted per pass as late-memory assisted
    /// when the result changed). Off: such ops are rendered as resolved at release.
    pub late_memory: bool,
    /// PSVI modules that intentionally differ from the reference's (indirect thread-dimension
    /// dispatches: indirect-argument variant) and passed the replacement rule (spirv-val, the
    /// pass alone with validation, picture comparison): accepted despite the module mismatch.
    /// CLI `--accept-modules id,...`.
    pub accept_modules: Vec<u64>,
    /// Diagnostic for single-pass runs: oracle ops left out (inclusive ranges; CLI
    /// `--omit-ops A-B,C`). The pass's picture is then not the reference's; used to run one new
    /// module kind alone while another kind in the same pass is still unvalidated.
    pub omit_ops: Vec<(u64, u64)>,
    /// Buffers hold the guest memory of the frame end for every op (the old behaviour; CLI
    /// `--late-cpu-memory`). Default: memory as of each pass's first op (versioned pages).
    pub late_cpu_memory: bool,
    /// Cut every pass's submit every N plan ops (0: only where arguments are read at execution
    /// time), one wait and one pre-submit log line naming the op range per submit.
    pub split_ops: usize,
}

/// What a run produced.
#[derive(Default)]
pub struct RunReport {
    pub lines: Vec<String>,
    pub assisted: Vec<String>,
    pub validation_errors: u64,
    pub executed_ops: usize,
    pub rejected_ops: u32,
    /// Per executed chain pass, in order.
    pub passes: Vec<PassOutcome>,
    pub cpu: CpuTimes,
    /// Draws whose register-decoded scissor differs from the oracle record (cross-check).
    pub scissor_mismatches: u32,
    /// Pipeline keys built from the draw state vs the oracle's key hash.
    pub keys: KeyStats,
    /// Passes not rendered because they read a side effect of a skipped pass.
    pub upstream_missing: usize,
    /// Root skip categories by passes they would unlock.
    pub blockers: Vec<String>,
}

/// Pipeline-key comparison: the key built from resolve's draw state against the oracle's.
#[derive(Default)]
pub struct KeyStats {
    pub draws: u32,
    pub exact: u32,
    pub not_buildable: u32,
    /// Oracle hash not among the store's keys (fields cannot be named).
    pub unknown_reference: u32,
    /// Field name -> draws in which it differs.
    pub fields: std::collections::BTreeMap<String, u32>,
    pub examples: Vec<String>,
}

impl KeyStats {
    fn compare(
        &mut self,
        op: u64,
        ours: Option<&psvi_pipeline::key::GraphicsPipelineKey>,
        oracle_hash: u64,
        store: &std::collections::HashMap<u64, psvi_pipeline::key::GraphicsPipelineKey>,
    ) {
        self.draws += 1;
        let Some(k) = ours else {
            self.not_buildable += 1;
            return;
        };
        if k.hash() == oracle_hash {
            self.exact += 1;
            return;
        }
        let Some(rk) = store.get(&oracle_hash) else {
            self.unknown_reference += 1;
            return;
        };
        let diff = psvi_resolve::draw_state::key_diff(k, rk);
        for d in &diff {
            *self.fields.entry(d.clone()).or_default() += 1;
        }
        if self.examples.len() < 12 {
            self.examples.push(format!("op {op}: {diff:?}"));
        }
    }

    /// One summary line plus the mismatching fields.
    pub fn lines(&self) -> Vec<String> {
        let mut v = vec![format!(
            "pipeline keys from resolve's draw state: {} of {} draws equal the oracle's key hash ({:.1}%), {} not buildable, {} with an oracle key unknown to the store",
            self.exact,
            self.draws,
            if self.draws == 0 {
                100.0
            } else {
                100.0 * f64::from(self.exact) / f64::from(self.draws)
            },
            self.not_buildable,
            self.unknown_reference
        )];
        for (f, n) in &self.fields {
            v.push(format!("  key field {f}: {n} draws"));
        }
        for e in &self.examples {
            v.push(format!("  key mismatch {e}"));
        }
        v
    }
}

impl RunReport {
    fn line(&mut self, s: impl Into<String>) {
        let s = s.into();
        println!("{s}");
        self.lines.push(s);
    }
    fn assist(&mut self, s: impl Into<String>) {
        let s = s.into();
        if !self.assisted.contains(&s) {
            self.assisted.push(s);
        }
    }
}

/// Guest memory for the arena and every other CPU read of guest bytes: the drive's map (memory
/// as of the last op) with the first version of every page that changed during the run
/// (`Driven::versions`), i.e. memory as of the first op; later versions are written into the
/// arena before the pass whose first op sees them (`--late-cpu-memory`: off, frame-end memory).
struct MapRead<'a, 'c>(
    &'a psvi_guestmap::GuestMap<'c>,
    Option<&'a crate::drive::MemVersions>,
);
impl GuestRead for MapRead<'_, '_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        let Some(v) = self.1.filter(|v| !v.is_empty()) else {
            return self.0.read(addr, out);
        };
        let mut done = 0usize;
        while done < out.len() {
            let a = addr + done as u64;
            let page = a & !4095;
            let o = (a - page) as usize;
            let n = (4096 - o).min(out.len() - done);
            match v.get(&page).and_then(|l| l.first()) {
                Some((_, b)) => out[done..done + n].copy_from_slice(&b[o..o + n]),
                None => {
                    if !self.0.read(a, &mut out[done..done + n]) {
                        return false;
                    }
                }
            }
            done += n;
        }
        true
    }
}

/// Fixed pipeline table for the frame: slot k = `built[k]`.
/// CPU reads of the upload arena (indirect records in it are validated on the CPU when no op of
/// the batch writes them; earlier batches' writes are excluded at prep time).
struct ArenaHost<'a>(&'a [u8]);
impl psvi_record::check::HostBuffers for ArenaHost<'_> {
    fn read(&self, res: psvi_plan::model::ResourceId, offset: u64, out: &mut [u8]) -> bool {
        let o = offset as usize;
        match (res == ARENA, self.0.get(o..o + out.len())) {
            (true, Some(b)) => {
                out.copy_from_slice(b);
                true
            }
            _ => false,
        }
    }
}

struct Fixed(Vec<BoundPipeline>);
impl PipelineSource for Fixed {
    fn resolve(&self, key: u64) -> (Slot, Option<Arc<dyn std::any::Any + Send + Sync>>) {
        match self.0.get(key as usize) {
            Some(b) => (Slot::Ready(*b), None),
            None => (Slot::SafeLane, None),
        }
    }
}

fn vk_aspect(a: Aspect) -> u8 {
    match a {
        Aspect::Depth => aspect::DEPTH,
        Aspect::Stencil => aspect::STENCIL,
        _ => aspect::COLOR,
    }
}

fn format_aspects(f: vk::Format) -> u8 {
    match f {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => {
            aspect::DEPTH
        }
        vk::Format::S8_UINT => aspect::STENCIL,
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => aspect::DEPTH | aspect::STENCIL,
        _ => aspect::COLOR,
    }
}

/// One device image standing for a guest target.
struct TargetImage {
    id: u32,
    image: Arc<Image>,
    _view: ImageView,
    aspects: u8,
}

const TARGET_ID0: u32 = 100;
/// The indirect guard's slot buffer (clamped records) and job buffer.
const GUARD: u32 = 53;
const GUARD_JOBS: u32 = 54;
const STAGING_ID0: u32 = 1000;
const READBACK_ID0: u32 = 2000;
const TEX_IMG0: u32 = 3000;
const TEX_VIEW0: u32 = 0;

/// Runs one pass.
pub fn run(
    trace: &Trace,
    oracle: &psvi_oracle::OracleDump,
    cap: &Capture,
    programs: &Programs,
    cfg: &RunConfig,
) -> Result<RunReport, Error> {
    let mut rep = RunReport::default();
    let run_start = std::time::SystemTime::now();
    let pass = gold::pass(trace, cfg.pass)
        .ok_or_else(|| Error::Input(format!("no golden pass {}", cfg.pass)))?
        .clone();
    let targets = gold::targets(&pass);
    let first = cfg.from.unwrap_or(cfg.pass).min(cfg.pass);
    let chain: Vec<psvi_trace::gold::GoldenPass> = trace
        .gold()
        .passes()
        .iter()
        .filter(|p| {
            p.kind == psvi_trace::gold::PassKind::Pass
                && p.frame == pass.frame
                && p.pass >= first
                && p.pass <= cfg.pass
        })
        .cloned()
        .collect();
    let chain_ops = chain
        .first()
        .map_or(pass.ops(), |c| c.ops().start..pass.ops().end);
    rep.line(format!(
        "pass {} (frame {}, frame pass {}): oracle ops {}..{} ({} ops), end {}",
        pass.pass,
        pass.frame,
        pass.frame_pass,
        pass.first_op,
        pass.last_op,
        pass.op_count(),
        pass.end.name()
    ));
    if targets.is_empty() {
        return Err(Error::Input("pass has no readable targets".into()));
    }

    // ---- device first: the image heap's slot-word arena (a device address) goes into the
    // walks' flattened SRTs. `--no-gpu`: an offline mirror with placeholder addresses. ----
    let store_path = psvi_shader::files::locate_store(&programs_dir()?)
        .map_err(|e| Error::Input(e.to_string()))?;
    let store_info =
        psvi_shader::Store::open(&store_path).map_err(|e| Error::Stage(format!("store: {e}")))?;
    let heap_cap = store_info
        .info()
        .map(|i| i.profile.image_heap_capacity)
        .unwrap_or(psvi_pipeline::layout::IMAGE_HEAP_CAPACITY);
    let mut store2 = Some(store_info);
    let dev: Option<Context> = if cfg.no_gpu {
        store2 = None;
        None
    } else {
        if cfg.real_gpu {
            // A reset still settling (last 15 s) refuses the start; an older one (e.g. this
            // worker's previous run) does not block iteration.
            let h = safety::kernel_hits_since(run_start - std::time::Duration::from_secs(15));
            if !h.is_empty() {
                return Err(Error::Stage(format!(
                    "kernel log reports GPU trouble before the run, not starting: {h:?}"
                )));
            }
        }
        // Robust buffer/image access as the reference's device enables it (out-of-range reads
        // give zero, e.g. page-table entries past the table this harness sizes to the frame's
        // pages).
        let open = |validation: bool| {
            Context::with_options(
                &ContextConfig {
                    app_name: "psvi-firstpix".into(),
                    policy: if cfg.real_gpu {
                        DevicePolicy::RealGpuIfAllowed
                    } else {
                        DevicePolicy::CpuOnly
                    },
                    validation,
                    print_validation: true,
                    sync_validation: false,
                },
                &psvi_vk::DeviceOptions {
                    robust_buffer_access2: true,
                    robust_image_access2: true,
                    ..Default::default()
                },
            )
        };
        // Validation is on by default; without the Khronos layer installed the run continues
        // without it (said loudly) instead of failing at once.
        let mut validation = cfg.validation;
        let ctx = match open(validation) {
            Err(psvi_vk::VkError::MissingValidationLayer) => {
                validation = false;
                let w = "WARNING: VK_LAYER_KHRONOS_validation is not installed (package vulkan-validation-layers or the LunarG SDK); running WITHOUT validation (pass --no-validation to silence this)";
                eprintln!("{w}");
                rep.line(w.to_string());
                open(false)
            }
            r => r,
        }
        .map_err(|e| Error::Stage(format!("vulkan: {e}")))?;
        rep.line(format!(
            "device: {} ({}), validation {}, mesh shaders {}",
            ctx.caps().device_name,
            ctx.caps().driver_name,
            validation,
            ctx.mesh_shader().is_some()
        ));
        if cfg.real_gpu && ctx.caps().is_cpu {
            return Err(Error::Stage(
                "real GPU requested but a CPU device was selected (PSVI_ALLOW_REAL_GPU=1?)".into(),
            ));
        }
        Some(ctx)
    };
    let (mut gpu_heap, mirror) = match &dev {
        Some(ctx) => {
            let (h, arena) = psvi_imageheap::GpuHeap::new(
                ctx,
                psvi_imageheap::HeapConfig {
                    capacity: heap_cap,
                    arena_bytes: 128 << 20,
                },
            )
            .map_err(|e| Error::Stage(format!("image heap: {e}")))?;
            if h.capacity() != heap_cap {
                rep.line(format!(
                    "image heap: device capacity {} differs from the store's {heap_cap}: heap pipelines would not be layout-compatible",
                    h.capacity()
                ));
            }
            let m = psvi_imageheap::Mirror::new(
                Box::new(psvi_imageheap::mirror::TranslatorClassifier),
                Box::new(arena),
                h.capacity(),
            );
            (Some(h), m)
        }
        None => (None, psvi_imageheap::Mirror::offline()),
    };
    let mirror = std::sync::Mutex::new(mirror);
    let heap_batch_of = |ord: u64| {
        chain
            .iter()
            .position(|c| c.ops().contains(&ord))
            .unwrap_or(chain.len().saturating_sub(1)) as u64
            + 1
    };

    // ---- scan + resolve ----
    let t = Instant::now();
    if chain.len() > 1 {
        rep.line(format!(
            "chain: executing passes {}..={} ({} passes, oracle ops {}..{})",
            first,
            cfg.pass,
            chain.len(),
            chain_ops.start,
            chain_ops.end
        ));
    }
    // `PSVI_FP_GPU_RESOLVE=<file>`: GPU-dependent resolve from the run's own GPU data. The file
    // holds words ("ordinal address value", hex) an earlier process of the same run read back
    // from its arena at a deferral point; the drive walks those ops on them.
    let gpu_resolve: Option<PathBuf> = std::env::var_os("PSVI_FP_GPU_RESOLVE").map(PathBuf::from);
    let run_words: Option<std::collections::HashMap<u64, Vec<(u64, u32)>>> = gpu_resolve.as_ref().map(|f| {
        let mut m: std::collections::HashMap<u64, Vec<(u64, u32)>> = std::collections::HashMap::new();
        for l in std::fs::read_to_string(f).unwrap_or_default().lines() {
            let v: Vec<&str> = l.split_whitespace().collect();
            if let [o, a, w] = v[..]
                && let (Ok(o), Ok(a), Ok(w)) = (o.parse::<u64>(), u64::from_str_radix(a, 16), u32::from_str_radix(w, 16))
            {
                let e = m.entry(o).or_default();
                match e.iter_mut().find(|x| x.0 == a) {
                    Some(x) => x.1 = w,
                    None => e.push((a, w)),
                }
            }
        }
        m
    });
    // The reference's flattened SRTs judge release-time vs late walks (`PSVI_FP_SRT_JUDGE=0` off).
    let srt_judge = (std::env::var("PSVI_FP_SRT_JUDGE").as_deref() != Ok("0"))
        .then(|| crate::srt::reference_srts(oracle));
    let driven = crate::drive::drive_with(
        cap,
        &oracle.ops,
        chain_ops.clone(),
        programs,
        cfg.resolve_prefix,
        Some(&crate::drive::HeapDrive {
            mirror: &mirror,
            batch_of: &heap_batch_of,
        }),
        cfg.late_memory,
        run_words.as_ref(),
        srt_judge.as_ref(),
    )?;
    rep.line(format!(
        "scan + resolve: {:.1} s ({} scan ops; {} pass ops resolved, {} earlier ops resolved)",
        t.elapsed().as_secs_f64(),
        driven.scan_ops,
        driven.ops.len(),
        driven.resolved_before
    ));
    for n in &driven.notes {
        rep.line(format!("  note: {n}"));
    }
    let mem = MapRead(
        &driven.map,
        (!cfg.late_cpu_memory).then_some(&driven.versions),
    );

    let late_count = |ci: usize| {
        let r = chain.get(ci).map(|c| c.ops());
        driven
            .ops
            .iter()
            .filter(|po| r.as_ref().is_some_and(|r| r.contains(&po.ordinal)))
            .fold((0u32, 0u32), |a, po| {
                (a.0 + u32::from(po.late), a.1 + u32::from(po.late_changed))
            })
    };
    // ---- start and expected images ----
    let mut starts = Vec::new();
    for t in &targets {
        starts.push(gold::start(trace, cfg.pass, t, cfg.frame.is_some()).1);
    }
    // Every target of the chain; the first occurrence of an image gets its start contents.
    let mut all_targets: Vec<(usize, psvi_trace::gold::GoldenTarget)> = Vec::new();
    for (ci, c) in chain.iter().enumerate() {
        for t in gold::targets(c) {
            all_targets.push((ci, t));
        }
    }
    let mut chain_starts = Vec::new();
    let mut seen: Vec<(u64, u32, psvi_trace::gold::Aspect)> = Vec::new();
    for (ci, t) in &all_targets {
        let k = (
            t.guest_address,
            if t.role == Role::Color {
                t.format
            } else {
                t.view_format
            },
            t.aspect,
        );
        if seen.contains(&k) {
            chain_starts.push(None);
            continue;
        }
        seen.push(k);
        let (src, tex) = gold::start(trace, chain[*ci].pass, t, cfg.frame.is_some());
        rep.line(format!(
            "  target {}{} {} fmt {} (view {}) {}x{} @ {:#x}: start {}",
            t.role.name(),
            t.slot,
            t.aspect.name(),
            t.format,
            t.view_format,
            t.layout.width,
            t.layout.height,
            t.guest_address,
            match &src {
                StartSource::Pass(p) => format!("golden pass {p}"),
                StartSource::GpuState { address } => format!("gpu-state image {address:#x}"),
                StartSource::Undefined => "undefined (zero)".into(),
            }
        ));
        chain_starts.push(Some(tex));
    }

    // The run's target images: one per (guest address, format); depth and stencil share one.
    let tkey = |t: &psvi_trace::gold::GoldenTarget| {
        (
            t.guest_address,
            if t.role == Role::Color {
                t.format
            } else {
                t.view_format
            },
            t.role == Role::Color,
        )
    };
    let mut tlist: Vec<(u64, u32, bool)> = Vec::new();
    let mut trefs: Vec<crate::tex::TargetRef> = Vec::new();
    let mut tindex: Vec<usize> = Vec::new();
    for (ci, t) in &all_targets {
        let (a, f, color) = tkey(t);
        let i = match tlist
            .iter()
            .position(|x| x.0 == a && (x.1 == f || (!color && !x.2)))
        {
            Some(i) => i,
            None => {
                tlist.push((a, f, color));
                let fmt = vk::Format::from_raw(f as i32);
                trefs.push(crate::tex::TargetRef {
                    address: a,
                    width: t.layout.width,
                    height: t.layout.height,
                    format: fmt,
                    aspect: if color {
                        aspect::COLOR
                    } else if format_aspects(fmt) & aspect::DEPTH != 0 {
                        aspect::DEPTH
                    } else {
                        aspect::STENCIL
                    },
                    users: Vec::new(),
                });
                tlist.len() - 1
            }
        };
        if !trefs[i].users.contains(ci) {
            trefs[i].users.push(*ci);
        }
        tindex.push(i);
    }

    // ---- CPU-side per-op preparation (no device yet): modules, descriptors, state, checks ----
    let align = 256u64;
    let mut arena = Arena::new(align);
    let mut modules = Modules::default();
    // Call programs emitted live in the drive: spirv-val clean modules become known to binding
    // and to the store compiler (by id); the others stay refused as missing.
    let mut live_tr = crate::live::LiveTranslator::default();
    let mut live_reqs: std::collections::HashMap<u64, Arc<psvi_compile::translate::TranslateRequest>> =
        Default::default();
    {
        let dir = cfg.out.as_ref().map(|o| o.join("live-spirv"));
        if let Some(d) = &dir {
            let _ = std::fs::create_dir_all(d);
        }
        let (mut ok, mut bad) = (0u32, 0u32);
        for m in driven.ops.iter().flat_map(|po| po.live.iter()) {
            if live_reqs.contains_key(&m.id) {
                continue;
            }
            let path = dir
                .clone()
                .unwrap_or_else(std::env::temp_dir)
                .join(format!("{:016x}.spv", m.id));
            let bytes: Vec<u8> = m.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            let valid = std::fs::write(&path, &bytes).is_ok()
                && std::process::Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.3"])
                    .arg(&path)
                    .output()
                    .map(|o| {
                        if !o.status.success() {
                            rep.line(format!(
                                "  live module {:016x}: spirv-val failed: {}",
                                m.id,
                                String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or("")
                            ));
                        }
                        o.status.success()
                    })
                    .unwrap_or(false);
            if valid && live_tr.add(m) {
                modules.insert_live(m.facts.clone());
                live_reqs.insert(m.id, Arc::clone(&m.request));
                ok += 1;
            } else {
                bad += 1;
            }
        }
        if ok + bad > 0 {
            rep.line(format!(
                "live call programs: {ok} modules spirv-val clean and registered, {bad} refused (SPIR-V in {})",
                dir.as_ref().map_or("<tmp>".into(), |d| d.display().to_string())
            ));
        }
    }
    let keys = pipes::store_keys(programs.store())?;
    struct Prep {
        ordinal: u64,
        req: psvi_compile::store::PipelineRequest,
        descs: Vec<psvi_record::input::Desc>,
        push: Vec<u32>,
        is_draw: bool,
        draw_args: Option<DrawArgs>,
        dispatch: Option<[u32; 3]>,
        state: Option<crate::contract::Dynamic>,
        /// The pipeline key came from the oracle store (diagnostic `--oracle-key`).
        oracle_key: bool,
        buffers: Vec<bind::BoundBuffer>,
        vertex: Vec<u64>,
        index: Option<psvi_record::input::IndexBuffer>,
        /// (view index, shader mask) of every image binding.
        views: Vec<(usize, u8)>,
        compute: bool,
        /// Index of the op's pass in the chain.
        chain: usize,
        /// Program hash (PS, else VS; CS), as the reference's GPU timing keys regions.
        program: u64,
        resolve_ns: u64,
        /// Reads memory through the address page table.
        page_table: bool,
        /// Mesh draw push data (dwords 0..5), the index address resolved at device time.
        mesh: Option<MeshPush>,
        /// Indirect-buffer mesh modules: arena offset of the 6-dword parameter block whose
        /// device address goes into push dwords 0..1 (instead of `mesh`).
        mesh_params: Option<u64>,
        /// Indirect record executed through the indirect guard.
        guard: Option<GuardUse>,
        /// Indirect thread-dimension dispatch: arguments read when it executes.
        cp_read: Option<CpArgs>,
        /// Writes guest memory through the address page table (any guest range).
        writes_memory: bool,
        /// (stage slot, program hash, module id) of every stage.
        modules: Vec<(u8, u64, u64)>,
        /// Samples through the image heap (set 1).
        heap: bool,
        /// DB_RENDER_CONTROL depth/stencil clear: (aspects, depth value, stencil value). The
        /// reference turns such a draw's attachment load into a clear (renderDraw.cpp:563-633,
        /// depthRenderTarget.cpp:304-312); the draw itself writes no depth.
        db_clear: Option<(u8, f32, u32)>,
        /// DB_DEPTH_CLEAR / DB_STENCIL_CLEAR at the draw.
        db_values: (f32, u32),
        /// Draws: the depth target's HTile (address, stencil compressed) when HTile is on.
        htile: Option<(u64, bool)>,
        /// Some stage uses bitwise XOR (the reference never treats such a dispatch as a clear).
        xor: bool,
        /// Dispatches: a proven uniform buffer fill (base, bytes, value).
        fill: Option<(u64, u64, u32)>,
        /// Draws: guest bases of the depth and stencil planes (DB_Z/STENCIL_READ_BASE).
        planes: (u64, u64),
        /// Draws: colour targets with DCC: (slot, metadata address, CB_COLOR_CLEAR_WORD1:0).
        dcc: Vec<(u8, u64, u64)>,
    }
    impl WrittenRanges for Prep {
        fn writes(&self, address: u64, len: u64) -> bool {
            self.writes_memory
                || self
                    .buffers
                    .iter()
                    .any(|b| b.written && address < b.guest + b.bytes && b.guest < address + len)
        }
    }
    let mut textures = Textures::default();
    // ---- image heap residency: every element the frame's views reach gets a texture of the
    // run (targets: their device image; others: a deferred upload) under a byte budget, in
    // table order after the run's targets (they cost nothing); the rest reads the null image
    // and is counted. ----
    let heap_budget: u64 = std::env::var("PSVI_HEAP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(6144)
        << 20;
    let mut heap_views: std::collections::HashMap<
        psvi_imageheap::ElementKey,
        Result<usize, String>,
    > = std::collections::HashMap::new();
    {
        let t0 = Instant::now();
        let mut keys: Vec<psvi_imageheap::ElementKey> = Vec::new();
        for pk in &driven.heap_packets {
            for e in &pk.new_elements {
                keys.push(e.key);
            }
        }
        let mut seen = std::collections::HashSet::new();
        keys.retain(|k| seen.insert(*k));
        // Run targets first, then textures some op of the run binds directly, then table order.
        let direct: std::collections::HashSet<u64> = driven
            .ops
            .iter()
            .filter_map(|po| po.resolved.as_ref())
            .flat_map(|r| r.stages.iter())
            .flat_map(|sb| sb.images.iter())
            .map(|ib| ib.address)
            .collect();
        let rank = |k: &psvi_imageheap::ElementKey| {
            if trefs.iter().any(|t| t.address == k.address()) {
                0
            } else if direct.contains(&k.address()) {
                1
            } else {
                2
            }
        };
        keys.sort_by_key(rank);
        let mut used = 0u64;
        let (mut on_target, mut on_texture) = (0u32, 0u32);
        let mut refused: std::collections::BTreeMap<String, u32> =
            std::collections::BTreeMap::new();
        let last_pass = chain.last().map_or(cfg.pass, |c| c.pass);
        for k in &keys {
            let r = textures.heap_element(
                k,
                trace,
                last_pass,
                &mut arena,
                &mem,
                &trefs,
                cfg.frame.is_some(),
                heap_budget.saturating_sub(used),
            );
            match &r {
                Ok(h) => {
                    used += h.new_bytes;
                    if matches!(
                        textures.images[textures.views[h.view].image].source,
                        TexSource::Target(_)
                    ) {
                        on_target += 1;
                    } else {
                        on_texture += 1;
                    }
                }
                Err(e) => {
                    let cat: String = e.split(':').next().unwrap_or("").chars().take(80).collect();
                    *refused.entry(cat).or_default() += 1;
                }
            }
            heap_views.insert(*k, r.map(|h| h.view));
        }
        if !keys.is_empty() {
            rep.line(format!(
                "image heap residency: {} elements reached ({} packets): {on_target} on run targets, {on_texture} on textures ({:.1} MiB new, budget {} MiB), {} null; {:.1} ms",
                keys.len(),
                driven.heap_packets.len(),
                used as f64 / (1u64 << 20) as f64,
                heap_budget >> 20,
                refused.values().sum::<u32>(),
                t0.elapsed().as_secs_f64() * 1e3
            ));
            for (k, n) in &refused {
                rep.line(format!("  heap elements null: {n:6}  {k}"));
            }
        }
    }
    // One arena copy per overlapping group of guest buffer ranges (see `bind::reserve_union`).
    {
        let mut ranges: Vec<(u64, u64)> = driven
            .ops
            .iter()
            .filter_map(|po| po.resolved.as_ref())
            .flat_map(|r| r.stages.iter())
            .flat_map(|sb| sb.buffers.iter())
            .filter(|bb| bb.range.address != 0 && bb.range.bytes != 0)
            .map(|bb| {
                let cap = if bb.vsharp[2] == u32::MAX {
                    bind::MAX_UNBOUNDED
                } else {
                    bind::MAX_BUFFER
                };
                (bb.range.address, bb.range.bytes.min(cap))
            })
            .collect();
        let (n, bytes) = bind::reserve_union(&mut arena, &mem, &mut ranges);
        rep.line(format!(
            "arena: {} buffer ranges reserved as {n} disjoint copies ({} MiB)",
            ranges.len(),
            bytes >> 20
        ));
    }
    let mut preps: Vec<Prep> = Vec::new();
    let mut omitted = 0u32;
    let mut guard_slots: u32 = 0;
    // Frame mode: chain passes that cannot run (first reason); their targets come from golden.
    let mut skipped: Vec<Option<String>> = vec![None; chain.len()];
    let chain_of = |ord: u64| {
        chain
            .iter()
            .position(|c| c.ops().contains(&ord))
            .unwrap_or(chain.len().saturating_sub(1))
    };
    // Flattened SRT words of every resolved stage against the reference's (oracle snapshots):
    // a difference means resolve's walk read other memory than the reference's did (e.g. a
    // descriptor table the GPU writes earlier in the frame, which the CPU walk cannot see).
    let srt_diff: std::collections::HashMap<u64, String> = {
        let flat = crate::srt::reference_srts(oracle);
        let mut out = std::collections::HashMap::new();
        let (mut cmp, mut any, mut per_pass) = (0u32, 0u32, std::collections::BTreeMap::<u32, u32>::new());
        for po in &driven.ops {
            let Some(r) = &po.resolved else { continue };
            let mut differs = false;
            for sb in &r.stages {
                let Some(f) = flat.get(&(po.ordinal, u32::from(sb.slot))) else { continue };
                cmp += 1;
                differs |= f.flat.as_slice() != sb.flat_srt.as_slice();
                if out.contains_key(&po.ordinal) {
                    continue;
                }
                if let Some(d) = crate::srt::pointer_diff(&sb.flat_srt, f, &|a| driven.map.contains(a)) {
                    *per_pass.entry(chain[chain_of(po.ordinal)].pass).or_default() += 1;
                    out.insert(po.ordinal, crate::srt::describe(sb.slot, d, po.late));
                }
            }
            any += u32::from(differs);
        }
        rep.line(format!(
            "SRT vs REFERENCE: {cmp} resolved stages compared with the oracle's flattened SRT; {any} ops differ in some word, {} in a POINTER-LIKE word (guest address); per pass {per_pass:?}",
            out.len()
        ));
        let mut v: Vec<_> = out.iter().collect();
        v.sort();
        for (o, d) in v.iter().take(40) {
            rep.line(format!("  SRT op {o}: {d}"));
        }
        out
    };
    // On by default (a stage whose pointer words differ from the reference's can walk or write
    // wild memory: the 2026-11-29 full device resets); `PSVI_FP_SRT_STRICT=0` turns it off.
    let srt_strict = std::env::var("PSVI_FP_SRT_STRICT").as_deref() != Ok("0");
    for po in &driven.ops {
        let ci0 = chain_of(po.ordinal);
        if skipped[ci0].is_some() {
            continue;
        }
        if srt_strict && let Some(d) = srt_diff.get(&po.ordinal) {
            rep.line(format!("  pass {} skipped (assisted): op {}: {d}", chain[ci0].pass, po.ordinal));
            skipped[ci0] = Some(format!("op {}: {d}", po.ordinal));
            preps.retain(|p| p.chain != ci0);
            continue;
        }
        if cfg.omit_ops.iter().any(|&(a, b)| (a..=b).contains(&po.ordinal)) {
            omitted += 1;
            continue;
        }
        let r: Result<Option<Prep>, Error> = (|| {
            let orec = &oracle.ops[po.ordinal as usize];
            let ci = chain_of(po.ordinal);
            let Some(r) = &po.resolved else {
                rep.line(format!(
                    "  op {}: zero-work (resolve skipped it; reference status {})",
                    po.ordinal,
                    psvi_oracle::status::name(orec.status)
                ));
                return Ok(None);
            };
            if let Some(e) = &po.derive_error {
                return Err(Error::Stage(format!(
                    "op {}: derive failed: {e}",
                    po.ordinal
                )));
            }
            if !po.stage_errors.is_empty() || !r.unresolved.is_empty() {
                return Err(Error::Stage(format!(
                    "op {}: unresolved {:?} {:?}",
                    po.ordinal, po.stage_errors, r.unresolved
                )));
            }
            let compute = matches!(r.class, OpClass::Dispatch { .. });
            let mut descs = Vec::new();
            let mut push = vec![0u32; 32];
            // Indirect thread-dimension dispatch: where the program reads its thread extent and
            // the group size (COMPUTE_NUM_THREAD_*), for the execution-time argument read.
            let mut dims_at: Option<bind::DimsAt> = None;
            let mut group_size: Option<[u32; 3]> = None;
            let mut any_push = false;
            let mut page_table = false;
            let mut uses_heap = false;
            let mut any_xor = false;
            let mut addr_writes = false;
            let mut stage_mods: Vec<(u8, u64, u64)> = Vec::new();
            let mut buffers = Vec::new();
            let mut stage_ids = [0u64; 4];
            let mut rect = Vec::new();
            let mut views = Vec::new();
            let mut program = 0u64;
            for sb in &r.stages {
                let Some(mid) = sb.module_id else {
                    return Err(Error::Stage(format!(
                        "op {} slot {}: no module in the store (needs a live translation)",
                        po.ordinal, sb.slot
                    )));
                };
                stage_ids[sb.slot as usize] = mid;
                if std::env::var_os("PSVI_FP_DUMP_SPIRV").is_some() {
                    rep.line(format!(
                        "  op {} slot {} module {mid:016x}",
                        po.ordinal, sb.slot
                    ));
                }
                // A module the store lacks: say whether the reference ran the same module (it
                // translates call programs live and never stores them).
                let m = match modules.get(programs.store(), mid) {
                    Ok(m) => m.clone(),
                    Err(e) => {
                        let reference = orec
                            .slots
                            .get(sb.slot as usize)
                            .filter(|s| s.present() && s.module_id != 0)
                            .map(|s| s.module_id);
                        return Err(Error::Stage(match reference {
                            Some(r) if r == mid => format!(
                                "{e} (the reference ran this same module, translated live: call program, not in any store)"
                            ),
                            Some(r) => format!("{e} (the reference ran module {r:016x})"),
                            None => format!("{e} (no reference module recorded)"),
                        }));
                    }
                };
                if m.info.stage == psvi_pipeline::layout::Stage::Mesh.raw() && po.mesh.is_none() {
                    return Err(Error::Stage(format!(
                        "op {} slot {}: mesh-shader module but no mesh launch info in the resolved stage",
                        po.ordinal, sb.slot
                    )));
                }
                if m.info.info_flags & (1 << 7) != 0 {
                    // Image heap: set 1 and the slot words (addresses patched into the flattened
                    // SRT by the drive's mirror re-walk).
                    if po.heap_requests.is_empty() {
                        return Err(Error::Stage(format!(
                            "op {} slot {}: image-heap module but no heap acquisition answered by the mirror",
                            po.ordinal, sb.slot
                        )));
                    }
                    uses_heap = true;
                }
                any_xor |= m.info.info_flags & 1 != 0;
                if m.info.mesh_task != 0 {
                    return Err(Error::Stage(format!(
                        "op {} slot {}: module needs the task shader (refused: no task shaders)",
                        po.ordinal, sb.slot
                    )));
                }
                if sb.slot == 3 {
                    rect = m.rect.clone();
                }
                if sb.slot == 3 || program == 0 {
                    program = m.info.shader_hash;
                }
                // DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS (bit 5) of a direct dispatch: the
                // packet's sizes are thread counts.
                let thread_dims = match &po.op {
                    Op::Dispatch(d) if d.initiator & (1 << 5) != 0 => match d.kind {
                        DispatchKind::Direct { x, y, z } => Some([x, y, z]),
                        _ => None,
                    },
                    _ => None,
                };
                let mut sd = bind::stage_descs(sb, &m, &mut arena, &mem, thread_dims)?;
                if po.cp_read_args.is_some() {
                    dims_at = sd.dims_at;
                    if sb.slot == 0 {
                        group_size = po.regs.as_ref().map(|r| {
                            [0u32, 1, 2].map(|a| {
                                (r.sh(psvi_pm4::regs::COMPUTE_NUM_THREAD_X + a) & 0xffff).max(1)
                            })
                        });
                    }
                }
                if std::env::var_os("PSVI_FP_VERBOSE").is_some() {
                    rep.line(format!(
                        "  op {} slot {} user data {:x?} push {:x?} flat srt {:x?} descs {:?}",
                        po.ordinal,
                        sb.slot,
                        sb.user_data,
                        sd.push,
                        &sb.flat_srt[..sb.flat_srt.len().min(24)],
                        sd.descs
                    ));
                    for b in &sd.buffers {
                        let o = b.arena_offset as usize;
                        let n = (b.bytes as usize).min(64);
                        let w: Vec<String> = arena.bytes[o..o + n]
                            .chunks_exact(4)
                            .map(|c| {
                                format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            })
                            .collect();
                        rep.line(format!(
                            "  op {} slot {} buffer @ {:#x}+{:#x} written {}: {}",
                            po.ordinal,
                            sb.slot,
                            b.guest,
                            b.bytes,
                            b.written,
                            w.join(" ")
                        ));
                    }
                }
                for n in &sd.notes {
                    rep.line(format!("  op {} {n}", po.ordinal));
                }
                let smask = if compute {
                    shader::COMPUTE
                } else if sb.slot == 3 {
                    shader::FRAGMENT
                } else {
                    shader::PRE_RASTER
                };
                for ir in &sd.images {
                    let v = textures
                        .image(
                            ir,
                            trace,
                            chain.get(ci).map_or(cfg.pass, |c| c.pass),
                            &mut arena,
                            &mem,
                            &trefs,
                            ci,
                            cfg.frame.is_some(),
                        )
                        .map_err(|e| {
                            Error::Stage(format!("op {} slot {}: {e}", po.ordinal, sb.slot))
                        })?;
                    let depth = textures.images[textures.views[v].image].aspect != aspect::COLOR;
                    sd.descs[ir.desc].kind = if ir.storage {
                        DescKind::StorageImage {
                            view: TEX_VIEW0 + v as u32,
                        }
                    } else {
                        DescKind::SampledImage {
                            view: TEX_VIEW0 + v as u32,
                            layout: if depth {
                                ImageUseLayout::DepthReadOnly
                            } else {
                                ImageUseLayout::ShaderReadOnly
                            },
                        }
                    };
                    views.push((v, smask));
                }
                for sr in &sd.samplers {
                    let i = textures.sampler(sr, 15.99);
                    sd.descs[sr.desc].kind = DescKind::Sampler { sampler: i as u32 };
                }
                if let Some((off, words)) = &sd.push {
                    let off = *off as usize;
                    if off + words.len() > 32 {
                        return Err(Error::Input(format!(
                            "op {} slot {}: push data {}+{} > 32 dwords",
                            po.ordinal,
                            sb.slot,
                            off,
                            words.len()
                        )));
                    }
                    push[off..off + words.len()].copy_from_slice(words);
                    any_push = true;
                }
                page_table |= sd.page_table;
                addr_writes |= sd.page_table && m.info.has_address_writes != 0;
                stage_mods.push((sb.slot, m.info.shader_hash, mid));
                descs.extend(sd.descs);
                buffers.extend(sd.buffers);
            }
            // Fixed push dwords of graphics programs (renderDraw.cpp:1630-1655): mesh draw data at
            // 0..5 (filled below / at device time), user clip planes from dword 5, object id at 31.
            // GPU safety (harness net): a stage whose resolved module differs from the module the
            // reference ran is refused. A wrong module selection (resolve's mesh-module mismatch)
            // executed on the real GPU hung the gfx ring once (pass 61, op 9212: resolve's
            // 424fc4c85e8ca1ff instead of the reference's f58e272fda2b1dab). The oracle is only
            // consulted to refuse, never as an input.
            for (i, sl) in orec.slots.iter().enumerate() {
                if sl.present()
                    && sl.module_id != 0
                    && stage_ids[i] != 0
                    && stage_ids[i] != sl.module_id
                {
                    // Indirect dispatch whose arguments are thread dimensions: the reference
                    // read the counts on the CPU and compiled a direct variant; PSVI keeps the
                    // arguments on the GPU, so its (indirect) module legitimately differs. Not
                    // run until that module passed the replacement rule (spirv-val, interface,
                    // pass alone with validation and a picture comparison).
                    if let Op::Dispatch(d) = &po.op
                        && d.initiator & (1 << 5) != 0
                        && !matches!(d.kind, DispatchKind::Direct { .. })
                    {
                        if cfg.accept_modules.contains(&stage_ids[i]) {
                            continue;
                        }
                        return Err(Error::Stage(format!(
                            "op {}: indirect thread-dimension dispatch: PSVI's indirect-argument module {:016x} differs from the reference's direct variant {:016x} by design; not yet validated alone (replacement rule)",
                            po.ordinal, stage_ids[i], sl.module_id
                        )));
                    }
                    return Err(Error::Stage(format!(
                        "op {}: resolve/reference module mismatch at slot {i} (resolved {:016x}, reference {:016x}): refused (GPU safety)",
                        po.ordinal, stage_ids[i], sl.module_id
                    )));
                }
            }
            // Draw state from resolve's contract output (pipeline-key inputs, dynamic state,
            // object-id and clip-plane push dwords).
            let cdraw = match &po.op {
                Op::Draw(_) => {
                    let seg = po.contract.as_ref().ok_or_else(|| {
                        Error::Stage(format!(
                            "op {}: no contract output from resolve",
                            po.ordinal
                        ))
                    })?;
                    let ds = crate::contract::draw_state(seg).ok_or_else(|| {
                        Error::Stage(format!("op {}: resolve emitted no draw state", po.ordinal))
                    })?;
                    Some((seg, ds))
                }
                _ => None,
            };
            let mut cdyn = cdraw.map(|(seg, ds)| crate::contract::dynamic(seg, &ds.dynamic));
            // DB_RENDER_CONTROL (CX 0x000) bits 0/1, DB_STENCIL_CLEAR (0x00A), DB_DEPTH_CLEAR (0x00B).
            let db_clear = match (&po.op, po.regs.as_ref()) {
                (Op::Draw(_), Some(regs)) => {
                    let rc = regs.cx(0x000);
                    let mut a = 0u8;
                    if rc & 1 != 0 {
                        a |= aspect::DEPTH;
                    }
                    if rc & 2 != 0 {
                        a |= aspect::STENCIL;
                    }
                    (a != 0).then(|| (a, f32::from_bits(regs.cx(0x00B)), regs.cx(0x00A) & 0xff))
                }
                _ => None,
            };
            let mut dcc_targets: Vec<(u8, u64, u64)> = Vec::new();
            if let (Op::Draw(_), Some(r)) = (&po.op, po.regs.as_ref()) {
                let cx: Vec<u32> = (0..0x400u32).map(|i| r.cx(i)).collect();
                for s in 0..8 {
                    if let Some(c) = psvi_desc::target::ColorTarget::decode(&cx, s)
                        && !c.is_disabled()
                        && (c.dcc_enable || c.fast_clear)
                    {
                        if c.dcc_enable && c.dcc != 0 {
                            dcc_targets.push((
                                s as u8,
                                c.dcc,
                                u64::from(cx[0x323 + s * 15]) | (u64::from(cx[0x324 + s * 15]) << 32),
                            ));
                        }
                        rep.line(format!(
                            "  op {} cb{s} @ {:#x}: dcc {} @ {:#x} (control {:#x}), fast clear {} cmask {:#x}, clear word {:#x}/{:#x}",
                            po.ordinal,
                            c.base,
                            c.dcc_enable,
                            c.dcc,
                            c.dcc_control,
                            c.fast_clear,
                            c.cmask,
                            cx[0x323 + s * 15],
                            cx[0x324 + s * 15]
                        ));
                    }
                }
                rep.line(format!(
                    "  op {} db: render control {:#x} depth control {:#x} z info {:#x} stencil info {:#x} htile base {:#x}/{:#x} clear depth {} stencil {}",
                    po.ordinal,
                    r.cx(0x000),
                    r.cx(0x200),
                    r.cx(0x010),
                    r.cx(0x011),
                    r.cx(0x005),
                    r.cx(0x01E),
                    f32::from_bits(r.cx(0x00B)),
                    r.cx(0x00A)
                ));
            }
            // DB_Z_READ_BASE (0x012) / DB_STENCIL_READ_BASE (0x013), 256-byte units, _HI
            // (0x01A / 0x01B) bits 0-7 << 40.
            let planes = match (&po.op, po.regs.as_ref()) {
                (Op::Draw(_), Some(r)) => (
                    (u64::from(r.cx(0x012)) << 8) | (u64::from(r.cx(0x01A) & 0xff) << 40),
                    (u64::from(r.cx(0x013)) << 8) | (u64::from(r.cx(0x01B) & 0xff) << 40),
                ),
                _ => (0, 0),
            };
            let db_values = po.regs.as_ref().map_or((0.0, 0), |r| {
                (f32::from_bits(r.cx(0x00B)), r.cx(0x00A) & 0xff)
            });
            // DB_Z_INFO (0x010) bit 29: HTile; DB_STENCIL_INFO (0x011) bit 29: HTile stencil off;
            // DB_HTILE_DATA_BASE (0x005) << 8 | DB_HTILE_DATA_BASE_HI (0x01E) bits 0-7 << 40
            // (pm4Handlers.cpp:2058-2070, depthRenderTarget.cpp:143-211).
            let htile = match (&po.op, po.regs.as_ref()) {
                (Op::Draw(_), Some(r)) if r.cx(0x010) & (1 << 29) != 0 => Some((
                    (u64::from(r.cx(0x005)) << 8) | (u64::from(r.cx(0x01E) & 0xff) << 40),
                    r.cx(0x011) & (1 << 29) == 0,
                )),
                _ => None,
            };
            let object_id = cdyn.as_ref().and_then(|d| d.object_id);
            if let Some(d) = &cdyn {
                if let Some(v) = d.object_id {
                    push[PUSH_OBJECT_ID as usize] = v;
                    any_push = true;
                }
                let n = d.clip_planes.len().min(32 - PUSH_CLIP_PLANES);
                if n > 0 {
                    push[PUSH_CLIP_PLANES..PUSH_CLIP_PLANES + n]
                        .copy_from_slice(&d.clip_planes[..n]);
                    any_push = true;
                }
            }
            if po.mesh.is_some() {
                any_push = true;
            }
            if !any_push {
                push.clear();
            }
            // An image bound as storage and sampled by the same op stays in GENERAL.
            let storage_images: Vec<usize> = views
                .iter()
                .filter(|(v, _)| textures.views[*v].storage)
                .map(|(v, _)| textures.views[*v].image)
                .collect();
            for d in descs.iter_mut() {
                if let DescKind::SampledImage { view, layout } = &mut d.kind
                    && let Some(tv) = textures.views.get((*view - TEX_VIEW0) as usize)
                    && storage_images.contains(&tv.image)
                {
                    *layout = ImageUseLayout::General;
                }
            }
            let (req, is_draw, draw_args, dispatch, st);
            let mut mesh_push: Option<MeshPush> = None;
            let mut indirect_params: Option<u64> = None;
            let mut mesh_launch: Option<(u32, u32)> = None;
            let mut vertex = Vec::new();
            let mut index = None;
            let mut guard: Option<GuardUse> = None;
            let mut cp_read: Option<CpArgs> = None;
            match &po.op {
                Op::Draw(d) => {
                    is_draw = true;
                    let (seg, ds) = cdraw.expect("draw: checked above");
                    let ours = crate::contract::key(seg, ds, stage_ids);
                    rep.keys.compare(
                        po.ordinal,
                        ours.as_ref().ok(),
                        orec.pipeline_key_hash,
                        &keys,
                    );
                    let key = if cfg.oracle_key {
                        let Some(key) = keys.get(&orec.pipeline_key_hash).copied() else {
                            return Err(Error::Stage(format!(
                                "op {}: oracle key {:016x} not in the store",
                                po.ordinal, orec.pipeline_key_hash
                            )));
                        };
                        rep.assist("graphics pipeline key taken from the store by the oracle's key hash (--oracle-key)");
                        if key.stage_ids != stage_ids {
                            return Err(Error::Stage(format!(
                                "op {}: store key stage ids {:x?} != resolved module ids {:x?}",
                                po.ordinal, key.stage_ids, stage_ids
                            )));
                        }
                        key
                    } else {
                        ours.map_err(|e| {
                            Error::Stage(format!(
                                "op {}: pipeline key not buildable from the draw state: {e}",
                                po.ordinal
                            ))
                        })?
                    };
                    let vs = r
                        .stages
                        .iter()
                        .find(|s| s.slot == 0)
                        .map_or(&[][..], |s| &s.vertex_resources[..]);
                    let mut vertex_caps = Vec::new();
                    if po.mesh.is_none() {
                        for (off, b) in
                            bind::vertex_buffers(vs, &key.vertex_input, &mut arena, &mem)?
                        {
                            if std::env::var_os("PSVI_FP_VERBOSE").is_some() {
                                let n = (b.bytes as usize).min(96);
                                let fl: Vec<f32> = arena.bytes[off as usize..off as usize + n]
                                    .chunks_exact(4)
                                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    .collect();
                                rep.line(format!("  op {} vertex binding @ {:#x} ({} bytes) attrs {:?} resources {:x?}: {fl:?}", po.ordinal, b.guest, b.bytes, &key.vertex_input.attributes[..key.vertex_input.attribute_count as usize], vs));
                            }
                            vertex.push(off);
                            vertex_caps.push(b.bytes);
                            buffers.push(b);
                        }
                    }
                    let regs = po.regs.as_ref().ok_or_else(|| {
                        Error::Stage(format!("op {}: no register snapshot", po.ordinal))
                    })?;
                    let mut dec = cdyn.take().expect("draw: dynamic state");
                    if std::env::var_os("PSVI_FP_NO_CULL").is_some() {
                        dec.state.cull_mode = 0;
                    }
                    // Cross-check only: viewport 0 / scissor 0 against the oracle record.
                    if let (Some(v), Some(sc)) = (dec.viewports.first(), dec.scissors.first()) {
                        let (sx, sy, sw, sh) = orec.scissor;
                        if (sx, sy, sw, sh) != (sc.x, sc.y, sc.width, sc.height) {
                            rep.scissor_mismatches += 1;
                            rep.line(format!(
                                "  op {} state: scissor {sc:?} differs from oracle {:?}",
                                po.ordinal, orec.scissor
                            ));
                        }
                        let ov = orec.viewport;
                        if v.width != 16384.0
                            && (ov[0] != v.x
                                || ov[1] != v.y
                                || ov[2] != v.width
                                || ov[3] != v.height)
                        {
                            rep.line(format!(
                                "  op {} state: viewport {v:?} differs from oracle {ov:?}",
                                po.ordinal
                            ));
                        }
                    }
                    if dec.viewports.len() as u32 != orec.viewport_count.max(1) {
                        rep.line(format!(
                            "  op {} state: {} viewports, oracle {}",
                            po.ordinal,
                            dec.viewports.len(),
                            orec.viewport_count
                        ));
                    }
                    rep.line(format!("  op {} draw: prim type {} (VGT_PRIMITIVE_TYPE), key topology {} patch points {}, kind {:?}", po.ordinal, regs.uc(0x242) & 0x3f, key.static_params.topology, key.static_params.patch_control_points, d.kind));
                    if std::env::var_os("PSVI_FP_VERBOSE").is_some() {
                        rep.line(format!(
                            "  op {} key {:?} rendering {:?}",
                            po.ordinal, key.static_params, key.rendering
                        ));
                    }
                    rep.line(format!("  op {} viewports {:?} scissors {:?} clip cntl {:#x} oracle viewport {:?} scissor {:?} state {:?}", po.ordinal, dec.viewports, dec.scissors, regs.cx(0x204), orec.viewport, orec.scissor, dec.state));
                    let instances = d.instances.max(1);
                    if let Some(ml) = po.mesh {
                        let regs = po.regs.as_ref().expect("checked above");
                        let (count, index_addr, elem) = match d.kind {
                            DrawKind::IndexAuto { vertex_count } => (vertex_count, None, 0u32),
                            DrawKind::Index {
                                index_address,
                                index_count,
                                ..
                            } => (index_count, Some(index_address), index_elem(d.index_type)),
                            DrawKind::IndexOffset {
                                index_offset,
                                index_count,
                                ..
                            } => {
                                let e = index_elem(d.index_type);
                                (
                                    index_count,
                                    Some(
                                        d.index_base
                                            .wrapping_add(u64::from(index_offset) * u64::from(e)),
                                    ),
                                    e,
                                )
                            }
                            DrawKind::Indirect {
                                base,
                                data_offset,
                                vertex_offset_reg: 0x280,
                                instance_offset_reg: 0x280,
                            } if ml.indirect_buffer => {
                                let a = base.wrapping_add(u64::from(data_offset));
                                let g = mesh_guard(
                                    &mut arena,
                                    &mem,
                                    po.ordinal,
                                    &ml,
                                    a,
                                    None,
                                    &mut guard_slots,
                                )?;
                                mesh_launch = Some((u32::MAX, u32::MAX));
                                guard = Some(g);
                                (u32::MAX, None, 0)
                            }
                            DrawKind::IndexIndirect {
                                base,
                                data_offset,
                                vertex_offset_reg: 0x280,
                                instance_offset_reg: 0x280,
                                index_offset_reg: None,
                            } if ml.indirect_buffer => {
                                let a = base.wrapping_add(u64::from(data_offset));
                                let e = index_elem(d.index_type);
                                let g = mesh_guard(
                                    &mut arena,
                                    &mem,
                                    po.ordinal,
                                    &ml,
                                    a,
                                    Some((d.index_base, d.index_buffer_size, e)),
                                    &mut guard_slots,
                                )?;
                                mesh_launch = Some((u32::MAX, u32::MAX));
                                guard = Some(g);
                                (u32::MAX, None, 0)
                            }
                            DrawKind::Indirect {
                                base,
                                data_offset,
                                vertex_offset_reg: 0x280,
                                instance_offset_reg: 0x280,
                            } => {
                                let rec = mesh_indirect_record(
                                    &mut arena,
                                    &mem,
                                    &preps,
                                    po.ordinal,
                                    base.wrapping_add(u64::from(data_offset)),
                                    false,
                                    cfg.real_gpu,
                                )?;
                                let params = MeshParams::from_record(&ml, &rec, false, 0, 0);
                                let (groups, inst) = params.launch;
                                mesh_push = Some(MeshPush {
                                    count: params.vertices,
                                    vertex_offset: params.base,
                                    elem: 0,
                                    index: None,
                                });
                                push_mesh_params(
                                    &mut arena,
                                    &ml,
                                    &params,
                                    &mut mesh_push,
                                    &mut indirect_params,
                                );
                                mesh_launch = Some((groups, inst));
                                mesh_indirect_note(&mut rep, po.ordinal, &rec, groups, inst);
                                (u32::MAX, None, 0)
                            }
                            DrawKind::IndexIndirect {
                                base,
                                data_offset,
                                vertex_offset_reg: 0x280,
                                instance_offset_reg: 0x280,
                                index_offset_reg: None,
                            } => {
                                let e = index_elem(d.index_type);
                                let rec = mesh_indirect_record(
                                    &mut arena,
                                    &mem,
                                    &preps,
                                    po.ordinal,
                                    base.wrapping_add(u64::from(data_offset)),
                                    true,
                                    cfg.real_gpu,
                                )?;
                                let limit = d.index_buffer_size;
                                let params = MeshParams::from_record(&ml, &rec, true, e, limit);
                                let (groups, inst) = params.launch;
                                // The indices the record reads: [first, first + vertices) of the index buffer.
                                let first = u64::from(rec[2].min(limit));
                                let a = d.index_base.wrapping_add(first * u64::from(e));
                                let begin = a & !3;
                                let end = (a + u64::from(params.vertices) * u64::from(e) + 3) & !3;
                                let mut raw = vec![0u8; (end - begin).max(4) as usize];
                                if !mem.read(begin, &mut raw) {
                                    return Err(Error::Input(format!(
                                        "op {}: mesh index buffer {a:#x}+{:#x} unreadable",
                                        po.ordinal,
                                        raw.len()
                                    )));
                                }
                                let (off, _, _) = arena.put_guest(begin, &raw);
                                mesh_push = Some(MeshPush {
                                    count: params.vertices,
                                    vertex_offset: params.base,
                                    elem: e,
                                    index: Some(off + (a & 3)),
                                });
                                push_mesh_params(
                                    &mut arena,
                                    &ml,
                                    &params,
                                    &mut mesh_push,
                                    &mut indirect_params,
                                );
                                mesh_launch = Some((groups, inst));
                                mesh_indirect_note(&mut rep, po.ordinal, &rec, groups, inst);
                                (u32::MAX, None, 0)
                            }
                            k => {
                                return Err(Error::Stage(format!(
                                    "op {}: mesh draw kind {k:?} not wired yet",
                                    po.ordinal
                                )));
                            }
                        };
                        if let Some((groups, inst)) = mesh_launch {
                            // Indirect: launch and push data set above (guarded: read from the
                            // guard slot, parameters by device address from the slot).
                            draw_args = Some(match &guard {
                                Some(g) => DrawArgs::MeshIndirect {
                                    res: GUARD,
                                    offset: u64::from(g.slot) * SLOT_BYTES,
                                },
                                None => DrawArgs::Mesh {
                                    x: groups,
                                    y: inst,
                                    z: 1,
                                },
                            });
                            dispatch = None;
                            req = pipes::graphics_request(key, &rect);
                            st = Some(dec);
                            return Ok(Some(Prep {
                                ordinal: po.ordinal,
                                req,
                                descs,
                                push,
                                is_draw,
                                draw_args,
                                dispatch,
                                state: st,
                                buffers,
                                vertex,
                                index,
                                views,
                                compute,
                                chain: ci,
                                program,
                                resolve_ns: po.resolve_ns,
                                mesh: mesh_push,
                                page_table,
                                mesh_params: indirect_params,
                                guard,
                                cp_read,
                                writes_memory: addr_writes,
                                modules: stage_mods.clone(),
                                oracle_key: cfg.oracle_key,
                                heap: uses_heap,
                                db_clear,
                                db_values,
                                htile,
                                xor: any_xor,
                                fill: po.uniform_fill,
                                planes,
                                dcc: dcc_targets.clone(),
                            }));
                        }
                        if ml.fast_launch && index_addr.is_some() {
                            return Err(Error::Stage(format!(
                                "op {}: fast-launch mesh draw with indices (reference: not implemented)",
                                po.ordinal
                            )));
                        }
                        if count > crate::safety::MAX_VERTICES {
                            return Err(Error::Input(format!(
                                "op {}: {count} mesh input vertices over the cap",
                                po.ordinal
                            )));
                        }
                        let groups = ml.groups(count);
                        mesh_push = Some(MeshPush {
                            count,
                            vertex_offset: regs.uc(GE_INDX_OFFSET),
                            elem,
                            index: None,
                        });
                        if let Some(a) = index_addr {
                            // Mesh shaders read the guest indices in whole dwords by device address.
                            let begin = a & !3;
                            let end = (a + u64::from(count) * u64::from(elem) + 3) & !3;
                            let mut raw = vec![0u8; (end - begin) as usize];
                            if !mem.read(begin, &mut raw) {
                                return Err(Error::Input(format!(
                                    "op {}: mesh index buffer {a:#x}+{:#x} unreadable",
                                    po.ordinal,
                                    raw.len()
                                )));
                            }
                            let (off, _, _) = arena.put_guest(begin, &raw);
                            mesh_push.as_mut().expect("set").index = Some(off + (a & 3));
                        }
                        draw_args = Some(DrawArgs::Mesh {
                            x: groups,
                            y: instances,
                            z: 1,
                        });
                        dispatch = None;
                        req = pipes::graphics_request(key, &rect);
                        st = Some(dec);
                        let _ = object_id;
                        return Ok(Some(Prep {
                            ordinal: po.ordinal,
                            req,
                            descs,
                            push,
                            is_draw,
                            draw_args,
                            dispatch,
                            state: st,
                            buffers,
                            vertex,
                            index,
                            views,
                            compute,
                            chain: ci,
                            program,
                            resolve_ns: po.resolve_ns,
                            mesh: mesh_push,
                            page_table,
                            mesh_params: indirect_params,
                            guard,
                            cp_read,
                            writes_memory: addr_writes,
                            modules: stage_mods.clone(),
                            oracle_key: cfg.oracle_key,
                            heap: uses_heap,
                            db_clear,
                            db_values,
                            htile,
                            xor: any_xor,
                            fill: po.uniform_fill,
                            planes,
                            dcc: dcc_targets.clone(),
                        }));
                    }
                    if regs.uc(0x242) & 0x3f == 19 {
                        // kQuadListLegacy: the reference draws a fan per quad; the key's fan
                        // topology does not fit record's shared quad index buffer (triangle list).
                        return Err(Error::Stage(format!(
                            "op {}: legacy quad list (fan per quad) not wired",
                            po.ordinal
                        )));
                    }
                    // First vertex / instance of direct draws (renderDraw.cpp ResolveDrawOffsets):
                    // GE_INDX_OFFSET, or with a rewritten vertex fetch the VS's vertex/instance
                    // offset SGPRs from its user data.
                    let (vertex_offset, instance_offset) = {
                        let vs_stage = r.stages.iter().find(|s| s.slot == 0);
                        let vs_info = match vs_stage.and_then(|s| s.module_id) {
                            Some(id) => Some(modules.get(programs.store(), id)?.info),
                            None => None,
                        };
                        draw_offsets(
                            regs.uc(GE_INDX_OFFSET),
                            !vs.is_empty(),
                            vs_info.as_ref(),
                            vs_stage.map_or(&[][..], |s| &s.user_data[..]),
                        )
                    };
                    if vertex_offset != 0 || instance_offset != 0 {
                        rep.line(format!("  op {} first vertex {vertex_offset}, first instance {instance_offset}", po.ordinal));
                    }
                    draw_args = Some(match d.kind {
                        DrawKind::IndexAuto { vertex_count } => DrawArgs::Direct {
                            vertex_count,
                            instance_count: instances,
                            first_vertex: vertex_offset as u32,
                            first_instance: instance_offset,
                        },
                        DrawKind::Index {
                            index_address,
                            index_count,
                            ..
                        } => {
                            let (off, size) = indices(
                                &mut arena,
                                &mem,
                                po.ordinal,
                                index_address,
                                index_count,
                                d.index_type,
                                &key.vertex_input,
                                &vertex_caps,
                            )?;
                            index = Some(psvi_record::input::IndexBuffer {
                                res: ARENA,
                                offset: off,
                                index_size: size,
                            });
                            DrawArgs::Indexed {
                                index_count,
                                instance_count: instances,
                                first_index: 0,
                                vertex_offset,
                                first_instance: instance_offset,
                            }
                        }
                        DrawKind::IndexOffset {
                            index_offset,
                            index_count,
                            ..
                        } => {
                            let elem = if d.index_type & 3 == 1 {
                                4
                            } else if d.index_type & 3 == 2 {
                                1
                            } else {
                                2
                            };
                            let addr = d.index_base.wrapping_add(u64::from(index_offset) * elem);
                            let (off, size) = indices(
                                &mut arena,
                                &mem,
                                po.ordinal,
                                addr,
                                index_count,
                                d.index_type,
                                &key.vertex_input,
                                &vertex_caps,
                            )?;
                            index = Some(psvi_record::input::IndexBuffer {
                                res: ARENA,
                                offset: off,
                                index_size: size,
                            });
                            DrawArgs::Indexed {
                                index_count,
                                instance_count: instances,
                                first_index: 0,
                                vertex_offset,
                                first_instance: instance_offset,
                            }
                        }
                        DrawKind::Indirect {
                            base,
                            data_offset,
                            vertex_offset_reg: 0x280,
                            instance_offset_reg: 0x280,
                        } => {
                            let a = base.wrapping_add(u64::from(data_offset));
                            let off = indirect_source(&mut arena, &mem, po.ordinal, a, 16)?;
                            let (capacity, instance_capacity) =
                                vertex_capacities(&key.vertex_input, &vertex_caps);
                            let slot = guard_slots;
                            guard_slots += 1;
                            guard = Some(GuardUse {
                                slot,
                                job: GuardJob::Draw {
                                    source_word: (off / 4) as u32,
                                    indexed: false,
                                    capacity,
                                    max_count: safety::MAX_VERTICES,
                                    max_instances: safety::MAX_INSTANCES,
                                    max_total: psvi_record::guard::MAX_TOTAL_ELEMENTS,
                                    instance_capacity,
                                },
                                index_arena: None,
                                source: (a, 16),
                                mesh_params: false,
                            });
                            DrawArgs::Indirect {
                                res: GUARD,
                                offset: u64::from(slot) * SLOT_BYTES,
                                count: 1,
                                stride: 16,
                                indexed: false,
                            }
                        }
                        // Indexed indirect (record: index count, instances, first index, base
                        // vertex, first instance): the whole index buffer is bound (indices
                        // checked against the vertex buffers), the record goes through the guard
                        // with the index capacity.
                        DrawKind::IndexIndirect {
                            base,
                            data_offset,
                            vertex_offset_reg: 0x280,
                            instance_offset_reg: 0x280,
                            index_offset_reg: None,
                        } => {
                            let a = base.wrapping_add(u64::from(data_offset));
                            let off = indirect_source(&mut arena, &mem, po.ordinal, a, 20)?;
                            let count = d.index_buffer_size;
                            let (ioff, isize) = indices(
                                &mut arena,
                                &mem,
                                po.ordinal,
                                d.index_base,
                                count,
                                d.index_type,
                                &key.vertex_input,
                                &vertex_caps,
                            )?;
                            index = Some(psvi_record::input::IndexBuffer {
                                res: ARENA,
                                offset: ioff,
                                index_size: isize,
                            });
                            let (_, instance_capacity) =
                                vertex_capacities(&key.vertex_input, &vertex_caps);
                            let slot = guard_slots;
                            guard_slots += 1;
                            guard = Some(GuardUse {
                                slot,
                                job: GuardJob::Draw {
                                    source_word: (off / 4) as u32,
                                    indexed: true,
                                    capacity: count,
                                    max_count: safety::MAX_VERTICES,
                                    max_instances: safety::MAX_INSTANCES,
                                    max_total: psvi_record::guard::MAX_TOTAL_ELEMENTS,
                                    instance_capacity,
                                },
                                index_arena: None,
                                source: (a, 20),
                                mesh_params: false,
                            });
                            DrawArgs::Indirect {
                                res: GUARD,
                                offset: u64::from(slot) * SLOT_BYTES,
                                count: 1,
                                stride: 20,
                                indexed: true,
                            }
                        }
                        k => {
                            return Err(Error::Stage(format!(
                                "op {}: draw kind {k:?} not wired yet",
                                po.ordinal
                            )));
                        }
                    });
                    dispatch = None;
                    req = pipes::graphics_request(key, &rect);
                    st = Some(dec);
                }
                Op::Dispatch(d) => {
                    if std::env::var_os("PSVI_FP_VERBOSE").is_some() {
                        rep.line(format!("  op {} dispatch {d:?}", po.ordinal));
                    }
                    is_draw = false;
                    draw_args = None;
                    st = None;
                    dispatch = Some(match d.kind {
                        // Command-processor semantics: the arguments are read when the op
                        // executes (submit_batch), the dispatch is direct.
                        _ if po.cp_read_args.is_some() => {
                            let (Some(a), Some(g)) = (po.cp_read_args, group_size) else {
                                return Err(Error::Stage(format!(
                                    "op {}: thread-dimension dispatch without a group size",
                                    po.ordinal
                                )));
                            };
                            let off = indirect_source(&mut arena, &mem, po.ordinal, a, 12)?;
                            cp_read = Some(CpArgs {
                                record: off,
                                group: g,
                                dims_at,
                            });
                            [0, 0, 0]
                        }
                        // Group counts as resolve derived them (thread counts divided by the
                        // group size under USE_THREAD_DIMENSIONS).
                        DispatchKind::Direct { x, y, z } => r
                            .stages
                            .first()
                            .and_then(|s| s.workgroup_counts)
                            .unwrap_or([x, y, z]),
                        DispatchKind::Indirect { base, offset } => {
                            let a = base.wrapping_add(u64::from(offset));
                            guard = Some(dispatch_guard(
                                &mut arena,
                                &mem,
                                po.ordinal,
                                a,
                                &mut guard_slots,
                            )?);
                            [0, 0, 0]
                        }
                        DispatchKind::IndirectAddress { address } => {
                            guard = Some(dispatch_guard(
                                &mut arena,
                                &mem,
                                po.ordinal,
                                address,
                                &mut guard_slots,
                            )?);
                            [0, 0, 0]
                        }
                    });
                    req = pipes::compute_request(stage_ids[0], live_reqs.get(&stage_ids[0]));
                }
                _ => return Ok(None),
            }
            for b in buffers.iter().filter(|b| b.written) {
                let alias: Vec<String> = targets
                    .iter()
                    .filter(|t| {
                        t.guest_address < b.guest + b.bytes
                            && b.guest < t.guest_address + t.layout.total_bytes()
                    })
                    .map(|t| format!("{}{}", t.role.name(), t.slot))
                    .collect();
                rep.line(format!(
                    "  op {} writes guest buffer {:#x}+{:#x}{}",
                    po.ordinal,
                    b.guest,
                    b.bytes,
                    if alias.is_empty() { String::new() } else { format!(" OVERLAPPING target memory of {alias:?} (written to the arena copy only)") }
                ));
            }
            Ok(Some(Prep {
                ordinal: po.ordinal,
                req,
                descs,
                push,
                is_draw,
                draw_args,
                dispatch,
                state: st,
                buffers,
                vertex,
                index,
                views,
                compute,
                chain: ci,
                program,
                resolve_ns: po.resolve_ns,
                mesh: mesh_push,
                page_table,
                mesh_params: indirect_params,
                guard,
                cp_read,
                writes_memory: addr_writes,
                modules: stage_mods.clone(),
                oracle_key: is_draw && cfg.oracle_key,
                heap: uses_heap,
                db_clear,
                db_values,
                htile,
                xor: any_xor,
                fill: po.uniform_fill,
                planes,
                dcc: dcc_targets.clone(),
            }))
        })();
        match r {
            Ok(Some(p)) => preps.push(p),
            Ok(None) => {}
            Err(e) if cfg.frame.is_some() => {
                rep.line(format!(
                    "  pass {} skipped (assisted): op {}: {e} [reference status {}]",
                    chain[ci0].pass,
                    po.ordinal,
                    oracle
                        .ops
                        .get(po.ordinal as usize)
                        .map_or("?", |o| psvi_oracle::status::name(o.status))
                ));
                skipped[ci0] = Some(format!("op {}: {e}", po.ordinal));
                preps.retain(|p| p.chain != ci0);
            }
            Err(e) => return Err(e),
        }
    }
    if omitted > 0 {
        rep.line(format!(
            "OMITTED {omitted} ops (--omit-ops, diagnostic: pictures are not the reference's)"
        ));
        // GPU safety (upstream-missing at op granularity): no op left in the run may read what
        // an omitted op writes (2026-11-29: a pass-15 run with its thread-dimension dispatches
        // omitted timed out the gfx ring; their consumers ran on inputs nobody produced).
        let omitted_op = |o: u64| cfg.omit_ops.iter().any(|&(a, b)| (a..=b).contains(&o));
        let t: Vec<crate::upstream::OpTouches> = driven
            .ops
            .iter()
            .filter_map(|po| {
                po.contract
                    .as_ref()
                    .map(|seg| crate::upstream::touches(chain_of(po.ordinal), po.ordinal, seg))
            })
            .collect();
        let lost: Vec<(u64, crate::upstream::Touch)> = t
            .iter()
            .filter(|o| omitted_op(o.op))
            .flat_map(|o| o.writes.iter().map(move |w| (o.op, *w)))
            .collect();
        for o in t.iter().filter(|o| !omitted_op(o.op)) {
            if let Some(r) = o.reads.iter().find_map(|r| {
                lost.iter().find(|(wo, w)| *wo < o.op && w.overlaps(r)).map(|x| x.0)
            }) && preps.iter().any(|p| p.ordinal == o.op)
            {
                return Err(Error::Stage(format!(
                    "--omit-ops refused: op {} reads what omitted op {r} writes (upstream-missing)",
                    o.op
                )));
            }
        }
    }
    // Depth textures later bound as storage were moved to their colour equivalent: sampled
    // descriptors written before that use the colour layout.
    for p in preps.iter_mut() {
        for d in p.descs.iter_mut() {
            if let DescKind::SampledImage { view, layout } = &mut d.kind
                && *layout == ImageUseLayout::DepthReadOnly
                && let Some(tv) = textures.views.get((*view - TEX_VIEW0) as usize)
                && textures.images[tv.image].aspect == aspect::COLOR
            {
                // The plan access of a sampled view is `Usage::Sampled` (read-only optimal);
                // GENERAL only when the same op also binds the image as storage.
                let also_storage = p.views.iter().any(|(w, _)| {
                    textures.views[*w].storage && textures.views[*w].image == tv.image
                });
                *layout = if also_storage {
                    ImageUseLayout::General
                } else {
                    ImageUseLayout::ShaderReadOnly
                };
            }
        }
    }
    // Pages an earlier run saw faulting (device-address reads of unmapped pages).
    if preps.iter().any(|p| p.page_table) && !cfg.bda_pages.is_empty() {
        let mut added = 0;
        for &pg in &cfg.bda_pages {
            let page = 1u64 << PT.page_bits;
            let a = pg & !(page - 1);
            if arena.find_guest(a, page).is_some() {
                continue;
            }
            let mut buf = vec![0u8; page as usize];
            if mem.read(a, &mut buf) {
                arena.put_guest(a, &buf);
                added += 1;
            }
        }
        rep.line(format!(
            "page table: {added} pages from earlier faults copied into the arena"
        ));
    }
    // GPU safety: CPU-side caps of every guest-derived count (frame mode: the pass is skipped).
    let mut refused: Vec<(usize, String)> = Vec::new();
    for p in &preps {
        let mut r = Ok(());
        if let Some(a) = &p.draw_args
            && p.guard.is_none()
        {
            r = safety::check_draw(p.ordinal, a);
        }
        if let Some(g) = &p.dispatch
            && r.is_ok()
            && p.guard.is_none()
        {
            r = safety::check_dispatch(p.ordinal, g);
        }
        if let Err(e) = r {
            if cfg.frame.is_none() {
                return Err(e);
            }
            refused.push((p.chain, e.to_string()));
        }
    }
    // `PSVI_FP_EXCLUDE_PASSES=a,b,...` (frame mode): passes kept off the GPU (e.g. one that hung
    // the ring); their dependants become upstream-missing like those of a refused pass.
    if cfg.frame.is_some()
        && let Ok(v) = std::env::var("PSVI_FP_EXCLUDE_PASSES")
    {
        let ex: Vec<u32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        for (ci, c) in chain.iter().enumerate() {
            if ex.contains(&c.pass) {
                refused.push((ci, "excluded (PSVI_FP_EXCLUDE_PASSES)".to_string()));
            }
        }
    }
    // `PSVI_FP_PASSES_FROM_CAPTURE=a,b,...` (frame mode, shortcut): passes kept off the GPU whose
    // side effects come from the capture instead: the buffer ranges they write start, before the
    // next pass, from the capture's memory at `PSVI_FP_GPU_MEMORY_CALL` (the emulator's
    // write-back of GPU-owned memory), their render targets from golden end images. Their
    // dependants run (assisted) when every output is covered; readers of an uncovered output
    // (page-table writes, storage images that are no golden target, unreadable ranges) stay
    // upstream-missing.
    let from_capture: Vec<usize> = if cfg.frame.is_some()
        && let Ok(v) = std::env::var("PSVI_FP_PASSES_FROM_CAPTURE")
    {
        let ps: Vec<u32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        (0..chain.len()).filter(|ci| ps.contains(&chain[*ci].pass)).collect()
    } else {
        Vec::new()
    };
    let fc_call: Option<u32> = std::env::var("PSVI_FP_GPU_MEMORY_CALL")
        .ok()
        .and_then(|v| v.parse::<u32>().ok());
    if !from_capture.is_empty() && fc_call.is_none() {
        return Err(Error::Input(
            "PSVI_FP_PASSES_FROM_CAPTURE needs PSVI_FP_GPU_MEMORY_CALL (the capture call whose memory holds the written-back outputs)".into(),
        ));
    }
    // Per from-capture chain pass: covered buffer ranges, and the uncovered writes.
    let mut fc_covered: Vec<(usize, Vec<(u64, u64)>)> = Vec::new();
    let mut fc_uncovered: Vec<(usize, u64, crate::upstream::Touch)> = Vec::new();
    if let Some(c) = fc_call
        && !from_capture.is_empty()
    {
        let late = cap.memory_at(c);
        let mut tmp = vec![0u8; 1 << 20];
        for &ci in &from_capture {
            refused.push((
                ci,
                format!("from capture (PSVI_FP_PASSES_FROM_CAPTURE: buffer outputs from the capture's memory at call {c}, targets from golden)"),
            ));
            let tgt: Vec<u64> = all_targets
                .iter()
                .filter(|(k, _)| *k == ci)
                .map(|(_, t)| t.guest_address)
                .collect();
            let mut cov: Vec<(u64, u64)> = Vec::new();
            for po in driven.ops.iter().filter(|po| chain_of(po.ordinal) == ci) {
                let Some(seg) = po.contract.as_ref() else { continue };
                for w in crate::upstream::touches(ci, po.ordinal, seg).writes {
                    let ok = match w {
                        crate::upstream::Touch::Range { address, image: true, .. } => tgt.contains(&address),
                        crate::upstream::Touch::Range { address, bytes, image: false } => {
                            let mut o = 0u64;
                            let mut ok = true;
                            while o < bytes && ok {
                                let n = (bytes - o).min(tmp.len() as u64) as usize;
                                ok = late.read(address + o, &mut tmp[..n]).is_ok();
                                o += n as u64;
                            }
                            if ok && !cov.contains(&(address, bytes)) {
                                cov.push((address, bytes));
                            }
                            ok
                        }
                        _ => false,
                    };
                    if !ok {
                        fc_uncovered.push((ci, po.ordinal, w));
                    }
                }
            }
            let l = format!(
                "PASS {} FROM CAPTURE (shortcut): {} written buffer ranges ({} MiB) from the capture's memory at call {c}, targets from golden; {} outputs NOT covered{}",
                chain[ci].pass,
                cov.len(),
                cov.iter().map(|r| r.1).sum::<u64>() >> 20,
                fc_uncovered.iter().filter(|u| u.0 == ci).count(),
                fc_uncovered
                    .iter()
                    .filter(|u| u.0 == ci)
                    .take(8)
                    .map(|(_, o, w)| format!(" [op {o}: {w:?}]"))
                    .collect::<String>()
            );
            rep.line(l.clone());
            rep.assist(l);
            fc_covered.push((ci, cov));
        }
    }
    for (ci, e) in refused {
        if skipped[ci].is_none() {
            rep.line(format!("  pass {} skipped (assisted): {e}", chain[ci].pass));
            skipped[ci] = Some(e);
        }
        preps.retain(|p| p.chain != ci);
    }
    for n in &textures.notes {
        rep.line(format!("  texture note: {n}"));
    }
    rep.line(safety::rss_line("after textures"));
    for (i, t) in textures.images.iter().enumerate() {
        rep.line(format!(
            "  texture {i} @ {:#x}: {:?} {}x{}x{} levels {} layers {} from {}",
            t.address,
            t.format,
            t.extent[0],
            t.extent[1],
            t.extent[2],
            t.levels,
            t.layers,
            match &t.source {
                TexSource::GoldenPass(p) => format!("golden pass {p} (GPU-written input)"),
                TexSource::GpuState => "gpu-state at the window start (GPU-written input)".into(),
                TexSource::Guest => "guest memory, detiled (CPU-written)".into(),
                TexSource::Null => "null T# (zero image)".into(),
                TexSource::Target(ti) =>
                    format!("the run's render target {ti} (GPU-written in the run)"),
                TexSource::TargetCopy(ti, c) =>
                    format!("copy of the run's render target {ti} before chain pass {c}"),
            }
        ));
    }
    // Side effects of skipped passes (step 3): passes reading a storage buffer/image or
    // page-table range that a skipped pass (or an upstream-missing one) should have written are
    // not rendered ("upstream-missing"): they would run on inputs nobody produced.
    if cfg.frame.is_some() {
        let mut touches: Vec<crate::upstream::OpTouches> = driven
            .ops
            .iter()
            .filter_map(|po| {
                po.contract
                    .as_ref()
                    .map(|seg| crate::upstream::touches(chain_of(po.ordinal), po.ordinal, seg))
            })
            .collect();
        // From-capture passes lose only their uncovered outputs.
        for t in touches.iter_mut().filter(|t| from_capture.contains(&t.pass)) {
            let (p, o) = (t.pass, t.op);
            t.writes.retain(|w| fc_uncovered.iter().any(|u| u.0 == p && u.1 == o && u.2 == *w));
        }
        let roots: Vec<bool> = skipped.iter().map(Option::is_some).collect();
        let missing = crate::upstream::upstream_missing(chain.len(), &touches, &roots);
        let mut n_missing = 0;
        for (ci, m) in missing.iter().enumerate() {
            let Some(m) = m else { continue };
            n_missing += 1;
            let ch: Vec<String> = crate::upstream::chain(ci, &missing)
                .iter()
                .map(|c| chain[*c].pass.to_string())
                .collect();
            let why = format!(
                "upstream-missing: op {} reads what op {} of pass {} should have written (chain {})",
                m.reader_op,
                m.writer_op,
                chain[m.from_pass].pass,
                ch.join(" <- ")
            );
            rep.line(format!("  pass {} not rendered: {why}", chain[ci].pass));
            skipped[ci] = Some(why);
            preps.retain(|p| p.chain != ci);
        }
        rep.upstream_missing = n_missing;
        // Blockers: per root skip category, how many passes become renderable (skip and
        // upstream-missing both lifted) if that category alone were fixed.
        let cats: Vec<Option<String>> = roots
            .iter()
            .enumerate()
            .map(|(ci, r)| {
                r.then(|| crate::summary::reason_category(skipped[ci].as_deref().unwrap_or("")))
            })
            .collect();
        let blocked = |rs: &[bool]| {
            let m = crate::upstream::upstream_missing(chain.len(), &touches, rs);
            rs.iter()
                .zip(&m)
                .filter(|(r, m)| **r || m.is_some())
                .count()
        };
        let base = blocked(&roots);
        let mut uniq: Vec<String> = cats.iter().flatten().cloned().collect();
        uniq.sort();
        uniq.dedup();
        let mut gains: Vec<(usize, String, usize)> = uniq
            .into_iter()
            .map(|c| {
                let rs: Vec<bool> = roots
                    .iter()
                    .zip(&cats)
                    .map(|(r, k)| *r && k.as_deref() != Some(c.as_str()))
                    .collect();
                let direct = cats
                    .iter()
                    .filter(|k| k.as_deref() == Some(c.as_str()))
                    .count();
                (base - blocked(&rs), c, direct)
            })
            .collect();
        gains.sort_by_key(|g| std::cmp::Reverse(g.0));
        rep.line(format!(
            "blockers: {} passes skipped, {} upstream-missing ({} not renderable)",
            roots.iter().filter(|r| **r).count(),
            n_missing,
            base
        ));
        for (g, c, d) in &gains {
            rep.blockers
                .push(format!("fixing \"{c}\" ({d} passes) unlocks {g} passes"));
        }
        for b in rep.blockers.clone() {
            rep.line(format!("  blocker: {b}"));
        }
    }
    // Golden data flow (the strict meter): a pass is "golden upstream" when it is assisted, uses
    // an oracle pipeline key, or
    // reads an image or buffer range that golden data reached (golden-filled targets of assisted
    // passes, golden-pass textures/start images, and transitively whatever such passes wrote).
    // Ops reading through the address page table read any buffer; ops writing through it taint
    // every buffer.
    let golden_upstream: Vec<bool> = {
        let mut img: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut bufs: Vec<(u64, u64)> = Vec::new();
        let mut all_bufs = false;
        let mut out = vec![false; chain.len()];
        for ci in 0..chain.len() {
            let targets: Vec<u64> = all_targets
                .iter()
                .filter(|(c, _)| *c == ci)
                .map(|(_, t)| t.guest_address)
                .collect();
            let ops: Vec<&Prep> = preps.iter().filter(|p| p.chain == ci).collect();
            // An oracle-keyed pipeline (diagnostic --oracle-key) is oracle data too.
            let mut t = skipped[ci].is_some()
                || targets.iter().any(|a| img.contains(a))
                || ops.iter().any(|p| p.oracle_key);
            // Single-pass / --from mode: start images come from earlier golden passes.
            t |= cfg.frame.is_none();
            for p in &ops {
                for (v, _) in &p.views {
                    let ti = &textures.images[textures.views[*v].image];
                    t |= img.contains(&ti.address) || matches!(ti.source, TexSource::GoldenPass(_));
                }
                for b in &p.buffers {
                    t |= all_bufs
                        || bufs
                            .iter()
                            .any(|&(a, n)| b.guest < a + n && a < b.guest + b.bytes);
                }
                t |= p.page_table && (all_bufs || !bufs.is_empty());
            }
            if t {
                img.extend(targets);
                if let Some((_, cov)) = fc_covered.iter().find(|f| f.0 == ci) {
                    bufs.extend(cov.iter().copied());
                }
                for p in &ops {
                    for (v, _) in &p.views {
                        if textures.views[*v].storage {
                            img.insert(textures.images[textures.views[*v].image].address);
                        }
                    }
                    bufs.extend(
                        p.buffers
                            .iter()
                            .filter(|b| b.written)
                            .map(|b| (b.guest, b.bytes)),
                    );
                    all_bufs |= p.page_table && p.buffers.iter().any(|b| b.written);
                }
            }
            out[ci] = t;
        }
        out
    };
    // Diagnostic: execute only ops up to this ordinal (bisecting which op of a pass goes wrong).
    if let Some(last) = std::env::var("PSVI_FP_LAST_OP")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
    {
        preps.retain(|p| p.ordinal <= last);
        rep.line(format!("PSVI_FP_LAST_OP={last}: ops after it dropped"));
    }
    rep.line(format!(
        "prepared {} ops; upload arena {} KiB",
        preps.len(),
        arena.bytes.len() / 1024
    ));

    // Arena aliasing: guest ranges held by more than one arena copy (writes through one copy
    // do not reach readers of another).
    {
        let copies = arena.guest_copies();
        let mut aliased = 0usize;
        for p in &preps {
            let Some(g) = &p.guard else { continue };
            let (a, n) = g.source;
            let k = copies
                .iter()
                .filter(|(ca, cn, _)| *ca < a + n && a < ca + cn)
                .count();
            if std::env::var_os("PSVI_FP_GUARD_WRITERS").is_some() {
                let w: Vec<String> = preps
                    .iter()
                    .filter(|q| q.ordinal < p.ordinal && q.writes(a, n))
                    .map(|q| format!("{}{}", q.ordinal, if q.writes_memory { "(pt)" } else { "" }))
                    .collect();
                rep.line(format!(
                    "  guard source op {}: {a:#x}+{n} written by earlier ops {w:?}",
                    p.ordinal
                ));
            }
            if k > 1 {
                aliased += 1;
                if aliased <= 5 {
                    rep.line(format!(
                        "  ALIASED indirect source op {}: {a:#x}+{n} lies in {k} arena copies",
                        p.ordinal
                    ));
                }
            }
        }
        // Any guest bytes held by two copies: a GPU write through one copy is invisible to
        // readers of the other (and the page table maps each page to one copy only).
        let mut sorted: Vec<(u64, u64, u64)> = copies.to_vec();
        sorted.sort_unstable();
        let (mut pairs, mut written_pairs) = (0usize, 0usize);
        for i in 0..sorted.len() {
            let (a, n, _) = sorted[i];
            for &(b, m, _) in &sorted[i + 1..] {
                if b >= a + n {
                    break;
                }
                pairs += 1;
                let (lo, hi) = (b, (a + n).min(b + m));
                let w = preps.iter().any(|p| p.writes(lo, hi - lo) && !p.writes_memory);
                if w {
                    written_pairs += 1;
                    if written_pairs <= 8 {
                        rep.line(format!(
                            "  ARENA ALIAS: copies {a:#x}+{n:#x} and {b:#x}+{m:#x} overlap ({lo:#x}..{hi:#x}), an op writes there"
                        ));
                    }
                }
            }
        }
        rep.line(format!(
            "arena: {} guest copies; {aliased} guarded indirect sources lie in more than one copy; {pairs} overlapping copy pairs, {written_pairs} of them in GPU-written bytes",
            copies.len()
        ));
    }
    // Views inside their images (checked again by psvi-vk at creation).
    for (vi, v) in textures.views.iter().enumerate() {
        let t = &textures.images[v.image];
        if v.base_level + v.level_count > t.levels || v.base_layer + v.layer_count > t.layers {
            rep.line(format!(
                "  VIEW OUTSIDE IMAGE: view {vi} {v:?} on image {} ({:?} {:?} levels {} layers {} {:?})",
                v.image, t.format, t.extent, t.levels, t.layers, t.source
            ));
        }
    }
    // Diagnostic `PSVI_FP_INPUT_SOURCES=lo-hi` (oracle ordinals): where every buffer an op of
    // the range reads gets its bytes from: an earlier op of this run (GPU-produced in the run),
    // the GPU-owned overlay (a range some op of the run writes, no earlier writer), or the CPU
    // memory at the op's release; for the last, whether the capture's bytes change between the
    // op's call and the overlay call (`PSVI_FP_GPU_MEMORY_CALL`, else the capture end): such a
    // range was produced by someone the run does not replay (STALE: the next hang candidate).
    if let Some((lo, hi)) = std::env::var("PSVI_FP_INPUT_SOURCES").ok().and_then(|v| {
        let (a, b) = v.split_once('-')?;
        Some((a.parse::<u64>().ok()?, b.parse::<u64>().ok()?))
    }) {
        let overlay = std::env::var("PSVI_FP_GPU_MEMORY_CALL")
            .ok()
            .and_then(|v| v.parse::<u32>().ok());
        let later_call = overlay.unwrap_or(cap.num_calls().saturating_sub(1));
        let calls: std::collections::HashMap<u64, (u32, Option<u64>)> = driven
            .ops
            .iter()
            .map(|o| (o.ordinal, (o.call, o.cp_read_args)))
            .collect();
        let mut mems: std::collections::HashMap<u32, psvi_capture::GuestMemory<'_>> = std::collections::HashMap::new();
        let late_mem = cap.memory_at(later_call);
        let (mut n_run, mut n_overlay, mut n_stale, mut n_cpu, mut n_wild) = (0u32, 0u32, 0u32, 0u32, 0u32);
        let diff = |a: &psvi_capture::GuestMemory<'_>, b: &psvi_capture::GuestMemory<'_>, g: u64, n: u64| -> Option<u64> {
            let mut d = 0u64;
            let (mut x, mut y) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
            let mut o = 0u64;
            while o < n {
                let k = (n - o).min(1 << 20) as usize;
                a.read(g + o, &mut x[..k]).ok()?;
                b.read(g + o, &mut y[..k]).ok()?;
                d += x[..k].iter().zip(&y[..k]).filter(|(p, q)| p != q).count() as u64;
                o += k as u64;
            }
            Some(d)
        };
        rep.line(format!(
            "INPUT SOURCES ops {lo}..={hi} (later memory: call {later_call}{})",
            if overlay.is_some() { ", the GPU-owned overlay" } else { ", capture end; no overlay" }
        ));
        for (pi, p) in preps.iter().enumerate() {
            if p.ordinal < lo || p.ordinal > hi {
                continue;
            }
            let (call, cp_args) = calls.get(&p.ordinal).copied().unwrap_or((0, None));
            let mem = mems.entry(call).or_insert_with(|| cap.memory_at(call));
            let mut items: Vec<(u64, u64, &str)> = p
                .buffers
                .iter()
                .filter(|b| b.read || !b.written)
                .map(|b| (b.guest, b.bytes, if b.written { "rw" } else { "r" }))
                .collect();
            if let Some(a) = cp_args {
                items.push((a, 12, "thread-dims"));
            }
            if let Some(g) = &p.guard {
                items.push((g.source.0, g.source.1, "indirect"));
            }
            let mut parts = Vec::new();
            for (g, n, kind) in items {
                let earlier: Vec<u64> = preps[..pi]
                    .iter()
                    .filter(|q| q.writes(g, n))
                    .map(|q| q.ordinal)
                    .collect();
                let src = if let Some(&w) = earlier.last() {
                    n_run += 1;
                    let wild = preps[..pi].iter().filter(|q| q.writes(g, n)).all(|q| q.writes_memory);
                    if wild {
                        n_wild += 1;
                    }
                    format!("run op {w}{} ({} writers)", if wild { " via page table only" } else { "" }, earlier.len())
                } else if let Some(q) = preps.iter().find(|q| q.writes(g, n) && !q.writes_memory) {
                    if overlay.is_some() {
                        n_overlay += 1;
                        format!("overlay (first in-run writer op {})", q.ordinal)
                    } else {
                        n_stale += 1;
                        format!("STALE: GPU-owned (in-run writer op {} comes later), capture bytes", q.ordinal)
                    }
                } else {
                    match diff(mem, &late_mem, g, n.min(256 << 20)) {
                        Some(0) => {
                            n_cpu += 1;
                            "cpu (unchanged up to the later call)".to_string()
                        }
                        Some(d) => {
                            n_stale += 1;
                            format!("STALE?: cpu bytes, {d} bytes change by call {later_call} with no in-run writer")
                        }
                        None => {
                            n_stale += 1;
                            "UNREADABLE in the capture".to_string()
                        }
                    }
                };
                parts.push(format!("{kind} {g:#x}+{n:#x}: {src}"));
            }
            rep.line(format!(
                "  op {} (call {call}, program {:016x}{}{}): {}",
                p.ordinal,
                p.program,
                if p.page_table { ", page-table reads" } else { "" },
                if p.writes_memory { ", page-table writes" } else { "" },
                parts.join("; ")
            ));
        }
        rep.line(format!(
            "INPUT SOURCES summary: {n_run} from earlier ops of the run ({n_wild} only through page-table writers), {n_overlay} overlay, {n_cpu} cpu unchanged, {n_stale} STALE/unreadable"
        ));
    }
    if cfg.no_gpu {
        rep.line("--no-gpu: CPU preparation only (no device created)".to_string());
        for (ci, c) in chain.iter().enumerate() {
            rep.passes.push(PassOutcome {
                pass: c.pass,
                skipped: skipped[ci].clone(),
                golden_upstream: golden_upstream[ci],
                late_ops: late_count(ci).0,
                late_changed: late_count(ci).1,
                oracle_keys: preps
                    .iter()
                    .filter(|p| p.chain == ci && p.oracle_key)
                    .count() as u32,
                ..Default::default()
            });
        }
        rep.line(safety::rss_line("end (no GPU)"));
        return Ok(rep);
    }
    let ctx = dev.ok_or_else(|| Error::Stage("no device".into()))?;
    let store2 = store2.ok_or_else(|| Error::Stage("no store".into()))?;
    let info = device_info(&ctx, heap_cap);
    rep.line(format!(
        "subgroup sizes: default {} min {} max {}, required-size stages {:#x}: compute {}, fragment {} (wave64 compute program -> required {:?}, wave32 -> {:?})",
        info.subgroup_size,
        info.min_subgroup_size,
        info.max_subgroup_size,
        info.required_subgroup_size_stages,
        info.compute_subgroup_size_control,
        info.fragment_subgroup_size_control,
        psvi_pipeline::vk::required_subgroup_size(&info, psvi_pipeline::layout::Stage::Compute, 64),
        psvi_pipeline::vk::required_subgroup_size(&info, psvi_pipeline::layout::Stage::Compute, 32),
    ));

    let frame_mode = cfg.frame.is_some();
    let (res, end) = with_pipeline_device(&ctx, info, |pdev| -> Result<(), Error> {
        let mut pipes = Pipes::new(
            Arc::clone(pdev),
            store2,
            cfg.spirv_override.clone(),
            Some(Box::new(std::mem::take(&mut live_tr))),
        )?;
        // Pipelines (slot per distinct request).
        let mut slots: Vec<psvi_compile::store::PipelineRequest> = Vec::new();
        let mut built = Vec::new();
        let mut bound = Vec::new();
        for p in &preps {
            if !slots.contains(&p.req) {
                let t = Instant::now();
                let b = pipes.get(p.req.clone())?;
                let bp = bound_from_built(&b);
                let shape = match &p.req {
                    psvi_compile::store::PipelineRequest::Graphics { key, rect, .. } => format!(
                        ", topology {} patch points {} rect list {} ({} rect params), draw {:?}",
                        key.static_params.topology,
                        key.static_params.patch_control_points,
                        key.is_rect_list(),
                        rect.len(),
                        p.draw_args
                    ),
                    _ => String::new(),
                };
                rep.line(format!(
                    "  pipeline for op {} ({}): built in {:.1} ms (set-0 push {}, heap {}){shape}",
                    p.ordinal,
                    if p.compute { "compute" } else { "graphics" },
                    t.elapsed().as_secs_f64() * 1e3,
                    bp.set0_push,
                    bp.uses_heap
                ));
                bound.push(bp);
                built.push(b);
                slots.push(p.req.clone());
            }
        }
        rep.line(pipes.subgroup_line());

        let mut res = ResourceTable::new();
        let mut keep_bufs: Vec<Buffer> = Vec::new();
        let mut pi = PlanInput::default();
        let mut ri = RecordInput::default();
        let push_op =
            |pi: &mut PlanInput, ri: &mut RecordInput, k: OpKind, a: &[Access], r: RecOp| {
                pi.push(k, 0, None, a);
                ri.ops.push(r);
            };

        // Upload arena.
        let arena_size = (arena.bytes.len() as u64).max(256);
        let mut ab = Buffer::new(
            &ctx,
            &BufferDesc {
                name: "upload-arena",
                size: arena_size,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                class: MemoryClass::Upload,
            },
        )
        .map_err(|e| Error::Stage(format!("arena: {e}")))?;
        let arena_address = ab
            .device_address()
            .ok_or_else(|| Error::Stage("arena has no device address".into()))?;
        // Indirect mesh parameter blocks hold the index address: patch it now that it is known.
        for p in &preps {
            if let Some(po) = p.mesh_params {
                let a = p
                    .mesh
                    .and_then(|m| m.index)
                    .map_or(0, |o| arena_address + o);
                let at = po as usize + 12;
                arena.bytes[at..at + 8].copy_from_slice(&a.to_le_bytes());
            }
        }
        // Shortcut (`PSVI_FP_GPU_MEMORY_CALL=C`): guest buffers the run's GPU ops write hold
        // GPU-owned data the capture never saw at the frame's time (it records the emulator's
        // write-backs later, e.g. at the next frame's start); their starting contents come from
        // the capture's memory at call C (after the write-back) instead of the capture start's
        // stale bytes. Counted as a memory shortcut.
        if let Some(c) = std::env::var("PSVI_FP_GPU_MEMORY_CALL")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
        {
            let mem = cap.memory_at(c);
            let mut seen = std::collections::HashSet::new();
            let (mut ranges, mut changed, mut unreadable) = (0u64, 0u64, 0u64);
            let mut tmp = vec![0u8; 1 << 20];
            for b in preps.iter().flat_map(|p| p.buffers.iter()).filter(|b| b.written) {
                if !seen.insert((b.guest, b.bytes, b.arena_offset)) {
                    continue;
                }
                ranges += 1;
                let mut o = 0u64;
                while o < b.bytes {
                    let n = (b.bytes - o).min(tmp.len() as u64) as usize;
                    let at = (b.arena_offset + o) as usize;
                    if at + n <= arena.bytes.len() && mem.read(b.guest + o, &mut tmp[..n]).is_ok() {
                        let dst = &mut arena.bytes[at..at + n];
                        changed += dst.iter().zip(&tmp[..n]).filter(|(x, y)| x != y).count() as u64;
                        dst.copy_from_slice(&tmp[..n]);
                    } else {
                        unreadable += n as u64;
                    }
                    o += n as u64;
                }
            }
            let l = format!(
                "GPU-OWNED MEMORY (shortcut): {ranges} GPU-written guest ranges start from the capture's memory at call {c}: {changed} bytes differ from the frame-time bytes, {unreadable} bytes unreadable"
            );
            rep.line(l.clone());
            rep.assist(l);
        }
        if !arena.bytes.is_empty() {
            ab.write(0, &arena.bytes)
                .map_err(|e| Error::Stage(format!("arena write: {e}")))?;
        }
        // Versioned pages inside arena copies: (page, versions, [(arena offset of the first
        // covered byte, first covered byte, end byte within the page)]).
        type VerTarget<'v> = (u64, &'v Vec<(u64, Box<[u8; 4096]>)>, Vec<(u64, usize, usize)>);
        let mut ver_targets: Vec<VerTarget<'_>> = Vec::new();
        if !cfg.late_cpu_memory {
            let mut copies: Vec<(u64, u64, u64)> = arena.guest_copies().to_vec();
            copies.sort_unstable();
            let max_len = copies.iter().map(|c| c.1).max().unwrap_or(0);
            for (&page, list) in &driven.versions {
                if list.len() < 2 {
                    continue;
                }
                let lo = copies.partition_point(|c| c.0 + max_len <= page);
                let mut t = Vec::new();
                for &(a, n, off) in copies[lo..].iter().take_while(|c| c.0 < page + 4096) {
                    if a + n <= page {
                        continue;
                    }
                    let s0 = a.max(page);
                    let e0 = (a + n).min(page + 4096);
                    t.push((off + (s0 - a), (s0 - page) as usize, (e0 - page) as usize));
                }
                if !t.is_empty() {
                    ver_targets.push((page, list, t));
                }
            }
            ver_targets.sort_unstable_by_key(|t| t.0);
        }
        // Version applied per entry of `ver_targets` (index into its list).
        let mut ver_applied: Vec<usize> = vec![0; ver_targets.len()];
        let (mut ver_pages, mut ver_bytes, mut ver_inside) = (0u64, 0u64, 0u64);
        res.set_buffer(
            ARENA,
            BufferEntry {
                raw: ab.raw(),
                size: arena_size,
                host_readable: true,
                guarded: false,
            },
        );
        // Address page table over the arena's guest copies, sized to the pages the frame maps.
        let pt = if preps.iter().any(|p| p.page_table) {
            Some(page_table(&ctx, &arena, arena_address, arena_size)?)
        } else {
            None
        };
        if let Some(pt) = &pt {
            res.set_buffer(
                PAGE_TABLE,
                BufferEntry {
                    raw: pt.table.raw(),
                    size: pt.table_bytes,
                    host_readable: true,
                    guarded: false,
                },
            );
            res.set_buffer(
                FAULT_BUFFER,
                BufferEntry {
                    raw: pt.faults.raw(),
                    size: pt.fault_bytes,
                    host_readable: true,
                    guarded: false,
                },
            );
            rep.line(format!(
                "page table: {} pages mapped, {} KiB table, {} pages over the window cap",
                pt.mapped,
                pt.table_bytes / 1024,
                pt.unmapped
            ));
        }
        let mut seen_faults: u64 = 0;
        let arena_buf = keep_bufs.len();
        keep_bufs.push(ab);
        // Indirect guard: slot buffer (clamped records; read back after the frame) and jobs.
        let guard_pipe = if preps.iter().any(|p| p.guard.is_some()) {
            Some(
                psvi_record::guard::IndirectGuard::new(&ctx)
                    .map_err(|e| Error::Stage(format!("indirect guard: {e}")))?
                    .ok_or_else(|| {
                        Error::Stage("indirect guard shader missing (glslc at build time)".into())
                    })?,
            )
        } else {
            None
        };
        let n_slots = guard_slots.max(1);
        let guard_bytes = u64::from(n_slots) * SLOT_BYTES;
        let jobs_bytes = u64::from(n_slots) * psvi_record::guard::JOB_WORDS as u64 * 4;

        let mut gbuf = Buffer::new(
            &ctx,
            &BufferDesc {
                name: "indirect-guard",
                size: guard_bytes,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::TRANSFER_SRC,
                class: MemoryClass::Readback,
            },
        )
        .map_err(|e| Error::Stage(format!("guard buffer: {e}")))?;
        let init: Vec<u8> = psvi_record::guard::initial_slots(n_slots)
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        gbuf.write(0, &init)
            .map_err(|e| Error::Stage(format!("guard init: {e}")))?;
        let guard_address = gbuf
            .device_address()
            .ok_or_else(|| Error::Stage("guard buffer has no device address".into()))?;
        let mut jbuf = Buffer::new(
            &ctx,
            &BufferDesc {
                name: "indirect-guard-jobs",
                size: jobs_bytes,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                class: MemoryClass::Upload,
            },
        )
        .map_err(|e| Error::Stage(format!("guard jobs: {e}")))?;
        {
            let mut words = vec![0u32; n_slots as usize * psvi_record::guard::JOB_WORDS];
            // The unit's budgets shared out over its records (psvi_record::guard::UnitCaps, the
            // same rule as the shared renderer's device half).
            let mut jobs: Vec<(u32, GuardJob)> = Vec::new();
            for p in &preps {
                let Some(g) = &p.guard else { continue };
                let mut job = g.job;
                if let (GuardJob::Mesh { index_address, .. }, Some(o)) = (&mut job, g.index_arena) {
                    *index_address = arena_address + o;
                }
                jobs.push((g.slot, job));
            }
            let mut only: Vec<GuardJob> = jobs.iter().map(|j| j.1).collect();
            psvi_record::guard::apply_unit_caps(&mut only, &psvi_record::guard::UnitCaps::default());
            for ((slot, _), job) in jobs.iter().zip(&only) {
                let w = job.encode(*slot);
                let b = *slot as usize * psvi_record::guard::JOB_WORDS;
                words[b..b + w.len()].copy_from_slice(&w);
            }
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            jbuf.write(0, &bytes)
                .map_err(|e| Error::Stage(format!("guard jobs write: {e}")))?;
        }
        res.set_buffer(
            GUARD,
            BufferEntry {
                raw: gbuf.raw(),
                size: guard_bytes,
                host_readable: false,
                guarded: true,
            },
        );
        res.set_buffer(
            GUARD_JOBS,
            BufferEntry {
                raw: jbuf.raw(),
                size: jobs_bytes,
                host_readable: true,
                guarded: false,
            },
        );
        let guard_slot_index = slots.len() as u32;
        if let Some(g) = &guard_pipe {
            bound.push(g.bound());
        }

        // Targets (the run's list: TARGET_ID0 + index); depth and stencil share one image.
        let mut timgs: Vec<TargetImage> = Vec::new();
        for (i, &(_, fmt_raw, color)) in tlist.iter().enumerate() {
            let t = &all_targets[tindex.iter().position(|&x| x == i).expect("listed")].1;
            let fmt = vk::Format::from_raw(fmt_raw as i32);
            let asp = format_aspects(fmt);
            // Any storage view on the target (also views made after the image was first sampled).
            let storage = textures.target_storage.contains(&(i as u32))
                || textures.views.iter().any(|v| {
                    v.storage && textures.images[v.image].source == TexSource::Target(i as u32)
                });
            let usage = vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED
                | if storage {
                    vk::ImageUsageFlags::STORAGE
                } else {
                    vk::ImageUsageFlags::empty()
                }
                | if asp == aspect::COLOR {
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                } else {
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                };
            // sRGB formats have no storage usage: such a target is created UNORM and every view
            // (attachment sRGB, storage UNORM) reinterprets it (mutable format).
            let img_fmt = match fmt {
                vk::Format::R8G8B8A8_SRGB if storage => vk::Format::R8G8B8A8_UNORM,
                vk::Format::B8G8R8A8_SRGB if storage => vk::Format::B8G8R8A8_UNORM,
                f => f,
            };
            let mut d =
                ImageDesc::new_2d("target", img_fmt, t.layout.width, t.layout.height, usage);
            if color {
                d = d.flags(vk::ImageCreateFlags::MUTABLE_FORMAT);
            }
            let im = Arc::new(
                Image::new(&ctx, &d)
                    .map_err(|e| Error::Stage(format!("target image {fmt:?}: {e}")))?,
            );
            let vd = ViewDesc {
                format: Some(vk::Format::from_raw(
                    if color { t.view_format } else { fmt_raw } as i32,
                )),
                range: Some(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(asp)),
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
                // The attachment view never needs the storage usage (sRGB views cannot have it).
                usage: Some(usage & !vk::ImageUsageFlags::STORAGE),
                ..Default::default()
            };
            let view = ImageView::new(&ctx, &im, &vd)
                .map_err(|e| Error::Stage(format!("target view: {e}")))?;
            let id = TARGET_ID0 + i as u32;
            res.set_image(
                id,
                ImageEntry {
                    raw: im.raw(),
                    format: fmt,
                    extent: vk::Extent3D {
                        width: t.layout.width,
                        height: t.layout.height,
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
                        view: view.raw(),
                    }],
                },
            );
            push_op(
                &mut pi,
                &mut ri,
                OpKind::Define {
                    res: id,
                    layout: Layout::Undefined,
                    init: false,
                },
                &[],
                RecOp::None,
            );
            timgs.push(TargetImage {
                id,
                image: im,
                _view: view,
                aspects: asp,
            });
        }
        let mut tsets = vec![TargetSet::default(); chain.len().max(1)];
        for (k, (ci, t)) in all_targets.iter().enumerate() {
            let ti = &timgs[tindex[k]];
            let att = Attachment {
                res: ti.id,
                range: ImageRange {
                    aspects: ti.aspects,
                    mip_base: 0,
                    mip_count: 1,
                    layer_base: 0,
                    layer_count: 1,
                },
                resolve: None,
            };
            match t.role {
                Role::Color => tsets[*ci].color[t.slot as usize & 7] = Some(att),
                _ => tsets[*ci].depth = Some(att),
            }
        }
        let tex_res = |img: usize| match textures.images[img].source {
            TexSource::Target(ti) => TARGET_ID0 + ti,
            _ => TEX_IMG0 + img as u32,
        };
        // Start contents.
        for (i, (_, t)) in all_targets.iter().enumerate() {
            let Some(start) = &chain_starts[i] else {
                continue;
            };
            let ti = &timgs[tindex[i]];
            let range = ImageRange {
                aspects: ti.aspects,
                mip_base: 0,
                mip_count: 1,
                layer_base: 0,
                layer_count: 1,
            };
            let data: Vec<u8> = match start {
                Some(s) => s.bytes.to_vec(),
                None => vec![0u8; t.layout.total_bytes() as usize],
            };
            let size = data.len() as u64;
            let mut st = Buffer::new(
                &ctx,
                &BufferDesc {
                    name: "staging",
                    size,
                    usage: vk::BufferUsageFlags::TRANSFER_SRC,
                    class: MemoryClass::Upload,
                },
            )
            .map_err(|e| Error::Stage(format!("staging: {e}")))?;
            st.write(0, &data)
                .map_err(|e| Error::Stage(format!("staging write: {e}")))?;
            let sid = STAGING_ID0 + i as u32;
            res.set_buffer(
                sid,
                BufferEntry {
                    raw: st.raw(),
                    size,
                    host_readable: true,
                    guarded: false,
                },
            );
            keep_bufs.push(st);
            push_op(
                &mut pi,
                &mut ri,
                OpKind::Copy,
                &[
                    Access {
                        res: sid,
                        range: Range::Buffer {
                            offset: 0,
                            len: size,
                        },
                        kind: AccessKind::Read,
                        usage: Usage::TransferSrc,
                        shader: 0,
                        flags: access_flags::CPU_ONLY,
                    },
                    Access {
                        res: ti.id,
                        range: Range::Image(range),
                        kind: AccessKind::Write,
                        usage: Usage::TransferDst,
                        shader: 0,
                        flags: 0,
                    },
                ],
                RecOp::Copy(Copy {
                    src: sid,
                    dst: ti.id,
                    region: CopyRegion::BufferToImage {
                        buffer_offset: 0,
                        row_length: 0,
                        aspect: vk_aspect(t.aspect),
                        mip: 0,
                        layer: 0,
                        layers: 1,
                        offset: [0; 3],
                        extent: [t.layout.width, t.layout.height, 1],
                    },
                }),
            );
        }
        // Textures: images, uploads from the arena, views, samplers.
        let mut keep_tex: Vec<ImageView> = Vec::new();
        let mut keep_smp: Vec<psvi_vk::Sampler> = Vec::new();
        let storage_imgs: Vec<bool> = (0..textures.images.len())
            .map(|i| textures.views.iter().any(|v| v.image == i && v.storage))
            .collect();
        let mut tex_imgs: Vec<Arc<Image>> = Vec::new();
        for (i, t) in textures.images.iter().enumerate() {
            if let TexSource::Target(ti) = t.source {
                tex_imgs.push(Arc::clone(&timgs[ti as usize].image));
                continue;
            }
            let usage = vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC
                | if storage_imgs[i] { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::empty() }
                // Depth read-only layouts need the attachment usage.
                | if t.aspect != aspect::COLOR { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { vk::ImageUsageFlags::empty() };
            // sRGB formats have no storage usage: such an image is created UNORM and its views
            // reinterpret it (mutable format), as the run's targets.
            let img_fmt = match t.format {
                vk::Format::R8G8B8A8_SRGB if storage_imgs[i] => vk::Format::R8G8B8A8_UNORM,
                vk::Format::B8G8R8A8_SRGB if storage_imgs[i] => vk::Format::B8G8R8A8_UNORM,
                f => f,
            };
            let mut d = ImageDesc::new_2d("texture", img_fmt, t.extent[0], t.extent[1], usage)
                .mips(t.levels)
                .layers(t.layers)
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT);
            if t.volume {
                d = d.kind(psvi_vk::ImageKind::D3).depth(t.extent[2]);
            } else if t.cube {
                d = d.flags(
                    vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::CUBE_COMPATIBLE,
                );
            }
            let im = Arc::new(
                Image::new(&ctx, &d)
                    .map_err(|e| Error::Stage(format!("texture image {i} {:?}: {e}", t.format)))?,
            );
            let id = TEX_IMG0 + i as u32;
            res.set_image(
                id,
                ImageEntry {
                    raw: im.raw(),
                    format: t.format,
                    extent: vk::Extent3D {
                        width: t.extent[0],
                        height: t.extent[1],
                        depth: t.extent[2],
                    },
                    mips: t.levels as u8,
                    layers: t.layers as u16,
                    samples: vk::SampleCountFlags::TYPE_1,
                    aspects: t.aspect,
                    views: Vec::new(),
                },
            );
            // Deferred contents are uploaded before the setup batch and left read-only optimal.
            let (layout, init) = match (&t.deferred, t.aspect == aspect::COLOR) {
                (Some(_), true) => (Layout::ShaderReadOnly, true),
                (Some(_), false) => (Layout::DepthReadOnly, true),
                (None, _) => (Layout::Undefined, false),
            };
            push_op(
                &mut pi,
                &mut ri,
                OpKind::Define {
                    res: id,
                    layout,
                    init,
                },
                &[],
                RecOp::None,
            );
            if t.source == TexSource::Null {
                let range = ImageRange {
                    aspects: t.aspect,
                    mip_base: 0,
                    mip_count: 1,
                    layer_base: 0,
                    layer_count: 1,
                };
                let value = if t.aspect == aspect::COLOR {
                    psvi_record::input::ClearValue::ColorU32([0; 4])
                } else {
                    psvi_record::input::ClearValue::DepthStencil {
                        depth: 0.0,
                        stencil: 0,
                    }
                };
                push_op(
                    &mut pi,
                    &mut ri,
                    OpKind::Clear { value: 0 },
                    &[Access {
                        res: id,
                        range: Range::Image(range),
                        kind: AccessKind::Write,
                        usage: Usage::TransferDst,
                        shader: 0,
                        flags: 0,
                    }],
                    RecOp::Clear(psvi_record::input::Clear {
                        res: id,
                        value,
                        aspects: t.aspect,
                        mip_base: 0,
                        mip_count: 1,
                        layer_base: 0,
                        layer_count: 1,
                        offset: 0,
                        size: 0,
                    }),
                );
            }
            for r in t.regions.iter().filter(|_| t.deferred.is_none()) {
                let range = ImageRange {
                    aspects: t.aspect,
                    mip_base: r.mip as u8,
                    mip_count: 1,
                    layer_base: r.layer as u16,
                    layer_count: r.layers as u16,
                };
                push_op(
                    &mut pi,
                    &mut ri,
                    OpKind::Copy,
                    &[
                        Access {
                            res: ARENA,
                            range: Range::Buffer {
                                offset: 0,
                                len: arena_size,
                            },
                            kind: AccessKind::Read,
                            usage: Usage::TransferSrc,
                            shader: 0,
                            flags: access_flags::CPU_ONLY,
                        },
                        Access {
                            res: id,
                            range: Range::Image(range),
                            kind: AccessKind::Write,
                            usage: Usage::TransferDst,
                            shader: 0,
                            flags: 0,
                        },
                    ],
                    RecOp::Copy(Copy {
                        src: ARENA,
                        dst: id,
                        region: CopyRegion::BufferToImage {
                            buffer_offset: r.arena_offset,
                            row_length: 0,
                            aspect: t.aspect,
                            mip: r.mip as u8,
                            layer: r.layer as u16,
                            layers: r.layers as u16,
                            offset: [0; 3],
                            extent: r.extent,
                        },
                    }),
                );
            }
            tex_imgs.push(im);
        }
        for (vi, v) in textures.views.iter().enumerate() {
            let t = &textures.images[v.image];
            let vd = ViewDesc {
                view_type: Some(v.view_type),
                // A depth view of a texture moved to its colour equivalent takes the image format.
                format: Some(
                    match (
                        t.aspect == aspect::COLOR && format_aspects(v.format) != aspect::COLOR,
                        v.format,
                        v.storage,
                    ) {
                        (true, _, _) => t.format,
                        (_, vk::Format::R8G8B8A8_SRGB, true) => vk::Format::R8G8B8A8_UNORM,
                        (_, vk::Format::B8G8R8A8_SRGB, true) => vk::Format::B8G8R8A8_UNORM,
                        (_, f, _) => f,
                    },
                ),
                components: v.swizzle,
                range: Some(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(t.aspect)),
                    base_mip_level: v.base_level,
                    level_count: v.level_count,
                    base_array_layer: v.base_layer,
                    layer_count: v.layer_count,
                }),
                usage: Some(if v.storage {
                    vk::ImageUsageFlags::STORAGE
                } else {
                    vk::ImageUsageFlags::SAMPLED
                }),
            };
            let view = ImageView::new(&ctx, &tex_imgs[v.image], &vd).map_err(|e| {
                Error::Stage(format!(
                    "texture view {vi} ({v:?}) of image {} ({:?} {:?} levels {} layers {}): {e}",
                    v.image, t.format, t.extent, t.levels, t.layers
                ))
            })?;
            res.set_view(
                TEX_VIEW0 + vi as u32,
                ViewEntry {
                    raw: view.raw(),
                    image: tex_res(v.image),
                },
            );
            keep_tex.push(view);
        }
        for (si, ci) in textures.samplers.iter().enumerate() {
            let d = sampler_desc(ci);
            let (d, _fb) = d.adapt(&ctx.caps().enabled, &ctx.caps().limits);
            let smp = psvi_vk::Sampler::new(&ctx, "sampler", &d)
                .map_err(|e| Error::Stage(format!("sampler {si}: {e}")))?;
            res.set_sampler(si as u32, smp.raw());
            keep_smp.push(smp);
        }
        // Deferred (image-heap) texture contents, in chunks through a bounded staging buffer.
        let plog = safety::PresubmitLog::open(cfg.out.as_deref());
        let up = upload_deferred(&ctx, &textures, &tex_imgs, &mem, trace, &plog)?;
        if up.images > 0 {
            rep.line(format!(
                "deferred texture uploads: {} images, {:.1} MiB in {} chunks, {:.1} ms; {} not resident (zero): {:?}",
                up.images,
                up.bytes as f64 / (1u64 << 20) as f64,
                up.chunks,
                up.ns as f64 / 1e6,
                up.failed.len(),
                &up.failed[..up.failed.len().min(6)]
            ));
        }
        // Image heap: element views of the run's textures; set 1 bound by record per layout.
        let heap_elems: std::collections::HashMap<
            psvi_imageheap::ElementKey,
            (vk::ImageView, vk::ImageLayout, u64, std::ops::Range<u64>),
        > = heap_views
            .iter()
            .filter_map(|(k, r)| {
                let v = *r.as_ref().ok()?;
                let img = &textures.images[textures.views[v].image];
                if up.failed_images.contains(&textures.views[v].image) {
                    return None;
                }
                let layout = if img.aspect == aspect::COLOR {
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                };
                Some((
                    *k,
                    (
                        keep_tex[v].raw(),
                        layout,
                        img.bytes(),
                        img.address..img.address + img.bytes().max(1),
                    ),
                ))
            })
            .collect();
        if let Some(h) = &gpu_heap {
            res.image_heap = Some(h.set().raw());
        }
        // GPU-written images that heap elements show (run targets, storage-written textures):
        // every heap op declares a sampled read of them so the plan orders and transitions them.
        let heap_gpu_images: Vec<usize> = {
            let mut v: Vec<usize> = heap_views
                .values()
                .filter_map(|r| r.as_ref().ok())
                .map(|&vi| textures.views[vi].image)
                .filter(|&i| {
                    matches!(textures.images[i].source, TexSource::Target(_))
                        || textures.views.iter().any(|w| w.image == i && w.storage)
                })
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let mut heap_prepared = 0usize;
        // HTile fast clears (renderCompute.cpp:79-110, textureCache.cpp ClearMeta /
        // ApplyPendingMetaClears): a dispatch that only writes a depth target's HTile (no read,
        // no XOR) is a clear; it is not executed and the next draw on that depth target clears
        // depth (and stencil when HTile-compressed) with the draw's clear values.
        let metas: std::collections::HashSet<u64> =
            preps.iter().filter_map(|p| p.htile.map(|h| h.0)).collect();
        let mut meta_pending: std::collections::HashSet<u64> = std::collections::HashSet::new();
        // Uniform buffer fills over a depth or stencil plane (FillBuffer + image re-read in the
        // reference): the next draw on that plane clears the aspect to the filled value.
        let planes: Vec<(u64, u8)> = preps
            .iter()
            .filter(|p| p.is_draw)
            .flat_map(|p| [(p.planes.0, aspect::DEPTH), (p.planes.1, aspect::STENCIL)])
            .filter(|x| x.0 != 0)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut fill_pending: std::collections::HashMap<(u64, u8), u32> =
            std::collections::HashMap::new();
        let mut fills_applied = 0u32;
        let (mut meta_consumed, mut meta_applied) = (0u32, 0u32);
        // DCC colour clears (textureCache.cpp MaterializeColorClear): metadata ranges of colour
        // targets that an op of the run writes, with the written size; per range the chain pass
        // of its last executed writer, and whether its keys were checked since.
        let mut dcc_meta: std::collections::HashMap<u64, u64> = std::collections::HashMap::new();
        for p in preps.iter().filter(|p| p.is_draw) {
            for &(_, d, _) in &p.dcc {
                let n = preps
                    .iter()
                    .flat_map(|q| q.buffers.iter())
                    .filter(|b| b.written && b.guest == d)
                    .map(|b| b.bytes)
                    .max();
                if let Some(n) = n {
                    dcc_meta.insert(d, n);
                }
            }
        }
        let color_fmt: std::collections::HashMap<(usize, u8), vk::Format> = all_targets
            .iter()
            .filter(|(_, t)| t.role == Role::Color)
            .map(|(ci, t)| ((*ci, t.slot as u8), vk::Format::from_raw(t.format as i32)))
            .collect();
        let mut dcc_writer: std::collections::HashMap<u64, usize> =
            std::collections::HashMap::new();
        let (mut dcc_cleared, mut dcc_checked) = (0u32, 0u32);
        pi.targets.extend_from_slice(&tsets);
        ri.pipelines = (0..bound.len() as u64).collect();
        let mut planner = Planner::new(PlanConfig::default());
        let src = Fixed(bound);
        let mut stage = RecordStage::new(
            &ctx,
            RecordConfig {
                threads: 1,
                split_draws: 256,
                breadcrumbs: true,
                timing: frame_mode,
                submit: true,
            },
        )
        .map_err(|e| Error::Stage(format!("record stage: {e}")))?;
        // Setup batch: defines, start contents, texture uploads.
        let mut plan = Plan::default();
        let mut plan_ns = submit_batch(
            &ctx,
            &mut planner,
            &mut stage,
            &mut pi,
            &mut ri,
            &res,
            &src,
            &mut plan,
            false,
            "setup (defines, start contents, texture uploads)",
            &ArenaHost(&arena.bytes),
            &plog,
            &Split::none(),
            None,
        )?
        .plan_ns;
        let mut worker_ns = 0u64;
        let mut wall_ns = 0u64;
        let mut last: Option<(PlanInput, RecordInput, Plan)> = None;
        // Buffers the last batch names (readbacks, golden staging): `--repeat` submits that
        // batch again, so they must outlive it (dropping them made the repeat copy into freed
        // memory: a GPU fault at address 0 in "repeat timing run 2").
        let mut last_bufs: Vec<Buffer> = Vec::new();
        // GPU-dependent resolve (`PSVI_FP_GPU_RESOLVE`): the first op whose walk loaded words an
        // earlier rendered op of this run writes, and which the run-words file does not hold
        // yet, is a deferral point: the run stops before it, reads those words back from the
        // arena and appends them (with every later op's such words whose writers all ran before
        // it) to the file; the next process resolves on them. Never words of an op that did not
        // render (only rendered ops are writers).
        let mut deferral: Option<(usize, u64)> = None;
        let mut needs: Vec<(usize, Vec<(u64, usize)>)> = Vec::new();
        if let Some(rw) = &run_words {
            let by_ord: std::collections::HashMap<u64, &crate::drive::PassOp> =
                driven.ops.iter().map(|o| (o.ordinal, o)).collect();
            // Written ranges in execution order: (prep index, start, end).
            let mut wr: Vec<(usize, u64, u64)> = Vec::new();
            for (i, p) in preps.iter().enumerate() {
                let have = rw.get(&p.ordinal);
                let mut nd: Vec<(u64, usize)> = Vec::new();
                if let Some(po) = by_ord.get(&p.ordinal) {
                    for &a in &po.loads {
                        if have.is_some_and(|h| h.iter().any(|x| x.0 == a)) {
                            continue;
                        }
                        // The last earlier writer of the word.
                        if let Some(&(j, _, _)) = wr.iter().rev().find(|(_, s0, e0)| a >= *s0 && a + 4 <= *e0) {
                            nd.push((a, j));
                        }
                    }
                }
                if !nd.is_empty() {
                    if deferral.is_none() {
                        deferral = Some((i, p.ordinal));
                    }
                    needs.push((i, nd));
                }
                wr.extend(p.buffers.iter().filter(|b| b.written).map(|b| (i, b.guest, b.guest + b.bytes)));
            }
            rep.line(format!(
                "GPU-RESOLVE: {} ops resolved on run words; {} ops load words an earlier op of the run writes and are not covered yet{}",
                preps.iter().filter(|p| by_ord.get(&p.ordinal).is_some_and(|o| o.run_data)).count(),
                needs.len(),
                deferral.map_or(String::new(), |(_, o)| format!("; deferral point before op {o}"))
            ));
        }
        for ci in 0..chain.len() {
            let cp = &chain[ci];
            if cfg.validation {
                // Context for validation messages (they go to stderr as they happen).
                eprintln!("[psvi-firstpix] pass {} (chain {ci}) begins", cp.pass);
            }
            let mut pi = PlanInput::default();
            let mut ri = RecordInput::default();
            let mut cp_reads: Vec<CpRead> = Vec::new();
            let mut op_ords: Vec<(usize, u64)> = Vec::new();
            pi.targets.extend_from_slice(&tsets);
            ri.pipelines = (0..src.0.len() as u64).collect();
            let mut pass_bufs: Vec<Buffer> = Vec::new();
            // Copies of targets this pass also renders into, taken before its ops.
            for (i, t) in textures.images.iter().enumerate() {
                if let TexSource::TargetCopy(ti, c) = t.source
                    && c == ci
                {
                    let src_t = &timgs[ti as usize];
                    let range = ImageRange {
                        aspects: t.aspect,
                        mip_base: 0,
                        mip_count: 1,
                        layer_base: 0,
                        layer_count: 1,
                    };
                    push_op(
                        &mut pi,
                        &mut ri,
                        OpKind::Copy,
                        &[
                            Access {
                                res: src_t.id,
                                range: Range::Image(range),
                                kind: AccessKind::Read,
                                usage: Usage::TransferSrc,
                                shader: 0,
                                flags: 0,
                            },
                            Access {
                                res: TEX_IMG0 + i as u32,
                                range: Range::Image(range),
                                kind: AccessKind::Write,
                                usage: Usage::TransferDst,
                                shader: 0,
                                flags: 0,
                            },
                        ],
                        RecOp::Copy(Copy {
                            src: src_t.id,
                            dst: TEX_IMG0 + i as u32,
                            region: CopyRegion::Image {
                                aspect: t.aspect,
                                src_mip: 0,
                                dst_mip: 0,
                                src_layer: 0,
                                dst_layer: 0,
                                layers: 1,
                                src_offset: [0; 3],
                                dst_offset: [0; 3],
                                extent: t.extent,
                            },
                        }),
                    );
                }
            }
            if skipped[ci].is_some() {
                // Assisted: the golden end images of the pass's targets.
                for (k, (c, t)) in all_targets.iter().enumerate() {
                    if *c != ci {
                        continue;
                    }
                    let Some(g) = gold::expected(trace, t) else {
                        continue;
                    };
                    let ti = &timgs[tindex[k]];
                    let size = g.bytes.len() as u64;
                    let mut st = Buffer::new(
                        &ctx,
                        &BufferDesc {
                            name: "golden",
                            size,
                            usage: vk::BufferUsageFlags::TRANSFER_SRC,
                            class: MemoryClass::Upload,
                        },
                    )
                    .map_err(|e| Error::Stage(format!("staging: {e}")))?;
                    st.write(0, g.bytes)
                        .map_err(|e| Error::Stage(format!("staging write: {e}")))?;
                    let sid = STAGING_ID0 + k as u32;
                    res.set_buffer(
                        sid,
                        BufferEntry {
                            raw: st.raw(),
                            size,
                            host_readable: true,
                            guarded: false,
                        },
                    );
                    pass_bufs.push(st);
                    let range = ImageRange {
                        aspects: vk_aspect(t.aspect),
                        mip_base: 0,
                        mip_count: 1,
                        layer_base: 0,
                        layer_count: 1,
                    };
                    push_op(
                        &mut pi,
                        &mut ri,
                        OpKind::Copy,
                        &[
                            Access {
                                res: sid,
                                range: Range::Buffer {
                                    offset: 0,
                                    len: size,
                                },
                                kind: AccessKind::Read,
                                usage: Usage::TransferSrc,
                                shader: 0,
                                flags: access_flags::CPU_ONLY,
                            },
                            Access {
                                res: ti.id,
                                range: Range::Image(range),
                                kind: AccessKind::Write,
                                usage: Usage::TransferDst,
                                shader: 0,
                                flags: 0,
                            },
                        ],
                        RecOp::Copy(Copy {
                            src: sid,
                            dst: ti.id,
                            region: CopyRegion::BufferToImage {
                                buffer_offset: 0,
                                row_length: 0,
                                aspect: vk_aspect(t.aspect),
                                mip: 0,
                                layer: 0,
                                layers: 1,
                                offset: [0; 3],
                                extent: [t.layout.width, t.layout.height, 1],
                            },
                        }),
                    );
                }
            }
            // Indirect guard: one dispatch in front of the pass for all its guarded records when no
            // op of the pass writes a record's source (no render pass split); otherwise one right
            // before each consumer.
            let pass_ops: Vec<&Prep> = preps
                .iter()
                .filter(|p| p.chain == ci && skipped[ci].is_none())
                .collect();
            let guarded: Vec<u32> = pass_ops
                .iter()
                .filter_map(|p| p.guard.as_ref().map(|g| g.slot))
                .collect();
            let hoist = !guarded.is_empty()
                && !pass_ops.iter().any(|w| {
                    pass_ops
                        .iter()
                        .filter_map(|p| p.guard.as_ref())
                        .any(|g| w.writes(g.source.0, g.source.1))
                });
            let guard_op = |pi: &mut PlanInput, ri: &mut RecordInput, first: u32, count: u32| {
                let dstart = ri.descs.len() as u32;
                for (binding, res_id, range) in [
                    (psvi_record::guard::BINDING_SOURCE, ARENA, arena_size),
                    (psvi_record::guard::BINDING_JOBS, GUARD_JOBS, jobs_bytes),
                    (psvi_record::guard::BINDING_SLOTS, GUARD, guard_bytes),
                ] {
                    ri.descs.push(psvi_record::input::Desc {
                        binding,
                        element: 0,
                        kind: DescKind::Buffer {
                            res: res_id,
                            offset: 0,
                            range,
                        },
                    });
                }
                let pstart = ri.push.len() as u32;
                ri.push.extend_from_slice(&[first, count]);
                let acc = [
                    Access {
                        res: ARENA,
                        range: Range::Buffer {
                            offset: 0,
                            len: arena_size,
                        },
                        kind: AccessKind::Read,
                        usage: Usage::Storage,
                        shader: shader::COMPUTE,
                        flags: 0,
                    },
                    Access {
                        res: GUARD_JOBS,
                        range: Range::Buffer {
                            offset: 0,
                            len: jobs_bytes,
                        },
                        kind: AccessKind::Read,
                        usage: Usage::Storage,
                        shader: shader::COMPUTE,
                        flags: access_flags::CPU_ONLY,
                    },
                    Access {
                        res: GUARD,
                        range: Range::Buffer {
                            offset: u64::from(first) * SLOT_BYTES,
                            len: u64::from(count) * SLOT_BYTES,
                        },
                        kind: AccessKind::ReadWrite,
                        usage: Usage::Storage,
                        shader: shader::COMPUTE,
                        flags: 0,
                    },
                ];
                push_op(
                    pi,
                    ri,
                    OpKind::Dispatch { indirect: false },
                    &acc,
                    RecOp::Dispatch(Dispatch {
                        pipeline: guard_slot_index,
                        descs: Span {
                            start: dstart,
                            len: 3,
                        },
                        push: Span {
                            start: pstart,
                            len: 2,
                        },
                        push_offset: 0,
                        args: DispatchArgs::Direct {
                            x: psvi_record::guard::IndirectGuard::groups(count),
                            y: 1,
                            z: 1,
                        },
                        program: 0,
                    }),
                );
            };
            if hoist {
                let (lo, hi) = (
                    guarded.iter().copied().min().unwrap_or(0),
                    guarded.iter().copied().max().unwrap_or(0),
                );
                guard_op(&mut pi, &mut ri, lo, hi - lo + 1);
            }
            for p in pass_ops.iter().copied() {
                if let Some(g) = &p.guard
                    && !hoist
                {
                    guard_op(&mut pi, &mut ri, g.slot, 1);
                }
                if let Some((base, bytes, value)) = p.fill {
                    for &(pl, a) in &planes {
                        if base <= pl && pl < base + bytes {
                            fill_pending.insert((pl, a), value);
                            rep.line(format!(
                                "  op {}: uniform fill {base:#x}+{bytes:#x} = {value:#x} covers a {} plane at {pl:#x}",
                                p.ordinal,
                                if a == aspect::DEPTH { "depth" } else { "stencil" }
                            ));
                        }
                    }
                }
                if !p.is_draw
                    && !p.xor
                    && !p
                        .buffers
                        .iter()
                        .any(|b| (!b.written || b.read) && metas.contains(&b.guest))
                    && let Some(b) = p
                        .buffers
                        .iter()
                        .find(|b| b.written && metas.contains(&b.guest))
                {
                    meta_pending.insert(b.guest);
                    meta_consumed += 1;
                    rep.line(format!(
                        "  op {}: HTile clear of {:#x} (dispatch replaced by a pending depth clear)",
                        p.ordinal, b.guest
                    ));
                    continue;
                }
                for b in p.buffers.iter().filter(|b| b.written) {
                    if dcc_meta.contains_key(&b.guest) {
                        dcc_writer.insert(b.guest, ci);
                    }
                }
                // A draw binding a DCC colour target whose metadata an earlier pass wrote: when
                // the whole run holds one key naming a clear, clear the target and expand the
                // keys (0xff), as the reference does at binding time.
                if p.is_draw {
                    for &(cslot, d, words) in &p.dcc {
                        let (Some(&n), Some(&wci)) = (dcc_meta.get(&d), dcc_writer.get(&d)) else {
                            continue;
                        };
                        if wci == ci {
                            rep.line(format!("  op {}: DCC {d:#x} written in the same pass: clear not materialised", p.ordinal));
                            dcc_writer.remove(&d);
                            continue;
                        }
                        dcc_writer.remove(&d);
                        let Some(off) = arena.find_guest(d, n) else { continue };
                        dcc_checked += 1;
                        let keys = keep_bufs[arena_buf]
                            .read(off, n)
                            .map_err(|x| Error::Stage(format!("DCC read: {x}")))?;
                        let code = keys.first().copied().unwrap_or(0xff);
                        let fmt = color_fmt.get(&(ci, cslot)).copied();
                        let value = (keys.iter().all(|k| *k == code))
                            .then(|| fmt.and_then(|f| crate::clear::dcc_clear(f, code, words)))
                            .flatten();
                        let att = tsets[p.chain].color[cslot as usize & 7];
                        rep.line(format!(
                            "  op {}: cb{cslot} DCC {d:#x}+{n:#x}: key {code:#04x} uniform {}, format {fmt:?}, clear {value:?}{}",
                            p.ordinal,
                            keys.iter().all(|k| *k == code),
                            if att.is_none() { " (no golden target: not applied)" } else { "" }
                        ));
                        if let (Some(v), Some(att)) = (value, att) {
                            push_op(
                                &mut pi,
                                &mut ri,
                                OpKind::Clear { value: 0 },
                                &[Access {
                                    res: att.res,
                                    range: Range::Image(att.range),
                                    kind: AccessKind::Write,
                                    usage: Usage::TransferDst,
                                    shader: 0,
                                    flags: 0,
                                }],
                                RecOp::Clear(psvi_record::input::Clear {
                                    res: att.res,
                                    value: v,
                                    aspects: att.range.aspects,
                                    mip_base: 0,
                                    mip_count: 1,
                                    layer_base: 0,
                                    layer_count: 1,
                                    offset: 0,
                                    size: 0,
                                }),
                            );
                            dcc_cleared += 1;
                            keep_bufs[arena_buf]
                                .write(off, &vec![0xffu8; n as usize])
                                .map_err(|x| Error::Stage(format!("DCC expand: {x}")))?;
                        }
                    }
                }
                let slot = slots.iter().position(|s| *s == p.req).expect("slot") as u32;
                let dstart = ri.descs.len() as u32;
                ri.descs.extend(p.descs.iter().map(|d| {
                    let mut d = *d;
                    if let DescKind::Buffer {
                        res: r @ (PAGE_TABLE | FAULT_BUFFER),
                        range,
                        ..
                    } = &mut d.kind
                        && *range == crate::bind::WHOLE
                    {
                        *range = pt.as_ref().map_or(16, |pt| {
                            if *r == PAGE_TABLE {
                                pt.table_bytes
                            } else {
                                pt.fault_bytes
                            }
                        });
                    }
                    d
                }));
                let descs = Span {
                    start: dstart,
                    len: p.descs.len() as u32,
                };
                let pstart = ri.push.len() as u32;
                let mut pw = p.push.clone();
                if let Some(g) = p.guard.as_ref().filter(|g| g.mesh_params) {
                    let pa = guard_address
                        + u64::from(g.slot) * SLOT_BYTES
                        + psvi_record::guard::MESH_PARAMS_OFFSET;
                    pw[..5].copy_from_slice(&[pa as u32, (pa >> 32) as u32, 0, 0, 0]);
                } else if let Some(po) = p.mesh_params {
                    let pa = arena_address + po;
                    pw[..5].copy_from_slice(&[pa as u32, (pa >> 32) as u32, 0, 0, 0]);
                } else if let Some(m) = &p.mesh {
                    let a = m.index.map_or(0, |o| arena_address + o);
                    pw[..5].copy_from_slice(&[
                        m.count,
                        m.vertex_offset,
                        m.elem,
                        a as u32,
                        (a >> 32) as u32,
                    ]);
                }
                ri.push.extend_from_slice(&pw);
                let push = Span {
                    start: pstart,
                    len: p.push.len() as u32,
                };
                let sh = if p.compute {
                    shader::COMPUTE
                } else {
                    shader::PRE_RASTER | shader::FRAGMENT
                };
                let mut acc: Vec<Access> = Vec::new();
                if p.page_table
                    && let Some(pt) = &pt
                {
                    // Device-address accesses can reach any mapped arena byte, and set fault bits.
                    acc.push(Access {
                        res: PAGE_TABLE,
                        range: Range::Buffer {
                            offset: 0,
                            len: pt.table_bytes,
                        },
                        kind: AccessKind::Read,
                        usage: Usage::Storage,
                        shader: sh,
                        flags: access_flags::CPU_ONLY,
                    });
                    acc.push(Access {
                        res: FAULT_BUFFER,
                        range: Range::Buffer {
                            offset: 0,
                            len: pt.fault_bytes,
                        },
                        kind: AccessKind::ReadWrite,
                        usage: Usage::Storage,
                        shader: sh,
                        flags: 0,
                    });
                    acc.push(Access {
                        res: ARENA,
                        range: Range::Buffer {
                            offset: 0,
                            len: arena_size,
                        },
                        kind: AccessKind::ReadWrite,
                        usage: Usage::Storage,
                        shader: sh,
                        flags: 0,
                    });
                }
                // Arena: one read access over the whole arena for host-written words, plus exact
                // read/write accesses for written guest buffers.
                acc.push(Access {
                    res: ARENA,
                    range: Range::Buffer {
                        offset: 0,
                        len: arena_size,
                    },
                    kind: AccessKind::Read,
                    usage: Usage::Storage,
                    shader: sh,
                    flags: access_flags::CPU_ONLY,
                });
                for b in p.buffers.iter().filter(|b| b.written) {
                    acc.push(Access {
                        res: ARENA,
                        range: Range::Buffer {
                            offset: b.arena_offset,
                            len: b.bytes,
                        },
                        kind: AccessKind::ReadWrite,
                        usage: Usage::Storage,
                        shader: sh,
                        flags: 0,
                    });
                }
                if acc.len() > 1 {
                    // A written range inside the arena: the arena is not CPU-only for this frame.
                    acc[0].flags = 0;
                }
                if let Some(g) = &p.guard {
                    let range = Range::Buffer {
                        offset: u64::from(g.slot) * SLOT_BYTES,
                        len: SLOT_BYTES,
                    };
                    acc.push(Access {
                        res: GUARD,
                        range,
                        kind: AccessKind::Read,
                        usage: Usage::Indirect,
                        shader: 0,
                        flags: 0,
                    });
                    if g.mesh_params {
                        acc.push(Access {
                            res: GUARD,
                            range,
                            kind: AccessKind::Read,
                            usage: Usage::Storage,
                            shader: shader::PRE_RASTER,
                            flags: 0,
                        });
                    }
                }
                for &(v, smask) in &p.views {
                    let tv = &textures.views[v];
                    let t = &textures.images[tv.image];
                    let range = ImageRange {
                        aspects: t.aspect,
                        mip_base: tv.base_level as u8,
                        mip_count: tv.level_count as u8,
                        layer_base: tv.base_layer as u16,
                        layer_count: tv.layer_count as u16,
                    };
                    let general = p.views.iter().any(|(w, _)| {
                        textures.views[*w].storage && textures.views[*w].image == tv.image
                    });
                    let (kind, usage) = if tv.storage || general {
                        (AccessKind::ReadWrite, Usage::Storage)
                    } else {
                        (AccessKind::Read, Usage::Sampled)
                    };
                    acc.push(Access {
                        res: tex_res(tv.image),
                        range: Range::Image(range),
                        kind,
                        usage,
                        shader: smask,
                        flags: 0,
                    });
                }
                if p.heap {
                    for &i in &heap_gpu_images {
                        let t = &textures.images[i];
                        let written_here = p.views.iter().any(|(w, _)| {
                            textures.views[*w].storage && textures.views[*w].image == i
                        }) || matches!(t.source, TexSource::Target(ti)
                                if tsets[p.chain].color.iter().flatten().chain(tsets[p.chain].depth.iter()).any(|a| a.res == TARGET_ID0 + ti));
                        if written_here {
                            continue;
                        }
                        acc.push(Access {
                            res: tex_res(i),
                            range: Range::Image(ImageRange {
                                aspects: t.aspect,
                                mip_base: 0,
                                mip_count: t.levels as u8,
                                layer_base: 0,
                                layer_count: t.layers as u16,
                            }),
                            kind: AccessKind::Read,
                            usage: Usage::Sampled,
                            shader: sh,
                            flags: 0,
                        });
                    }
                }
                let mut clear = p.db_clear;
                if let Some((h, stencil_compressed)) = p.htile
                    && meta_pending.remove(&h)
                {
                    meta_applied += 1;
                    let a = aspect::DEPTH
                        | if stencil_compressed {
                            aspect::STENCIL
                        } else {
                            0
                        };
                    let (d, st) = p.db_values;
                    clear = Some((clear.map_or(0, |c| c.0) | a, d, st));
                }
                if p.is_draw {
                    if let Some(v) = fill_pending.remove(&(p.planes.0, aspect::DEPTH)) {
                        let c = clear.unwrap_or((0, f32::from_bits(v), 0));
                        clear = Some((c.0 | aspect::DEPTH, f32::from_bits(v), c.2));
                        fills_applied += 1;
                    }
                    if let Some(v) = fill_pending.remove(&(p.planes.1, aspect::STENCIL)) {
                        let c = clear.unwrap_or((0, 0.0, 0));
                        clear = Some((c.0 | aspect::STENCIL, c.1, v & 0xff));
                        fills_applied += 1;
                    }
                }
                if let (Some((a, depth, stencil)), Some(att)) = (clear, tsets[p.chain].depth) {
                    let a = a & att.range.aspects;
                    if a != 0 {
                        let range = ImageRange {
                            aspects: a,
                            ..att.range
                        };
                        push_op(
                            &mut pi,
                            &mut ri,
                            OpKind::Clear { value: 0 },
                            &[Access {
                                res: att.res,
                                range: Range::Image(range),
                                kind: AccessKind::Write,
                                usage: Usage::TransferDst,
                                shader: 0,
                                flags: 0,
                            }],
                            RecOp::Clear(psvi_record::input::Clear {
                                res: att.res,
                                value: psvi_record::input::ClearValue::DepthStencil {
                                    depth,
                                    stencil,
                                },
                                aspects: a,
                                mip_base: 0,
                                mip_count: 1,
                                layer_base: 0,
                                layer_count: 1,
                                offset: 0,
                                size: 0,
                            }),
                        );
                    }
                }
                if p.is_draw {
                    let dec = p.state.as_ref().expect("draw state");
                    let vstart = ri.viewports.len() as u32;
                    ri.viewports.extend_from_slice(&dec.viewports);
                    ri.scissors.extend_from_slice(&dec.scissors);
                    let mut s = dec.state;
                    s.viewports = Span {
                        start: vstart,
                        len: dec.viewports.len() as u32,
                    };
                    let sidx = ri.states.len() as u32;
                    ri.states.push(s);
                    let vstart = ri.vertex_buffers.len() as u32;
                    ri.vertex_buffers.extend(
                        p.vertex
                            .iter()
                            .map(|&offset| psvi_record::input::VertexBuffer { res: ARENA, offset }),
                    );
                    let vertex = Span {
                        start: vstart,
                        len: p.vertex.len() as u32,
                    };
                    if !p.vertex.is_empty() {
                        acc.push(Access {
                            res: ARENA,
                            range: Range::Buffer {
                                offset: 0,
                                len: arena_size,
                            },
                            kind: AccessKind::Read,
                            usage: Usage::Vertex,
                            shader: 0,
                            flags: acc[0].flags,
                        });
                    }
                    let target_idx = p.chain as u32;
                    // Always read-write when the pass has a depth target: the dynamic state masks writes,
                    // and read-only attachment layouts disagreed with the planner's layout state
                    // across batches (validation: oldLayout mismatch after a read-only pass).
                    let depth = if tsets[p.chain].depth.is_some() {
                        DepthUse::ReadWrite
                    } else {
                        DepthUse::None
                    };
                    op_ords.push((pi.ops.len(), p.ordinal));
                    push_op(
                        &mut pi,
                        &mut ri,
                        OpKind::Draw {
                            target: target_idx,
                            depth,
                        },
                        &acc,
                        RecOp::Draw(Draw {
                            pipeline: slot,
                            state: sidx,
                            descs,
                            push,
                            push_offset: 0,
                            vertex,
                            index: p.index,
                            args: p.draw_args.expect("args"),
                            program: p.program,
                        }),
                    );
                } else {
                    let [x, y, z] = p.dispatch.expect("grid");
                    op_ords.push((pi.ops.len(), p.ordinal));
                    if let Some(args) = p.cp_read {
                        cp_reads.push(CpRead {
                            plan_op: pi.ops.len(),
                            ordinal: p.ordinal,
                            args,
                            push_start: push.start,
                        });
                    }
                    push_op(
                        &mut pi,
                        &mut ri,
                        OpKind::Dispatch {
                            indirect: p.guard.is_some(),
                        },
                        &acc,
                        RecOp::Dispatch(Dispatch {
                            pipeline: slot,
                            descs,
                            push,
                            push_offset: 0,
                            args: match &p.guard {
                                Some(g) => DispatchArgs::Indirect {
                                    res: GUARD,
                                    offset: u64::from(g.slot) * SLOT_BYTES,
                                },
                                None => DispatchArgs::Direct { x, y, z },
                            },
                            program: p.program,
                        }),
                    );
                }
            }
            // Readbacks of the compared targets.
            let compare_this = frame_mode || ci + 1 == chain.len();
            let ptargets = if compare_this {
                gold::targets(cp)
            } else {
                Vec::new()
            };
            let mut readbacks = Vec::new();
            for (i, t) in ptargets.iter().enumerate() {
                let k = all_targets
                    .iter()
                    .position(|(c, x)| *c == ci && x == t)
                    .expect("chain target");
                let ti = &timgs[tindex[k]];
                let range = ImageRange {
                    aspects: ti.aspects,
                    mip_base: 0,
                    mip_count: 1,
                    layer_base: 0,
                    layer_count: 1,
                };
                let size = t.layout.total_bytes();
                let rb = Buffer::new(
                    &ctx,
                    &BufferDesc {
                        name: "readback",
                        size,
                        usage: vk::BufferUsageFlags::TRANSFER_DST,
                        class: MemoryClass::Readback,
                    },
                )
                .map_err(|e| Error::Stage(format!("readback: {e}")))?;
                let rid = READBACK_ID0 + i as u32;
                res.set_buffer(
                    rid,
                    BufferEntry {
                        raw: rb.raw(),
                        size,
                        host_readable: false,
                        guarded: false,
                    },
                );
                push_op(
                    &mut pi,
                    &mut ri,
                    OpKind::Copy,
                    &[
                        Access {
                            res: ti.id,
                            range: Range::Image(range),
                            kind: AccessKind::Read,
                            usage: Usage::TransferSrc,
                            shader: 0,
                            flags: 0,
                        },
                        Access {
                            res: rid,
                            range: Range::Buffer {
                                offset: 0,
                                len: size,
                            },
                            kind: AccessKind::Write,
                            usage: Usage::TransferDst,
                            shader: 0,
                            flags: 0,
                        },
                    ],
                    RecOp::Copy(Copy {
                        src: ti.id,
                        dst: rid,
                        region: CopyRegion::ImageToBuffer {
                            buffer_offset: 0,
                            row_length: 0,
                            aspect: vk_aspect(t.aspect),
                            mip: 0,
                            layer: 0,
                            layers: 1,
                            offset: [0; 3],
                            extent: [t.layout.width, t.layout.height, 1],
                        },
                    }),
                );
                readbacks.push(rb);
            }
            // From-capture passes before this one: their written buffer ranges, where the arena
            // holds a copy, take the capture's bytes at the overlay call (once, before the first
            // later batch; earlier batches completed).
            for (e, cov) in fc_covered.iter_mut() {
                if *e >= ci || cov.is_empty() {
                    continue;
                }
                let late = cap.memory_at(fc_call.unwrap_or(0));
                let (mut nb, mut nr) = (0u64, 0u64);
                for &(g, n) in cov.iter() {
                    for &(a, len, off) in arena.guest_copies().to_vec().iter() {
                        let (s0, e0) = (g.max(a), (g + n).min(a + len));
                        if s0 >= e0 {
                            continue;
                        }
                        let mut buf = vec![0u8; (e0 - s0) as usize];
                        if late.read(s0, &mut buf).is_err() {
                            continue;
                        }
                        let o = off + (s0 - a);
                        keep_bufs[arena_buf]
                            .write(o, &buf)
                            .map_err(|x| Error::Stage(format!("arena from-capture write: {x}")))?;
                        arena.bytes[o as usize..o as usize + buf.len()].copy_from_slice(&buf);
                        nb += buf.len() as u64;
                        nr += 1;
                    }
                }
                plog.note(&format!(
                    "pass {} outputs from the capture (call {}): {nr} arena pieces, {nb} bytes, before pass {}",
                    chain[*e].pass,
                    fc_call.unwrap_or(0),
                    cp.pass
                ));
                cov.clear();
            }
            // Memory as of the pass's first op: CPU / CP changes since the version applied are
            // written into the arena copies (the previous batch completed: host writes are
            // safe); only the bytes that changed between the two versions, so GPU writes of
            // earlier ops to other bytes of the page stay.
            {
                let first = cp.ops().start;
                let last = cp.ops().end.saturating_sub(1);
                let (mut pages_now, mut bytes_now) = (0u64, 0u64);
                for (k, (_, list, tgts)) in ver_targets.iter().enumerate() {
                    let want = list.partition_point(|v| v.0 <= first).saturating_sub(1);
                    if list.iter().any(|v| v.0 > first && v.0 <= last) {
                        ver_inside += 1;
                    }
                    let have = ver_applied[k];
                    if want == have {
                        continue;
                    }
                    let (old, new) = (&list[have].1, &list[want].1);
                    ver_applied[k] = want;
                    pages_now += 1;
                    for &(off, s0, e0) in tgts {
                        let mut j = s0;
                        while j < e0 {
                            if old[j] == new[j] {
                                j += 1;
                                continue;
                            }
                            let st = j;
                            while j < e0 && old[j] != new[j] {
                                j += 1;
                            }
                            let o = off + (st - s0) as u64;
                            keep_bufs[arena_buf]
                                .write(o, &new[st..j])
                                .map_err(|e| Error::Stage(format!("arena version write: {e}")))?;
                            arena.bytes[o as usize..o as usize + (j - st)].copy_from_slice(&new[st..j]);
                            bytes_now += (j - st) as u64;
                        }
                    }
                }
                if pages_now > 0 {
                    plog.note(&format!(
                        "pass {} memory versions: {pages_now} pages, {bytes_now} bytes written into the arena",
                        cp.pass
                    ));
                }
                ver_pages += pages_now;
                ver_bytes += bytes_now;
            }
            // Image heap: descriptors of the batch's new elements, then its slot words (own
            // submit, waited: every earlier batch completed, so in-place slot writes are safe).
            if let Some(h) = gpu_heap.as_mut() {
                let src = HeapTextures(&heap_elems);
                while heap_prepared < driven.heap_packets.len()
                    && driven.heap_packets[heap_prepared].batch <= ci as u64 + 1
                {
                    let pk = &driven.heap_packets[heap_prepared];
                    let mut m = mirror
                        .lock()
                        .map_err(|_| Error::Stage("heap mirror poisoned".into()))?;
                    h.prepare(pk, &mut m, &src);
                    drop(m);
                    if pk.upload_bytes() > 0 {
                        let e = |w: &str, x: String| Error::Stage(format!("heap slots {w}: {x}"));
                        let mut pool = psvi_vk::CommandPool::new(&ctx, "heap-slots")
                            .map_err(|x| e("pool", x.to_string()))?;
                        let mut r = pool
                            .begin_primary()
                            .map_err(|x| e("begin", x.to_string()))?;
                        h.record(&ctx, pk, &mut r)
                            .map_err(|x| e("record", x.to_string()))?;
                        let list = r.finish().map_err(|x| e("finish", x.to_string()))?;
                        plog.note(&format!(
                            "image heap batch {}: {} slot uploads ({} KiB), {} new elements",
                            pk.batch,
                            pk.uploads.len(),
                            pk.upload_bytes() / 1024,
                            pk.new_elements.len()
                        ));
                        let v = ctx
                            .queue()
                            .submit(psvi_vk::Batch::new().with(list))
                            .map_err(|x| e("submit", x.to_string()))?;
                        ctx.queue()
                            .wait(v, Some(Duration::from_secs(20)))
                            .map_err(|x| e("wait", x.to_string()))?;
                    }
                    heap_prepared += 1;
                }
            }
            let range_timeout = Duration::from_millis(
                std::env::var("PSVI_FP_RANGE_TIMEOUT_MS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(20_000),
            );
            let bo = submit_batch(
                &ctx,
                &mut planner,
                &mut stage,
                &mut pi,
                &mut ri,
                &res,
                &src,
                &mut plan,
                frame_mode,
                &format!(
                    "pass {} (chain {ci}) oracle ops {}..={} {}",
                    cp.pass,
                    cp.first_op,
                    cp.last_op,
                    if skipped[ci].is_some() {
                        "golden copies only"
                    } else {
                        "rendered"
                    }
                ),
                &ArenaHost(&arena.bytes),
                &plog,
                &Split {
                    ops: cfg.split_ops,
                    cp_reads: &cp_reads,
                    ordinals: &op_ords,
                    timeout: range_timeout,
                    stop_before: deferral.map(|d| d.1),
                    guard: guard_pipe.is_some().then_some((&gbuf, n_slots)),
                },
                Some(&mut keep_bufs[arena_buf]),
            )?;
            if bo.stopped && let Some((di, dord)) = deferral {
                // Read back the words: the deferral op's, and every later op's whose last
                // earlier writer ran before the deferral op.
                let mut lines = String::new();
                let (mut words, mut ops_n) = (0usize, 0usize);
                for (i, nd) in &needs {
                    let take: Vec<u64> = nd.iter().filter(|(_, j)| *j < di).map(|x| x.0).collect();
                    if take.is_empty() {
                        continue;
                    }
                    ops_n += 1;
                    let ord = preps[*i].ordinal;
                    for a in take {
                        let Some(off) = arena.find_guest(a, 4) else { continue };
                        let b = keep_bufs[arena_buf]
                            .read(off, 4)
                            .map_err(|e| Error::Stage(format!("gpu-resolve read: {e}")))?;
                        let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        lines.push_str(&format!("{ord} {a:x} {w:x}\n"));
                        words += 1;
                    }
                }
                if let Some(f) = &gpu_resolve {
                    use std::io::Write;
                    let mut fh = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(f)
                        .map_err(|e| Error::Stage(format!("gpu-resolve file: {e}")))?;
                    fh.write_all(lines.as_bytes())
                        .map_err(|e| Error::Stage(format!("gpu-resolve file: {e}")))?;
                }
                let l = format!(
                    "GPU-RESOLVE DEFERRED before op {dord} (pass {}): {words} words of {ops_n} ops read back from the run's arena; run again to resolve on them",
                    cp.pass
                );
                rep.line(l.clone());
                return Err(Error::Stage(l));
            }
            let fr = &bo.fr;
            plan_ns += bo.plan_ns;
            if let (Some(h), Ok(mut m)) = (gpu_heap.as_mut(), mirror.lock()) {
                h.gpu_completed(ci as u64 + 1, &mut m);
            }
            worker_ns += fr.worker_ns;
            wall_ns += fr.wall_ns;
            let mut outcome = PassOutcome {
                pass: cp.pass,
                skipped: skipped[ci].clone(),
                golden_upstream: golden_upstream[ci],
                late_ops: late_count(ci).0,
                late_changed: late_count(ci).1,
                oracle_keys: preps
                    .iter()
                    .filter(|p| p.chain == ci && p.oracle_key)
                    .count() as u32,
                executed: (fr.ops.draws + fr.ops.dispatches) as usize,
                rejected: fr.ops.rejected_total(),
                ..Default::default()
            };
            rep.rejected_ops += fr.ops.rejected_total();
            rep.executed_ops += outcome.executed;
            if bo.chunks > 1 {
                rep.line(format!(
                    "  pass {}: {} submits ({} execution-time argument reads, split every {} plan ops)",
                    cp.pass,
                    bo.chunks,
                    cp_reads.len(),
                    cfg.split_ops
                ));
            }
            for &(cat, hash, ns) in &bo.times {
                outcome.gpu_ns += ns;
                if matches!(
                    cat,
                    psvi_gputime::Category::GuestDraw | psvi_gputime::Category::GuestDispatch
                ) {
                    outcome.programs.push((hash, ns));
                }
            }
            let vram = ctx.memory_budget();
            outcome.vram = vram.device_local_usage();
            if frame_mode {
                rep.line(format!(
                    "pass {:3} {}: {} draws+dispatches, rejected {}, GPU {:.1} us, VRAM {:.2} GiB of {:.2}",
                    cp.pass,
                    if skipped[ci].is_some() { "ASSISTED" } else { "rendered" },
                    outcome.executed,
                    outcome.rejected,
                    outcome.gpu_ns / 1e3,
                    outcome.vram as f64 / (1u64 << 30) as f64,
                    vram.device_local_budget() as f64 / (1u64 << 30) as f64
                ));
            }
            let stop = safety::vram_stop(&vram);
            if outcome.vram > stop {
                return Err(Error::Stage(format!(
                    "VRAM use {:.2} GiB after pass {} over the {:.2} GiB limit: stopping",
                    outcome.vram as f64 / (1u64 << 30) as f64,
                    cp.pass,
                    stop as f64 / (1u64 << 30) as f64
                )));
            }
            if cfg.real_gpu && frame_mode {
                let h = safety::kernel_hits_since(run_start);
                if !h.is_empty() {
                    return Err(Error::Stage(format!(
                        "kernel log reports GPU trouble after pass {} (in flight): {h:?}",
                        cp.pass
                    )));
                }
            }
            let pcfg = RunConfig {
                pass: cp.pass,
                ..cfg.clone()
            };
            for (i, t) in ptargets.iter().enumerate() {
                let got = readbacks[i]
                    .read(0, t.layout.total_bytes())
                    .map_err(|e| Error::Stage(format!("readback read: {e}")))?;
                let want = gold::expected(trace, t)
                    .ok_or_else(|| Error::Input("golden image missing".into()))?;
                let start = if frame_mode {
                    None
                } else {
                    starts[i].as_ref().map(|s| s.bytes)
                };
                let r = report::compare_target(
                    &pcfg,
                    t,
                    &got,
                    &want,
                    start,
                    !frame_mode || ci + 1 == chain.len(),
                )?;
                if !frame_mode || !r.result.within_tolerance() {
                    for l in &r.lines {
                        rep.line(l.clone());
                    }
                }
                outcome.targets.push(r);
            }
            if let Some(gb) = trace.gold().pass_buffers_for(cp.pass) {
                let br = report::compare_pass_buffers(
                    cp.pass,
                    gb,
                    |addr, len| match arena.find_guest(addr, len) {
                        Some(off) => keep_bufs[arena_buf]
                            .read(off, len)
                            .map(Some)
                            .map_err(|e| Error::Stage(format!("buffer readback: {e}"))),
                        None => Ok(None),
                    },
                    |d| trace.golden_bytes(d),
                )?;
                if !frame_mode || br.first_diff.is_some() {
                    for l in &br.lines {
                        rep.line(l.clone());
                    }
                }
                outcome.buffers = Some(br);
            }
            last_bufs.clear();
            if cfg.repeat > 0 {
                last_bufs.extend(readbacks);
                last_bufs.extend(pass_bufs);
            } else {
                drop(readbacks);
                drop(pass_bufs);
            }
            // Diagnostic: guest ranges (`PSVI_FP_DUMP_GUEST=addr:len,...`, hex) as the GPU left
            // them in the arena after this pass, against the uploaded bytes.
            if let Ok(spec) = std::env::var("PSVI_FP_DUMP_GUEST") {
                for item in spec.split(',') {
                    let mut it = item.split(':').map(|s| {
                        u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).unwrap_or(0)
                    });
                    let (a, n) = (it.next().unwrap_or(0), it.next().unwrap_or(0));
                    let Some(off) = arena.find_guest(a, n) else {
                        rep.line(format!("  dump {a:#x}+{n:#x}: not in one arena copy"));
                        continue;
                    };
                    let got = keep_bufs[arena_buf]
                        .read(off, n)
                        .map_err(|e| Error::Stage(format!("dump read: {e}")))?;
                    let was = &arena.bytes[off as usize..(off + n) as usize];
                    let w = |b: &[u8]| -> Vec<u32> {
                        b.chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    };
                    let (g, o) = (w(&got), w(was));
                    let changed = g.iter().zip(&o).filter(|(x, y)| x != y).count();
                    let nz = g.iter().filter(|x| **x != 0).count();
                    let head: Vec<String> = g.iter().take(24).map(|x| format!("{x:08x}")).collect();
                    rep.line(format!(
                        "  dump after pass {} {a:#x}+{n:#x} (arena {off:#x}): {changed} of {} dwords changed by the GPU, {nz} nonzero: {}",
                        cp.pass,
                        g.len(),
                        head.join(" ")
                    ));
                    if let Some(dir) = &cfg.out {
                        let _ = std::fs::write(
                            dir.join(format!("guest-{a:x}-after-pass{}.bin", cp.pass)),
                            &got,
                        );
                    }
                }
            }
            if let Some(pt) = &pt {
                let (n, first, pages) = pt.faults_set()?;
                if let (Some(dir), true) = (&cfg.out, n > seen_faults) {
                    let _ = std::fs::create_dir_all(dir);
                    let mut all: Vec<u64> = cfg
                        .bda_pages
                        .iter()
                        .copied()
                        .chain(pages.iter().copied())
                        .collect();
                    all.sort_unstable();
                    all.dedup();
                    let txt: String = all.iter().map(|p| format!("{p:#x}\n")).collect();
                    let _ = std::fs::write(dir.join("page-faults.txt"), txt);
                }
                if n > seen_faults {
                    outcome.bda_faults = n - seen_faults;
                    rep.line(format!("  pass {}: {} new page-table faults (unmapped pages read by device address; first {first:#x})", cp.pass, n - seen_faults));
                    seen_faults = n;
                }
            }
            rep.passes.push(outcome);
            // A split batch has one plan per submit: `--repeat` needs the last pass unsplit.
            last = (bo.chunks == 1).then(|| (pi, ri, std::mem::take(&mut plan)));
        }
        // Indirect guard report: every slot of an executed pass, with what the guard changed and
        // a cross-check against the reference's outcome (oracle status: zero work / instances).
        if guard_pipe.is_some() {
            let bytes = gbuf
                .read(0, guard_bytes)
                .map_err(|e| Error::Stage(format!("guard readback: {e}")))?;
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut counts: std::collections::BTreeMap<String, u32> =
                std::collections::BTreeMap::new();
            let mut lines = Vec::new();
            let (mut empty_ours, mut agree_empty, mut disagree) = (0u32, 0u32, 0u32);
            let (mut gpu_records, mut gpu_empty) = (0u32, 0u32);
            for p in preps.iter().filter(|p| skipped[p.chain].is_none()) {
                let Some(g) = &p.guard else { continue };
                let Some(r) = psvi_record::guard::decode_slot(&words, g.slot) else {
                    continue;
                };
                *counts.entry(format!("{:?}", r.verdict)).or_default() += 1;
                let kind = match g.job {
                    GuardJob::Dispatch { .. } => "dispatch",
                    GuardJob::ThreadDims { .. } => "dispatch (thread counts)",
                    GuardJob::Draw { .. } => "draw",
                    GuardJob::Mesh { .. } => "mesh",
                };
                let empty = match g.job {
                    GuardJob::Dispatch { .. } | GuardJob::ThreadDims { .. } => r.executed[..3].contains(&0),
                    _ => r.executed[0] == 0 || r.executed[1] == 0,
                };
                let ostat = oracle
                    .ops
                    .get(p.ordinal as usize)
                    .map_or(u32::MAX, |o| o.status);
                let oracle_empty = matches!(
                    ostat,
                    psvi_oracle::status::ZERO_WORK
                        | psvi_oracle::status::ZERO_INSTANCES
                        | psvi_oracle::status::MESH_EMPTY
                        | psvi_oracle::status::DISPATCH_LIMIT
                );
                if empty {
                    empty_ours += 1;
                    if oracle_empty {
                        agree_empty += 1;
                    }
                }
                // The reference issues a record an earlier GPU op wrote without knowing its
                // contents: its status says "executed" whatever the count, so only records with
                // CPU-known contents can be compared.
                let (ga, gn) = g.source;
                let gpu_record = preps
                    .iter()
                    .any(|q| q.ordinal < p.ordinal && q.writes(ga, gn));
                if gpu_record {
                    gpu_records += 1;
                    if empty {
                        gpu_empty += 1;
                    }
                }
                if empty != oracle_empty && ostat != u32::MAX && !gpu_record {
                    disagree += 1;
                    lines.push(format!("  guard op {} ({kind}): empty {empty} but oracle status {} (record {:?} -> {:?})", p.ordinal, psvi_oracle::status::name(ostat), r.original, r.executed));
                }
                if !matches!(r.verdict, psvi_record::guard::Verdict::Unchanged) {
                    lines.push(format!(
                        "  guard op {} pass {} ({kind}): {:?}: record {:?} -> executed {:?}{}",
                        p.ordinal,
                        chain[p.chain].pass,
                        r.verdict,
                        r.original,
                        r.executed,
                        if kind == "mesh" {
                            format!(" params {:?}", r.mesh_params)
                        } else {
                            String::new()
                        }
                    ));
                }
            }
            rep.line(format!("GUARD: {} guarded indirect records in executed passes, verdicts {counts:?}; {empty_ours} executed empty ({agree_empty} of them empty in the reference too); {disagree} CPU-known records disagree with the oracle's empty/non-empty status; {gpu_records} records written by an earlier GPU op ({gpu_empty} empty here; the reference's count is not recorded)", counts.values().sum::<u32>()));
            for l in lines.iter().take(60) {
                rep.line(l.clone());
            }
        }
        drop(jbuf);
        // Modules per pass (generator input) and SPIR-V overrides in use (image attribution).
        let overridden = pipes.overridden();
        if !overridden.is_empty() {
            rep.line(format!(
                "SPIR-V OVERRIDE: {} modules replaced: {}",
                overridden.len(),
                overridden
                    .iter()
                    .map(|m| format!("{m:016x}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            ));
            for m in &overridden {
                let passes: std::collections::BTreeSet<u32> = preps
                    .iter()
                    .filter(|p| skipped[p.chain].is_none() && p.modules.iter().any(|x| x.2 == *m))
                    .map(|p| chain[p.chain].pass)
                    .collect();
                rep.line(format!("  override {m:016x} used in passes {passes:?}"));
            }
        }
        if cfg.list_modules
            && let Some(dir) = &cfg.out
        {
            let mut tsv = String::from("pass\top\tstage_slot\tprogram_hash\tmodule_id\trendered\n");
            for p in &preps {
                for (slot, hash, id) in &p.modules {
                    tsv.push_str(&format!(
                        "{}\t{}\t{slot}\t{hash:016x}\t{id:016x}\t{}\n",
                        chain[p.chain].pass,
                        p.ordinal,
                        skipped[p.chain].is_none()
                    ));
                }
            }
            let _ = std::fs::create_dir_all(dir);
            match std::fs::write(dir.join("modules.tsv"), tsv) {
                Ok(()) => rep.line(format!("modules: {}", dir.join("modules.tsv").display())),
                Err(e) => rep.line(format!("modules.tsv: {e}")),
            }
        }
        rep.line(format!(
            "DCC colour clears: {dcc_checked} metadata runs checked at a binding, {dcc_cleared} targets cleared"
        ));
        if fills_applied > 0 {
            rep.line(format!("plane fills applied at draws: {fills_applied}"));
            if !cfg.late_cpu_memory {
                rep.line(format!(
                    "MEMORY VERSIONS: {} versioned pages inside arena copies; {ver_pages} page updates ({ver_bytes} bytes) written at pass starts; {ver_inside} (page, pass) pairs change inside a pass (those ops see the pass-start version)",
                    ver_targets.len()
                ));
            }
        }
        if meta_consumed > 0 {
            rep.line(format!(
                "HTile clears: {meta_consumed} dispatches consumed, {meta_applied} applied at a draw, {} pending at the end",
                meta_pending.len()
            ));
        }
        let n_ops = preps.len().max(1) as f64;
        rep.line(format!(
            "CPU: plan {:.1} us ({:.2} us per op); record workers {:.1} us ({:.2} us per op), record+submit wall {:.1} us",
            plan_ns as f64 / 1e3,
            plan_ns as f64 / 1e3 / n_ops,
            worker_ns as f64 / 1e3,
            worker_ns as f64 / 1e3 / n_ops,
            wall_ns as f64 / 1e3
        ));
        rep.cpu = CpuTimes {
            plan_ns,
            record_ns: worker_ns,
            wall_ns,
            resolve_ns: preps.iter().map(|p| p.resolve_ns).sum(),
            ops: preps.len(),
        };
        if cfg.repeat > 0
            && let Some((pi, ri, plan)) = &last
        {
            repeat_timing(
                &ctx,
                cfg,
                pi,
                ri,
                plan,
                &res,
                &src,
                &mut rep,
                &ArenaHost(&arena.bytes),
            )?;
        }
        drop(last_bufs);
        drop(stage);
        drop(gpu_heap.take());
        drop(keep_bufs);
        drop(built);
        drop(pipes);
        drop(timgs);
        drop(keep_tex);
        drop(keep_smp);
        drop(tex_imgs);
        Ok(())
    });
    res?;
    if end == ScopeEnd::Leaked {
        rep.line("note: pipeline device wrapper leaked (an object outlived the scope)");
    }
    rep.validation_errors = ctx.validation().error_count();
    rep.line(format!("validation errors: {}", rep.validation_errors));
    drop(ctx);
    if cfg.real_gpu {
        let h = safety::kernel_hits_since(run_start);
        if !h.is_empty() {
            return Err(Error::Stage(format!(
                "kernel log reports GPU trouble after the run (pass {} in flight): {h:?}",
                cfg.pass
            )));
        }
        rep.line("kernel log clean");
    }
    rep.line(safety::rss_line("end"));
    Ok(rep)
}


/// One chain pass of a run.
#[derive(Default)]
pub struct PassOutcome {
    pub pass: u32,
    /// Skipped (assisted: targets from golden) and why.
    pub skipped: Option<String>,
    /// Golden data reached the pass's inputs (assisted itself, or reads what golden data or a
    /// pass fed by it wrote).
    pub golden_upstream: bool,
    /// Draws whose graphics pipeline key came from the oracle's key hash (oracle-assisted).
    pub oracle_keys: u32,
    pub targets: Vec<TargetResult>,
    /// Per-pass GPU-written buffer comparison against `golden/buffers/`, if present in the trace.
    pub buffers: Option<report::BufferReport>,
    pub executed: usize,
    pub rejected: u32,
    /// GPU time of the pass's nodes (timestamps; frame mode only), ns.
    pub gpu_ns: f64,
    /// (program hash, ns) per guest draw/dispatch node.
    pub programs: Vec<(u64, f64)>,
    /// Device-local memory in use after the pass, bytes.
    pub vram: u64,
    /// New page-table faults (unmapped guest pages the pass read by device address).
    pub bda_faults: u64,
    /// Ops resolved again over late memory (GPU-dependent walks), and of them those whose
    /// result changed (late-memory assisted).
    pub late_ops: u32,
    pub late_changed: u32,
}

/// The page table and fault bitmap of a run.
struct PageTableBufs {
    table: Buffer,
    faults: Buffer,
    table_bytes: u64,
    fault_bytes: u64,
    mapped: u64,
    unmapped: u64,
}

/// The reference layout of the translated shaders' page table (psvi-cache `PageTableLayout`).
const PT: psvi_cache::buffers::PageTableLayout = psvi_cache::buffers::PageTableLayout::REFERENCE;

impl PageTableBufs {
    /// Fault bits set so far and the guest address of the first.
    fn faults_set(&self) -> Result<(u64, u64, Vec<u64>), Error> {
        let b = self
            .faults
            .read(0, self.fault_bytes)
            .map_err(|e| Error::Stage(format!("fault buffer read: {e}")))?;
        let mut n = 0u64;
        let mut pages = Vec::new();
        for (i, w) in b.chunks_exact(8).enumerate() {
            let mut v = u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
            n += u64::from(v.count_ones());
            while v != 0 && pages.len() < 1 << 16 {
                let bit = u64::from(v.trailing_zeros());
                let page = i as u64 * 64 + bit;
                if page < PT.pages() {
                    pages.push(PT.guest_address(page));
                }
                v &= v - 1;
            }
        }
        Ok((n, pages.first().copied().unwrap_or(0), pages))
    }
}

/// Largest page table this harness creates (the reference's always covers 1.5 TiB of guest space
/// in 768 MiB; here the table ends at the highest mapped page, so a frame whose buffers lie only in
/// the lower window gets a few MiB, one with buffers in the extended window ~520 MiB);
/// `PSVI_PAGE_TABLE_MAX_MIB` lowers the cap. Pages past the table read as unmapped (robust
/// access gives zero) and set their fault bit.
fn page_table_cap() -> u64 {
    std::env::var("PSVI_PAGE_TABLE_MAX_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(768)
        << 20
}

/// Maps every 16 KiB guest page of the arena's guest copies to its arena device address. A page
/// is mapped only when the whole page window lies inside the arena (an address outside the copy
/// but inside its page then reads other arena bytes, never memory outside the buffer).
fn page_table(
    ctx: &Context,
    arena: &Arena,
    arena_address: u64,
    arena_size: u64,
) -> Result<PageTableBufs, Error> {
    let page = 1u64 << PT.page_bits;
    let mut entries: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
    for &(a, n, o) in arena.guest_copies() {
        let (Some(p0), Some(p1)) = (PT.page_index(a), PT.page_index(a + n.max(1) - 1)) else {
            continue;
        };
        for p in p0..=p1 {
            let start = PT.guest_address(p);
            let Some(rel) = (o + start).checked_sub(a) else {
                continue;
            };
            if rel + page <= arena_size {
                entries.entry(p).or_insert(arena_address + rel);
            }
        }
    }
    let cap_pages = page_table_cap() / 8;
    let unmapped = entries.range(cap_pages..).count() as u64;
    let max = entries
        .range(..cap_pages)
        .next_back()
        .map_or(0, |(p, _)| *p);
    let table_bytes = ((max + 1) * 8).next_multiple_of(64 << 10);
    let e = |w: &str, x: psvi_vk::VkError| Error::Stage(format!("{w}: {x}"));
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    let mut table = Buffer::new(
        ctx,
        &BufferDesc {
            name: "page-table",
            size: table_bytes,
            usage,
            class: MemoryClass::Upload,
        },
    )
    .map_err(|x| e("page table", x))?;
    let zero = vec![0u8; 1 << 20];
    let mut off = 0;
    while off < table_bytes {
        let n = (table_bytes - off).min(zero.len() as u64);
        table
            .write(off, &zero[..n as usize])
            .map_err(|x| e("page table write", x))?;
        off += n;
    }
    let mut mapped = 0;
    for (&p, &addr) in entries.range(..cap_pages) {
        table
            .write(p * 8, &addr.to_le_bytes())
            .map_err(|x| e("page table write", x))?;
        mapped += 1;
    }
    let fault_bytes = PT.fault_bitmap_bytes();
    let mut faults = Buffer::new(
        ctx,
        &BufferDesc {
            name: "page-faults",
            size: fault_bytes,
            usage,
            class: MemoryClass::Readback,
        },
    )
    .map_err(|x| e("fault buffer", x))?;
    let mut off = 0;
    while off < fault_bytes {
        let n = (fault_bytes - off).min(zero.len() as u64);
        faults
            .write(off, &zero[..n as usize])
            .map_err(|x| e("fault buffer write", x))?;
        off += n;
    }
    Ok(PageTableBufs {
        table,
        faults,
        table_bytes,
        fault_bytes,
        mapped,
        unmapped,
    })
}

/// CPU time of the run's stages.
#[derive(Default, Clone, Copy, Debug)]
pub struct CpuTimes {
    pub resolve_ns: u64,
    pub plan_ns: u64,
    pub record_ns: u64,
    pub wall_ns: u64,
    pub ops: usize,
}

/// What one (possibly split) batch did.
struct BatchOut {
    fr: psvi_record::stage::FrameReport,
    /// Per timed node: (category, program hash, ns); empty without timing.
    times: Vec<(psvi_gputime::Category, u64, f64)>,
    plan_ns: u64,
    /// Submits the batch was split into.
    chunks: usize,
    /// Stopped before `Split::stop_before`.
    stopped: bool,
}

/// How a batch is cut into submits: every `ops` plan ops (0: no cut) and before every op
/// whose arguments are read at execution time; one wait per submit (`timeout`).
struct Split<'a> {
    /// Stop before the submit holding this oracle op (a GPU-resolve deferral point).
    stop_before: Option<u64>,
    ops: usize,
    cp_reads: &'a [CpRead],
    /// (plan op, oracle ordinal) of the guest draws and dispatches, ascending.
    ordinals: &'a [(usize, u64)],
    timeout: Duration,
    /// The indirect guard buffer and its slots: summarised into the pre-submit log after each
    /// waited submit (psvi_record::guard::summarize; slots of later submits count as not run).
    guard: Option<(&'a Buffer, u32)>,
}

impl Split<'_> {
    fn none() -> Split<'static> {
        Split {
            stop_before: None,
            ops: 0,
            cp_reads: &[],
            ordinals: &[],
            timeout: Duration::from_secs(20),
            guard: None,
        }
    }
}

/// The command processor's read of an indirect thread-dimension dispatch's arguments
/// (graphicsRun.cpp DispatchIndirect: thread counts -> DispatchDirect), from the arena after
/// every earlier submit completed: group counts into the op, thread counts into the program's
/// extent words. Counts over the dispatch caps make the op empty (noted).
fn cp_read_apply(
    c: &CpRead,
    rec: &mut RecOp,
    push: &mut [u32],
    arena: &mut Buffer,
    log: &safety::PresubmitLog,
) -> Result<(), Error> {
    let e = |w: &str, x: psvi_vk::VkError| Error::Stage(format!("op {}: {w}: {x}", c.ordinal));
    let b = arena.read(c.args.record, 12).map_err(|x| e("argument read", x))?;
    let t: [u32; 3] = [0, 1, 2].map(|k| u32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]));
    let mut g: [u32; 3] = [0, 1, 2].map(|k| t[k].div_ceil(c.args.group[k].max(1)));
    let total = g.iter().map(|&v| u64::from(v)).product::<u64>();
    let over = g[0] > safety::MAX_GROUPS_X
        || g[1] > safety::MAX_GROUPS
        || g[2] > safety::MAX_GROUPS
        || total > safety::MAX_TOTAL_GROUPS;
    if over {
        g = [0; 3];
    }
    let dims = if over { [0; 3] } else { t };
    match c.args.dims_at {
        Some(bind::DimsAt::Push(i)) => {
            for (k, v) in dims.iter().enumerate() {
                if let Some(w) = push.get_mut(c.push_start as usize + i as usize + k) {
                    *w = *v;
                }
            }
        }
        Some(bind::DimsAt::Arena(off)) => {
            let bytes: Vec<u8> = dims.iter().flat_map(|v| v.to_le_bytes()).collect();
            arena.write(off, &bytes).map_err(|x| e("extent write", x))?;
        }
        None => {}
    }
    if let RecOp::Dispatch(d) = rec {
        d.args = DispatchArgs::Direct {
            x: g[0],
            y: g[1],
            z: g[2],
        };
    }
    log.note(&format!(
        "op {}: thread-dimension arguments read at execution: threads {t:?}, group {:?} -> groups {g:?}{}",
        c.ordinal,
        c.args.group,
        if over { " (over the dispatch caps: empty)" } else { "" }
    ));
    Ok(())
}

/// Plans, records, submits and waits for one batch, cut into several submits by `split`;
/// transfer writes made host-visible after each.
#[allow(clippy::too_many_arguments)]
fn submit_batch(
    ctx: &Context,
    planner: &mut Planner,
    stage: &mut RecordStage<'_>,
    pi: &mut PlanInput,
    ri: &mut RecordInput,
    res: &ResourceTable,
    src: &dyn psvi_record::pipelines::PipelineSource,
    plan: &mut Plan,
    timing: bool,
    label: &str,
    host: &dyn psvi_record::check::HostBuffers,
    log: &safety::PresubmitLog,
    split: &Split<'_>,
    mut arena: Option<&mut Buffer>,
) -> Result<BatchOut, Error> {
    ri.validate(pi.ops.len())
        .map_err(|e| Error::Stage(format!("{label}: record input: {e}")))?;
    let n = pi.ops.len();
    let mut cuts: Vec<usize> = vec![0];
    if split.ops > 0 {
        cuts.extend((split.ops..n).step_by(split.ops));
    }
    cuts.extend(split.cp_reads.iter().map(|c| c.plan_op).filter(|&o| o < n));
    if let Some(stop) = split.stop_before {
        cuts.extend(split.ordinals.iter().filter(|x| x.1 == stop).map(|x| x.0));
    }
    cuts.sort_unstable();
    cuts.dedup();
    let all_ops = std::mem::take(&mut pi.ops);
    let all_meta = std::mem::take(&mut pi.meta);
    let mut all_rec = std::mem::take(&mut ri.ops);
    let mut out = BatchOut {
        fr: psvi_record::stage::FrameReport::default(),
        times: Vec::new(),
        plan_ns: 0,
        chunks: cuts.len(),
        stopped: false,
    };
    let mut result = Ok(());
    // Diagnostic (`PSVI_FP_STOP_BEFORE_OP=N`): no submit of the batch from the one holding
    // oracle op N on (the rest of the run sees what the GPU left; dumps still run).
    let stop_at: Option<u64> = split.stop_before.or_else(|| {
        std::env::var("PSVI_FP_STOP_BEFORE_OP")
            .ok()
            .and_then(|v| v.parse().ok())
    });
    for (ci, &a) in cuts.iter().enumerate() {
        let b = cuts.get(ci + 1).copied().unwrap_or(n);
        if let Some(stop) = stop_at
            && split
                .ordinals
                .iter()
                .any(|&(o, ord)| (a..b).contains(&o) && ord >= stop)
        {
            log.note(&format!(
                "{label}: stopped before plan op {a} (PSVI_FP_STOP_BEFORE_OP={stop}): {} of {} submits done",
                ci,
                cuts.len()
            ));
            out.stopped = true;
            break;
        }
        if let Some(c) = split.cp_reads.iter().find(|c| c.plan_op == a) {
            let Some(buf) = arena.as_deref_mut() else {
                result = Err(Error::Stage(format!("{label}: op {}: no arena for the argument read", c.ordinal)));
                break;
            };
            if let Err(e) = cp_read_apply(c, &mut all_rec[a], &mut ri.push, buf, log) {
                result = Err(e);
                break;
            }
        }
        pi.ops = all_ops[a..b].to_vec();
        pi.meta = if all_meta.is_empty() {
            Vec::new()
        } else {
            all_meta[a..b].to_vec()
        };
        ri.ops = all_rec[a..b].to_vec();
        let ords: Vec<u64> = split
            .ordinals
            .iter()
            .filter(|(o, _)| (a..b).contains(o))
            .map(|x| x.1)
            .collect();
        let sub = if cuts.len() > 1 {
            format!(
                "{label} [submit {}/{}: plan ops {a}..{b}, oracle ops {}]",
                ci + 1,
                cuts.len(),
                match (ords.iter().min(), ords.iter().max()) {
                    (Some(x), Some(y)) => format!("{x}..={y}"),
                    _ => "none".into(),
                }
            )
        } else {
            label.to_string()
        };
        match submit_one(ctx, planner, stage, pi, ri, res, src, plan, timing, &sub, host, log, split.timeout) {
            Ok((fr, times, pns)) => {
                if let Some((b, n)) = split.guard
                    && let Ok(bytes) = b.read(0, u64::from(n) * SLOT_BYTES)
                {
                    let words: Vec<u32> = bytes
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    log.note(&format!("guard after {sub}: {:?}", psvi_record::guard::summarize(&words, n)));
                }
                out.fr.ops.add(&fr.ops);
                out.fr.worker_ns += fr.worker_ns;
                out.fr.wall_ns += fr.wall_ns;
                out.fr.batch_values = fr.batch_values;
                out.times.extend(times);
                out.plan_ns += pns;
            }
            Err(e) => {
                result = Err(e);
                break;
            }
        }
    }
    pi.ops = all_ops;
    pi.meta = all_meta;
    ri.ops = all_rec;
    result.map(|()| out)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn submit_one(
    ctx: &Context,
    planner: &mut Planner,
    stage: &mut RecordStage<'_>,
    pi: &PlanInput,
    ri: &RecordInput,
    res: &ResourceTable,
    src: &dyn psvi_record::pipelines::PipelineSource,
    plan: &mut Plan,
    timing: bool,
    label: &str,
    host: &dyn psvi_record::check::HostBuffers,
    log: &safety::PresubmitLog,
    timeout: Duration,
) -> Result<
    (
        psvi_record::stage::FrameReport,
        Vec<(psvi_gputime::Category, u64, f64)>,
        u64,
    ),
    Error,
> {
    let tp = Instant::now();
    planner
        .plan(pi, plan)
        .map_err(|e| Error::Stage(format!("{label}: plan: {e}")))?;
    let plan_ns = tp.elapsed().as_nanos() as u64;
    // Diagnostic: the image barriers of one resource id.
    if let Some(id) = std::env::var("PSVI_FP_PLAN_RES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        for b in plan.image_barriers.iter().filter(|b| b.res == id) {
            eprintln!(
                "[psvi-firstpix] {label}: plan barrier res {id} aspect {} {:?} -> {:?}",
                b.aspect, b.old, b.new
            );
        }
        for (i, o) in pi.ops.iter().enumerate() {
            let a: Vec<_> = pi.accesses
                [o.acc_start as usize..o.acc_start as usize + o.acc_len as usize]
                .iter()
                .filter(|a| a.res == id)
                .map(|a| (a.kind, a.usage, a.range))
                .collect();
            if !a.is_empty() {
                eprintln!(
                    "[psvi-firstpix] {label}: op {i} {:?} accesses {a:?}",
                    o.kind
                );
            }
        }
    }
    let pool = if timing {
        Some(
            stage
                .timing_pool(plan)
                .map_err(|e| Error::Stage(format!("{label}: timing pool: {e}")))?,
        )
    } else {
        None
    };
    log.note(&format!(
        "{label}: {} plan ops ({} draws, {} dispatches)",
        pi.ops.len(),
        ri.ops
            .iter()
            .filter(|o| matches!(o, RecOp::Draw(_)))
            .count(),
        ri.ops
            .iter()
            .filter(|o| matches!(o, RecOp::Dispatch(_)))
            .count()
    ));
    let fr = stage
        .run(
            &FrameIn {
                plan_input: pi,
                plan,
                input: ri,
                resources: res,
                source: src,
                host: Some(host),
                labels: None,
            },
            pool.as_ref(),
        )
        .map_err(|e| Error::Stage(format!("{label}: record: {e}")))?;
    if let Some(&v) = fr.batch_values.last()
        && let Err(e) = ctx.queue().wait(v, Some(timeout))
    {
        return Err(Error::Stage(format!(
            "{label}: GPU wait failed ({} ms): {e}; breadcrumbs: {:?}; VRAM in use {} MiB",
            timeout.as_millis(),
            stage.breadcrumbs().map(|b| b.read()),
            ctx.memory_budget().device_local_usage() >> 20
        )));
    }
    safety::host_visibility(ctx)?;
    let mut times = Vec::new();
    if let Some(pool) = pool {
        let nodes = RecordStage::timing_nodes(ri, pi, plan);
        let period = f64::from(ctx.caps().limits.timestamp_period_ns);
        let ft = psvi_record::stage::FrameTiming {
            pool,
            nodes: nodes.clone(),
        };
        if let Ok(t) = ft.read(period) {
            for (k, x) in t.iter().enumerate() {
                if let (Some((_, _, ns)), Some((cat, hash))) = (x, nodes.get(k)) {
                    times.push((*cat, *hash, *ns));
                }
            }
        }
    }
    Ok((fr, times, plan_ns))
}

/// `--repeat`: the last batch submitted again with per-node timestamps (median after the first).
#[allow(clippy::too_many_arguments)]
fn repeat_timing(
    ctx: &Context,
    cfg: &RunConfig,
    pi: &PlanInput,
    ri: &RecordInput,
    plan: &Plan,
    res: &ResourceTable,
    src: &Fixed,
    rep: &mut RunReport,
    host: &dyn psvi_record::check::HostBuffers,
) -> Result<(), Error> {
    let mut tstage = RecordStage::new(
        ctx,
        RecordConfig {
            threads: 1,
            split_draws: 256,
            breadcrumbs: true,
            timing: true,
            submit: true,
        },
    )
    .map_err(|e| Error::Stage(format!("record stage: {e}")))?;
    let nodes = RecordStage::timing_nodes(ri, pi, plan);
    let period = f64::from(ctx.caps().limits.timestamp_period_ns);
    let mut per_node: Vec<Vec<f64>> = vec![Vec::new(); nodes.len()];
    let mut freq = None;
    let plog = safety::PresubmitLog::open(cfg.out.as_deref());
    for run in 0..=cfg.repeat {
        plog.note(&format!(
            "repeat timing run {run}: last batch again ({} plan ops)",
            pi.ops.len()
        ));
        let pool = tstage
            .timing_pool(plan)
            .map_err(|e| Error::Stage(format!("timing pool: {e}")))?;
        let r = tstage
            .run(
                &FrameIn {
                    plan_input: pi,
                    plan,
                    input: ri,
                    resources: res,
                    source: src,
                    host: Some(host),
                    labels: None,
                },
                Some(&pool),
            )
            .map_err(|e| Error::Stage(format!("record (timing): {e}")))?;
        if run == cfg.repeat / 2 {
            freq = safety::gpu_sclk();
        }
        if let Some(&v) = r.batch_values.last() {
            ctx.queue()
                .wait(v, Some(Duration::from_secs(20)))
                .map_err(|e| Error::Stage(format!("GPU wait (timing): {e}")))?;
        }
        let ft = psvi_record::stage::FrameTiming {
            pool,
            nodes: nodes.clone(),
        };
        let times = ft
            .read(period)
            .map_err(|e| Error::Stage(format!("timestamps: {e}")))?;
        if run == 0 {
            continue;
        }
        for (i, t) in times.iter().enumerate() {
            if let Some((_, _, ns)) = t {
                per_node[i].push(*ns);
            }
        }
    }
    rep.line(format!(
        "GPU timing: {} runs (first dropped), validation {}, breadcrumbs on (a full barrier per node), GPU clock mid-run: {}",
        cfg.repeat,
        if cfg.validation { "ON (timings not representative)" } else { "off" },
        freq.unwrap_or_else(|| "unknown".into())
    ));
    for (i, (cat, hash)) in nodes.iter().enumerate() {
        let v = &mut per_node[i];
        if v.is_empty()
            || !matches!(
                cat,
                psvi_gputime::Category::GuestDraw | psvi_gputime::Category::GuestDispatch
            )
        {
            continue;
        }
        v.sort_by(f64::total_cmp);
        let med = v[v.len() / 2];
        rep.line(format!(
            "  node {i} {cat:?} program {hash:016x}: median {:.1} us (min {:.1}, max {:.1})",
            med / 1e3,
            v[0] / 1e3,
            v[v.len() - 1] / 1e3
        ));
    }
    Ok(())
}

/// Push dword of the object id (`PushData::ObjectIdDword`).
const PUSH_OBJECT_ID: u32 = 31;
/// First push dword of the user clip planes (`PushData::UserClipPlaneDword`).
const PUSH_CLIP_PLANES: usize = 5;
/// `ResolveDrawOffsets` (renderDraw.cpp): the Vulkan first vertex (vertex offset of indexed
/// draws) and first instance of a direct draw. `index_offset` is GE_INDX_OFFSET; with a rewritten
/// (dynamic) vertex fetch and no GE_INDX_OFFSET, the VS's vertex-offset SGPR from its user data,
/// and the instance-offset SGPR likewise.
fn draw_offsets(
    index_offset: u32,
    dynamic_fetch: bool,
    vs: Option<&psvi_shader::ModuleInfo>,
    user_data: &[u32],
) -> (i32, u32) {
    let mut vertex = index_offset as i32;
    let mut instance = 0;
    let Some(m) = vs.filter(|_| dynamic_fetch) else {
        return (vertex, instance);
    };
    let ud = |sgpr: i32| -> Option<u32> {
        let i = u32::try_from(sgpr).ok()?.checked_sub(m.user_data_base)?;
        user_data.get(i as usize).copied()
    };
    if index_offset == 0
        && let Some(v) = ud(m.vertex_offset_sgpr)
    {
        vertex = v as i32;
    }
    if let Some(v) = ud(m.instance_offset_sgpr) {
        instance = v;
    }
    (vertex, instance)
}

/// User-config GE_INDX_OFFSET.
const GE_INDX_OFFSET: u32 = 0x24A;

/// Push data of a mesh draw: (index or vertex count, vertex offset, guest index size, index
/// address = arena device address + `index`).
#[derive(Clone, Copy, Debug)]
struct MeshPush {
    count: u32,
    vertex_offset: u32,
    elem: u32,
    index: Option<u64>,
}

/// One indirect mesh record's launch and draw parameters, with the clamps of the reference's
/// gpu_mesh_indirect_prepass.comp (and the CPU path's SanitizeIndirectRecord it mirrors).
struct MeshParams {
    vertices: u32,
    base: u32,
    first_instance: u32,
    /// (groups, instances).
    launch: (u32, u32),
}

impl MeshParams {
    fn from_record(
        ml: &crate::drive::MeshLaunch,
        rec: &[u32; 5],
        indexed: bool,
        index_size: u32,
        index_limit: u32,
    ) -> Self {
        let mut vertices = rec[0];
        let mut instances = rec[1];
        let mut base = 2;
        if indexed {
            let first = rec[2];
            vertices = vertices.min(index_limit - first.min(index_limit));
            base = 3;
        }
        let _ = index_size;
        if rec[2] >= 1 << 28 {
            vertices = 0;
        }
        vertices = vertices.min(1 << 24);
        if vertices != 0 && u64::from(vertices) * u64::from(instances) > 1 << 26 {
            instances = (1 << 26) / vertices;
        }
        let mut groups = ml.groups(vertices);
        if groups > crate::safety::MAX_GROUPS
            || instances > crate::safety::MAX_GROUPS
            || u64::from(groups) * u64::from(instances) > crate::safety::MAX_TOTAL_GROUPS
        {
            groups = 0;
        }
        MeshParams {
            vertices,
            base: rec[base],
            first_instance: rec[base + 1],
            launch: (groups, if groups == 0 { 0 } else { instances }),
        }
    }
}

/// Reads an indirect mesh record (CPU-record path: the record must be CPU-checkable).
fn mesh_indirect_record<P: WrittenRanges>(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    earlier: &[P],
    op: u64,
    address: u64,
    indexed: bool,
    real_gpu: bool,
) -> Result<[u32; 5], Error> {
    let len = if indexed { 20 } else { 16 };
    let mut raw = [0u8; 20];
    if !mem.read(address, &mut raw[..len]) {
        return Err(Error::Input(format!(
            "op {op}: indirect mesh record at {address:#x} unreadable"
        )));
    }
    if real_gpu && earlier.iter().any(|p| p.writes(address, len as u64)) {
        return Err(Error::Input(format!(
            "op {op}: indirect mesh record at {address:#x} is written by an earlier op of this run (GPU guard path not wired): refused on the real GPU"
        )));
    }
    let _ = arena;
    let w =
        |i: usize| u32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
    Ok([w(0), w(1), w(2), w(3), w(4)])
}

/// Indirect-buffer mesh modules read their draw parameters by device address (push dwords
/// 0..1): the 6-dword block [vertices, base, index size, index address lo/hi, first instance]
/// goes into the arena (the index address is patched at device time).
fn push_mesh_params(
    arena: &mut Arena,
    ml: &crate::drive::MeshLaunch,
    p: &MeshParams,
    push: &mut Option<MeshPush>,
    params: &mut Option<u64>,
) {
    if !ml.indirect_buffer {
        return;
    }
    let elem = push.map_or(0, |m| m.elem);
    let (off, _) = arena.put_words(&[p.vertices, p.base, elem, 0, 0, p.first_instance]);
    *params = Some(off);
}

fn mesh_indirect_note(rep: &mut RunReport, op: u64, rec: &[u32; 5], groups: u32, inst: u32) {
    rep.line(format!(
        "  op {op}: indirect mesh record {rec:?} (CPU-checked) -> {groups}x{inst} mesh groups"
    ));
}

fn index_elem(index_type: u32) -> u32 {
    match index_type & 3 {
        1 => 4,
        2 => 1,
        _ => 2,
    }
}

fn programs_dir() -> Result<PathBuf, Error> {
    std::env::var_os("PSVI_SHADER_STORE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::Input("PSVI_SHADER_STORE not set".into()))
}

/// psvi-vk's sampler description from the decoded create info.
fn sampler_desc(ci: &vk::SamplerCreateInfo<'_>) -> psvi_vk::SamplerDesc {
    psvi_vk::SamplerDesc {
        mag_filter: ci.mag_filter,
        min_filter: ci.min_filter,
        mipmap_mode: ci.mipmap_mode,
        address_u: ci.address_mode_u,
        address_v: ci.address_mode_v,
        address_w: ci.address_mode_w,
        mip_lod_bias: ci.mip_lod_bias,
        max_anisotropy: (ci.anisotropy_enable != 0).then_some(ci.max_anisotropy),
        compare: (ci.compare_enable != 0).then_some(ci.compare_op),
        min_lod: ci.min_lod,
        max_lod: ci.max_lod,
        border_color: ci.border_color,
        unnormalized_coordinates: ci.unnormalized_coordinates != 0,
        reduction: None,
    }
}

/// Copies a draw's guest indices into the arena (8-bit indices widened to 16 bits) and checks
/// on the CPU that no index fetches a vertex beyond its binding's guest range (the bound vertex
/// buffers are arena ranges: an index past them would read other arena data or past the buffer).
#[allow(clippy::too_many_arguments)]
fn indices(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    op: u64,
    address: u64,
    count: u32,
    index_type: u32,
    vi: &psvi_pipeline::key::VertexInputState,
    vertex_bytes: &[u64],
) -> Result<(u64, u8), Error> {
    if count > crate::safety::MAX_VERTICES {
        return Err(Error::Input(format!(
            "op {op}: {count} indices over the cap"
        )));
    }
    let elem: usize = match index_type & 3 {
        1 => 4,
        2 => 1,
        _ => 2,
    };
    let mut raw = vec![0u8; count as usize * elem];
    if !mem.read(address, &mut raw) {
        return Err(Error::Input(format!(
            "op {op}: index buffer {address:#x}+{:#x} unreadable",
            raw.len()
        )));
    }
    let vals: Vec<u32> = match elem {
        4 => raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        2 => raw
            .chunks_exact(2)
            .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        _ => raw.iter().map(|&b| u32::from(b)).collect(),
    };
    let restart = if elem == 4 {
        u32::MAX
    } else if elem == 2 {
        0xffff
    } else {
        0xff
    };
    let max = vals
        .iter()
        .copied()
        .filter(|&v| v != restart)
        .max()
        .unwrap_or(0);
    for (b, (vb, &bytes)) in vi
        .bindings
        .iter()
        .zip(vertex_bytes)
        .take(vi.binding_count as usize)
        .enumerate()
    {
        if vb.instance || vb.stride == 0 {
            continue;
        }
        let need = (u64::from(max) + 1) * u64::from(vb.stride);
        if need > bytes + 64 {
            return Err(Error::Input(format!(
                "op {op}: refused before submission: index {max} reads vertex binding {b} past its {bytes} bytes (stride {})",
                vb.stride
            )));
        }
    }
    if elem == 1 {
        let w: Vec<u8> = vals
            .iter()
            .flat_map(|&v| (v as u16).to_le_bytes())
            .collect();
        Ok((arena.put(&w).0, 2))
    } else {
        Ok((arena.put(&raw).0, elem as u8))
    }
}

/// An indirect record's bytes: copied from guest memory into the arena (sharing the bytes of a
/// buffer an earlier op of the run binds, so a producing op of the run writes them on the GPU).
/// Never validated from these CPU bytes: the indirect guard clamps the record on the GPU.
fn indirect_source(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    op: u64,
    address: u64,
    len: usize,
) -> Result<u64, Error> {
    if address % 4 != 0 {
        return Err(Error::Input(format!(
            "op {op}: indirect record at {address:#x} is not dword aligned"
        )));
    }
    let mut raw = [0u8; 20];
    let len = len.min(raw.len());
    if !mem.read(address, &mut raw[..len]) {
        return Err(Error::Input(format!(
            "op {op}: indirect record at {address:#x} unreadable"
        )));
    }
    let (off, _, _) = arena.put_guest(address, &raw[..len]);
    if off % 4 != 0 {
        return Err(Error::Input(format!(
            "op {op}: indirect record at {address:#x}: arena copy not dword aligned"
        )));
    }
    Ok(off)
}

/// Arguments of an indirect thread-dimension dispatch, read when the op executes.
#[derive(Clone, Copy, Debug)]
struct CpArgs {
    /// Arena byte offset of the three argument dwords (thread counts).
    record: u64,
    /// COMPUTE_NUM_THREAD_X/Y/Z.
    group: [u32; 3],
    /// Where the program reads its thread extent.
    dims_at: Option<bind::DimsAt>,
}

/// A plan op whose dispatch arguments are read before its batch is submitted.
#[derive(Clone, Copy, Debug)]
struct CpRead {
    plan_op: usize,
    ordinal: u64,
    args: CpArgs,
    /// Start of the op's push span in `RecordInput::push`.
    push_start: u32,
}

/// An indirect record executed through the indirect guard.
#[derive(Clone, Copy, Debug)]
struct GuardUse {
    slot: u32,
    /// The job (a mesh job's index address is relative to the arena until device time).
    job: GuardJob,
    /// Arena offset of the index data of an indexed mesh record.
    index_arena: Option<u64>,
    /// Guest range of the record (ordering against writers in the same pass).
    source: (u64, u64),
    /// Indirect-buffer mesh module: its parameter block is the slot's mesh parameters.
    mesh_params: bool,
}

fn dispatch_guard(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    op: u64,
    address: u64,
    slots: &mut u32,
) -> Result<GuardUse, Error> {
    let off = indirect_source(arena, mem, op, address, 12)?;
    let slot = *slots;
    *slots += 1;
    let job = GuardJob::Dispatch {
        source_word: (off / 4) as u32,
        max: [safety::MAX_GROUPS_X, safety::MAX_GROUPS, safety::MAX_GROUPS],
        max_total: safety::MAX_TOTAL_GROUPS as u32,
    };
    Ok(GuardUse {
        slot,
        job,
        index_arena: None,
        source: (address, 12),
        mesh_params: false,
    })
}

/// An indirect mesh record of an indirect-buffer mesh module: launch and parameters from the
/// guard (task-less prepass). `index`: (index base, index buffer size in indices, index bytes);
/// the whole index buffer goes into the arena.
fn mesh_guard(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    op: u64,
    ml: &crate::drive::MeshLaunch,
    address: u64,
    index: Option<(u64, u32, u32)>,
    slots: &mut u32,
) -> Result<GuardUse, Error> {
    let len = if index.is_some() { 20 } else { 16 };
    let off = indirect_source(arena, mem, op, address, len)?;
    let (index_limit, index_size, index_arena) = match index {
        Some((base, size, e)) => {
            let bytes = u64::from(size)
                .checked_mul(u64::from(e))
                .filter(|&b| b <= crate::bind::MAX_BUFFER)
                .ok_or_else(|| {
                    Error::Input(format!(
                        "op {op}: mesh index buffer of {size} indices over the cap"
                    ))
                })?;
            let begin = base & !3;
            let end = base
                .checked_add(bytes)
                .and_then(|x| x.checked_add(3))
                .ok_or_else(|| Error::Input(format!("op {op}: mesh index range overflows")))?
                & !3;
            let mut raw = vec![0u8; (end - begin).max(4) as usize];
            if !mem.read(begin, &mut raw) {
                return Err(Error::Input(format!(
                    "op {op}: mesh index buffer {base:#x}+{bytes:#x} unreadable"
                )));
            }
            let (o, _, _) = arena.put_guest(begin, &raw);
            (size, e, Some(o + (base & 3)))
        }
        None => (0, 0, None),
    };
    let slot = *slots;
    *slots += 1;
    let job = GuardJob::Mesh {
        source_word: (off / 4) as u32,
        index_limit,
        index_size,
        primitive_size: ml.input_primitive_size(),
        group_step: ml.input_primitive_step(),
        max_groups: safety::MAX_GROUPS,
        max_instances: safety::MAX_GROUPS,
        max_total: safety::MAX_TOTAL_GROUPS as u32,
        index_address: 0,
    };
    Ok(GuardUse {
        slot,
        job,
        index_arena,
        source: (address, len as u64),
        mesh_params: true,
    })
}

/// (vertices, instances) addressable by the bound vertex buffers (`u32::MAX`: no limit).
fn vertex_capacities(vi: &psvi_pipeline::key::VertexInputState, bytes: &[u64]) -> (u32, u32) {
    let (mut v, mut i) = (u32::MAX, u32::MAX);
    for (b, &n) in vi
        .bindings
        .iter()
        .zip(bytes)
        .take(vi.binding_count as usize)
    {
        if b.stride == 0 {
            continue;
        }
        let c = u32::try_from(n / u64::from(b.stride)).unwrap_or(u32::MAX);
        if b.instance {
            i = i.min(c);
        } else {
            v = v.min(c);
        }
    }
    (v, i)
}

/// Guest ranges an op writes.
trait WrittenRanges {
    fn writes(&self, address: u64, len: u64) -> bool;
}

/// Image-heap texture source over the run's element views (resolved at CPU preparation).
struct HeapTextures<'a>(
    &'a std::collections::HashMap<
        psvi_imageheap::ElementKey,
        (vk::ImageView, vk::ImageLayout, u64, std::ops::Range<u64>),
    >,
);

impl psvi_imageheap::TextureSource for HeapTextures<'_> {
    fn resolve(
        &self,
        e: &psvi_imageheap::NewElement,
    ) -> Result<psvi_imageheap::Resolved, psvi_imageheap::Unresolved> {
        let Some((v, layout, bytes, range)) = self.0.get(&e.key) else {
            return Err(psvi_imageheap::Unresolved::Permanent(
                "not resident in this run".into(),
            ));
        };
        Ok(psvi_imageheap::Resolved {
            view: psvi_imageheap::ElementView::Raw(*v),
            layout: *layout,
            keep: None,
            texture: psvi_imageheap::mirror::TextureInfo {
                range: range.clone(),
                bytes: *bytes,
            },
        })
    }
}

/// Result of the deferred uploads.
#[derive(Default)]
struct Uploaded {
    images: usize,
    bytes: u64,
    chunks: usize,
    ns: u64,
    /// (address, why) of images whose bytes could not be read (left zero).
    failed: Vec<(u64, String)>,
    failed_images: std::collections::HashSet<usize>,
}

/// Staging chunk of the deferred uploads.
const UPLOAD_CHUNK: u64 = 256 << 20;

/// Uploads every deferred image (guest bytes detiled now, trace blobs) through a staging
/// buffer of at most [`UPLOAD_CHUNK`] bytes per submit (waited), leaving each image in its
/// read-only layout (the setup batch defines them initialised in that layout). Images whose
/// bytes are unavailable are zero-filled and reported.
fn upload_deferred(
    ctx: &Context,
    textures: &Textures,
    imgs: &[Arc<Image>],
    mem: &dyn GuestRead,
    trace: &Trace,
    plog: &safety::PresubmitLog,
) -> Result<Uploaded, Error> {
    use psvi_detile::Detiler;
    let t0 = Instant::now();
    let mut out = Uploaded::default();
    let e = |w: &str, x: String| Error::Stage(format!("deferred upload {w}: {x}"));
    // (image, staging offset, regions) of the open chunk.
    let mut pending: Vec<(usize, Vec<vk::BufferImageCopy>)> = Vec::new();
    let mut staging: Option<Buffer> = None;
    let mut fill = 0u64;
    let flush = |staging: &mut Option<Buffer>,
                 pending: &mut Vec<(usize, Vec<vk::BufferImageCopy>)>,
                 fill: &mut u64,
                 out: &mut Uploaded|
     -> Result<(), Error> {
        let Some(st) = staging.as_ref() else {
            return Ok(());
        };
        if pending.is_empty() {
            return Ok(());
        }
        let mut pool = psvi_vk::CommandPool::new(ctx, "deferred-upload")
            .map_err(|x| e("pool", x.to_string()))?;
        let mut r = pool
            .begin_primary()
            .map_err(|x| e("begin", x.to_string()))?;
        let range = |i: usize| {
            let t = &textures.images[i];
            vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(t.aspect)),
                base_mip_level: 0,
                level_count: t.levels,
                base_array_layer: 0,
                layer_count: t.layers,
            }
        };
        let to_dst: Vec<psvi_vk::ImageBarrier<'_>> = pending
            .iter()
            .map(|(i, _)| {
                psvi_vk::ImageBarrier::new(
                    &imgs[*i],
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    psvi_vk::MemoryDependency {
                        src_stage: vk::PipelineStageFlags2::NONE,
                        src_access: vk::AccessFlags2::NONE,
                        dst_stage: vk::PipelineStageFlags2::COPY,
                        dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    },
                )
                .range(range(*i))
            })
            .collect();
        r.barrier(&[], &[], &to_dst)
            .map_err(|x| e("barrier", x.to_string()))?;
        for (i, regions) in pending.iter() {
            r.copy_buffer_to_image(
                st,
                &imgs[*i],
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                regions,
            )
            .map_err(|x| e("copy", format!("image {i}: {x}")))?;
        }
        let to_read: Vec<psvi_vk::ImageBarrier<'_>> = pending
            .iter()
            .map(|(i, _)| {
                let depth = textures.images[*i].aspect != aspect::COLOR;
                psvi_vk::ImageBarrier::new(
                    &imgs[*i],
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    if depth {
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    },
                    psvi_vk::MemoryDependency {
                        src_stage: vk::PipelineStageFlags2::COPY,
                        src_access: vk::AccessFlags2::TRANSFER_WRITE,
                        dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                        dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                    },
                )
                .range(range(*i))
            })
            .collect();
        r.barrier(&[], &[], &to_read)
            .map_err(|x| e("barrier", x.to_string()))?;
        let list = r.finish().map_err(|x| e("finish", x.to_string()))?;
        plog.note(&format!(
            "deferred texture upload chunk {}: {} images, {} KiB",
            out.chunks,
            pending.len(),
            *fill / 1024
        ));
        let v = ctx
            .queue()
            .submit(psvi_vk::Batch::new().with(list))
            .map_err(|x| e("submit", x.to_string()))?;
        ctx.queue()
            .wait(v, Some(Duration::from_secs(60)))
            .map_err(|x| e("wait", x.to_string()))?;
        out.chunks += 1;
        pending.clear();
        *fill = 0;
        Ok(())
    };
    for (i, t) in textures.images.iter().enumerate() {
        let Some(d) = &t.deferred else { continue };
        // The image's bytes as (bytes, region) parts.
        let mut parts: Vec<(Vec<u8>, Region)> = Vec::new();
        match d {
            Deferred::Guest { key, floor } => {
                let r = (|| -> Result<Vec<u8>, String> {
                    let desc = psvi_cache::textures::surface_of(key).map_err(|x| x.to_string())?;
                    let layout = psvi_detile::surface_layout(&desc).map_err(|x| x.to_string())?;
                    let (guest, _) = psvi_cache::textures::read_resident(
                        &layout,
                        key.address,
                        *floor,
                        |a, o| mem.read(a, o),
                    )?;
                    let mut linear = vec![0u8; layout.linear().size as usize];
                    psvi_detile::CpuDetiler::default()
                        .detile(&layout, &guest, &mut linear)
                        .map_err(|x| x.to_string())?;
                    Ok(linear)
                })();
                let linear = match r {
                    Ok(l) => l,
                    Err(why) => {
                        // Not resident: transitioned only (the element reads null; a direct
                        // binding of the same image sees undefined contents).
                        out.failed.push((t.address, why));
                        out.failed_images.insert(i);
                        pending.push((i, Vec::new()));
                        continue;
                    }
                };
                // One part: regions index into the linear bytes.
                for g in &t.regions {
                    parts.push((Vec::new(), *g));
                }
                parts.insert(
                    0,
                    (
                        linear,
                        Region {
                            arena_offset: u64::MAX,
                            mip: 0,
                            layer: 0,
                            layers: 0,
                            extent: [0; 3],
                        },
                    ),
                );
            }
            Deferred::Trace(blobs) => {
                for (golden, data, g) in blobs {
                    let b = if *golden {
                        trace.golden_bytes(data)
                    } else {
                        trace.gpu_state_bytes(data)
                    };
                    match b {
                        Some(b) => parts.push((b.to_vec(), *g)),
                        None => {
                            out.failed.push((t.address, "trace blob missing".into()));
                            out.failed_images.insert(i);
                        }
                    }
                }
            }
        }
        let total: u64 = parts.iter().map(|(b, _)| b.len() as u64).sum();
        if total == 0 || out.failed_images.contains(&i) {
            pending.push((i, Vec::new()));
            continue;
        }
        let need = total.next_multiple_of(256);
        if fill + need > staging.as_ref().map_or(0, Buffer::size) {
            flush(&mut staging, &mut pending, &mut fill, &mut out)?;
            if staging.as_ref().is_none_or(|s| s.size() < need) {
                staging = Some(
                    Buffer::new(
                        ctx,
                        &BufferDesc {
                            name: "deferred-staging",
                            size: need.max(UPLOAD_CHUNK),
                            usage: vk::BufferUsageFlags::TRANSFER_SRC,
                            class: MemoryClass::Upload,
                        },
                    )
                    .map_err(|x| e("staging", x.to_string()))?,
                );
            }
        }
        let st = staging.as_mut().expect("staging");
        let mut regions = Vec::new();
        let mut base_of_linear = None;
        let mut off = fill;
        for (b, g) in &parts {
            if g.arena_offset == u64::MAX {
                // Guest image: the linear bytes; following regions index into it.
                st.write(off, b)
                    .map_err(|x| e("staging write", x.to_string()))?;
                base_of_linear = Some(off);
                off += b.len() as u64;
                continue;
            }
            let src = match base_of_linear {
                Some(base) => base + g.arena_offset,
                None => {
                    st.write(off, b)
                        .map_err(|x| e("staging write", x.to_string()))?;
                    let o = off;
                    off += (b.len() as u64).next_multiple_of(16);
                    o
                }
            };
            regions.push(vk::BufferImageCopy {
                buffer_offset: src,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(t.aspect)),
                    mip_level: g.mip,
                    base_array_layer: g.layer,
                    layer_count: g.layers.max(1),
                },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D {
                    width: g.extent[0],
                    height: g.extent[1],
                    depth: g.extent[2].max(1),
                },
            });
        }
        fill = off.next_multiple_of(256);
        out.images += 1;
        out.bytes += total;
        pending.push((i, regions));
    }
    flush(&mut staging, &mut pending, &mut fill, &mut out)?;
    out.ns = t0.elapsed().as_nanos() as u64;
    Ok(out)
}
