//! Plans real frames: drives `psvi-resolve`'s stage over a KytyPS5 capture (memory as of each
//! op's intake event, no oracle pacing), takes its contract output (`psvi_ir::resolved`: image
//! identity by `ImageKey`, render-target sets, draw state; [`push_legacy_op`] converts the
//! legacy output for ops without one), adds every non-draw scan op with
//! `ResolvedSegment::push_scan_op`, and runs the backend's plan adapter, `psvi-plan`'s planner
//! and its checker per frame (the flip packet ends a frame).
//!
//! A host/tool crate (layer 5): it links the translator. The conversion is a stop-gap adapter
//! that goes away when resolve emits `psvi_ir::resolved` itself.

#![forbid(unsafe_code)]

pub mod explain;

use psvi_backend::plan_adapter::{AdapterStats, PlanAdapter};
use psvi_ir::plan::input::PlanInput;
use psvi_ir::plan::output::{Plan, PlanStats};
use psvi_ir::resolved::{
    AccessUsage, ColorAttachment, DepthAttachment, GuestAccess, GuestRange, ImageKey, ImageWindow,
    IndirectArgs, ModuleRef, PageTableUse, RenderTargets, ResolvedKind, ResolvedSegment,
    ShaderWork, StageBinding,
};
use psvi_ir::{Op, OpId, SafeReason, SegmentOutput, Span32};
use psvi_resolve::output as old;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("resolve: {0}")]
    Resolve(#[from] psvi_resolve::Error),
    #[error("shader: {0}")]
    Shader(#[from] psvi_shader::Error),
    #[error("guest map: {0}")]
    GuestMap(#[from] psvi_guestmap::Error),
    #[error("capture: {0}")]
    Capture(String),
    #[error("plan: {0}")]
    Plan(String),
}

/// Plan aspect bits (`psvi_ir::plan::input::aspect`).
const COLOR: u8 = 1;
const DEPTH: u8 = 2;

fn key(address: u64) -> ImageKey {
    // The legacy output carries no image format / extent: images are identified by address
    // (so a view and its render target are one resource, whatever their mip windows).
    ImageKey {
        address,
        ..Default::default()
    }
}

fn window(m: [u16; 4], aspects: u8) -> ImageWindow {
    ImageWindow {
        mip_base: m[0].min(15) as u8,
        mip_count: m[1].clamp(1, 16) as u8,
        layer_base: m[2],
        layer_count: m[3].max(1),
        aspects,
    }
}

fn stage_mask(slot: u8, compute: bool) -> u8 {
    if compute {
        4
    } else if slot == 3 {
        2
    } else {
        1
    }
}

/// Appends a legacy resolved draw/dispatch as a contract op (scan op `scan_op`, identity `id`).
pub fn push_legacy_op(seg: &mut ResolvedSegment, id: OpId, scan_op: &Op, op: &old::ResolvedOp) {
    let compute = matches!(op.class, old::OpClass::Dispatch { .. });
    let acc0 = seg.accesses.len();
    let mut rt = RenderTargets::default();
    let mut next_slot = 0u8;
    for a in &op.accesses {
        let mut g = GuestAccess {
            range: GuestRange {
                address: a.range.address,
                bytes: a.range.bytes,
            },
            read: a.read,
            write: a.write,
            usage: AccessUsage::UniformBuffer,
            stages: stage_mask(a.slot, compute),
            host_only: a.host_only && keep_host_only(),
            image: None,
        };
        match a.usage {
            old::Usage::Buffer => {
                g.usage = if a.write {
                    AccessUsage::StorageBuffer
                } else {
                    AccessUsage::UniformBuffer
                }
            }
            old::Usage::Image => {
                g.usage = if a.write {
                    AccessUsage::StorageImage
                } else {
                    AccessUsage::Sampled
                };
                g.image = a.image.map(|m| (key(a.range.address), window(m, COLOR)));
            }
            old::Usage::Vertex => g.usage = AccessUsage::Vertex,
            old::Usage::Index => g.usage = AccessUsage::Index,
            old::Usage::IndirectArgs => {
                g.usage = AccessUsage::IndirectArgs;
                g.stages = 0;
            }
            old::Usage::ColorTarget => {
                if next_slot < 8 {
                    rt.color[usize::from(next_slot)] = Some(ColorAttachment {
                        slot: next_slot,
                        image: key(a.range.address),
                        window: window(a.image.unwrap_or([0, 1, 0, 1]), COLOR),
                        view_format: 0,
                        resolve: None,
                    });
                    next_slot += 1;
                }
                continue;
            }
            old::Usage::DepthTarget => {
                rt.depth = Some(DepthAttachment {
                    image: key(a.range.address),
                    window: window(a.image.unwrap_or([0, 1, 0, 1]), DEPTH),
                    stencil_address: 0,
                    view_format: 0,
                    has_depth: true,
                    has_stencil: false,
                    depth_read_only: !a.write,
                    stencil_read_only: true,
                });
                continue;
            }
        }
        seg.accesses.push(g);
    }
    let st0 = seg.stages.len();
    for s in &op.stages {
        let wildcard = |usage, read, write| GuestAccess {
            range: GuestRange::default(),
            read,
            write,
            usage,
            stages: stage_mask(s.slot, compute),
            host_only: false,
            image: None,
        };
        if !s.heap.is_empty() {
            seg.accesses
                .push(wildcard(AccessUsage::ImageHeap, true, false));
        }
        let pt = match s.page_table {
            old::PageTableUse::None => PageTableUse::None,
            old::PageTableUse::ReadOnly => {
                seg.accesses
                    .push(wildcard(AccessUsage::PageTable, true, false));
                PageTableUse::ReadOnly
            }
            old::PageTableUse::ReadWrite => {
                seg.accesses
                    .push(wildcard(AccessUsage::PageTable, true, true));
                PageTableUse::ReadWrite
            }
            old::PageTableUse::Unknown => {
                seg.accesses
                    .push(wildcard(AccessUsage::PageTable, true, true));
                PageTableUse::Unknown
            }
        };
        seg.stages.push(StageBinding {
            slot: s.slot,
            stage: s.stage,
            code_addr: s.code_addr,
            module: ModuleRef {
                module_id: s.module_id,
                program_key_hash: s.program_key_hash,
                specialization: Span32::EMPTY,
                specialization_hash: 0,
            },
            user_data: Span32::EMPTY,
            push_window: s.push_window,
            buffers: Span32::EMPTY,
            images: Span32::EMPTY,
            samplers: Span32::EMPTY,
            flat_srt: Span32::EMPTY,
            heap: Span32::EMPTY,
            vertex_resources: Span32::EMPTY,
            page_table: pt,
            call_link: s.call_link,
        });
    }
    let up0 = seg.uploads.len();
    seg.uploads.extend(op.uploads.iter().map(|u| GuestRange {
        address: u.address,
        bytes: u.bytes,
    }));
    let indirect = match scan_op {
        Op::Draw(d) => match d.kind {
            psvi_ir::DrawKind::Indirect {
                base, data_offset, ..
            }
            | psvi_ir::DrawKind::IndexIndirect {
                base, data_offset, ..
            } => Some(IndirectArgs {
                address: base.wrapping_add(u64::from(data_offset)),
                bytes: 20,
            }),
            _ => None,
        },
        Op::Dispatch(d) => match d.kind {
            psvi_ir::DispatchKind::Indirect { base, offset } => Some(IndirectArgs {
                address: base.wrapping_add(u64::from(offset)),
                bytes: 12,
            }),
            psvi_ir::DispatchKind::IndirectAddress { address } => {
                Some(IndirectArgs { address, bytes: 12 })
            }
            _ => None,
        },
        _ => None,
    };
    let snapshot = match scan_op {
        Op::Draw(d) => d.snapshot,
        Op::Dispatch(d) => d.snapshot,
        _ => Default::default(),
    };
    let w = ShaderWork {
        snapshot,
        stages: Span32::since(&seg.stages, st0),
        accesses: Span32::since(&seg.accesses, acc0),
        uploads: Span32::since(&seg.uploads, up0),
        indirect,
        targets: (!compute).then_some(rt),
        state: None,
        gpu_dependent: false,
    };
    let reasons: Vec<SafeReason> = op
        .unresolved
        .iter()
        .map(|u| match u {
            old::Unresolved::Derive(_) => SafeReason::DeriveFailed,
            old::Unresolved::NoProgram { .. } => SafeReason::NoProgram,
            old::Unresolved::WalkFailed { .. } => SafeReason::WalkFailed,
        })
        .collect();
    let kind = if compute {
        ResolvedKind::Dispatch(w)
    } else {
        ResolvedKind::Draw(w)
    };
    seg.push_op(id, op.packet, kind, &reasons);
}

/// One planned frame.
#[derive(Clone, Debug)]
pub struct FrameResult {
    pub frame: u32,
    pub plan_ops: usize,
    pub stats: PlanStats,
    /// `Ok(())` or the checker's violation count.
    pub check: Result<(), usize>,
    /// The first checker violations (kind, op, resource, detail), with the op's metadata.
    pub violations: Vec<String>,
    pub resolve_reasons: Vec<(&'static str, u64)>,
    /// Cause tables (with `ProbeOptions::explain`).
    pub explain: Option<explain::FrameExplain>,
    /// Planner wall time for the frame (ns).
    pub plan_ns: u64,
}

/// Probe results.
#[derive(Clone, Debug, Default)]
pub struct ProbeReport {
    pub segments: usize,
    pub scan_ops: usize,
    pub resolved_shader_ops: usize,
    pub zero_work: usize,
    pub frames: Vec<FrameResult>,
    pub adapter: AdapterStats,
}

/// Options.
#[derive(Clone, Debug, Default)]
pub struct ProbeOptions {
    /// Frames to plan (flip-delimited; `None` = all).
    pub max_frames: Option<u32>,
    pub check: bool,
    /// Record the planner's diagnostics and classify every boundary and barrier.
    pub explain: bool,
    /// Order every hazard between known accesses (`KnownOrdering::Always`) instead of
    /// trusting the title's barrier epochs (the production setting).
    pub known_always: bool,
}

/// Scans `cap`, resolves every op with the current resolve stage and plans each frame.
pub fn probe(
    cap: &psvi_capture::Capture,
    store: &Path,
    opts: &ProbeOptions,
) -> Result<ProbeReport, Error> {
    let mut rep = ProbeReport::default();
    let events =
        psvi_scan::capture::intake_events(cap).map_err(|e| Error::Capture(e.to_string()))?;
    let mut segs: Vec<SegmentOutput> = Vec::new();
    let ro = psvi_scan::capture::RunOptions {
        scan: psvi_scan::ScanConfig::production(),
        ..Default::default()
    };
    psvi_scan::capture::run_capture(cap, &ro, |_, out| segs.push(out.clone()))
        .map_err(|e| Error::Capture(e.to_string()))?;
    rep.segments = segs.len();
    let programs = psvi_resolve::programs::Programs::open(store)?;
    let host = psvi_resolve::derive::HostConfig {
        cpu_reads_thread_dimension_args: true,
        ..programs.capture_host()
    };
    let mut stage = psvi_resolve::stage::ResolveStage::new(&programs, host)?;
    // Memory identity (canonical addresses for aliased memory); `PSVI_NO_ALIASES=1`: off.
    if std::env::var_os("PSVI_NO_ALIASES").is_none() {
        stage.set_aliases(Some(std::sync::Arc::new(psvi_guestmap::alias_map(cap))));
    }
    let registry = psvi_resolve::run::Registry::from_capture(cap);
    for m in registry.maps.values() {
        stage.register_shader(*m);
    }
    let call_of = |s: &SegmentOutput| {
        events
            .get(s.segment.event_seq as usize)
            .map_or(0, |e| e.origin)
    };
    let first = segs.first().map_or(0, call_of);
    let mut map = psvi_guestmap::GuestMap::new(cap, first)?;
    let _ = psvi_shader::install_walker_fault_handler();
    let mut adapter = PlanAdapter::new();
    let known = if opts.known_always {
        psvi_plan::KnownOrdering::Always
    } else {
        psvi_plan::KnownOrdering::TitleSyncPoints
    };
    let mut planner = psvi_plan::Planner::new(psvi_plan::Config {
        known,
        ..Default::default()
    });
    planner.set_explain(opts.explain);
    let mut checker =
        psvi_plan::Checker::with_known(psvi_plan::WildcardOrdering::TitleSyncPoints, known);
    let mut input = PlanInput::default();
    let mut plan = Plan::default();
    let mut rseg = ResolvedSegment::default();
    let mut cur: Option<u32> = None;
    let mut reasons = psvi_ir::ReasonCounts::default();
    let mut finish = |frame: u32,
                      input: &mut PlanInput,
                      reasons: &mut psvi_ir::ReasonCounts,
                      rep: &mut ProbeReport|
     -> Result<(), Error> {
        let t0 = std::time::Instant::now();
        planner
            .plan(input, &mut plan)
            .map_err(|e| Error::Plan(e.to_string()))?;
        let plan_ns = t0.elapsed().as_nanos() as u64;
        let explain = planner
            .take_explain()
            .map(|e| explain::classify(input, &plan, &e));
        let mut violations = Vec::new();
        let check = if opts.check {
            checker.check(input, &plan).map(|_| ()).map_err(|v| {
                for x in v.iter().take(8) {
                    let m = input.meta(x.op as usize);
                    let k = input.ops.get(x.op as usize).map(|o| o.kind);
                    violations.push(format!(
                        "{:?} node {} op {} {:?} res {} id {:?} packet {:#x}: {}",
                        x.kind,
                        x.node,
                        x.op,
                        k,
                        x.res,
                        m.map(|m| m.id),
                        m.map_or(0, |m| m.packet),
                        x.detail
                    ));
                }
                v.len()
            })
        } else {
            Ok(())
        };
        rep.frames.push(FrameResult {
            frame,
            plan_ops: input.ops.len(),
            stats: plan.stats.clone(),
            check,
            violations,
            resolve_reasons: reasons.entries(),
            explain,
            plan_ns,
        });
        *input = PlanInput::default();
        *reasons = psvi_ir::ReasonCounts::default();
        Ok(())
    };
    let mut index = 0u32;
    'segments: for s in &segs {
        let call = call_of(s);
        if call > map.ordinal() {
            let pages = map.advance(call)?;
            stage.cpu_wrote(&pages);
        }
        stage.add_segment(s);
        rseg.begin(s);
        for (i, (op, id)) in s.ops.iter().zip(s.op_ids()).enumerate() {
            rep.scan_ops += 1;
            if cur.is_some_and(|f| f != id.frame) {
                adapter.append(&rseg, &mut input);
                rseg.begin(s);
                let f = cur.unwrap_or(0);
                adapter.mark_host_only(&mut input);
                finish(f, &mut input, &mut reasons, &mut rep)?;
                if opts
                    .max_frames
                    .is_some_and(|m| rep.frames.len() as u32 >= m)
                {
                    break 'segments;
                }
            }
            cur = Some(id.frame);
            if rseg.push_scan_op_id(s, i, id) {
                continue;
            }
            let (snapshot, r) = match op {
                Op::Draw(d) => (d.snapshot, d.user_data),
                Op::Dispatch(d) => (d.snapshot, d.user_data),
                _ => continue,
            };
            let us = r.start as usize;
            let ud = s.user_data.get(us..us + r.total() as usize).unwrap_or(&[]);
            let inp = psvi_resolve::stage::OpInput {
                index,
                queue: s.segment.queue,
                op,
                snapshot,
                user_data: ud,
                counts: r.counts,
            };
            index += 1;
            let reader = psvi_resolve::resolve::MapReader(&map);
            let load = |a| map.guard_load(a);
            let out = psvi_shader::WalkerGuard::scoped(map.guard_counts(), &load, || {
                stage.resolve_op(&reader, &inp)
            })?;
            match (&out.op, &out.segment) {
                (Some(_), Some(seg)) if !seg.ops.is_empty() => {
                    rep.resolved_shader_ops += 1;
                    // The contract op (image identity, render targets, draw state) with the
                    // scan's op identity.
                    let mut o = seg.ops[0];
                    o.id = id;
                    psvi_resolve::merge::append_op(&mut rseg, seg, &o);
                    if let Some(last) = rseg.ops.last() {
                        for r in rseg.op_reasons(last) {
                            reasons.add(*r, 1);
                        }
                    }
                }
                (Some(o), _) => {
                    rep.resolved_shader_ops += 1;
                    push_legacy_op(&mut rseg, id, op, o);
                }
                (None, _) => rep.zero_work += 1,
            }
        }
        adapter.append(&rseg, &mut input);
        rseg.begin(s);
    }
    if opts
        .max_frames
        .is_none_or(|m| (rep.frames.len() as u32) < m)
        && let Some(f) = cur
        && !input.ops.is_empty()
    {
        adapter.mark_host_only(&mut input);
        finish(f, &mut input, &mut reasons, &mut rep)?;
    }
    rep.adapter = adapter.stats.clone();
    Ok(rep)
}

/// Resolve's `host_only` decisions are dropped by default: the contract gives that decision to
/// the plan side's GPU-written set (REVIEW-1 S12), and on the reference capture resolve marks
/// images that earlier dispatches of the same frame wrote (the checker then finds unordered
/// reads). `PSVI_PROBE_KEEP_HOST_ONLY=1` keeps them to reproduce that.
fn keep_host_only() -> bool {
    std::env::var_os("PSVI_PROBE_KEEP_HOST_ONLY").is_some()
}
