//! One golden pass through PSVI: drive (scan + resolve) -> modules -> descriptors -> pipelines
//! -> plan -> record -> submit -> readback -> compare.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use psvi_capture::Capture;
use psvi_ir::{DispatchKind, DrawKind, Op};
use psvi_plan::model::{Access, AccessKind, Attachment, DepthUse, ImageRange, Layout, OpKind, Range, TargetSet, Usage, access_flags, aspect, shader};
use psvi_plan::{Config as PlanConfig, Plan, PlanInput, Planner};
use psvi_record::device::{ScopeEnd, device_info, with_pipeline_device};
use psvi_record::input::{Copy, CopyRegion, DescKind, Dispatch, ImageUseLayout, DispatchArgs, Draw, DrawArgs, RecOp, RecordInput, Span};
use psvi_record::pipelines::{BoundPipeline, PipelineSource, Slot, bound_from_built};
use psvi_record::resources::{BufferEntry, ImageEntry, ResourceTable, SubView, ViewEntry};
use psvi_record::{FrameIn, RecordConfig, RecordStage};
use psvi_resolve::output::OpClass;
use psvi_resolve::programs::Programs;
use psvi_trace::Trace;
use psvi_trace::gold::{Aspect, Role};
use psvi_vk::{Buffer, BufferDesc, Context, ContextConfig, DevicePolicy, Image, ImageDesc, ImageView, MemoryClass, ViewDesc};

use crate::bind::{self, ARENA, Arena, GuestRead};
use crate::gold::{self, StartSource};
use crate::modules::Modules;
use crate::pipes::{self, Pipes};
use crate::report::{self, TargetResult};
use crate::tex::{TexSource, Textures};
use crate::{Error, safety, state};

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
}

/// What a run produced.
#[derive(Default)]
pub struct RunReport {
    pub lines: Vec<String>,
    pub assisted: Vec<String>,
    pub targets: Vec<TargetResult>,
    pub validation_errors: u64,
    pub executed_ops: usize,
    pub rejected_ops: u32,
    /// Draws whose register-decoded scissor differs from the oracle record (cross-check).
    pub scissor_mismatches: u32,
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

struct MapRead<'a, 'c>(&'a psvi_guestmap::GuestMap<'c>);
impl GuestRead for MapRead<'_, '_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        self.0.read(addr, out)
    }
}

/// Fixed pipeline table for the frame: slot k = `built[k]`.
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
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => aspect::DEPTH,
        vk::Format::S8_UINT => aspect::STENCIL,
        vk::Format::D16_UNORM_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => aspect::DEPTH | aspect::STENCIL,
        _ => aspect::COLOR,
    }
}

/// One device image standing for a guest target.
struct TargetImage {
    id: u32,
    _image: Arc<Image>,
    _view: ImageView,
    aspects: u8,
}

const TARGET_ID0: u32 = 100;
const STAGING_ID0: u32 = 1000;
const READBACK_ID0: u32 = 2000;
const TEX_IMG0: u32 = 3000;
const TEX_VIEW0: u32 = 0;

/// Runs one pass.
pub fn run(trace: &Trace, oracle: &psvi_oracle::OracleDump, cap: &Capture, programs: &Programs, cfg: &RunConfig) -> Result<RunReport, Error> {
    let mut rep = RunReport::default();
    let pass = gold::pass(trace, cfg.pass).ok_or_else(|| Error::Input(format!("no golden pass {}", cfg.pass)))?.clone();
    let targets = gold::targets(&pass);
    let first = cfg.from.unwrap_or(cfg.pass).min(cfg.pass);
    let chain: Vec<psvi_trace::gold::GoldenPass> = trace
        .gold()
        .passes()
        .iter()
        .filter(|p| p.kind == psvi_trace::gold::PassKind::Pass && p.frame == pass.frame && p.pass >= first && p.pass <= cfg.pass)
        .cloned()
        .collect();
    let chain_ops = chain.first().map_or(pass.ops(), |c| c.ops().start..pass.ops().end);
    rep.line(format!("pass {} (frame {}, frame pass {}): oracle ops {}..{} ({} ops), end {}", pass.pass, pass.frame, pass.frame_pass, pass.first_op, pass.last_op, pass.op_count(), pass.end.name()));
    if targets.is_empty() {
        return Err(Error::Input("pass has no readable targets".into()));
    }

    // ---- scan + resolve ----
    let t = Instant::now();
    if chain.len() > 1 {
        rep.line(format!("chain: executing passes {}..={} ({} passes, oracle ops {}..{})", first, cfg.pass, chain.len(), chain_ops.start, chain_ops.end));
    }
    let driven = crate::drive::drive(cap, &oracle.ops, chain_ops.clone(), programs, cfg.resolve_prefix)?;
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
    let mem = MapRead(&driven.map);

    // ---- start and expected images ----
    let mut starts = Vec::new();
    for t in &targets {
        starts.push(gold::start(trace, cfg.pass, t).1);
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
        let k = (t.guest_address, if t.role == Role::Color { t.format } else { t.view_format }, t.aspect);
        if seen.contains(&k) {
            chain_starts.push(None);
            continue;
        }
        seen.push(k);
        let (src, tex) = gold::start(trace, chain[*ci].pass, t);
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

    // ---- CPU-side per-op preparation (no device yet): modules, descriptors, state, checks ----
    let align = 256u64;
    let mut arena = Arena::new(align);
    let mut modules = Modules::default();
    let keys = pipes::store_keys(programs.store())?;
    struct Prep {
        ordinal: u64,
        req: psvi_compile::store::PipelineRequest,
        descs: Vec<psvi_record::input::Desc>,
        push: Vec<u32>,
        is_draw: bool,
        draw_args: Option<DrawArgs>,
        dispatch: Option<[u32; 3]>,
        state: Option<state::Decoded>,
        buffers: Vec<bind::BoundBuffer>,
        vertex: Vec<u64>,
        index: Option<psvi_record::input::IndexBuffer>,
        /// Arena offset of indirect arguments.
        indirect: Option<u64>,
        /// (view index, shader mask) of every image binding.
        views: Vec<(usize, u8)>,
        compute: bool,
        /// Index of the op's pass in the chain.
        chain: usize,
        /// Program hash (PS, else VS; CS), as the reference's GPU timing keys regions.
        program: u64,
        resolve_ns: u64,
        /// Mesh draw push data (dwords 0..5), the index address resolved at device time.
        mesh: Option<MeshPush>,
        /// Indirect-buffer mesh modules: arena offset of the 6-dword parameter block whose
        /// device address goes into push dwords 0..1 (instead of `mesh`).
        mesh_params: Option<u64>,
    }
    impl WrittenRanges for Prep {
        fn writes(&self, address: u64, len: u64) -> bool {
            self.buffers.iter().any(|b| b.written && address < b.guest + b.bytes && b.guest < address + len)
        }
    }
    let mut textures = Textures::default();
    let mut preps: Vec<Prep> = Vec::new();
    let chain_of = |ord: u64| chain.iter().position(|c| c.ops().contains(&ord)).unwrap_or(chain.len().saturating_sub(1));
    for po in &driven.ops {
        let orec = &oracle.ops[po.ordinal as usize];
        let ci = chain_of(po.ordinal);
        let Some(r) = &po.resolved else {
            rep.line(format!("  op {}: zero-work (resolve skipped it)", po.ordinal));
            continue;
        };
        if let Some(e) = &po.derive_error {
            return Err(Error::Stage(format!("op {}: derive failed: {e}", po.ordinal)));
        }
        if !po.stage_errors.is_empty() || !r.unresolved.is_empty() {
            return Err(Error::Stage(format!("op {}: unresolved {:?} {:?}", po.ordinal, po.stage_errors, r.unresolved)));
        }
        let compute = matches!(r.class, OpClass::Dispatch { .. });
        let mut descs = Vec::new();
        let mut push = vec![0u32; 32];
        let mut any_push = false;
        let mut buffers = Vec::new();
        let mut stage_ids = [0u64; 4];
        let mut rect = Vec::new();
        let mut views = Vec::new();
        let mut program = 0u64;
        for sb in &r.stages {
            let Some(mid) = sb.module_id else {
                return Err(Error::Stage(format!("op {} slot {}: no module in the store (needs a live translation)", po.ordinal, sb.slot)));
            };
            stage_ids[sb.slot as usize] = mid;
            let m = modules.get(programs.store(), mid)?.clone();
            if m.info.stage == psvi_pipeline::layout::Stage::Mesh.raw() && po.mesh.is_none() {
                return Err(Error::Stage(format!("op {} slot {}: mesh-shader module but no mesh launch info in the resolved stage", po.ordinal, sb.slot)));
            }
            if m.info.mesh_task != 0 {
                return Err(Error::Stage(format!("op {} slot {}: module needs the task shader (refused: no task shaders)", po.ordinal, sb.slot)));
            }
            if sb.slot == 3 {
                rect = m.rect.clone();
            }
            if sb.slot == 3 || program == 0 {
                program = m.info.shader_hash;
            }
            let mut sd = bind::stage_descs(sb, &m, &mut arena, &mem)?;
            for n in &sd.notes {
                rep.line(format!("  op {} {n}", po.ordinal));
            }
            let smask = if compute { shader::COMPUTE } else if sb.slot == 3 { shader::FRAGMENT } else { shader::PRE_RASTER };
            for ir in &sd.images {
                let v = textures.image(ir, trace, chain.get(ci).map_or(cfg.pass, |c| c.pass), &mut arena, &mem).map_err(|e| Error::Stage(format!("op {} slot {}: {e}", po.ordinal, sb.slot)))?;
                let depth = textures.images[textures.views[v].image].aspect != aspect::COLOR;
                sd.descs[ir.desc].kind = if ir.storage {
                    DescKind::StorageImage { view: TEX_VIEW0 + v as u32 }
                } else {
                    DescKind::SampledImage { view: TEX_VIEW0 + v as u32, layout: if depth { ImageUseLayout::DepthReadOnly } else { ImageUseLayout::ShaderReadOnly } }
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
                    return Err(Error::Input(format!("op {} slot {}: push data {}+{} > 32 dwords", po.ordinal, sb.slot, off, words.len())));
                }
                push[off..off + words.len()].copy_from_slice(words);
                any_push = true;
            }
            descs.extend(sd.descs);
            buffers.extend(sd.buffers);
        }
        // Fixed push dwords of graphics programs (renderDraw.cpp:1630-1655): mesh draw data at
        // 0..5 (filled below / at device time), user clip planes from dword 5, object id at 31.
        let mut object_id = false;
        if let (Op::Draw(_), Some(regs)) = (&po.op, po.regs.as_ref()) {
            object_id = r.stages.iter().any(|s| s.push_window.1 == PUSH_OBJECT_ID);
            if object_id {
                push[PUSH_OBJECT_ID as usize] = regs.uc(VGT_OBJECT_ID);
                any_push = true;
            }
            if po.user_clip_planes != 0 {
                let n = (32 - po.user_clip_planes.leading_zeros()) as usize * 4;
                for (i, w) in push[PUSH_CLIP_PLANES..PUSH_CLIP_PLANES + n].iter_mut().enumerate() {
                    *w = regs.cx(PA_CL_UCP_0_X + i as u32);
                }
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
        let storage_images: Vec<usize> = views.iter().filter(|(v, _)| textures.views[*v].storage).map(|(v, _)| textures.views[*v].image).collect();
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
        let mut indirect: Option<u64> = None;
        match &po.op {
            Op::Draw(d) => {
                is_draw = true;
                let Some(key) = keys.get(&orec.pipeline_key_hash).copied() else {
                    return Err(Error::Stage(format!("op {}: oracle key {:016x} not in the store", po.ordinal, orec.pipeline_key_hash)));
                };
                rep.assist("graphics pipeline key taken from the store by the oracle's key hash (draw-state decode S6 missing)");
                if key.stage_ids != stage_ids {
                    return Err(Error::Stage(format!("op {}: store key stage ids {:x?} != resolved module ids {:x?}", po.ordinal, key.stage_ids, stage_ids)));
                }
                let vs = r.stages.iter().find(|s| s.slot == 0).map_or(&[][..], |s| &s.vertex_resources[..]);
                let mut vertex_caps = Vec::new();
                if po.mesh.is_none() {
                    for (off, b) in bind::vertex_buffers(vs, &key.vertex_input, &mut arena, &mem)? {
                        vertex.push(off);
                        vertex_caps.push(b.bytes);
                        buffers.push(b);
                    }
                }
                let regs = po.regs.as_ref().ok_or_else(|| Error::Stage(format!("op {}: no register snapshot", po.ordinal)))?;
                let dt = depth_target(&all_targets, ci);
                let extent = all_targets.iter().filter(|(c, _)| *c == ci).map(|(_, t)| (t.layout.width, t.layout.height)).fold((u32::MAX, u32::MAX), |a, b| (a.0.min(b.0), a.1.min(b.1)));
                let dec = state::decode(regs, Some(orec), dt, extent, key.is_rect_list());
                if dec.scissor_mismatch {
                    rep.scissor_mismatches += 1;
                }
                for n in &dec.notes {
                    rep.line(format!("  op {} state: {n}", po.ordinal));
                }
                let instances = d.instances.max(1);
                if let Some(ml) = po.mesh {
                    let regs = po.regs.as_ref().expect("checked above");
                    let (count, index_addr, elem) = match d.kind {
                        DrawKind::IndexAuto { vertex_count } => (vertex_count, None, 0u32),
                        DrawKind::Index { index_address, index_count, .. } => (index_count, Some(index_address), index_elem(d.index_type)),
                        DrawKind::IndexOffset { index_offset, index_count, .. } => {
                            let e = index_elem(d.index_type);
                            (index_count, Some(d.index_base.wrapping_add(u64::from(index_offset) * u64::from(e))), e)
                        }
                        DrawKind::Indirect { base, data_offset, vertex_offset_reg: 0x280, instance_offset_reg: 0x280 } => {
                            let rec = mesh_indirect_record(&mut arena, &mem, &preps, po.ordinal, base.wrapping_add(u64::from(data_offset)), false, cfg.real_gpu)?;
                            let params = MeshParams::from_record(&ml, &rec, false, 0, 0);
                            let (groups, inst) = params.launch;
                            mesh_push = Some(MeshPush { count: params.vertices, vertex_offset: params.base, elem: 0, index: None });
                            push_mesh_params(&mut arena, &ml, &params, &mut mesh_push, &mut indirect_params);
                            mesh_launch = Some((groups, inst));
                            mesh_indirect_note(&mut rep, po.ordinal, &rec, groups, inst);
                            (u32::MAX, None, 0)
                        }
                        DrawKind::IndexIndirect { base, data_offset, vertex_offset_reg: 0x280, instance_offset_reg: 0x280, index_offset_reg: None } => {
                            let e = index_elem(d.index_type);
                            let rec = mesh_indirect_record(&mut arena, &mem, &preps, po.ordinal, base.wrapping_add(u64::from(data_offset)), true, cfg.real_gpu)?;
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
                                return Err(Error::Input(format!("op {}: mesh index buffer {a:#x}+{:#x} unreadable", po.ordinal, raw.len())));
                            }
                            let (off, _, _) = arena.put_guest(begin, &raw);
                            mesh_push = Some(MeshPush { count: params.vertices, vertex_offset: params.base, elem: e, index: Some(off + (a & 3)) });
                            push_mesh_params(&mut arena, &ml, &params, &mut mesh_push, &mut indirect_params);
                            mesh_launch = Some((groups, inst));
                            mesh_indirect_note(&mut rep, po.ordinal, &rec, groups, inst);
                            (u32::MAX, None, 0)
                        }
                        k => return Err(Error::Stage(format!("op {}: mesh draw kind {k:?} not wired yet", po.ordinal))),
                    };
                    if let Some((groups, inst)) = mesh_launch {
                        // Indirect: launch and push data set above.
                        draw_args = Some(DrawArgs::Mesh { x: groups, y: inst, z: 1 });
                        dispatch = None;
                        req = pipes::graphics_request(key, &rect);
                        st = Some(dec);
                        preps.push(Prep { ordinal: po.ordinal, req, descs, push, is_draw, draw_args, dispatch, state: st, buffers, vertex, index, views, compute, chain: ci, indirect, program, resolve_ns: po.resolve_ns, mesh: mesh_push, mesh_params: indirect_params });
                        continue;
                    }
                    if ml.fast_launch && index_addr.is_some() {
                        return Err(Error::Stage(format!("op {}: fast-launch mesh draw with indices (reference: not implemented)", po.ordinal)));
                    }
                    if count > crate::safety::MAX_VERTICES {
                        return Err(Error::Input(format!("op {}: {count} mesh input vertices over the cap", po.ordinal)));
                    }
                    let groups = ml.groups(count);
                    mesh_push = Some(MeshPush { count, vertex_offset: regs.uc(GE_INDX_OFFSET), elem, index: None });
                    if let Some(a) = index_addr {
                        // Mesh shaders read the guest indices in whole dwords by device address.
                        let begin = a & !3;
                        let end = (a + u64::from(count) * u64::from(elem) + 3) & !3;
                        let mut raw = vec![0u8; (end - begin) as usize];
                        if !mem.read(begin, &mut raw) {
                            return Err(Error::Input(format!("op {}: mesh index buffer {a:#x}+{:#x} unreadable", po.ordinal, raw.len())));
                        }
                        let (off, _, _) = arena.put_guest(begin, &raw);
                        mesh_push.as_mut().expect("set").index = Some(off + (a & 3));
                    }
                    draw_args = Some(DrawArgs::Mesh { x: groups, y: instances, z: 1 });
                    dispatch = None;
                    req = pipes::graphics_request(key, &rect);
                    st = Some(dec);
                    let _ = object_id;
                    preps.push(Prep { ordinal: po.ordinal, req, descs, push, is_draw, draw_args, dispatch, state: st, buffers, vertex, index, views, compute, chain: ci, indirect, program, resolve_ns: po.resolve_ns, mesh: mesh_push, mesh_params: indirect_params });
                    continue;
                }
                draw_args = Some(match d.kind {
                    DrawKind::IndexAuto { vertex_count } => {
                        DrawArgs::Direct { vertex_count, instance_count: instances, first_vertex: 0, first_instance: 0 }
                    }
                    DrawKind::Index { index_address, index_count, .. } => {
                        let (off, size) = indices(&mut arena, &mem, po.ordinal, index_address, index_count, d.index_type, &key.vertex_input, &vertex_caps)?;
                        index = Some(psvi_record::input::IndexBuffer { res: ARENA, offset: off, index_size: size });
                        DrawArgs::Indexed { index_count, instance_count: instances, first_index: 0, vertex_offset: 0, first_instance: 0 }
                    }
                    DrawKind::IndexOffset { index_offset, index_count, .. } => {
                        let elem = if d.index_type & 3 == 1 { 4 } else if d.index_type & 3 == 2 { 1 } else { 2 };
                        let addr = d.index_base.wrapping_add(u64::from(index_offset) * elem);
                        let (off, size) = indices(&mut arena, &mem, po.ordinal, addr, index_count, d.index_type, &key.vertex_input, &vertex_caps)?;
                        index = Some(psvi_record::input::IndexBuffer { res: ARENA, offset: off, index_size: size });
                        DrawArgs::Indexed { index_count, instance_count: instances, first_index: 0, vertex_offset: 0, first_instance: 0 }
                    }
                    DrawKind::Indirect { base, data_offset, vertex_offset_reg: 0x280, instance_offset_reg: 0x280 } => {
                        let a = base.wrapping_add(u64::from(data_offset));
                        let (off, g) = indirect_args(&mut arena, &mem, &preps, po.ordinal, a, 16, cfg.real_gpu)?;
                        indirect = Some(off);
                        let rec = DrawArgs::Direct { vertex_count: g[0], instance_count: g[1], first_vertex: g[2], first_instance: g[3] };
                        safety::check_draw(po.ordinal, &rec)?;
                        DrawArgs::Indirect { res: ARENA, offset: off, count: 1, stride: 16, indexed: false }
                    }
                    k => return Err(Error::Stage(format!("op {}: draw kind {k:?} not wired yet", po.ordinal))),
                });
                dispatch = None;
                req = pipes::graphics_request(key, &rect);
                st = Some(dec);
            }
            Op::Dispatch(d) => {
                is_draw = false;
                draw_args = None;
                st = None;
                dispatch = Some(match d.kind {
                    DispatchKind::Direct { x, y, z } => [x, y, z],
                    DispatchKind::Indirect { base, offset } => {
                        let a = base.wrapping_add(u64::from(offset));
                        let (off, g) = indirect_args(&mut arena, &mem, &preps, po.ordinal, a, 12, cfg.real_gpu)?;
                        indirect = Some(off);
                        [g[0], g[1], g[2]]
                    }
                    DispatchKind::IndirectAddress { address } => {
                        let (off, g) = indirect_args(&mut arena, &mem, &preps, po.ordinal, address, 12, cfg.real_gpu)?;
                        indirect = Some(off);
                        [g[0], g[1], g[2]]
                    }
                });
                req = pipes::compute_request(stage_ids[0]);
            }
            _ => continue,
        }
        for b in buffers.iter().filter(|b| b.written) {
            let alias: Vec<String> = targets
                .iter()
                .filter(|t| t.guest_address < b.guest + b.bytes && b.guest < t.guest_address + t.layout.total_bytes())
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
        preps.push(Prep { ordinal: po.ordinal, req, descs, push, is_draw, draw_args, dispatch, state: st, buffers, vertex, index, views, compute, chain: ci, indirect, program, resolve_ns: po.resolve_ns, mesh: mesh_push, mesh_params: indirect_params });
    }
    // GPU safety: CPU-side caps of every guest-derived count.
    for p in &preps {
        if let Some(a) = &p.draw_args
            && p.indirect.is_none()
        {
            safety::check_draw(p.ordinal, a)?;
        }
        if let Some(g) = &p.dispatch {
            safety::check_dispatch(p.ordinal, g)?;
        }
    }
    for n in &textures.notes {
        rep.line(format!("  texture note: {n}"));
    }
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
            }
        ));
    }
    rep.line(format!("prepared {} ops; upload arena {} KiB", preps.len(), arena.bytes.len() / 1024));

    // ---- device ----
    if cfg.real_gpu {
        let h = safety::kernel_hits();
        if !h.is_empty() {
            return Err(Error::Stage(format!("kernel log reports GPU trouble before the run, not starting: {h:?}")));
        }
    }
    let ctx = Context::new(&ContextConfig {
        app_name: "psvi-firstpix".into(),
        policy: if cfg.real_gpu { DevicePolicy::RealGpuIfAllowed } else { DevicePolicy::CpuOnly },
        validation: cfg.validation,
        print_validation: true,
        sync_validation: false,
    })
    .map_err(|e| Error::Stage(format!("vulkan: {e}")))?;
    rep.line(format!("device: {} ({}), validation {}, mesh shaders {}", ctx.caps().device_name, ctx.caps().driver_name, cfg.validation, ctx.mesh_shader().is_some()));
    if cfg.real_gpu && ctx.caps().is_cpu {
        return Err(Error::Stage("real GPU requested but a CPU device was selected (PSVI_ALLOW_REAL_GPU=1?)".into()));
    }
    let store_path = psvi_shader::files::store_file(&programs_dir()?).ok_or_else(|| Error::Input("no .shaders file".into()))?;
    let store2 = psvi_shader::Store::open(&store_path).map_err(|e| Error::Stage(format!("store: {e}")))?;
    let heap_cap = store2.info().map(|i| i.profile.image_heap_capacity).unwrap_or(psvi_pipeline::layout::IMAGE_HEAP_CAPACITY);
    let info = device_info(&ctx, heap_cap);

    let (res, end) = with_pipeline_device(&ctx, info, |pdev| -> Result<(), Error> {
        let mut pipes = Pipes::new(Arc::clone(pdev), store2)?;
        // Pipelines (slot per distinct request).
        let mut slots: Vec<psvi_compile::store::PipelineRequest> = Vec::new();
        let mut built = Vec::new();
        let mut bound = Vec::new();
        for p in &preps {
            if !slots.contains(&p.req) {
                let t = Instant::now();
                let b = pipes.get(p.req.clone())?;
                let bp = bound_from_built(&b);
                rep.line(format!("  pipeline for op {} ({}): built in {:.1} ms (set-0 push {}, heap {})", p.ordinal, if p.compute { "compute" } else { "graphics" }, t.elapsed().as_secs_f64() * 1e3, bp.set0_push, bp.uses_heap));
                bound.push(bp);
                built.push(b);
                slots.push(p.req.clone());
            }
        }

        let mut res = ResourceTable::new();
        let mut keep_bufs: Vec<Buffer> = Vec::new();
        let mut pi = PlanInput::default();
        let mut ri = RecordInput::default();
        let push_op = |pi: &mut PlanInput, ri: &mut RecordInput, k: OpKind, a: &[Access], r: RecOp| {
            pi.push(k, 0, None, a);
            ri.ops.push(r);
        };

        // Upload arena.
        let arena_size = (arena.bytes.len() as u64).max(256);
        let mut ab = Buffer::new(&ctx, &BufferDesc { name: "upload-arena", size: arena_size, usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, class: MemoryClass::Upload })
            .map_err(|e| Error::Stage(format!("arena: {e}")))?;
        let arena_address = ab.device_address().ok_or_else(|| Error::Stage("arena has no device address".into()))?;
        // Indirect mesh parameter blocks hold the index address: patch it now that it is known.
        for p in &preps {
            if let Some(po) = p.mesh_params {
                let a = p.mesh.and_then(|m| m.index).map_or(0, |o| arena_address + o);
                let at = po as usize + 12;
                arena.bytes[at..at + 8].copy_from_slice(&a.to_le_bytes());
            }
        }
        if !arena.bytes.is_empty() {
            ab.write(0, &arena.bytes).map_err(|e| Error::Stage(format!("arena write: {e}")))?;
        }
        res.set_buffer(ARENA, BufferEntry { raw: ab.raw(), size: arena_size, host_readable: true });
        keep_bufs.push(ab);

        // Targets: one image per (guest address, format); depth and stencil share one image.
        let mut timgs: Vec<(u64, u32, TargetImage)> = Vec::new();
        let mut tsets = vec![TargetSet::default(); chain.len().max(1)];
        for (ci, t) in &all_targets {
            let tset = &mut tsets[*ci];
            let key_addr = t.guest_address;
            let fmt_raw = if t.role == Role::Color { t.format } else { t.view_format };
            if !timgs.iter().any(|x| x.0 == key_addr && (x.1 == fmt_raw || t.role != Role::Color)) {
                let fmt = vk::Format::from_raw(fmt_raw as i32);
                let asp = format_aspects(fmt);
                let usage = vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | if asp == aspect::COLOR { vk::ImageUsageFlags::COLOR_ATTACHMENT } else { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT };
                let mut d = ImageDesc::new_2d("target", fmt, t.layout.width, t.layout.height, usage);
                if t.role == Role::Color && t.view_format != t.format {
                    d = d.flags(vk::ImageCreateFlags::MUTABLE_FORMAT);
                }
                let im = Arc::new(Image::new(&ctx, &d).map_err(|e| Error::Stage(format!("target image {fmt:?}: {e}")))?);
                let vd = ViewDesc {
                    format: Some(vk::Format::from_raw(if t.role == Role::Color { t.view_format } else { fmt_raw } as i32)),
                    range: Some(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(asp)), base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }),
                    ..Default::default()
                };
                let view = ImageView::new(&ctx, &im, &vd).map_err(|e| Error::Stage(format!("target view: {e}")))?;
                let id = TARGET_ID0 + timgs.len() as u32;
                res.set_image(id, ImageEntry {
                    raw: im.raw(),
                    format: fmt,
                    extent: vk::Extent3D { width: t.layout.width, height: t.layout.height, depth: 1 },
                    mips: 1,
                    layers: 1,
                    samples: vk::SampleCountFlags::TYPE_1,
                    aspects: asp,
                    views: vec![SubView { mip: 0, layer_base: 0, layer_count: 1, view: view.raw() }],
                });
                push_op(&mut pi, &mut ri, OpKind::Define { res: id, layout: Layout::Undefined, init: false }, &[], RecOp::None);
                timgs.push((key_addr, fmt_raw, TargetImage { id, _image: im, _view: view, aspects: asp }));
            }
            let ti = &timgs.iter().find(|x| x.0 == key_addr && (x.1 == fmt_raw || t.role != Role::Color)).expect("just added").2;
            let att = Attachment { res: ti.id, range: ImageRange { aspects: ti.aspects, mip_base: 0, mip_count: 1, layer_base: 0, layer_count: 1 }, resolve: None };
            match t.role {
                Role::Color => tset.color[t.slot as usize & 7] = Some(att),
                _ => tset.depth = Some(att),
            }
        }
        // Start contents.
        for (i, (_, t)) in all_targets.iter().enumerate() {
            let Some(start) = &chain_starts[i] else { continue };
            let fmt_raw = if t.role == Role::Color { t.format } else { t.view_format };
            let ti = &timgs.iter().find(|x| x.0 == t.guest_address && (x.1 == fmt_raw || t.role != Role::Color)).expect("target").2;
            let range = ImageRange { aspects: ti.aspects, mip_base: 0, mip_count: 1, layer_base: 0, layer_count: 1 };
            let data: Vec<u8> = match start {
                Some(s) => s.bytes.to_vec(),
                None => vec![0u8; t.layout.total_bytes() as usize],
            };
            let size = data.len() as u64;
            let mut st = Buffer::new(&ctx, &BufferDesc { name: "staging", size, usage: vk::BufferUsageFlags::TRANSFER_SRC, class: MemoryClass::Upload }).map_err(|e| Error::Stage(format!("staging: {e}")))?;
            st.write(0, &data).map_err(|e| Error::Stage(format!("staging write: {e}")))?;
            let sid = STAGING_ID0 + i as u32;
            res.set_buffer(sid, BufferEntry { raw: st.raw(), size, host_readable: true });
            keep_bufs.push(st);
            push_op(
                &mut pi,
                &mut ri,
                OpKind::Copy,
                &[
                    Access { res: sid, range: Range::Buffer { offset: 0, len: size }, kind: AccessKind::Read, usage: Usage::TransferSrc, shader: 0, flags: access_flags::CPU_ONLY },
                    Access { res: ti.id, range: Range::Image(range), kind: AccessKind::Write, usage: Usage::TransferDst, shader: 0, flags: 0 },
                ],
                RecOp::Copy(Copy { src: sid, dst: ti.id, region: CopyRegion::BufferToImage { buffer_offset: 0, row_length: 0, aspect: vk_aspect(t.aspect), mip: 0, layer: 0, layers: 1, offset: [0; 3], extent: [t.layout.width, t.layout.height, 1] } }),
            );
        }
        // Textures: images, uploads from the arena, views, samplers.
        let mut keep_tex: Vec<ImageView> = Vec::new();
        let mut keep_smp: Vec<psvi_vk::Sampler> = Vec::new();
        let storage_imgs: Vec<bool> = (0..textures.images.len()).map(|i| textures.views.iter().any(|v| v.image == i && v.storage)).collect();
        let mut tex_imgs: Vec<Arc<Image>> = Vec::new();
        for (i, t) in textures.images.iter().enumerate() {
            let usage = vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC
                | if storage_imgs[i] { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::empty() }
                // Depth read-only layouts need the attachment usage.
                | if t.aspect != aspect::COLOR { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { vk::ImageUsageFlags::empty() };
            let mut d = ImageDesc::new_2d("texture", t.format, t.extent[0], t.extent[1], usage).mips(t.levels).layers(t.layers).flags(vk::ImageCreateFlags::MUTABLE_FORMAT);
            if t.volume {
                d = d.kind(psvi_vk::ImageKind::D3).depth(t.extent[2]);
            } else if t.cube {
                d = d.flags(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::CUBE_COMPATIBLE);
            }
            let im = Arc::new(Image::new(&ctx, &d).map_err(|e| Error::Stage(format!("texture image {i} {:?}: {e}", t.format)))?);
            let id = TEX_IMG0 + i as u32;
            res.set_image(id, ImageEntry {
                raw: im.raw(),
                format: t.format,
                extent: vk::Extent3D { width: t.extent[0], height: t.extent[1], depth: t.extent[2] },
                mips: t.levels as u8,
                layers: t.layers as u16,
                samples: vk::SampleCountFlags::TYPE_1,
                aspects: t.aspect,
                views: Vec::new(),
            });
            push_op(&mut pi, &mut ri, OpKind::Define { res: id, layout: Layout::Undefined, init: false }, &[], RecOp::None);
            if t.source == TexSource::Null {
                let range = ImageRange { aspects: t.aspect, mip_base: 0, mip_count: 1, layer_base: 0, layer_count: 1 };
                let value = if t.aspect == aspect::COLOR { psvi_record::input::ClearValue::ColorU32([0; 4]) } else { psvi_record::input::ClearValue::DepthStencil { depth: 0.0, stencil: 0 } };
                push_op(
                    &mut pi,
                    &mut ri,
                    OpKind::Clear { value: 0 },
                    &[Access { res: id, range: Range::Image(range), kind: AccessKind::Write, usage: Usage::TransferDst, shader: 0, flags: 0 }],
                    RecOp::Clear(psvi_record::input::Clear { res: id, value, aspects: t.aspect, mip_base: 0, mip_count: 1, layer_base: 0, layer_count: 1, offset: 0, size: 0 }),
                );
            }
            for r in &t.regions {
                let range = ImageRange { aspects: t.aspect, mip_base: r.mip as u8, mip_count: 1, layer_base: r.layer as u16, layer_count: r.layers as u16 };
                push_op(
                    &mut pi,
                    &mut ri,
                    OpKind::Copy,
                    &[
                        Access { res: ARENA, range: Range::Buffer { offset: 0, len: arena_size }, kind: AccessKind::Read, usage: Usage::TransferSrc, shader: 0, flags: access_flags::CPU_ONLY },
                        Access { res: id, range: Range::Image(range), kind: AccessKind::Write, usage: Usage::TransferDst, shader: 0, flags: 0 },
                    ],
                    RecOp::Copy(Copy { src: ARENA, dst: id, region: CopyRegion::BufferToImage { buffer_offset: r.arena_offset, row_length: 0, aspect: t.aspect, mip: r.mip as u8, layer: r.layer as u16, layers: r.layers as u16, offset: [0; 3], extent: r.extent } }),
                );
            }
            tex_imgs.push(im);
        }
        for (vi, v) in textures.views.iter().enumerate() {
            let t = &textures.images[v.image];
            let vd = ViewDesc {
                view_type: Some(v.view_type),
                format: Some(v.format),
                components: v.swizzle,
                range: Some(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(t.aspect)), base_mip_level: v.base_level, level_count: v.level_count, base_array_layer: v.base_layer, layer_count: v.layer_count }),
            };
            let view = ImageView::new(&ctx, &tex_imgs[v.image], &vd).map_err(|e| Error::Stage(format!("texture view {vi}: {e}")))?;
            res.set_view(TEX_VIEW0 + vi as u32, ViewEntry { raw: view.raw(), image: TEX_IMG0 + v.image as u32 });
            keep_tex.push(view);
        }
        for (si, ci) in textures.samplers.iter().enumerate() {
            let d = sampler_desc(ci);
            let (d, _fb) = d.adapt(&ctx.caps().enabled, &ctx.caps().limits);
            let smp = psvi_vk::Sampler::new(&ctx, "sampler", &d).map_err(|e| Error::Stage(format!("sampler {si}: {e}")))?;
            res.set_sampler(si as u32, smp.raw());
            keep_smp.push(smp);
        }
        let target_base = pi.targets.len() as u32;
        pi.targets.extend_from_slice(&tsets);

        // The pass's ops.
        for p in &preps {
            let slot = slots.iter().position(|s| *s == p.req).expect("slot") as u32;
            let dstart = ri.descs.len() as u32;
            ri.descs.extend_from_slice(&p.descs);
            let descs = Span { start: dstart, len: p.descs.len() as u32 };
            let pstart = ri.push.len() as u32;
            let mut pw = p.push.clone();
            if let Some(po) = p.mesh_params {
                let pa = arena_address + po;
                pw[..5].copy_from_slice(&[pa as u32, (pa >> 32) as u32, 0, 0, 0]);
            } else if let Some(m) = &p.mesh {
                let a = m.index.map_or(0, |o| arena_address + o);
                pw[..5].copy_from_slice(&[m.count, m.vertex_offset, m.elem, a as u32, (a >> 32) as u32]);
            }
            ri.push.extend_from_slice(&pw);
            let push = Span { start: pstart, len: p.push.len() as u32 };
            let sh = if p.compute { shader::COMPUTE } else { shader::PRE_RASTER | shader::FRAGMENT };
            let mut acc: Vec<Access> = Vec::new();
            // Arena: one read access over the whole arena for host-written words, plus exact
            // read/write accesses for written guest buffers.
            acc.push(Access { res: ARENA, range: Range::Buffer { offset: 0, len: arena_size }, kind: AccessKind::Read, usage: Usage::Storage, shader: sh, flags: access_flags::CPU_ONLY });
            for b in p.buffers.iter().filter(|b| b.written) {
                acc.push(Access { res: ARENA, range: Range::Buffer { offset: b.arena_offset, len: b.bytes }, kind: AccessKind::ReadWrite, usage: Usage::Storage, shader: sh, flags: 0 });
            }
            if acc.len() > 1 {
                // A written range inside the arena: the arena is not CPU-only for this frame.
                acc[0].flags = 0;
            }
            if let Some(o) = p.indirect {
                acc.push(Access { res: ARENA, range: Range::Buffer { offset: o, len: 16 }, kind: AccessKind::Read, usage: Usage::Indirect, shader: 0, flags: 0 });
            }
            for &(v, smask) in &p.views {
                let tv = &textures.views[v];
                let t = &textures.images[tv.image];
                let range = ImageRange { aspects: t.aspect, mip_base: tv.base_level as u8, mip_count: tv.level_count as u8, layer_base: tv.base_layer as u16, layer_count: tv.layer_count as u16 };
                let general = p.views.iter().any(|(w, _)| textures.views[*w].storage && textures.views[*w].image == tv.image);
                let (kind, usage) = if tv.storage || general { (AccessKind::ReadWrite, Usage::Storage) } else { (AccessKind::Read, Usage::Sampled) };
                acc.push(Access { res: TEX_IMG0 + tv.image as u32, range: Range::Image(range), kind, usage, shader: smask, flags: 0 });
            }
            if p.is_draw {
                let dec = p.state.as_ref().expect("draw state");
                let vstart = ri.viewports.len() as u32;
                ri.viewports.push(dec.viewport);
                ri.scissors.push(dec.scissor);
                let mut s = dec.state;
                s.viewports = Span { start: vstart, len: 1 };
                let sidx = ri.states.len() as u32;
                ri.states.push(s);
                let vstart = ri.vertex_buffers.len() as u32;
                ri.vertex_buffers.extend(p.vertex.iter().map(|&offset| psvi_record::input::VertexBuffer { res: ARENA, offset }));
                let vertex = Span { start: vstart, len: p.vertex.len() as u32 };
                if !p.vertex.is_empty() {
                    acc.push(Access { res: ARENA, range: Range::Buffer { offset: 0, len: arena_size }, kind: AccessKind::Read, usage: Usage::Vertex, shader: 0, flags: acc[0].flags });
                }
                let target_idx = target_base + p.chain as u32;
                let depth = if tsets[p.chain].depth.is_some() { if s.depth_write { DepthUse::ReadWrite } else { DepthUse::ReadOnly } } else { DepthUse::None };
                push_op(
                    &mut pi,
                    &mut ri,
                    OpKind::Draw { target: target_idx, depth },
                    &acc,
                    RecOp::Draw(Draw { pipeline: slot, state: sidx, descs, push, push_offset: 0, vertex, index: p.index, args: p.draw_args.expect("args"), program: p.program }),
                );
            } else {
                let [x, y, z] = p.dispatch.expect("grid");
                push_op(
                    &mut pi,
                    &mut ri,
                    OpKind::Dispatch { indirect: p.indirect.is_some() },
                    &acc,
                    RecOp::Dispatch(Dispatch {
                        pipeline: slot,
                        descs,
                        push,
                        push_offset: 0,
                        args: match p.indirect {
                            Some(offset) => DispatchArgs::Indirect { res: ARENA, offset },
                            None => DispatchArgs::Direct { x, y, z },
                        },
                        program: p.program,
                    }),
                );
            }
        }
        ri.pipelines = (0..slots.len() as u64).collect();

        // Readbacks.
        let mut readbacks = Vec::new();
        for (i, t) in targets.iter().enumerate() {
            let fmt_raw = if t.role == Role::Color { t.format } else { t.view_format };
            let ti = &timgs.iter().find(|x| x.0 == t.guest_address && (x.1 == fmt_raw || t.role != Role::Color)).expect("target").2;
            let range = ImageRange { aspects: ti.aspects, mip_base: 0, mip_count: 1, layer_base: 0, layer_count: 1 };
            let size = t.layout.total_bytes();
            let rb = Buffer::new(&ctx, &BufferDesc { name: "readback", size, usage: vk::BufferUsageFlags::TRANSFER_DST, class: MemoryClass::Readback }).map_err(|e| Error::Stage(format!("readback: {e}")))?;
            let rid = READBACK_ID0 + i as u32;
            res.set_buffer(rid, BufferEntry { raw: rb.raw(), size, host_readable: false });
            push_op(
                &mut pi,
                &mut ri,
                OpKind::Copy,
                &[
                    Access { res: ti.id, range: Range::Image(range), kind: AccessKind::Read, usage: Usage::TransferSrc, shader: 0, flags: 0 },
                    Access { res: rid, range: Range::Buffer { offset: 0, len: size }, kind: AccessKind::Write, usage: Usage::TransferDst, shader: 0, flags: 0 },
                ],
                RecOp::Copy(Copy { src: ti.id, dst: rid, region: CopyRegion::ImageToBuffer { buffer_offset: 0, row_length: 0, aspect: vk_aspect(t.aspect), mip: 0, layer: 0, layers: 1, offset: [0; 3], extent: [t.layout.width, t.layout.height, 1] } }),
            );
            readbacks.push(rb);
        }
        ri.validate(pi.ops.len()).map_err(|e| Error::Stage(format!("record input: {e}")))?;

        let mut planner = Planner::new(PlanConfig::default());
        let mut plan = Plan::default();
        let t_plan = Instant::now();
        planner.plan(&pi, &mut plan).map_err(|e| Error::Stage(format!("plan: {e}")))?;
        let plan_ns = t_plan.elapsed().as_nanos() as u64;
        let mut stage = RecordStage::new(&ctx, RecordConfig { threads: 1, split_draws: 256, breadcrumbs: true, timing: false, submit: true }).map_err(|e| Error::Stage(format!("record stage: {e}")))?;
        let src = Fixed(bound);
        let fr = stage
            .run(&FrameIn { plan_input: &pi, plan: &plan, input: &ri, resources: &res, source: &src, host: None, labels: None }, None)
            .map_err(|e| Error::Stage(format!("record: {e}")))?;
        rep.rejected_ops = fr.ops.rejected_total();
        rep.executed_ops = (fr.ops.draws + fr.ops.dispatches) as usize;
        if let Some(&v) = fr.batch_values.last()
            && let Err(e) = ctx.queue().wait(v, Some(Duration::from_secs(20)))
        {
            return Err(Error::Stage(format!("GPU wait failed: {e}; breadcrumbs: {:?}", stage.breadcrumbs().map(|b| b.read()))));
        }
        safety::host_visibility(&ctx)?;
        rep.line(format!(
            "record: {} nodes, {} batches, {} draws, {} dispatches, rejected {} ({:?})",
            fr.nodes,
            fr.batch_values.len(),
            fr.ops.draws,
            fr.ops.dispatches,
            fr.ops.rejected_total(),
            fr.ops.rejected
        ));
        drop(stage);
        // ---- metrics ----
        let n_ops = preps.len().max(1) as f64;
        let resolve_us: Vec<String> = preps.iter().map(|p| format!("{}:{:.1}", p.ordinal, p.resolve_ns as f64 / 1e3)).collect();
        rep.line(format!(
            "CPU: resolve per op [op:us] {}; plan {:.1} us for {} plan ops ({:.2} us per pass op); record workers {:.1} us ({:.2} us per pass op), record+submit wall {:.1} us",
            resolve_us.join(" "),
            plan_ns as f64 / 1e3,
            pi.ops.len(),
            plan_ns as f64 / 1e3 / n_ops,
            fr.worker_ns as f64 / 1e3,
            fr.worker_ns as f64 / 1e3 / n_ops,
            fr.wall_ns as f64 / 1e3
        ));
        if cfg.repeat > 0 {
            let mut tstage = RecordStage::new(&ctx, RecordConfig { threads: 1, split_draws: 256, breadcrumbs: true, timing: true, submit: true }).map_err(|e| Error::Stage(format!("record stage: {e}")))?;
            let nodes = RecordStage::timing_nodes(&ri, &pi, &plan);
            let period = f64::from(ctx.caps().limits.timestamp_period_ns);
            let mut per_node: Vec<Vec<f64>> = vec![Vec::new(); nodes.len()];
            let mut freq = None;
            for run in 0..=cfg.repeat {
                let pool = tstage.timing_pool(&plan).map_err(|e| Error::Stage(format!("timing pool: {e}")))?;
                let r = tstage
                    .run(&FrameIn { plan_input: &pi, plan: &plan, input: &ri, resources: &res, source: &src, host: None, labels: None }, Some(&pool))
                    .map_err(|e| Error::Stage(format!("record (timing): {e}")))?;
                if run == cfg.repeat / 2 {
                    freq = safety::gpu_sclk();
                }
                if let Some(&v) = r.batch_values.last() {
                    ctx.queue().wait(v, Some(Duration::from_secs(20))).map_err(|e| Error::Stage(format!("GPU wait (timing): {e}")))?;
                }
                let ft = psvi_record::stage::FrameTiming { pool, nodes: nodes.clone() };
                let times = ft.read(period).map_err(|e| Error::Stage(format!("timestamps: {e}")))?;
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
                if v.is_empty() || !matches!(cat, psvi_gputime::Category::GuestDraw | psvi_gputime::Category::GuestDispatch) {
                    continue;
                }
                v.sort_by(f64::total_cmp);
                let med = v[v.len() / 2];
                rep.line(format!("  node {i} {cat:?} program {hash:016x}: median {:.1} us (min {:.1}, max {:.1})", med / 1e3, v[0] / 1e3, v[v.len() - 1] / 1e3));
            }
        }
        // Compare.
        for (i, t) in targets.iter().enumerate() {
            let got = readbacks[i].read(0, t.layout.total_bytes()).map_err(|e| Error::Stage(format!("readback read: {e}")))?;
            let want = gold::expected(trace, t).ok_or_else(|| Error::Input("golden image missing".into()))?;
            let start = starts[i].as_ref().map(|s| s.bytes);
            let r = report::compare_target(cfg, t, &got, &want, start)?;
            for l in &r.lines {
                rep.line(l.clone());
            }
            rep.targets.push(r);
        }
        drop(built);
        drop(pipes);
        drop(keep_bufs);
        drop(readbacks);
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
        let h = safety::kernel_hits();
        if !h.is_empty() {
            return Err(Error::Stage(format!("kernel log reports GPU trouble after the run (pass {} in flight): {h:?}", cfg.pass)));
        }
        rep.line("kernel log clean");
    }
    Ok(rep)
}

/// Push dword of the object id (`PushData::ObjectIdDword`).
const PUSH_OBJECT_ID: u32 = 31;
/// First push dword of the user clip planes (`PushData::UserClipPlaneDword`).
const PUSH_CLIP_PLANES: usize = 5;
/// User-config VGT_OBJECT_ID.
const VGT_OBJECT_ID: u32 = 0x248;
/// User-config GE_INDX_OFFSET.
const GE_INDX_OFFSET: u32 = 0x24A;
/// Context PA_CL_UCP_0_X.
const PA_CL_UCP_0_X: u32 = 0x16F;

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
    fn from_record(ml: &crate::drive::MeshLaunch, rec: &[u32; 5], indexed: bool, index_size: u32, index_limit: u32) -> Self {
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
        if groups > crate::safety::MAX_GROUPS || instances > crate::safety::MAX_GROUPS || u64::from(groups) * u64::from(instances) > crate::safety::MAX_TOTAL_GROUPS {
            groups = 0;
        }
        MeshParams { vertices, base: rec[base], first_instance: rec[base + 1], launch: (groups, if groups == 0 { 0 } else { instances }) }
    }
}

/// Reads an indirect mesh record (CPU-record path: the record must be CPU-checkable).
fn mesh_indirect_record<P: WrittenRanges>(arena: &mut Arena, mem: &dyn GuestRead, earlier: &[P], op: u64, address: u64, indexed: bool, real_gpu: bool) -> Result<[u32; 5], Error> {
    let len = if indexed { 20 } else { 16 };
    let mut raw = [0u8; 20];
    if !mem.read(address, &mut raw[..len]) {
        return Err(Error::Input(format!("op {op}: indirect mesh record at {address:#x} unreadable")));
    }
    if real_gpu && earlier.iter().any(|p| p.writes(address, len as u64)) {
        return Err(Error::Input(format!("op {op}: indirect mesh record at {address:#x} is written by an earlier op of this run (GPU guard path not wired): refused on the real GPU")));
    }
    let _ = arena;
    let w = |i: usize| u32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
    Ok([w(0), w(1), w(2), w(3), w(4)])
}

/// Indirect-buffer mesh modules read their draw parameters by device address (push dwords
/// 0..1): the 6-dword block [vertices, base, index size, index address lo/hi, first instance]
/// goes into the arena (the index address is patched at device time).
fn push_mesh_params(arena: &mut Arena, ml: &crate::drive::MeshLaunch, p: &MeshParams, push: &mut Option<MeshPush>, params: &mut Option<u64>) {
    if !ml.indirect_buffer {
        return;
    }
    let elem = push.map_or(0, |m| m.elem);
    let (off, _) = arena.put_words(&[p.vertices, p.base, elem, 0, 0, p.first_instance]);
    *params = Some(off);
}

fn mesh_indirect_note(rep: &mut RunReport, op: u64, rec: &[u32; 5], groups: u32, inst: u32) {
    rep.line(format!("  op {op}: indirect mesh record {rec:?} (CPU-checked) -> {groups}x{inst} mesh groups"));
}

fn index_elem(index_type: u32) -> u32 {
    match index_type & 3 {
        1 => 4,
        2 => 1,
        _ => 2,
    }
}

/// The depth/stencil attachment of chain pass `ci`.
fn depth_target(all: &[(usize, psvi_trace::gold::GoldenTarget)], ci: usize) -> state::DepthTarget {
    let mut d = state::DepthTarget::default();
    for (c, t) in all {
        if *c != ci {
            continue;
        }
        match t.aspect {
            Aspect::Depth => {
                d.has_depth = true;
                d.format = vk::Format::from_raw(t.view_format as i32);
            }
            Aspect::Stencil => d.has_stencil = true,
            _ => {}
        }
    }
    d
}

fn programs_dir() -> Result<PathBuf, Error> {
    std::env::var_os("PSVI_SHADER_STORE").map(PathBuf::from).ok_or_else(|| Error::Input("PSVI_SHADER_STORE not set".into()))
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
        return Err(Error::Input(format!("op {op}: {count} indices over the cap")));
    }
    let elem: usize = match index_type & 3 {
        1 => 4,
        2 => 1,
        _ => 2,
    };
    let mut raw = vec![0u8; count as usize * elem];
    if !mem.read(address, &mut raw) {
        return Err(Error::Input(format!("op {op}: index buffer {address:#x}+{:#x} unreadable", raw.len())));
    }
    let vals: Vec<u32> = match elem {
        4 => raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        2 => raw.chunks_exact(2).map(|c| u32::from(u16::from_le_bytes([c[0], c[1]]))).collect(),
        _ => raw.iter().map(|&b| u32::from(b)).collect(),
    };
    let restart = if elem == 4 { u32::MAX } else if elem == 2 { 0xffff } else { 0xff };
    let max = vals.iter().copied().filter(|&v| v != restart).max().unwrap_or(0);
    for b in 0..(vi.binding_count as usize).min(vertex_bytes.len()) {
        let vb = vi.bindings[b];
        if vb.instance || vb.stride == 0 {
            continue;
        }
        let need = (u64::from(max) + 1) * u64::from(vb.stride);
        if need > vertex_bytes[b] + 64 {
            return Err(Error::Input(format!(
                "op {op}: refused before submission: index {max} reads vertex binding {b} past its {} bytes (stride {})",
                vertex_bytes[b], vb.stride
            )));
        }
    }
    if elem == 1 {
        let w: Vec<u8> = vals.iter().flat_map(|&v| (v as u16).to_le_bytes()).collect();
        Ok((arena.put(&w).0, 2))
    } else {
        Ok((arena.put(&raw).0, elem as u8))
    }
}

/// Indirect arguments: copied from guest memory into the arena (sharing the bytes of a buffer an
/// earlier op of the run binds, so a producing dispatch in the run writes them on the GPU) and
/// validated on the CPU from the guest copy. Arguments that an earlier op of this run writes
/// cannot be validated before submission: refused on the real GPU.
fn indirect_args<P>(arena: &mut Arena, mem: &dyn GuestRead, earlier: &[P], op: u64, address: u64, len: usize, real_gpu: bool) -> Result<(u64, [u32; 4]), Error>
where
    P: WrittenRanges,
{
    let mut raw = vec![0u8; 16];
    if !mem.read(address, &mut raw[..len]) {
        return Err(Error::Input(format!("op {op}: indirect arguments at {address:#x} unreadable")));
    }
    let gpu_written = earlier.iter().any(|p| p.writes(address, len as u64));
    if gpu_written && real_gpu {
        return Err(Error::Input(format!("op {op}: indirect arguments at {address:#x} are written by an earlier op of this run: cannot be validated on the CPU, refused on the real GPU")));
    }
    let (off, _, _) = arena.put_guest(address, &raw[..len]);
    let w = |i: usize| u32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
    let g = [w(0), w(1), w(2), w(3)];
    if len == 12 {
        safety::check_dispatch(op, &[g[0], g[1], g[2]])?;
    }
    Ok((off, g))
}

/// Guest ranges an op writes.
trait WrittenRanges {
    fn writes(&self, address: u64, len: u64) -> bool;
}
