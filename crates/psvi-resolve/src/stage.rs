//! The RESOLVE stage proper: per draw/dispatch from the scan's records to [`ResolvedOp`]s.
//!
//! [`ResolveStage`] keeps the state that outlives one op: state snapshots and shader
//! registrations seen so far, the image-heap model, heap rows, GPU-written ranges, live call
//! programs and the walk scratch. Its interface mirrors `psvi-backend`'s `Stage` (plain-data
//! input -> plain-data output, state between batches): [`ResolveStage::run`] takes a scan
//! segment, [`ResolveStage::resolve_op`] one op (the parity harness drives that with paced
//! memory). Guest memory must be readable at guest addresses in this process (the x86 walker
//! dereferences them; see `psvi-guestmap` / the host's mapping).

use crate::derive::{
    self, DeriveError, GuestBytes, HostConfig, OpKind, ShaderLookup, ShaderMapping, StageDesc,
};
use crate::dirty::GpuDirty;
use crate::heap::{HeapRows, HeapState, HeapWalk, TableReader};
use crate::output::*;
use crate::programs::Programs;
use crate::regs::SnapshotStore;
use crate::resolve::{ResolvedStage, StageRequest, resolve_stage};
use psvi_ir::{DispatchKind, DrawKind, Op, SegmentOutput, SnapshotId, UdStage, UserDataRef};
use psvi_shader::{Descriptor, GuestReader, Plan, ProgramKey, WalkScratch};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Guest memory as the stage reads it (all three views of the same bytes).
pub trait StageMemory: GuestReader + GuestBytes + TableReader + Sync {}
impl<T: GuestReader + GuestBytes + TableReader + Sync> StageMemory for T {}

/// One draw/dispatch as the scan emitted it.
#[derive(Clone, Copy, Debug)]
pub struct OpInput<'a> {
    pub index: u32,
    pub queue: u32,
    pub op: &'a Op,
    pub snapshot: SnapshotId,
    /// The op's user-data words (all stages, `UdStage::ALL` order) and counts.
    pub user_data: &'a [u32],
    pub counts: [u8; 4],
}

impl OpInput<'_> {
    fn user(&self, s: UdStage) -> &[u32] {
        let r = UserDataRef {
            start: 0,
            counts: self.counts,
        }
        .range(s);
        self.user_data.get(r).unwrap_or(&[])
    }
}

/// A recorded image-heap answer.
pub type HeapAnswer = (u32, Arc<[Descriptor]>);

/// Per-stage detail for verification and timing.
pub struct StageResult {
    pub desc: StageDesc,
    pub key: ProgramKey,
    pub key_hash: u64,
    /// `None`: no program (neither stored nor a call program).
    pub walk: Option<Result<ResolvedStage, String>>,
    pub plan: Option<Arc<Plan>>,
    pub heap: Vec<HeapAnswer>,
    pub live_call: bool,
}

/// What [`ResolveStage::resolve_op`] produced.
pub struct OpOutcome {
    /// `None`: zero-work op (the old renderer returns before the program lookup).
    pub op: Option<ResolvedOp>,
    pub stages: Vec<StageResult>,
    pub derive_error: Option<DeriveError>,
    /// Nanoseconds spent in walks that acquired an image heap.
    pub heap_ns: u64,
}

/// Counters of a stage instance.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageCounters {
    pub ops: u64,
    pub zero_work: u64,
    pub stages: u64,
    pub no_program: u64,
    pub walk_failed: u64,
    pub live_links: u64,
}

pub struct ResolveStage<'p> {
    programs: &'p Programs,
    pub host: HostConfig,
    snapshots: SnapshotStore,
    shaders: HashMap<u64, ShaderMapping>,
    hashes: RefCell<HashMap<u64, Option<u64>>>,
    pub heap: Mutex<HeapState>,
    rows: HeapRows,
    pub dirty: GpuDirty,
    calls: HashMap<u64, Option<psvi_shader::CallProgram>>,
    scratch: WalkScratch,
    /// Produce the oracle-format bytes per stage (verification only).
    pub verify: bool,
    /// Guest memory is mapped, resident and unprotected: the materializer dereferences table
    /// addresses directly instead of calling the reader.
    pub direct_reads: bool,
    pub counters: StageCounters,
}

struct Lookup<'a> {
    maps: &'a HashMap<u64, ShaderMapping>,
    hashes: &'a RefCell<HashMap<u64, Option<u64>>>,
    mem: &'a dyn GuestBytes,
}

impl ShaderLookup for Lookup<'_> {
    fn mapping(&self, address: u64) -> Option<ShaderMapping> {
        self.maps.get(&address).copied()
    }
    fn code_hash(&self, address: u64) -> Option<u64> {
        if let Some(h) = self.hashes.borrow().get(&address) {
            return *h;
        }
        let h = self
            .maps
            .get(&address)
            .and_then(|m| derive::compute_code_hash(m, self.mem));
        self.hashes.borrow_mut().insert(address, h);
        h
    }
}

const SH_NOP: u16 = 0x280;
const SH_USER_DATA_GS_0: u16 = 0x8C;

/// `IndirectDrawOffsets`: the GS user-data slots an indirect draw patches, or `None` when the
/// draw needs the CPU path (index offset patched, or a slot out of range).
pub fn indirect_offsets(vertex: u16, instance: u16, index: Option<u16>) -> Option<(u8, u8)> {
    if index.is_some_and(|i| i != SH_NOP) {
        return None;
    }
    let mut out = (0xffu8, 0xffu8);
    for (loc, slot) in [(vertex, &mut out.0), (instance, &mut out.1)] {
        if loc == SH_NOP {
            continue;
        }
        let i = loc.wrapping_sub(SH_USER_DATA_GS_0);
        if i >= 32 {
            return None;
        }
        *slot = i as u8;
    }
    Some(out)
}

impl<'p> ResolveStage<'p> {
    pub fn new(programs: &'p Programs, host: HostConfig) -> crate::Result<Self> {
        Ok(Self {
            programs,
            host,
            snapshots: SnapshotStore::default(),
            shaders: HashMap::new(),
            hashes: RefCell::new(HashMap::new()),
            heap: Mutex::new(HeapState::new()),
            rows: HeapRows::default(),
            dirty: GpuDirty::default(),
            calls: HashMap::new(),
            scratch: WalkScratch::new()?,
            verify: false,
            direct_reads: false,
            counters: StageCounters::default(),
        })
    }

    pub fn name(&self) -> &'static str {
        "resolve"
    }

    /// A shader registration (intake event / capture record).
    pub fn register_shader(&mut self, m: ShaderMapping) {
        self.shaders.insert(m.address, m);
        self.hashes.borrow_mut().remove(&m.address);
    }

    pub fn shader_count(&self) -> usize {
        self.shaders.len()
    }

    /// Takes the state versions and snapshots of a scan segment (before its ops are resolved).
    pub fn add_segment(&mut self, out: &SegmentOutput) {
        self.snapshots.add_segment(out);
    }

    /// A suspend point the GPU thread processed (frame boundary).
    pub fn suspend_point(&mut self) {
        self.heap.lock().unwrap().suspend_point();
    }

    /// Guest pages (4 KiB addresses) the CPU wrote since the last call.
    pub fn cpu_wrote(&mut self, pages: &[u64]) {
        self.heap.lock().unwrap().note_written(pages);
        self.dirty.cpu_wrote_pages(pages);
    }

    /// A range the command processor wrote (CP writes are not GPU-shader writes).
    pub fn cp_wrote(&mut self, address: u64, bytes: u64) {
        self.heap.lock().unwrap().note_range(address, bytes);
    }

    /// The stage on a whole scan segment with memory as of now.
    pub fn run(
        &mut self,
        mem: &dyn StageMemory,
        seg: &SegmentOutput,
        first_index: u32,
    ) -> Vec<ResolvedOp> {
        self.add_segment(seg);
        let mut out = Vec::new();
        let mut index = first_index;
        for op in &seg.ops {
            let (snapshot, r) = match op {
                Op::Draw(d) => (d.snapshot, d.user_data),
                Op::Dispatch(d) => (d.snapshot, d.user_data),
                _ => continue,
            };
            let s = r.start as usize;
            let ud = seg.user_data.get(s..s + r.total() as usize).unwrap_or(&[]);
            let o = self.resolve_op(
                mem,
                &OpInput {
                    index,
                    queue: seg.segment.queue,
                    op,
                    snapshot,
                    user_data: ud,
                    counts: r.counts,
                },
            );
            index += 1;
            if let Some(r) = o.op {
                out.push(r);
            }
        }
        out
    }

    /// Resolves one draw/dispatch.
    pub fn resolve_op(&mut self, mem: &dyn StageMemory, inp: &OpInput<'_>) -> OpOutcome {
        let mut outcome = OpOutcome {
            op: None,
            stages: Vec::new(),
            derive_error: None,
            heap_ns: 0,
        };
        let Some(regs) = self.snapshots.file(inp.snapshot) else {
            outcome.derive_error = Some(DeriveError::Unsupported("unknown snapshot"));
            return outcome;
        };
        let (kind, class) = match *inp.op {
            Op::Dispatch(d) => {
                let (groups, args) = match d.kind {
                    DispatchKind::Direct { x, y, z } => ([x, y, z], 0u64),
                    DispatchKind::Indirect { base, offset } => {
                        ([0; 3], base.wrapping_add(u64::from(offset)))
                    }
                    DispatchKind::IndirectAddress { address } => ([0; 3], address),
                };
                let mut g = groups;
                let mut indirect_args = args;
                if args != 0 {
                    let mut a = [0u32; 3];
                    let ok = TableReader::read_dwords(mem, args, &mut a);
                    if self.host.cpu_reads_thread_dimension_args && d.initiator & (1 << 5) != 0 {
                        g = a; // the old renderer's CP reads the args and dispatches directly (parity only)
                        indirect_args = 0;
                    } else if ok && !self.dirty.overlaps(args, 12) && a.contains(&0) {
                        g = [0; 3]; // arguments the CPU wrote: zero work
                        indirect_args = 0;
                    }
                }
                if g.contains(&0) && indirect_args == 0 {
                    self.counters.zero_work += 1;
                    return outcome;
                }
                (
                    OpKind::Dispatch {
                        initiator: d.initiator,
                        groups: g,
                        indirect_args,
                    },
                    OpClass::Dispatch {
                        indirect: indirect_args != 0,
                    },
                )
            }
            Op::Draw(d) => {
                let (indirect, offsets) = match d.kind {
                    DrawKind::Indirect {
                        vertex_offset_reg,
                        instance_offset_reg,
                        ..
                    } => indirect_offsets(vertex_offset_reg, instance_offset_reg, None)
                        .map_or((false, (0xff, 0xff)), |o| (true, o)),
                    DrawKind::IndexIndirect {
                        vertex_offset_reg,
                        instance_offset_reg,
                        index_offset_reg,
                        ..
                    } => indirect_offsets(vertex_offset_reg, instance_offset_reg, index_offset_reg)
                        .map_or((false, (0xff, 0xff)), |o| (true, o)),
                    _ => (false, (0xff, 0xff)),
                };
                (
                    OpKind::Draw { indirect, offsets },
                    OpClass::Draw {
                        indirect: matches!(
                            d.kind,
                            DrawKind::Indirect { .. } | DrawKind::IndexIndirect { .. }
                        ),
                    },
                )
            }
            _ => return outcome,
        };
        self.heap.lock().unwrap().begin_draw();
        self.counters.ops += 1;
        let mut rop = ResolvedOp {
            index: inp.index,
            queue: inp.queue,
            packet: inp.op.packet(),
            class,
            stages: Vec::new(),
            accesses: Vec::new(),
            uploads: Vec::new(),
            unresolved: Vec::new(),
        };
        let lookup = Lookup {
            maps: &self.shaders,
            hashes: &self.hashes,
            mem,
        };
        let stages = match kind {
            OpKind::Dispatch { .. } => {
                derive::derive_compute(&regs, inp.user(UdStage::Cs), kind, &self.host, &lookup)
                    .map(|s| vec![s])
            }
            OpKind::Draw { .. } => derive::derive_graphics(
                &regs,
                inp.user(UdStage::Gs),
                inp.user(UdStage::Ps),
                kind,
                &self.host,
                &lookup,
                mem,
            )
            .map(|g| g.stages),
        };
        let mut stages = match stages {
            Ok(s) => s,
            Err(e) => {
                rop.unresolved.push(Unresolved::Derive(format!("{e:?}")));
                outcome.derive_error = Some(e);
                outcome.op = Some(rop);
                return outcome;
            }
        };
        // The old renderer binds the pixel stage first; the vertex stage gets the push-data
        // window the pixel module leaves.
        stages.sort_by_key(|s| std::cmp::Reverse(s.slot));
        let mut window_end: Option<u32> = None;
        for mut sd in stages {
            self.counters.stages += 1;
            if sd.slot != 3
                && let Some(e) = window_end
            {
                sd.push_window.1 = e;
            }
            let key = ProgramKey {
                stage: sd.stage,
                user_data_count: sd.user_data.len() as u32,
                hash: sd.code_hash,
                static_state: sd.static_state.clone(),
            };
            let key_hash = key.packed_hash();
            let mut res = StageResult {
                desc: sd,
                key,
                key_hash,
                walk: None,
                plan: None,
                heap: Vec::new(),
                live_call: false,
            };
            let sd = &res.desc;
            // Program lookup by our key; programs with GPU-selected calls are linked and
            // translated live (the old renderer never stores them).
            let mut function_code: Option<(u64, Vec<u32>)> = None;
            let plan: Arc<Plan> = match self.programs.get(key_hash) {
                Some(p) => p.plan,
                None => match call_plan(
                    &mut self.calls,
                    &self.shaders,
                    mem,
                    sd,
                    &res.key,
                    key_hash,
                    self.programs.profile,
                ) {
                    Some((plan, link, code)) => {
                        function_code = Some((link, code));
                        res.live_call = true;
                        self.counters.live_links += 1;
                        plan
                    }
                    None => {
                        self.counters.no_program += 1;
                        rop.unresolved.push(Unresolved::NoProgram {
                            stage: sd.stage,
                            code_hash: sd.code_hash,
                        });
                        outcome.stages.push(res);
                        continue;
                    }
                },
            };
            let req = StageRequest {
                user_data: &sd.user_data,
                shader_base: sd.code_addr,
                workgroup_counts: sd.workgroup_counts,
                indirect_args_address: sd.indirect_args,
            };
            let reader: &dyn TableReader = mem;
            let hw = HeapWalk::new(&self.heap, mem);
            let th = Instant::now();
            let mut walk = resolve_stage(
                &mut self.scratch,
                &plan,
                &res.key,
                None,
                if self.direct_reads {
                    None
                } else {
                    Some(mem as &dyn GuestReader)
                },
                if self.direct_reads {
                    psvi_shader::WALK_DIRECT_TABLE_READS
                } else {
                    0
                },
                Some(&hw),
                Some(&self.rows),
                &req,
                None,
                self.verify,
            );
            let _ = reader;
            if hw.acquired.load(std::sync::atomic::Ordering::Relaxed) > 0 {
                outcome.heap_ns += th.elapsed().as_nanos() as u64;
            }
            res.heap = hw.answers();
            let mut facts = None;
            if let Ok(r) = &mut walk {
                // FindModule over the compiled modules (known from the recipes); a call program's
                // module is compiled live: its id includes the linked function code.
                r.module_id = match &function_code {
                    Some((_, code)) => res
                        .key
                        .module_id_with_code(sd.push_window.0, &r.specialization, code)
                        .ok(),
                    None => self.programs.module_for(
                        key_hash,
                        sd.stage,
                        sd.push_window,
                        &r.specialization,
                    ),
                };
                facts = r.module_id.and_then(|m| self.programs.facts(m));
                if sd.slot == 3 {
                    window_end = facts.map(|f| f.push_start).filter(|&p| p != u32::MAX);
                }
            }
            match &walk {
                Ok(r) => {
                    let page_table = match (function_code.is_some(), facts) {
                        (true, _) | (false, None) => PageTableUse::Unknown,
                        (false, Some(f)) if !f.device_address => PageTableUse::None,
                        (false, Some(f)) if f.address_writes => PageTableUse::ReadWrite,
                        _ => PageTableUse::ReadOnly,
                    };
                    let b = binding(
                        sd,
                        key_hash,
                        r,
                        &res.heap,
                        page_table,
                        function_code.as_ref().map_or(0, |c| c.0),
                    );
                    accesses(&b, &self.dirty, &mut rop.accesses);
                    for br in &r.buffer_ranges {
                        if (br.access.written || br.access.atomic)
                            && br.address != 0
                            && br.bytes <= 1 << 32
                        {
                            self.dirty.add(br.address, br.bytes);
                        }
                    }
                    rop.stages.push(b);
                }
                Err(e) => {
                    self.counters.walk_failed += 1;
                    rop.unresolved.push(Unresolved::WalkFailed {
                        slot: sd.slot,
                        reason: e.to_string(),
                    });
                }
            }
            res.plan = Some(plan);
            res.walk = Some(walk.map_err(|e| e.to_string()));
            outcome.stages.push(res);
        }
        if let OpKind::Dispatch { indirect_args, .. } = kind
            && indirect_args != 0
        {
            rop.accesses.push(GuestAccess {
                range: GuestRange {
                    address: indirect_args,
                    bytes: 12,
                },
                read: true,
                write: false,
                usage: Usage::IndirectArgs,
                slot: 0xff,
                host_only: !self.dirty.overlaps(indirect_args, 12),
                image: None,
            });
        }
        if let Op::Draw(_) = inp.op {
            targets(&regs, &mut rop.accesses);
        }
        rop.uploads = rop
            .accesses
            .iter()
            .filter(|a| a.host_only)
            .map(|a| a.range)
            .collect();
        rop.uploads.sort_by_key(|r| r.address);
        rop.uploads.dedup();
        outcome.op = Some(rop);
        outcome
    }
}

fn binding(
    sd: &StageDesc,
    key_hash: u64,
    r: &ResolvedStage,
    heap: &[HeapAnswer],
    page_table: PageTableUse,
    call_link: u64,
) -> StageBinding {
    StageBinding {
        slot: sd.slot,
        stage: sd.stage,
        code_addr: sd.code_addr,
        program_key_hash: key_hash,
        module_id: r.module_id,
        specialization: r.specialization.clone(),
        user_data: sd.user_data.clone(),
        push_window: sd.push_window,
        buffers: r
            .buffer_ranges
            .iter()
            .zip(&r.buffers)
            .map(|(br, v)| BufferBinding {
                vsharp: *v,
                range: GuestRange {
                    address: br.address,
                    bytes: br.bytes,
                },
                access: br.access,
            })
            .collect(),
        images: r
            .images
            .iter()
            .zip(&r.image_access)
            .map(|((t, n), a)| ImageBinding {
                tsharp: *t,
                dword_count: *n,
                address: image_extent(t, *n).0,
                access: *a,
            })
            .collect(),
        samplers: r.samplers.clone(),
        flat_srt: r.flat_srt.clone(),
        heap: heap
            .iter()
            .map(|(n, k)| HeapUse {
                table: GuestRange::default(),
                slot_count: *n,
                kinds: k.iter().map(|d| d.dwords).collect(),
            })
            .collect(),
        vertex_resources: sd.vertex_resources.clone(),
        workgroup_counts: sd.workgroup_counts,
        indirect_args: sd.indirect_args,
        page_table,
        call_link,
    }
}

fn accesses(b: &StageBinding, dirty: &GpuDirty, out: &mut Vec<GuestAccess>) {
    for buf in &b.buffers {
        if buf.range.address == 0 || buf.range.bytes == 0 {
            continue;
        }
        let write = buf.access.written || buf.access.atomic;
        let read = buf.access.read || buf.access.atomic || !write;
        out.push(GuestAccess {
            range: buf.range,
            read,
            write,
            usage: Usage::Buffer,
            slot: b.slot,
            host_only: !write && !dirty.overlaps(buf.range.address, buf.range.bytes),
            image: None,
        });
    }
    for img in &b.images {
        if img.tsharp.iter().all(|&w| w == 0) {
            continue;
        }
        let (address, bytes, m) = image_extent(&img.tsharp, img.dword_count);
        let write = img.access.written || img.access.atomic;
        out.push(GuestAccess {
            range: GuestRange { address, bytes },
            read: !write || img.access.read,
            write,
            usage: Usage::Image,
            slot: b.slot,
            host_only: !write && !dirty.overlaps(address, bytes),
            image: Some(m),
        });
    }
    for v in &b.vertex_resources {
        let (address, bytes) = crate::resolve::vsharp_range(&[v[0], v[1], v[2], v[3], 0, 0, 0, 0]);
        if address != 0 && bytes != 0 {
            out.push(GuestAccess {
                range: GuestRange { address, bytes },
                read: true,
                write: false,
                usage: Usage::Vertex,
                slot: b.slot,
                host_only: !dirty.overlaps(address, bytes),
                image: None,
            });
        }
    }
}

fn targets(f: &crate::regs::RegFile, out: &mut Vec<GuestAccess>) {
    let mask = f.cx(derive::reg::CB_TARGET_MASK);
    for slot in 0..8usize {
        if (mask >> (slot * 4)) & 0xf == 0 {
            continue;
        }
        let Some(t) = psvi_desc::target::ColorTarget::decode(&f.cx, slot) else {
            continue;
        };
        if t.is_disabled() {
            continue;
        }
        let bpe = t
            .format(true)
            .and_then(|(_, g)| g.info())
            .map_or(4, |i| u64::from(i.element_bytes));
        let bytes = u64::from(t.width) * u64::from(t.height) * bpe * u64::from(t.depth.max(1));
        out.push(GuestAccess {
            range: GuestRange {
                address: t.base,
                bytes,
            },
            read: false,
            write: true,
            usage: Usage::ColorTarget,
            slot: 0xff,
            host_only: false,
            image: Some([
                t.mip_level as u16,
                1,
                t.slice_start as u16,
                (t.slice_max.saturating_sub(t.slice_start) + 1) as u16,
            ]),
        });
    }
    let d = psvi_desc::target::DepthTarget::decode(&f.cx);
    if !d.is_disabled() {
        let bpe = if d.z_format == 1 { 2 } else { 4 };
        let bytes = u64::from(d.width) * u64::from(d.height) * bpe;
        out.push(GuestAccess {
            range: GuestRange {
                address: if d.z_write != 0 { d.z_write } else { d.z_read },
                bytes,
            },
            read: true,
            write: !d.z_read_only,
            usage: Usage::DepthTarget,
            slot: 0xff,
            host_only: false,
            image: Some([0, 1, 0, 1]),
        });
    }
}

/// A call program's plan for this stage's inputs (created and translated on first use).
fn call_plan(
    calls: &mut HashMap<u64, Option<psvi_shader::CallProgram>>,
    shaders: &HashMap<u64, ShaderMapping>,
    mem: &dyn StageMemory,
    sd: &StageDesc,
    key: &ProgramKey,
    key_hash: u64,
    profile: psvi_shader::HostProfile,
) -> Option<(Arc<Plan>, u64, Vec<u32>)> {
    let cf = sd.compute?;
    let cp = calls.entry(key_hash).or_insert_with(|| {
        let map = shaders.get(&sd.code_addr)?;
        let code = derive::code_words(map, mem)?;
        let fields = psvi_shader::ComputeInputFields {
            threads_num: cf.threads_num,
            lds_size_dwords: cf.lds_size_dwords,
            scratch_size_dwords: cf.scratch_size_dwords,
            host_subgroup_size: cf.host_subgroup_size,
            wave_size: cf.wave_size,
            workgroup_counts: cf.workgroup_counts,
            indirect_args_address: cf.indirect_args_address,
            thread_ids_num: cf.thread_ids_num as i32,
            workgroup_register: cf.workgroup_register as i32,
            float_mode: cf.float_mode as u8,
            group_id: cf.group_id.map(|g| g as u8),
            dispatch_thread_dimensions: u8::from(cf.dispatch_thread_dimensions),
            lds_storage: u8::from(cf.lds_storage),
            tg_size_en: u8::from(cf.tg_size_en),
            ..Default::default()
        };
        let info = psvi_shader::compute_input_info(&fields).ok()?;
        let input = psvi_shader::TranslateInput {
            stage: sd.stage,
            code: &code,
            back_code: &[],
            input_info: &info,
            user_data: &sd.user_data,
            user_data_count: sd.user_data.len() as u32,
            user_data_base: 0,
            wave_size: sd.wave_size,
            shader_hash: sd.code_hash,
            static_state: &key.static_state,
        };
        psvi_shader::CallProgram::new(&input, profile).ok()
    });
    let link = cp.as_mut()?.link(&sd.user_data, sd.code_addr, mem).ok()?;
    Some((Arc::new(link.plan), link.link_id, link.function_code))
}
