//! The executor: one [`WalkContext`] per thread, no global state, no allocation per walk after
//! warm-up. Semantics: see `program` (module docs); reference: SrtWalker.cpp:1119-1794.

use crate::materialize::{self, Descriptor, Env, HeapRows, ImageHeap, IndirectTable, Materialized};
use crate::program::{AluOp, GATE_ALWAYS, INVALID, LoadKind, Node, Op, Operand, Program, Range};

/// Guest memory as the walk sees it. Unreadable dwords read as 0 (the reference's fault handler
/// completes such loads with 0).
pub trait WalkMemory {
    /// One aligned dword; `None` when unreadable.
    fn read_dword(&self, address: u64) -> Option<u32>;
    /// Optional fast path: the 4 KiB page at `page` (page-aligned) as dwords. Pages handed out
    /// must not change during the walk.
    fn page(&self, _page: u64) -> Option<&[u32; 1024]> {
        None
    }
    /// The materialization rules' table reads (`read_specialization_memory`): `out.len()` dwords
    /// at `address` (any alignment); false when some byte is unreadable.
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        for (k, o) in out.iter_mut().enumerate() {
            let a = address + 4 * k as u64;
            let sh = (a & 3) * 8;
            let lo = match self.read_dword(a & !3) {
                Some(v) => v,
                None => return false,
            };
            *o = if sh == 0 {
                lo
            } else {
                let hi = match self.read_dword((a & !3) + 4) {
                    Some(v) => v,
                    None => return false,
                };
                ((u64::from(lo) | (u64::from(hi) << 32)) >> sh) as u32
            };
        }
        true
    }
}

/// Per-walk inputs (the root inputs of a cache key, together with `Program::user_data_used`).
#[derive(Clone, Copy, Default)]
pub struct Inputs<'a> {
    pub user_data: &'a [u32],
    pub shader_base: u64,
    /// Guest address of an indirect dispatch's arguments (0: none).
    pub indirect_args_address: u64,
    /// A direct dispatch's workgroup counts (indirect roots keyed by the workgroup ID).
    pub workgroup_counts: Option<[u32; 3]>,
    /// The host's resident image heap and heap-row reports (indirect roots only).
    pub image_heap: Option<&'a dyn ImageHeap>,
    pub heap_rows: Option<&'a dyn HeapRows>,
}

/// Translation switches the materialization rules depend on (process-wide in the reference).
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// `KYTY_F16_STORE_CLAMP`
    pub f16_store_clamp: bool,
    /// Recursion bound of one node evaluation chain; deeper walks return
    /// [`WalkError::TooDeep`] (callers fall back to the reference walker).
    pub max_depth: u32,
    /// Keep every load as (address, value) and the node that made it (verification, cache
    /// keys). Off: only the coalesced load ranges are kept (what the GPU-dependence check needs).
    pub record_values: bool,
    /// `KYTY_FINITE_BUFFER_DESCRIPTORS=1`
    pub finite_buffer_descriptors: bool,
    /// `KYTY_INDIRECT_FORMATTED_STORES=1`
    pub indirect_formatted_stores: bool,
}

impl Config {
    /// The translation switches from the process environment (as the reference reads them).
    pub fn from_env() -> Self {
        let on = |k: &str| std::env::var(k).is_ok_and(|v| !v.is_empty() && !v.starts_with('0'));
        let one = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
        Self {
            f16_store_clamp: on("KYTY_F16_STORE_CLAMP"),
            finite_buffer_descriptors: one("KYTY_FINITE_BUFFER_DESCRIPTORS"),
            indirect_formatted_stores: one("KYTY_INDIRECT_FORMATTED_STORES"),
            ..Self::default()
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            f16_store_clamp: false,
            max_depth: 4096,
            record_values: true,
            finite_buffer_descriptors: false,
            indirect_formatted_stores: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum WalkError {
    /// The reference fails this walk too (`KYTY_SHADER_ERROR_WALK_FAILED`).
    #[error("walk failed: {0}")]
    Failed(&'static str),
    /// A rule the executor does not implement (the reference walker must be used).
    #[error("not covered: {0}")]
    Uncovered(&'static str),
    #[error("evaluation deeper than the configured bound")]
    TooDeep,
    /// The walk stopped early because its caller discards it (a speculative walk whose image
    /// heap declined: [`crate::ImageHeap::walk_discarded`]). It says nothing about the result
    /// the walk would have had; the caller redoes the walk.
    #[error("walk discarded by its caller: {0}")]
    Discarded(&'static str),
}

pub(crate) const UNEVALUATED: u8 = 0;
pub(crate) const RUNNING: u8 = 1;
pub(crate) const KNOWN: u8 = 2;
pub(crate) const PHI_FIRST: u8 = 3;

/// Per-thread walk state (grow-only buffers).
#[derive(Default)]
pub struct WalkContext {
    pub config: Config,
    pub(crate) state: Vec<u8>,
    pub(crate) slot: Vec<u64>,
    pub(crate) reach: Vec<u8>,
    pub(crate) active: Vec<u8>,
    pub(crate) flat: Vec<u32>,
    pub(crate) desc: Vec<[u32; 8]>,
    pub(crate) desc_known: Vec<bool>,
    pub(crate) outputs: Vec<u64>,
    pub(crate) loads: Vec<(u64, u32)>,
    pub(crate) load_nodes: Vec<u32>,
    pub(crate) ranges: Vec<(u64, u32)>,
    pub(crate) calls: Vec<Option<u64>>,
    pub(crate) pages: Vec<u64>,
    pub(crate) mat: Materialized,
    pub(crate) lines: Vec<[u32; 64]>,
    pub(crate) cells: Vec<crate::fast::Cell>,
    /// Statistics of the last walk.
    pub stats: WalkStats,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WalkStats {
    pub nodes_evaluated: u32,
    pub restarts: u32,
    pub max_depth: u32,
    /// Reached blocks the reachability pass visited (compiled executor).
    pub block_visits: u32,
}

/// What one walk produced; borrows the context until its next walk.
pub struct WalkOutput<'c> {
    pub(crate) ctx: &'c WalkContext,
}

impl<'c> WalkOutput<'c> {
    pub fn buffers(&self) -> &'c [Descriptor] {
        &self.ctx.mat.buffers
    }
    /// Images without FMASK roots (as the reference compacts them).
    pub fn images(&self) -> &'c [Descriptor] {
        &self.ctx.mat.images
    }
    pub fn samplers(&self) -> &'c [Descriptor] {
        &self.ctx.mat.samplers
    }
    pub fn flattened_srt(&self) -> &'c [u32] {
        &self.ctx.flat
    }
    /// Runtime-indexed indirect buffer tables.
    pub fn indirect_tables(&self) -> &'c [IndirectTable] {
        &self.ctx.mat.tables
    }
    /// Serialized specialization (byte-identical to the reference's `ResourceSpecialization`).
    pub fn specialization(&self) -> &'c [u8] {
        &self.ctx.mat.spec_bytes
    }
    pub fn spec(&self) -> &'c materialize::Specialization {
        &self.ctx.mat.spec
    }
    pub fn uniform_fill(&self) -> materialize::UniformFillOut {
        self.ctx.mat.uniform_fill
    }
    /// Every guest load in walk order: (address, value).
    pub fn loads(&self) -> &'c [(u64, u32)] {
        &self.ctx.loads
    }
    /// Specialization reads (address, bytes) when the program captures them, else empty.
    pub fn specialization_reads(&self) -> &'c [(u64, u64)] {
        &self.ctx.mat.spec_reads
    }
    /// Distinct pages the loads touched (sorted): with the root inputs, everything a cached
    /// result depends on.
    pub fn pages(&self) -> &'c [u64] {
        &self.ctx.pages
    }
    /// The loads as coalesced byte ranges (start, bytes), in walk order: consecutive dwords
    /// merge. This is the input of the GPU-dependence check (no per-load list needed there).
    pub fn load_ranges(&self) -> &'c [(u64, u32)] {
        &self.ctx.ranges
    }
    /// The program node that made each load (parallel to [`WalkOutput::loads`]).
    pub fn load_nodes(&self) -> &'c [u32] {
        &self.ctx.load_nodes
    }
    /// Call target addresses (`None`: not known on the CPU).
    pub fn call_targets(&self) -> &'c [Option<u64>] {
        &self.ctx.calls
    }
    /// Node states after the walk (0 not evaluated, 2 known, else evaluated but unknown).
    pub fn node_states(&self) -> &'c [u8] {
        &self.ctx.state
    }
}

impl WalkContext {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            ..Default::default()
        }
    }

    /// Walks a validated program. `pages()` of the output is filled only when `want_pages`.
    pub fn walk<'c>(
        &'c mut self,
        p: &Program,
        inputs: &Inputs<'_>,
        mem: &dyn WalkMemory,
        want_pages: bool,
    ) -> Result<WalkOutput<'c>, WalkError> {
        self.stats = WalkStats::default();
        self.loads.clear();
        self.load_nodes.clear();
        self.ranges.clear();
        self.calls.clear();
        self.pages.clear();
        if p.always_fails {
            return Err(WalkError::Failed("plan incomplete"));
        }
        if (inputs.user_data.len() as u64) < u64::from(p.min_user_data) {
            return Err(WalkError::Failed("user data shorter than the walker reads"));
        }
        let n = p.nodes.len();
        resize(&mut self.state, n);
        self.state[..n].fill(UNEVALUATED);
        if self.slot.len() < n {
            self.slot.resize(n, 0);
        }
        resize(&mut self.reach, p.blocks.len());
        self.reach[..p.blocks.len()].fill(0);
        let na = p.sources.len() + p.images.len();
        resize(&mut self.active, na);
        self.flat.clear();
        self.flat.resize(p.flat_len as usize, 0);
        let ns = p.sources.len();
        if self.desc.len() < ns {
            self.desc.resize(ns, [0; 8]);
            self.desc_known.resize(ns, false);
        }
        self.desc_known[..ns].fill(false);
        self.outputs.clear();
        self.outputs.resize(p.outputs.len(), u64::MAX);
        {
            let mut w = Walker {
                p,
                ud: inputs.user_data,
                base: inputs.shader_base,
                mem,
                state: &mut self.state,
                slot: &mut self.slot,
                reach: &mut self.reach,
                loads: &mut self.loads,
                load_nodes: &mut self.load_nodes,
                ranges: &mut self.ranges,
                current: 0,
                cache: [(u64::MAX, None); 4],
                depth: 0,
                abort: false,
                record_values: self.config.record_values,
                max_depth: self.config.max_depth,
                stats: &mut self.stats,
            };
            let r = w.body(
                &mut self.flat,
                &mut self.active,
                &mut self.desc,
                &mut self.desc_known,
                &mut self.outputs,
            );
            if w.abort {
                return Err(WalkError::TooDeep);
            }
            r?;
            for t in &p.call_targets {
                let lo = w.get(t[0]);
                let hi = w.get(t[1]);
                w.calls_out(
                    &mut self.calls,
                    lo.zip(hi).map(|(l, h)| (l & 0xffff_ffff) | (h << 32)),
                );
            }
            if w.abort {
                return Err(WalkError::TooDeep);
            }
        }
        self.state.truncate(n);
        if want_pages {
            for &(a, n) in &self.ranges {
                let mut pg = a & !0xfff;
                while pg < a + u64::from(n) {
                    self.pages.push(pg);
                    pg += 0x1000;
                }
            }
            self.pages.sort_unstable();
            self.pages.dedup();
        }
        let walked = materialize::Walked {
            capture: p.capture_reads
                || (inputs.indirect_args_address != 0 && !p.workgroup_sources.is_empty()),
            active: &self.active[..na],
            desc: &self.desc[..ns],
            desc_known: &self.desc_known[..ns],
            outputs: &self.outputs,
            ranges: &self.ranges,
            user_data: inputs.user_data,
        };
        let env = Env {
            mem,
            heap: inputs.image_heap,
            rows: inputs.heap_rows,
            workgroup_counts: inputs.workgroup_counts,
            indirect_args_address: inputs.indirect_args_address,
        };
        materialize::materialize(p, &walked, &env, &self.config, &mut self.flat, &mut self.mat)?;
        Ok(WalkOutput { ctx: self })
    }
}

pub(crate) fn resize(v: &mut Vec<u8>, n: usize) {
    if v.len() < n {
        v.resize(n, 0);
    }
}

type PageRef<'m> = Option<&'m [u32; 1024]>;

struct Walker<'p, 'm, 's> {
    p: &'p Program,
    ud: &'s [u32],
    base: u64,
    mem: &'m dyn WalkMemory,
    state: &'s mut Vec<u8>,
    slot: &'s mut Vec<u64>,
    reach: &'s mut Vec<u8>,
    loads: &'s mut Vec<(u64, u32)>,
    load_nodes: &'s mut Vec<u32>,
    ranges: &'s mut Vec<(u64, u32)>,
    current: u32,
    cache: [(u64, PageRef<'m>); 4],
    depth: u32,
    max_depth: u32,
    abort: bool,
    record_values: bool,
    stats: &'s mut WalkStats,
}

/// Control flow of the walk body: `Restart` is the reference's `reset` label.
enum Flow {
    Restart,
}

impl<'m> Walker<'_, 'm, '_> {
    #[inline(always)]
    fn get(&mut self, o: Operand) -> Option<u64> {
        match o {
            Operand::Unknown => None,
            Operand::Const(v) => Some(v),
            Operand::UserData(i) => Some(u64::from(self.ud.get(i as usize).copied().unwrap_or(0))),
            Operand::ShaderBase => Some(self.base),
            Operand::Node(i) => {
                let i = i as usize;
                if self.state[i] == UNEVALUATED {
                    self.run(i);
                }
                if self.state[i] == KNOWN {
                    Some(self.slot[i])
                } else {
                    None
                }
            }
        }
    }

    #[inline]
    fn arg(&self, nd: &Node, k: usize) -> Operand {
        self.p.operands[nd.args as usize + k]
    }

    fn read(&mut self, address: u64) -> u32 {
        let page = address & !0xfff;
        let idx = ((address >> 12) & 3) as usize;
        let v = if self.cache[idx].0 == page {
            self.cache[idx]
                .1
                .map(|pg| pg[((address & 0xfff) >> 2) as usize])
        } else {
            let pg = self.mem.page(page);
            self.cache[idx] = (page, pg);
            pg.map(|pg| pg[((address & 0xfff) >> 2) as usize])
        };
        let v = match v {
            Some(v) => v,
            None => self.mem.read_dword(address).unwrap_or(0),
        };
        if self.record_values {
            self.loads.push((address, v));
            self.load_nodes.push(self.current);
        }
        match self.ranges.last_mut() {
            Some(r) if r.0 + u64::from(r.1) == address => r.1 += 4,
            _ => self.ranges.push((address, 4)),
        }
        v
    }

    fn calls_out(&self, out: &mut Vec<Option<u64>>, v: Option<u64>) {
        out.push(v);
    }

    /// Evaluates node `i` (state UNEVALUATED on entry).
    #[inline(never)]
    fn run(&mut self, i: usize) {
        self.depth += 1;
        if self.depth > self.max_depth {
            // Abort: the node reads as unknown; the walk returns TooDeep.
            self.abort = true;
            self.state[i] = RUNNING;
            self.depth -= 1;
            return;
        }
        self.stats.max_depth = self.stats.max_depth.max(self.depth);
        self.stats.nodes_evaluated += 1;
        self.state[i] = RUNNING;
        let nd = self.p.nodes[i];
        let saved = self.current;
        self.current = i as u32;
        let r = self.eval(i, &nd);
        self.current = saved;
        if let Some(v) = r {
            self.slot[i] = v;
            self.state[i] = KNOWN;
        }
        self.depth -= 1;
    }

    /// The node's value, or `None` (state stays RUNNING / PHI_FIRST: unknown).
    fn eval(&mut self, i: usize, nd: &Node) -> Option<u64> {
        macro_rules! fetch {
            ($o:expr) => {
                match self.get($o) {
                    Some(v) => v,
                    None => return None,
                }
            };
        }
        match nd.op {
            Op::Alias => Some(fetch!(self.arg(nd, 0))),
            Op::Phi { pred } => {
                for k in 0..nd.nargs as usize {
                    let b = self.p.phi_blocks[pred as usize + k] as usize;
                    if self.reach[b] == 0 {
                        continue;
                    }
                    let v = fetch!(self.arg(nd, k));
                    if self.state[i] == RUNNING {
                        self.slot[i] = v;
                        self.state[i] = PHI_FIRST;
                    } else if v != self.slot[i] {
                        return None;
                    }
                }
                if self.state[i] != PHI_FIRST {
                    return None;
                }
                Some(self.slot[i])
            }
            Op::Select => {
                let c = fetch!(self.arg(nd, 0));
                Some(fetch!(self.arg(nd, if c != 0 { 1 } else { 2 })))
            }
            Op::ULt | Op::ULe => {
                let less = nd.op == Op::ULt;
                let bound = fetch!(self.arg(nd, 0));
                if bound as u32 == 0 {
                    return Some(u64::from(!less));
                }
                let other = fetch!(self.arg(nd, 1)) as u32;
                let b = bound as u32;
                Some(u64::from(if less { other < b } else { other >= b }))
            }
            Op::And | Op::Or => {
                let conj = nd.op == Op::And;
                let decided = u64::from(!conj);
                let (a, b, refined) = (self.arg(nd, 0), self.arg(nd, 1), self.arg(nd, 2));
                if let Some(av) = self.get(a) {
                    if (av == 0) == conj {
                        return Some(decided);
                    }
                    let bv = fetch!(b);
                    return Some(u64::from(bv != 0));
                }
                if a.may_be_unknown() {
                    if b != Operand::Unknown
                        && let Some(bv) = self.get(b)
                        && (bv == 0) == conj
                    {
                        return Some(decided);
                    }
                    let rv = fetch!(refined);
                    if rv != 0 {
                        return None;
                    }
                }
                Some(decided)
            }
            Op::Load { kind, offset } => self.load(nd, kind, offset),
            Op::Alu(op) => {
                let mut v = [0u64; 4];
                for (k, slot) in v.iter_mut().enumerate().take(nd.nargs as usize) {
                    *slot = fetch!(self.arg(nd, k));
                }
                alu(op, v)
            }
        }
    }

    fn load(&mut self, nd: &Node, kind: LoadKind, offset: i32) -> Option<u64> {
        macro_rules! fetch {
            ($o:expr) => {
                match self.get($o) {
                    Some(v) => v,
                    None => return None,
                }
            };
        }
        let mut k0 = 0usize;
        let vector = kind == LoadKind::VectorBuffer;
        if vector {
            if fetch!(self.arg(nd, 0)) == 0 {
                return Some(0);
            }
            if nd.nargs == 1 {
                return None;
            }
            k0 = 1;
        }
        let nargs = nd.nargs as usize - k0;
        let mut v = [0u64; 5];
        for (k, slot) in v.iter_mut().enumerate().take(nargs) {
            *slot = fetch!(self.arg(nd, k0 + k));
        }
        let imm = (i64::from(offset) & !3) as u64;
        let off = u64::from(v[2] as u32 & !3).wrapping_add(imm);
        let base = ((v[1] & 0xffff) << 32) | u64::from(v[0] as u32 & !3);
        let address = base.wrapping_add(off);
        if kind == LoadKind::Address {
            if address >> 48 != 0 {
                return None;
            }
        } else {
            let w1 = (v[1] as u32) >> 16;
            if vector {
                let w3 = v[4] as u32;
                if w1 & (1 << 15) != 0 || w3 & ((1 << 23) | 0xf000_0000) != 0 {
                    return None;
                }
                if w1 & 0x3fff == 0 || w3 & (0x7f << 12) == 0 {
                    return Some(0);
                }
            }
            let stride = u64::from(w1 & 0x3fff);
            let mut size = v[3];
            if vector && size as u32 == 0 {
                return Some(0);
            }
            if stride != 0 {
                size = size.wrapping_mul(stride);
            }
            if off.wrapping_add(4) > size {
                return Some(0);
            }
        }
        Some(u64::from(self.read(address)))
    }

    fn mark(&mut self, block: usize, target: usize) -> Option<(Flow, usize)> {
        let b = &self.p.blocks[target];
        if target > block && b.rechecks.len == 0 {
            self.reach[target] = 1;
            return None;
        }
        if self.reach[target] != 0 {
            return None;
        }
        self.reach[target] = 1;
        for &ph in b.rechecks.get(&self.p.lists) {
            if self.state[ph as usize] != UNEVALUATED {
                return Some((Flow::Restart, 0));
            }
        }
        if target <= block {
            // Jump back: continue the pass at the target.
            return Some((Flow::Restart, target + 1));
        }
        None
    }

    fn reachability(&mut self) -> Result<(), WalkError> {
        let p = self.p;
        if p.blocks.is_empty() {
            return Ok(());
        }
        self.reach[0] = 1;
        let mut block = 0usize;
        while block < p.blocks.len() {
            if self.reach[block] == 0 {
                block += 1;
                continue;
            }
            let b = p.blocks[block];
            let succ = b.successors.get(&p.lists);
            let mut jump = None;
            let chosen = match b.condition {
                Operand::Const(c) => Some(usize::from(c == 0)),
                Operand::Unknown => None,
                o => self.get(o).map(|v| usize::from(v == 0)),
            };
            match chosen {
                Some(k) => jump = self.mark(block, succ[k] as usize),
                None => {
                    for &s in succ {
                        if let Some(j) = self.mark(block, s as usize) {
                            jump = Some(j);
                            break;
                        }
                    }
                }
            }
            match jump {
                None => block += 1,
                Some((Flow::Restart, 0)) => {
                    // reset: fresh values, loads discarded, pass from the start.
                    self.state.fill(UNEVALUATED);
                    self.loads.clear();
                    self.load_nodes.clear();
                    self.ranges.clear();
                    self.stats.restarts += 1;
                    block = 0;
                }
                Some((Flow::Restart, t)) => block = t - 1,
            }
        }
        Ok(())
    }

    fn gate_open(&self, gates: Range, active: &[u8]) -> bool {
        let g = gates.get(&self.p.lists);
        g.contains(&GATE_ALWAYS) || g.iter().any(|&s| active[s as usize] != 0)
    }

    fn body(
        &mut self,
        flat: &mut [u32],
        active: &mut [u8],
        desc: &mut [[u32; 8]],
        known: &mut [bool],
        outputs: &mut [u64],
    ) -> Result<(), WalkError> {
        let p = self.p;
        self.reachability()?;
        let mut flat_read = |w: &mut Self, f: u32| -> Result<(), WalkError> {
            let fr = p.flat[f as usize];
            if fr.word == INVALID {
                return Err(WalkError::Failed("flat word out of range"));
            }
            match w.get(fr.value) {
                Some(v) => flat[fr.word as usize] = v as u32,
                None if fr.branch_only => {}
                None => return Err(WalkError::Failed("flat word unknown")),
            }
            Ok(())
        };
        if p.blocks.is_empty() {
            for f in 0..p.flat.len() as u32 {
                flat_read(self, f)?;
            }
        } else {
            for (bi, b) in p.blocks.iter().enumerate() {
                if self.reach[bi] == 0 {
                    continue;
                }
                for &f in b.flat.get(&p.lists) {
                    flat_read(self, f)?;
                }
            }
        }
        let listed = |r: Range, reach: &[u8]| -> u8 {
            if r.len == 0 {
                1
            } else {
                r.get(&p.lists)
                    .iter()
                    .fold(0, |a, &b| a | reach[b as usize])
            }
        };
        for (k, s) in p.sources.iter().enumerate() {
            active[k] = listed(s.blocks, self.reach);
        }
        for (k, r) in p.image_blocks.iter().enumerate() {
            active[p.sources.len() + k] = listed(*r, self.reach);
        }
        for (k, s) in p.sources.iter().enumerate() {
            if s.gates.len == 0 || !self.gate_open(s.gates, active) {
                continue;
            }
            let mut ok = true;
            for (w, &o) in s.words.iter().enumerate().take(s.count as usize) {
                match self.get(o) {
                    Some(v) => desc[k][w] = v as u32,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            known[k] = ok;
        }
        for (k, o) in p.outputs.iter().enumerate() {
            if o.gates.len == 0 || !self.gate_open(o.gates, active) {
                continue;
            }
            if let Some(v) = self.get(o.value) {
                outputs[k] = v & 0xffff_ffff;
            }
        }
        Ok(())
    }
}

fn f(v: u64) -> f32 {
    f32::from_bits(v as u32)
}

/// Strict operations, bit-exact with the reference's x86 sequences (EmitStrict).
pub(crate) fn alu(op: AluOp, a: [u64; 4]) -> Option<u64> {
    use AluOp::*;
    let (x, y) = (a[0], a[1]);
    let (x32, y32) = (x as u32, y as u32);
    let z = |v: u32| Some(u64::from(v));
    let b = |c: bool| Some(u64::from(c));
    match op {
        ConstructU64 => Some(x | (y << 32)),
        ExtractLo => z(x32),
        ExtractHi => z((x >> 32) as u32),
        IAdd32 => z(x32.wrapping_add(y32)),
        IAdd64 => Some(x.wrapping_add(y)),
        ISub32 => z(x32.wrapping_sub(y32)),
        ISub64 => Some(x.wrapping_sub(y)),
        IMul32 => z(x32.wrapping_mul(y32)),
        UMulHi => Some(x.wrapping_mul(y) >> 32),
        UMin32 => z(x32.min(y32)),
        UMax32 => z(x32.max(y32)),
        SMin32 => z((x32 as i32).min(y32 as i32) as u32),
        SMax32 => z((x32 as i32).max(y32 as i32) as u32),
        CvtF32FromU32 => z(((x as i64) as f32).to_bits()),
        CvtU32FromF32 => {
            let v = f(x);
            // ucomiss v, 0; jbe -> 0 (also NaN); v >= 2^32 -> max; else truncation.
            if v.is_nan() || v <= 0.0 {
                Some(0)
            } else if v >= 4_294_967_296.0 {
                z(u32::MAX)
            } else {
                Some(v as u64)
            }
        }
        CvtS32FromF32 => {
            let v = f(x);
            if v.is_nan() {
                Some(0)
            } else if v >= 2_147_483_648.0 {
                z(i32::MAX as u32)
            } else if v < -2_147_483_648.0 {
                z(0x8000_0000)
            } else {
                z(v as i32 as u32)
            }
        }
        FMul32 => z((f(x) * f(y)).to_bits()),
        FTrunc32 => {
            let v = f(x);
            if v.is_nan() {
                z(x32 | 0x0040_0000)
            } else {
                z(v.trunc().to_bits())
            }
        }
        FRcpPow2 => {
            if x32 & 0x807f_ffff != 0 {
                return None;
            }
            let e = x32 >> 23;
            if e == 0 || e >= 254 {
                return None;
            }
            z((254 - e) << 23)
        }
        FIsNan32 => b((x32 & 0x7fff_ffff) > 0x7f80_0000),
        FLe32 { flush } | FGe32 { flush } => {
            let fl = |v: u32| {
                if flush && (v & 0x7fff_ffff) < 0x0080_0000 {
                    v & 0x8000_0000
                } else {
                    v
                }
            };
            let (p, q) = (f32::from_bits(fl(x32)), f32::from_bits(fl(y32)));
            b(if matches!(op, FLe32 { .. }) {
                p <= q
            } else {
                p >= q
            })
        }
        And32 => z(x32 & y32),
        And64 => Some(x & y),
        Or32 => z(x32 | y32),
        Xor32 => z(x32 ^ y32),
        Not32 => z(!x32),
        Shl32 => z(x32.wrapping_shl(y32 & 31)),
        Shl64 => Some(x.wrapping_shl(y as u32 & 63)),
        Shr32 => z(x32.wrapping_shr(y32 & 31)),
        Shr64 => Some(x.wrapping_shr(y as u32 & 63)),
        Sar32 => z(((x32 as i32) >> (y32 & 31)) as u32),
        Sar64 => Some(((x as i64) >> (y as u32 & 63)) as u64),
        BfeU | BfeS => {
            let (off, width) = (y, a[2]);
            if off.wrapping_add(width) > 32 {
                return None;
            }
            let mask = (1u64 << (width as u32 & 63)).wrapping_sub(1);
            let mut r = x.wrapping_shr(off as u32 & 63) & mask;
            if op == BfeS {
                let bit = (width as u32).wrapping_sub(1) & 63;
                if (r >> bit) & 1 != 0 {
                    r = (r | !mask) & 0xffff_ffff;
                }
            }
            Some(r)
        }
        Bfi => {
            let (ins, off, width) = (y, a[2], a[3]);
            if off.wrapping_add(width) > 32 {
                return None;
            }
            let sh = off as u32 & 63;
            let mask = (1u64 << (width as u32 & 63))
                .wrapping_sub(1)
                .wrapping_shl(sh);
            let r = (x & !mask) | (ins.wrapping_shl(sh) & mask);
            Some(r & 0xffff_ffff)
        }
        Eq32 => b(x32 == y32),
        Ne32 => b(x32 != y32),
        Eq64 => b(x == y),
        Ne64 => b(x != y),
        UGt32 => b(x32 > y32),
        SGe32 => b(x32 as i32 >= y32 as i32),
        LXor => b((x != 0) ^ (y != 0)),
        LNot => b(x == 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alu_edges() {
        assert_eq!(alu(AluOp::BfeU, [0xff00, 8, 8, 0]), Some(0xff));
        assert_eq!(alu(AluOp::BfeS, [0x80, 0, 8, 0]), Some(0xffff_ff80));
        assert_eq!(alu(AluOp::BfeU, [1, 30, 3, 0]), None);
        assert_eq!(alu(AluOp::Bfi, [0xffff_ffff, 0, 4, 8]), Some(0xffff_f00f));
        assert_eq!(
            alu(AluOp::CvtU32FromF32, [f32::NAN.to_bits() as u64, 0, 0, 0]),
            Some(0)
        );
        assert_eq!(
            alu(AluOp::CvtU32FromF32, [5e9f32.to_bits() as u64, 0, 0, 0]),
            Some(u32::MAX as u64)
        );
        assert_eq!(
            alu(AluOp::CvtS32FromF32, [(-3e9f32).to_bits() as u64, 0, 0, 0]),
            Some(0x8000_0000)
        );
        assert_eq!(
            alu(AluOp::FRcpPow2, [4.0f32.to_bits() as u64, 0, 0, 0]),
            Some(0.25f32.to_bits() as u64)
        );
        assert_eq!(alu(AluOp::Shl32, [1, 33, 0, 0]), Some(2));
        assert_eq!(
            alu(AluOp::UMulHi, [0xffff_ffff, 0xffff_ffff, 0, 0]),
            Some(0xffff_fffe)
        );
    }
}
