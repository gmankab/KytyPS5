//! The compiled executor: a [`Program`] lowered once into a compact form (every operand a slot
//! index, nodes with inline arguments and typed load kinds, the walk body's lists flattened and
//! its gates pre-resolved), executed with the same semantics as [`crate::exec`] (results, load
//! order and failures are identical; the parity example and the tests compare both).
//!
//! Slots: `0` unknown, `1` shader base, then the constants, then the user-data words the program
//! reads, then one slot per node. Constants and user data are written once per walk; only node
//! states are reset.

use crate::exec::{
    Inputs, KNOWN, PHI_FIRST, RUNNING, UNEVALUATED, WalkContext, WalkError, WalkMemory,
    WalkOutput, WalkStats, alu, resize,
};
use crate::materialize::{self, Env};
use crate::program::{AluOp, GATE_ALWAYS, INVALID, LoadKind, Op, Operand, Program, Range};
use std::collections::HashMap;

const UNKNOWN_SLOT: u32 = 0;
const BASE_SLOT: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum K {
    Alias,
    Phi,
    Select,
    ULt,
    ULe,
    And,
    Or,
    LoadAddress,
    LoadScalar,
    LoadVectorGuard,
    LoadVector,
    Alu(AluOp),
}

/// One node: kind, argument count, immediate (load offset or Phi predecessor start), inline
/// argument slots (Phi arguments live in `phi_args`).
#[derive(Clone, Copy, Debug)]
struct N {
    k: K,
    n: u32,
    imm: i64,
    a: [u32; 6],
}

#[derive(Clone, Copy, Debug)]
enum Gate {
    Never,
    Always,
    One(u32),
    Any(Range),
}

#[derive(Clone, Copy, Debug)]
struct Blk {
    /// condition: `Some(k)` fixed successor index, else `cond` slot (UNKNOWN_SLOT: both)
    fixed: Option<u8>,
    cond: u32,
    succ: Range,
    rechecks: Range,
    flat: Range,
    /// successors after this block without Phi rechecks (reaching them only sets their byte),
    /// and the others in successor order
    simple: Range,
    complex: Range,
}

#[derive(Clone, Copy, Debug)]
struct FlatW {
    word: u32,
    slot: u32,
    branch_only: bool,
}

/// A program lowered for the compiled executor. Build once per program ([`Fast::new`]).
#[derive(Clone, Debug)]
pub struct Fast {
    pub program: Program,
    node_base: u32,
    consts: Vec<u64>,
    /// initial cells below `node_base` (unknown, base, constants, user data)
    prefix: Vec<Cell>,
    /// user-data index of each user-data slot
    ud: Vec<u32>,
    nodes: Vec<N>,
    phi_args: Vec<u32>,
    phi_blocks: Vec<u32>,
    blocks: Vec<Blk>,
    /// successors, rechecks (node indices), block lists, gate lists
    lists: Vec<u32>,
    flat: Vec<FlatW>,
    /// per source then per image: blocks listing it (empty: always active)
    listed_some: Vec<(u32, Range)>,
    gated_src: Vec<u32>,
    gated_out: Vec<u32>,
    src_gate: Vec<Gate>,
    src_words: Vec<[u32; 8]>,
    src_count: Vec<u32>,
    out_gate: Vec<Gate>,
    out_slot: Vec<u32>,
    calls: Vec<[u32; 2]>,
}

impl Fast {
    /// Lowers a validated program.
    #[allow(clippy::needless_range_loop)]
    pub fn new(p: Program) -> Self {
        let mut consts: Vec<u64> = Vec::new();
        let mut cidx: HashMap<u64, u32> = HashMap::new();
        let ud: Vec<u32> = p.user_data_used();
        let nc_guess = {
            let mut set = std::collections::HashSet::new();
            let mut add = |o: &Operand| {
                if let Operand::Const(c) = o {
                    set.insert(*c);
                }
            };
            p.operands.iter().for_each(&mut add);
            p.blocks.iter().for_each(|b| add(&b.condition));
            p.flat.iter().for_each(|f| add(&f.value));
            p.sources.iter().for_each(|s| s.words.iter().for_each(&mut add));
            p.outputs.iter().for_each(|o| add(&o.value));
            p.call_targets.iter().flatten().for_each(&mut add);
            let mut v: Vec<u64> = set.into_iter().collect();
            v.sort_unstable();
            v
        };
        for c in nc_guess {
            cidx.insert(c, consts.len() as u32);
            consts.push(c);
        }
        let ud_base = 2 + consts.len() as u32;
        let node_base = ud_base + ud.len() as u32;
        let slot = |o: Operand| -> u32 {
            match o {
                Operand::Unknown => UNKNOWN_SLOT,
                Operand::ShaderBase => BASE_SLOT,
                Operand::Const(c) => 2 + cidx[&c],
                Operand::UserData(i) => ud_base + ud.binary_search(&i).unwrap_or(0) as u32,
                Operand::Node(i) => node_base + i,
            }
        };
        let mut phi_args = Vec::new();
        let mut nodes = Vec::with_capacity(p.nodes.len());
        for nd in &p.nodes {
            let args = &p.operands[nd.args as usize..(nd.args + nd.nargs) as usize];
            let mut a = [UNKNOWN_SLOT; 6];
            let mut imm = 0i64;
            let k = match nd.op {
                Op::Alias => K::Alias,
                Op::Phi { pred } => {
                    imm = i64::from(pred);
                    a[0] = phi_args.len() as u32;
                    phi_args.extend(args.iter().map(|&o| slot(o)));
                    K::Phi
                }
                Op::Select => K::Select,
                Op::ULt => K::ULt,
                Op::ULe => K::ULe,
                Op::And => K::And,
                Op::Or => K::Or,
                Op::Load { kind, offset } => {
                    imm = i64::from(offset);
                    match kind {
                        LoadKind::Address => K::LoadAddress,
                        LoadKind::ScalarBuffer => K::LoadScalar,
                        LoadKind::VectorBuffer if nd.nargs == 1 => K::LoadVectorGuard,
                        LoadKind::VectorBuffer => K::LoadVector,
                    }
                }
                Op::Alu(op) => K::Alu(op),
            };
            if k != K::Phi {
                for (j, &o) in args.iter().enumerate().take(6) {
                    a[j] = slot(o);
                }
            }
            nodes.push(N {
                k,
                n: nd.nargs,
                imm,
                a,
            });
        }
        let mut lists: Vec<u32> = Vec::new();
        let mut list = |items: &mut dyn Iterator<Item = u32>| -> Range {
            let start = lists.len() as u32;
            lists.extend(items);
            Range {
                start,
                len: lists.len() as u32 - start,
            }
        };
        let mut flat = Vec::new();
        let flat_of = |f: u32, flat: &mut Vec<FlatW>| {
            let fr = p.flat[f as usize];
            flat.push(FlatW {
                word: fr.word,
                slot: slot(fr.value),
                branch_only: fr.branch_only,
            });
        };
        let mut blocks = Vec::new();
        if p.blocks.is_empty() {
            for f in 0..p.flat.len() as u32 {
                flat_of(f, &mut flat);
            }
        } else {
            for b in &p.blocks {
                let start = flat.len() as u32;
                for &f in b.flat.get(&p.lists) {
                    flat_of(f, &mut flat);
                }
                let fr = Range {
                    start,
                    len: flat.len() as u32 - start,
                };
                let (fixed, cond) = match b.condition {
                    Operand::Const(c) => (Some(u8::from(c == 0)), UNKNOWN_SLOT),
                    o => (None, slot(o)),
                };
                blocks.push(Blk {
                    fixed,
                    cond,
                    succ: list(&mut b.successors.get(&p.lists).iter().copied()),
                    rechecks: list(&mut b.rechecks.get(&p.lists).iter().copied()),
                    flat: fr,
                    simple: Range::default(),
                    complex: Range::default(),
                });
            }
            // Marking a later block without rechecks early is invisible: only Phis read reach
            // bytes during the pass, and their predecessors all have rechecks.
            for bi in 0..blocks.len() {
                let succ: Vec<u32> = p.blocks[bi].successors.get(&p.lists).to_vec();
                let simple = |t: u32| t as usize > bi && p.blocks[t as usize].rechecks.len == 0;
                let mut s: Vec<u32> = succ.iter().copied().filter(|&t| simple(t)).collect();
                s.sort_unstable();
                s.dedup();
                blocks[bi].simple = list(&mut s.into_iter());
                blocks[bi].complex =
                    list(&mut succ.iter().copied().filter(|&t| !simple(t)));
            }
        }
        let mut listed = Vec::new();
        for s in &p.sources {
            listed.push(list(&mut s.blocks.get(&p.lists).iter().copied()));
        }
        for r in &p.image_blocks {
            listed.push(list(&mut r.get(&p.lists).iter().copied()));
        }
        let mut gate = |g: Range| -> Gate {
            let g = g.get(&p.lists);
            if g.is_empty() {
                Gate::Never
            } else if g.contains(&GATE_ALWAYS) {
                Gate::Always
            } else {
                let mut v: Vec<u32> = g.to_vec();
                v.sort_unstable();
                v.dedup();
                if v.len() == 1 {
                    Gate::One(v[0])
                } else {
                    Gate::Any(list(&mut v.into_iter()))
                }
            }
        };
        let src_gate: Vec<Gate> = p.sources.iter().map(|s| gate(s.gates)).collect();
        let out_gate: Vec<Gate> = p.outputs.iter().map(|o| gate(o.gates)).collect();
        let open = |g: &Gate| !matches!(g, Gate::Never);
        let gated_src = (0..src_gate.len() as u32)
            .filter(|&k| open(&src_gate[k as usize]))
            .collect();
        let gated_out = (0..out_gate.len() as u32)
            .filter(|&k| open(&out_gate[k as usize]))
            .collect();
        let listed_some = listed
            .iter()
            .enumerate()
            .filter(|(_, r)| r.len != 0)
            .map(|(k, r)| (k as u32, *r))
            .collect();
        let src_words = p
            .sources
            .iter()
            .map(|s| s.words.map(slot))
            .collect();
        let src_count = p.sources.iter().map(|s| s.count).collect();
        let out_slot = p.outputs.iter().map(|o| slot(o.value)).collect();
        let calls = p
            .call_targets
            .iter()
            .map(|t| [slot(t[0]), slot(t[1])])
            .collect();
        let phi_blocks = p.phi_blocks.clone();
        let mut prefix = vec![
            Cell { v: 0, st: KNOWN };
            node_base as usize
        ];
        prefix[0].st = RUNNING;
        for (k, &c) in consts.iter().enumerate() {
            prefix[2 + k].v = c;
        }
        Fast {
            node_base,
            prefix,
            consts,
            ud,
            nodes,
            phi_args,
            phi_blocks,
            blocks,
            lists,
            flat,
            listed_some,
            gated_src,
            gated_out,
            src_gate,
            src_words,
            src_count,
            out_gate,
            out_slot,
            calls,
            program: p,
        }
    }
}

type PageRef<'m> = Option<&'m [u32; 1024]>;
const TLB: usize = 8;
const LINES: usize = 8;

/// A slot: value and evaluation state (one bounds check per operand read).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Cell {
    v: u64,
    st: u8,
}

struct Run<'f, 'm, 's, const R: bool> {
    f: &'f Fast,
    mem: &'m dyn WalkMemory,
    cells: &'s mut [Cell],
    reach: &'s mut [u8],
    loads: &'s mut Vec<(u64, u32)>,
    load_nodes: &'s mut Vec<u32>,
    ranges: &'s mut Vec<(u64, u32)>,
    tlb: [(u64, PageRef<'m>); TLB],
    /// 256-byte lines copied with `read_dwords` when the memory has no page access
    line_tag: [u64; LINES],
    lines: &'s mut [[u32; 64]],
    current: u32,
    depth: u32,
    max_depth: u32,
    /// The program has enough nodes to exceed the depth bound (else the check is skipped).
    check_depth: bool,
    abort: bool,
    stats: &'s mut WalkStats,
}

impl WalkContext {
    /// Walks a compiled program; same results as [`WalkContext::walk`] on `f.program`.
    pub fn walk_fast<'c>(
        &'c mut self,
        f: &Fast,
        inputs: &Inputs<'_>,
        mem: &dyn WalkMemory,
        want_pages: bool,
    ) -> Result<WalkOutput<'c>, WalkError> {
        let p = &f.program;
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
        let nb = f.node_base as usize;
        let total = nb + f.nodes.len();
        if self.cells.len() < total {
            self.cells.resize(total, Cell::default());
        }
        let cells = &mut self.cells[..total];
        cells[..nb].copy_from_slice(&f.prefix);
        cells[1].v = inputs.shader_base;
        let ub = 2 + f.consts.len();
        for (k, &u) in f.ud.iter().enumerate() {
            cells[ub + k].v = u64::from(inputs.user_data.get(u as usize).copied().unwrap_or(0));
        }
        cells[nb..].fill(Cell::default());
        if self.lines.len() < LINES {
            self.lines.resize(LINES, [0; 64]);
        }
        let nblk = f.blocks.len();
        resize(&mut self.reach, nblk);
        self.reach[..nblk].fill(0);
        let ns = p.sources.len();
        let na = ns + p.images.len();
        resize(&mut self.active, na);
        self.flat.clear();
        self.flat.resize(p.flat_len as usize, 0);
        if self.desc.len() < ns {
            self.desc.resize(ns, [0; 8]);
            self.desc_known.resize(ns, false);
        }
        self.desc_known[..ns].fill(false);
        self.outputs.clear();
        self.outputs.resize(p.outputs.len(), u64::MAX);
        macro_rules! go {
            ($r:literal) => {{
                let mut r = Run::<$r> {
                    f,
                    mem,
                    cells,
                    reach: &mut self.reach[..nblk],
                    loads: &mut self.loads,
                    load_nodes: &mut self.load_nodes,
                    ranges: &mut self.ranges,
                    tlb: [(u64::MAX, None); TLB],
                    line_tag: [u64::MAX; LINES],
                    lines: &mut self.lines[..LINES],
                    current: 0,
                    depth: 0,
                    max_depth: self.config.max_depth,
                    check_depth: f.nodes.len() as u64 >= u64::from(self.config.max_depth),
                    abort: false,
                    stats: &mut self.stats,
                };
                let res = r.body(
                    &mut self.flat,
                    &mut self.active[..na],
                    &mut self.desc[..ns],
                    &mut self.desc_known[..ns],
                    &mut self.outputs,
                );
                if r.abort {
                    return Err(WalkError::TooDeep);
                }
                res?;
                for t in &f.calls {
                    let lo = r.get(t[0]);
                    let hi = r.get(t[1]);
                    self.calls
                        .push(lo.zip(hi).map(|(l, h)| (l & 0xffff_ffff) | (h << 32)));
                }
                if r.abort {
                    return Err(WalkError::TooDeep);
                }
            }};
        }
        let record = self.config.record_values;
        if record {
            go!(true);
        } else {
            go!(false);
        }
        // The node states as the reference executor leaves them (node_states(); recording
        // walks only).
        if record {
            self.state.clear();
            self.state
                .extend(self.cells[nb..total].iter().map(|c| c.st));
        }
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

impl<'m, const R: bool> Run<'_, 'm, '_, R> {
    #[inline(always)]
    fn get(&mut self, s: u32) -> Option<u64> {
        let s = s as usize;
        let c = self.cells[s];
        if c.st == KNOWN {
            return Some(c.v);
        }
        if c.st != UNEVALUATED {
            return None;
        }
        self.run(s);
        let c = self.cells[s];
        (c.st == KNOWN).then_some(c.v)
    }

    #[inline(never)]
    fn run(&mut self, s: usize) {
        if self.check_depth {
            self.depth += 1;
            if self.depth > self.max_depth {
                self.abort = true;
                self.cells[s].st = RUNNING;
                self.depth -= 1;
                return;
            }
            self.stats.max_depth = self.stats.max_depth.max(self.depth);
        }
        self.stats.nodes_evaluated += 1;
        self.cells[s].st = RUNNING;
        let f = self.f;
        let i = s - f.node_base as usize;
        let nd = &f.nodes[i];
        let r = if R {
            let saved = self.current;
            self.current = i as u32;
            let r = self.eval(s, nd);
            self.current = saved;
            r
        } else {
            self.eval(s, nd)
        };
        if let Some(v) = r {
            self.cells[s] = Cell { v, st: KNOWN };
        }
        if self.check_depth {
            self.depth -= 1;
        }
    }

    #[inline(always)]
    fn eval(&mut self, s: usize, nd: &N) -> Option<u64> {
        macro_rules! fetch {
            ($o:expr) => {
                match self.get($o) {
                    Some(v) => v,
                    None => return None,
                }
            };
        }
        match nd.k {
            K::Alias => Some(fetch!(nd.a[0])),
            K::Alu(op) => {
                let mut v = [0u64; 4];
                for k in 0..nd.n as usize {
                    v[k] = fetch!(nd.a[k]);
                }
                alu(op, v)
            }
            K::LoadAddress => {
                let lo = fetch!(nd.a[0]);
                let hi = fetch!(nd.a[1]);
                let off = fetch!(nd.a[2]);
                let imm = (nd.imm & !3) as u64;
                let o = u64::from(off as u32 & !3).wrapping_add(imm);
                let address = (((hi & 0xffff) << 32) | u64::from(lo as u32 & !3)).wrapping_add(o);
                if address >> 48 != 0 {
                    return None;
                }
                Some(u64::from(self.read(address)))
            }
            K::LoadScalar => {
                let w0 = fetch!(nd.a[0]);
                let w1 = fetch!(nd.a[1]);
                let off = fetch!(nd.a[2]);
                let w2 = fetch!(nd.a[3]);
                let _w3 = fetch!(nd.a[4]);
                let imm = (nd.imm & !3) as u64;
                let o = u64::from(off as u32 & !3).wrapping_add(imm);
                let address = (((w1 & 0xffff) << 32) | u64::from(w0 as u32 & !3)).wrapping_add(o);
                let stride = u64::from((w1 as u32 >> 16) & 0x3fff);
                let size = if stride != 0 {
                    w2.wrapping_mul(stride)
                } else {
                    w2
                };
                if o.wrapping_add(4) > size {
                    return Some(0);
                }
                Some(u64::from(self.read(address)))
            }
            K::LoadVectorGuard => {
                if fetch!(nd.a[0]) == 0 {
                    Some(0)
                } else {
                    None
                }
            }
            K::LoadVector => {
                if fetch!(nd.a[0]) == 0 {
                    return Some(0);
                }
                let w0 = fetch!(nd.a[1]);
                let w1 = fetch!(nd.a[2]);
                let off = fetch!(nd.a[3]);
                let w2 = fetch!(nd.a[4]);
                let w3 = fetch!(nd.a[5]) as u32;
                let imm = (nd.imm & !3) as u64;
                let o = u64::from(off as u32 & !3).wrapping_add(imm);
                let address = (((w1 & 0xffff) << 32) | u64::from(w0 as u32 & !3)).wrapping_add(o);
                let hi = (w1 as u32) >> 16;
                if hi & (1 << 15) != 0 || w3 & ((1 << 23) | 0xf000_0000) != 0 {
                    return None;
                }
                if hi & 0x3fff == 0 || w3 & (0x7f << 12) == 0 || w2 as u32 == 0 {
                    return Some(0);
                }
                let size = w2.wrapping_mul(u64::from(hi & 0x3fff));
                if o.wrapping_add(4) > size {
                    return Some(0);
                }
                Some(u64::from(self.read(address)))
            }
            K::Select => {
                let c = fetch!(nd.a[0]);
                Some(fetch!(nd.a[if c != 0 { 1 } else { 2 }]))
            }
            K::ULt | K::ULe => {
                let less = nd.k == K::ULt;
                let bound = fetch!(nd.a[0]);
                if bound as u32 == 0 {
                    return Some(u64::from(!less));
                }
                let other = fetch!(nd.a[1]) as u32;
                let b = bound as u32;
                Some(u64::from(if less { other < b } else { other >= b }))
            }
            K::And | K::Or => {
                let conj = nd.k == K::And;
                let decided = u64::from(!conj);
                let (a, b, refined) = (nd.a[0], nd.a[1], nd.a[2]);
                if let Some(av) = self.get(a) {
                    if (av == 0) == conj {
                        return Some(decided);
                    }
                    let bv = fetch!(b);
                    return Some(u64::from(bv != 0));
                }
                // `a` unknown: a constant/user-data/base `a` is never unknown, so here `a` is
                // the unknown slot or a node (may_be_unknown).
                if b != UNKNOWN_SLOT
                    && let Some(bv) = self.get(b)
                    && (bv == 0) == conj
                {
                    return Some(decided);
                }
                let rv = fetch!(refined);
                if rv != 0 {
                    return None;
                }
                Some(decided)
            }
            K::Phi => {
                let pred = nd.imm as usize;
                for k in 0..nd.n as usize {
                    let b = self.f.phi_blocks[pred + k] as usize;
                    if self.reach[b] == 0 {
                        continue;
                    }
                    let v = fetch!(self.f.phi_args[nd.a[0] as usize + k]);
                    let c = self.cells[s];
                    if c.st == RUNNING {
                        self.cells[s] = Cell { v, st: PHI_FIRST };
                    } else if v != c.v {
                        return None;
                    }
                }
                let c = self.cells[s];
                (c.st == PHI_FIRST).then_some(c.v)
            }
        }
    }

    #[inline(always)]
    fn read(&mut self, address: u64) -> u32 {
        let page = address & !0xfff;
        let idx = ((address >> 12) as usize) & (TLB - 1);
        let e = self.tlb[idx];
        let pg = if e.0 == page {
            e.1
        } else {
            self.tlb_miss(page, idx)
        };
        let v = match pg {
            Some(pg) => pg[((address & 0xfff) >> 2) as usize],
            None => self.read_line(address),
        };
        if R {
            self.loads.push((address, v));
            self.load_nodes.push(self.current);
        }
        match self.ranges.last_mut() {
            Some(r) if r.0 + u64::from(r.1) == address => r.1 += 4,
            _ => self.ranges.push((address, 4)),
        }
        v
    }

    #[inline(never)]
    fn tlb_miss(&mut self, page: u64, idx: usize) -> PageRef<'m> {
        let pg = self.mem.page(page);
        self.tlb[idx] = (page, pg);
        pg
    }

    #[cold]
    fn read_line(&mut self, address: u64) -> u32 {
        let line = address & !0xff;
        let i = ((address >> 8) as usize) & (LINES - 1);
        if self.line_tag[i] != line {
            if !self.mem.read_dwords(line, &mut self.lines[i]) {
                return self.mem.read_dword(address).unwrap_or(0);
            }
            self.line_tag[i] = line;
        }
        self.lines[i][((address & 0xff) >> 2) as usize]
    }

    fn mark(&mut self, block: usize, target: usize) -> Option<usize> {
        let f = self.f;
        let b = &f.blocks[target];
        if target > block && b.rechecks.len == 0 {
            self.reach[target] = 1;
            return None;
        }
        if self.reach[target] != 0 {
            return None;
        }
        self.reach[target] = 1;
        let nb = self.f.node_base as usize;
        for &ph in b.rechecks.get(&self.f.lists) {
            if self.cells[nb + ph as usize].st != UNEVALUATED {
                return Some(0);
            }
        }
        if target <= block {
            return Some(target + 1);
        }
        None
    }

    fn reachability(&mut self) {
        let n = self.f.blocks.len();
        if n == 0 {
            return;
        }
        self.reach[0] = 1;
        let mut block = 0usize;
        while block < n {
            if self.reach[block] == 0 {
                block += 1;
                continue;
            }
            self.stats.block_visits += 1;
            let f = self.f;
            let b = &f.blocks[block];
            let chosen = match b.fixed {
                Some(k) => Some(k as usize),
                None if b.cond == UNKNOWN_SLOT => None,
                None => self.get(b.cond).map(|v| usize::from(v == 0)),
            };
            let succ = b.succ;
            let mut jump = None;
            match chosen {
                Some(k) => {
                    let t = self.f.lists[(succ.start as usize) + k] as usize;
                    jump = self.mark(block, t);
                }
                None => {
                    let f = self.f;
                    for &t in b.simple.get(&f.lists) {
                        self.reach[t as usize] = 1;
                    }
                    for &t in b.complex.get(&f.lists) {
                        if let Some(x) = self.mark(block, t as usize) {
                            jump = Some(x);
                            break;
                        }
                    }
                }
            }
            match jump {
                None => block += 1,
                Some(0) => {
                    let nb = self.f.node_base as usize;
                    self.cells[nb..].fill(Cell::default());
                    self.loads.clear();
                    self.load_nodes.clear();
                    self.ranges.clear();
                    self.stats.restarts += 1;
                    block = 0;
                }
                Some(t) => block = t - 1,
            }
        }
    }

    #[inline]
    fn gate_open(&self, g: Gate, active: &[u8]) -> bool {
        match g {
            Gate::Never => false,
            Gate::Always => true,
            Gate::One(s) => active[s as usize] != 0,
            Gate::Any(r) => r.get(&self.f.lists).iter().any(|&s| active[s as usize] != 0),
        }
    }

    #[inline(always)]
    fn flat_read(&mut self, fw: FlatW, flat: &mut [u32]) -> Result<(), WalkError> {
        if fw.word == INVALID {
            return Err(WalkError::Failed("flat word out of range"));
        }
        match self.get(fw.slot) {
            Some(v) => flat[fw.word as usize] = v as u32,
            None if fw.branch_only => {}
            None => return Err(WalkError::Failed("flat word unknown")),
        }
        Ok(())
    }

    #[allow(clippy::needless_range_loop)]
    fn body(
        &mut self,
        flat: &mut [u32],
        active: &mut [u8],
        desc: &mut [[u32; 8]],
        known: &mut [bool],
        outputs: &mut [u64],
    ) -> Result<(), WalkError> {
        let f = self.f;
        self.reachability();
        if f.blocks.is_empty() {
            for &fw in &f.flat {
                self.flat_read(fw, flat)?;
            }
        } else {
            for (bi, b) in f.blocks.iter().enumerate() {
                if self.reach[bi] == 0 {
                    continue;
                }
                for &fw in &f.flat[b.flat.start as usize..(b.flat.start + b.flat.len) as usize] {
                    self.flat_read(fw, flat)?;
                }
            }
        }
        active.fill(1);
        for &(k, r) in &f.listed_some {
            active[k as usize] = r
                .get(&f.lists)
                .iter()
                .fold(0, |a, &b| a | self.reach[b as usize]);
        }
        for &k in &f.gated_src {
            let k = k as usize;
            if !self.gate_open(f.src_gate[k], active) {
                continue;
            }
            let mut ok = true;
            for w in 0..f.src_count[k] as usize {
                match self.get(f.src_words[k][w]) {
                    Some(v) => desc[k][w] = v as u32,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            known[k] = ok;
        }
        for &k in &f.gated_out {
            let k = k as usize;
            if !self.gate_open(f.out_gate[k], active) {
                continue;
            }
            if let Some(v) = self.get(f.out_slot[k]) {
                outputs[k] = v & 0xffff_ffff;
            }
        }
        Ok(())
    }
}
