//! Loop fuel: no shader module may run unbounded on a GPU, whatever its inputs.
//!
//! Translated guest shaders hold loops whose exit depends on memory (pointer chases, retry
//! loops of compare-exchange locks). With inputs that are not the guest's (stale bytes, a
//! producer that did not run) such a loop never ends: the GPU job never finishes, the OS resets
//! the card after its timeout (2 s on Windows) and the reset can take the desktop with it
//! (run B1-f1873415-a12: module e14938e8766d6d31, `node = buffer[node] >> 3` until zero).
//!
//! [`instrument`] is a SPIR-V to SPIR-V pass over a whole module (pure: no device), applied to
//! every module before the driver gets it ([`crate::vk::ShaderModule::new`]):
//! - every reachable loop (`OpLoopMerge`) gets a function-local counter (zero at function
//!   entry, never reset: it bounds the loop's iterations per function activation, re-entries
//!   included);
//! - the counter is advanced in one block of the loop that every iteration passes (it dominates
//!   every back edge) and that already ends in a conditional branch to the loop's merge block;
//!   that branch's condition is combined with "counter < cap", so a loop out of fuel leaves
//!   through its own exit edge. Where the exit branch sits inside selections (a `break` under
//!   `if`s), the counter is advanced in the block every iteration passes and the conditional
//!   branches on the way from it to the exit branch (each the only way into the next) are
//!   forced towards the exit as well. No block, edge or phi is added or changed: the module's
//!   structure is exactly the input's;
//! - with a report binding, the loop's merge block stores 1 into word 0 of a storage buffer
//!   when the cap fired (word 1 takes the store otherwise: no branch), so the host can read
//!   that a cap fired;
//! - a module the pass cannot bound is an error (the caller refuses the module): a loop
//!   without such an exit block, a cycle that is no `OpLoopMerge` loop, recursion.
//!
//! [`verify`] is the independent check (the proof the store-wide test runs on every output): it
//! parses a module from scratch and accepts it only when every reachable loop carries the fuel
//! pattern with a cap of at most the given value, and no other cycle or recursion exists.

use std::collections::{HashMap, HashSet};

/// Default iteration cap per loop and function activation.
///
/// Basis: not measured iteration counts (no module was run for it). The loop that hung a GPU
/// (e14938e8766d6d31) walks a chain inside a buffer of 1,929 elements in the recorded frame
/// (run-06); a chain without a cycle cannot be longer than its buffer, so the cap is 34 times
/// that. Whether any of the store's other loops legitimately needs more is not known: that is
/// what the report word is for (`FuelConfig::report_binding`), and [`CAP_ENV`] changes the cap.
pub const DEFAULT_CAP: u32 = 65_536;

/// Environment switch: the cap (`0` = pass off, modules go to the driver as they are).
pub const CAP_ENV: &str = "PSVI_LOOP_CAP";

/// The set-0 binding numbers of the report buffer by binding group (`Stage::binding_group`):
/// above every `NativeBinding(stage, kind)` (at most 3 * 58 + 57 = 231).
pub const REPORT_BINDING_BASE: u32 = 240;

/// Words of the report buffer: word 0 is set to 1 by a fired cap, word 1 takes the store of
/// every loop exit that did not fire.
pub const REPORT_WORDS: u32 = 2;

/// Bytes of the report buffer a host binds.
pub const REPORT_BYTES: u64 = 16;

/// Environment switch of the report (`0` = off) for hosts that bind it
/// ([`host_binds_report`]).
pub const REPORT_ENV: &str = "PSVI_LOOP_REPORT";

static REPORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A host that binds the report buffer says so here, BEFORE it creates its first shader module,
/// pipeline layout or lowering: from then on every module with loops stores into the report
/// buffer ([`apply_stage`]), every set-0 layout carries one report binding per stage
/// (`PipelineLayoutDesc::build`), and the host writes a buffer of [`REPORT_BYTES`] to each.
/// Returns whether the report is on ([`REPORT_ENV`] `0` keeps it off).
pub fn host_binds_report() -> bool {
    let on = std::env::var(REPORT_ENV).map_or(true, |v| v.trim() != "0");
    REPORT.store(on, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Whether the report is on in this process ([`host_binds_report`]).
#[must_use]
pub fn report_enabled() -> bool {
    REPORT.load(std::sync::atomic::Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuelConfig {
    /// Iterations a loop may make per function activation.
    pub cap: u32,
    /// Set-0 binding of the report buffer (`None`: caps fire without a report).
    pub report_binding: Option<u32>,
}

impl FuelConfig {
    /// The process default: [`DEFAULT_CAP`] or [`CAP_ENV`]; `None` when switched off (`0`).
    #[must_use]
    pub fn from_env() -> Option<u32> {
        match std::env::var(CAP_ENV)
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
        {
            Some(0) => None,
            Some(n) => Some(n),
            None => Some(DEFAULT_CAP),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FuelStats {
    pub functions: u32,
    /// `OpLoopMerge` instructions in the module.
    pub loops: u32,
    /// Loops that carry the fuel pattern.
    pub fueled: u32,
    /// Loops in blocks no path from their function's entry reaches (never run; left alone).
    pub unreachable: u32,
    /// Fueled loops whose exit block is the loop header itself.
    pub exit_in_header: u32,
    /// Fueled loops whose exit branch sits inside selections (more than one branch forced).
    pub nested_exit: u32,
    /// The report buffer was declared.
    pub report: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FuelError {
    #[error("malformed SPIR-V: {0}")]
    Malformed(&'static str),
    #[error(
        "loop %{header}: no block that every iteration passes ends in a conditional branch to the merge block %{merge}"
    )]
    NoExit { header: u32, merge: u32 },
    #[error("block %{block}: a cycle that is not an OpLoopMerge loop")]
    Cycle { block: u32 },
    #[error("function %{function} is recursive")]
    Recursion { function: u32 },
    #[error(
        "no 32-bit unsigned integer type for the report buffer in a SPIR-V {0}.{1} module (1.3 needed)"
    )]
    ReportVersion(u32, u32),
    #[error("loop %{header}: fuel pattern missing or wrong ({why})")]
    NotFueled { header: u32, why: &'static str },
}

mod op {
    pub const UNDEF: u32 = 1;
    pub const LINE: u32 = 8;
    pub const ENTRY_POINT: u32 = 15;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const CONSTANT: u32 = 43;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const FUNCTION_CALL: u32 = 57;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const IADD: u32 = 128;
    pub const LOGICAL_OR: u32 = 166;
    pub const LOGICAL_AND: u32 = 167;
    pub const SELECT: u32 = 169;
    pub const UGREATER_THAN: u32 = 172;
    pub const UGREATER_THAN_EQUAL: u32 = 174;
    pub const ULESS_THAN: u32 = 176;
    pub const PHI: u32 = 245;
    pub const LOOP_MERGE: u32 = 246;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const SWITCH: u32 = 251;
    pub const KILL: u32 = 252;
    pub const RETURN: u32 = 253;
    pub const RETURN_VALUE: u32 = 254;
    pub const UNREACHABLE: u32 = 255;
    pub const NO_LINE: u32 = 317;
    pub const TERMINATE_INVOCATION: u32 = 4416;
    pub const IGNORE_INTERSECTION: u32 = 4448;
    pub const TERMINATE_RAY: u32 = 4449;
    pub const EMIT_MESH_TASKS: u32 = 5294;
}

const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

fn is_terminator(o: u32) -> bool {
    matches!(
        o,
        op::BRANCH
            | op::BRANCH_CONDITIONAL
            | op::SWITCH
            | op::KILL
            | op::RETURN
            | op::RETURN_VALUE
            | op::UNREACHABLE
            | op::TERMINATE_INVOCATION
            | op::IGNORE_INTERSECTION
            | op::TERMINATE_RAY
            | op::EMIT_MESH_TASKS
    )
}

/// Opcodes of the sections before the types (capabilities .. annotations).
fn is_preamble(o: u32) -> bool {
    matches!(o, 2..=7 | 10 | 11 | 14..=17 | 71..=75 | 330..=332 | 5632 | 5633)
}

#[derive(Debug)]
struct Block {
    label: u32,
    /// Word offset of the `OpLabel`.
    start: usize,
    /// Word offset of the terminator.
    term: usize,
    /// Word offset of a merge instruction directly before the terminator.
    merge_at: Option<usize>,
    /// `OpLoopMerge`: (merge block, continue target).
    loop_merge: Option<(u32, u32)>,
    succ: Vec<usize>,
}

#[derive(Debug)]
struct Function {
    id: u32,
    start: usize,
    end: usize,
    blocks: Vec<Block>,
    calls: Vec<u32>,
    /// Immediate dominator per block (`usize::MAX`: unreachable; the entry is its own).
    idom: Vec<usize>,
}

impl Function {
    fn reachable(&self, b: usize) -> bool {
        self.idom[b] != usize::MAX
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if !self.reachable(a) || !self.reachable(b) {
            return false;
        }
        loop {
            if a == b {
                return true;
            }
            let i = self.idom[b];
            if i == b {
                return false;
            }
            b = i;
        }
    }
}

struct Module<'a> {
    w: &'a [u32],
    version: (u32, u32),
    bound: u32,
    /// Word offset of the first instruction of the type section.
    types_at: usize,
    /// Word offset of the first `OpFunction` (the module's end without functions).
    functions_at: usize,
    uint: Option<u32>,
    boolean: Option<u32>,
    entry_points: Vec<usize>,
    functions: Vec<Function>,
    /// `OpConstant` of a 32-bit unsigned type: id -> value.
    uint_consts: HashMap<u32, u32>,
}

fn inst(w: &[u32], at: usize) -> Result<(u32, usize), FuelError> {
    let x = *w.get(at).ok_or(FuelError::Malformed("truncated"))?;
    let n = (x >> 16) as usize;
    if n == 0 || at + n > w.len() {
        return Err(FuelError::Malformed("instruction length"));
    }
    Ok((x & 0xffff, n))
}

fn parse(w: &[u32]) -> Result<Module<'_>, FuelError> {
    if w.len() < 5 || w[0] != 0x0723_0203 {
        return Err(FuelError::Malformed("header"));
    }
    let mut m = Module {
        w,
        version: ((w[1] >> 16) & 0xff, (w[1] >> 8) & 0xff),
        bound: w[3],
        types_at: 0,
        functions_at: w.len(),
        uint: None,
        boolean: None,
        entry_points: Vec::new(),
        functions: Vec::new(),
        uint_consts: HashMap::new(),
    };
    let mut at = 5;
    let mut cur: Option<Function> = None;
    let mut block: Option<Block> = None;
    // Successor labels per block, resolved to indices at the function's end.
    let mut succ_labels: Vec<Vec<u32>> = Vec::new();
    while at < w.len() {
        let (o, n) = inst(w, at)?;
        let a = &w[at + 1..at + n];
        if m.types_at == 0 && !is_preamble(o) {
            m.types_at = at;
        }
        match o {
            op::ENTRY_POINT => m.entry_points.push(at),
            op::TYPE_INT if cur.is_none() && a.len() == 3 && a[1] == 32 && a[2] == 0 => {
                m.uint.get_or_insert(a[0]);
            }
            op::TYPE_BOOL if cur.is_none() && a.len() == 1 => {
                m.boolean.get_or_insert(a[0]);
            }
            op::CONSTANT if cur.is_none() && a.len() == 3 && Some(a[0]) == m.uint => {
                m.uint_consts.insert(a[1], a[2]);
            }
            op::FUNCTION => {
                if cur.is_some() || a.len() != 4 {
                    return Err(FuelError::Malformed("OpFunction"));
                }
                if m.functions.is_empty() {
                    m.functions_at = at;
                }
                cur = Some(Function {
                    id: a[1],
                    start: at,
                    end: 0,
                    blocks: Vec::new(),
                    calls: Vec::new(),
                    idom: Vec::new(),
                });
                succ_labels.clear();
            }
            op::FUNCTION_END => {
                let mut f = cur.take().ok_or(FuelError::Malformed("OpFunctionEnd"))?;
                if block.is_some() {
                    return Err(FuelError::Malformed("block without terminator"));
                }
                f.end = at + n;
                let index: HashMap<u32, usize> = f
                    .blocks
                    .iter()
                    .enumerate()
                    .map(|(i, b)| (b.label, i))
                    .collect();
                for (b, labels) in f.blocks.iter_mut().zip(&succ_labels) {
                    for l in labels {
                        // A switch contributes every operand word that names a block of the
                        // function (a superset of its targets: conservative for every check).
                        if let Some(&i) = index.get(l)
                            && !b.succ.contains(&i)
                        {
                            b.succ.push(i);
                        }
                    }
                }
                dominators(&mut f);
                m.functions.push(f);
            }
            op::LABEL => {
                if cur.is_none() || block.is_some() || a.len() != 1 {
                    return Err(FuelError::Malformed("OpLabel"));
                }
                block = Some(Block {
                    label: a[0],
                    start: at,
                    term: 0,
                    merge_at: None,
                    loop_merge: None,
                    succ: Vec::new(),
                });
            }
            op::LOOP_MERGE | op::SELECTION_MERGE => {
                let b = block
                    .as_mut()
                    .ok_or(FuelError::Malformed("merge outside a block"))?;
                b.merge_at = Some(at);
                if o == op::LOOP_MERGE {
                    if a.len() < 3 {
                        return Err(FuelError::Malformed("OpLoopMerge"));
                    }
                    b.loop_merge = Some((a[0], a[1]));
                }
            }
            op::FUNCTION_CALL => {
                if let (Some(f), true) = (cur.as_mut(), a.len() >= 3) {
                    f.calls.push(a[2]);
                }
            }
            _ if is_terminator(o) => {
                let mut b = block
                    .take()
                    .ok_or(FuelError::Malformed("terminator outside a block"))?;
                let f = cur
                    .as_mut()
                    .ok_or(FuelError::Malformed("terminator outside a function"))?;
                b.term = at;
                if b.merge_at
                    .is_some_and(|ma| ma + (w[ma] >> 16) as usize != at)
                {
                    return Err(FuelError::Malformed(
                        "merge instruction not before the terminator",
                    ));
                }
                let labels = match o {
                    op::BRANCH => a.first().copied().into_iter().collect(),
                    op::BRANCH_CONDITIONAL => {
                        if a.len() < 3 {
                            return Err(FuelError::Malformed("OpBranchConditional"));
                        }
                        vec![a[1], a[2]]
                    }
                    op::SWITCH => a.get(1..).unwrap_or(&[]).to_vec(),
                    _ => Vec::new(),
                };
                succ_labels.push(labels);
                f.blocks.push(b);
            }
            _ => {}
        }
        at += n;
    }
    if cur.is_some() {
        return Err(FuelError::Malformed("function without end"));
    }
    if m.types_at == 0 {
        m.types_at = m.functions_at;
    }
    Ok(m)
}

/// Immediate dominators (Cooper, Harvey, Kennedy) over the blocks the entry reaches.
fn dominators(f: &mut Function) {
    let n = f.blocks.len();
    f.idom = vec![usize::MAX; n];
    if n == 0 {
        return;
    }
    // Reverse postorder from block 0.
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(&mut (b, ref mut i)) = stack.last_mut() {
        if let Some(&s) = f.blocks[b].succ.get(*i) {
            *i += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            order.push(b);
            stack.pop();
        }
    }
    order.reverse();
    let mut rpo = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        rpo[b] = i;
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &b in &order {
        for &s in &f.blocks[b].succ {
            preds[s].push(b);
        }
    }
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while rpo[x] > rpo[y] {
                            x = idom[x];
                        }
                        while rpo[y] > rpo[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    f.idom = idom;
}

/// A reachable loop of a function and the block its fuel sits in.
#[derive(Debug)]
struct Loop {
    header: usize,
    merge: u32,
    /// Blocks with an edge to the header from inside the loop.
    latches: Vec<usize>,
    /// Ways out a fuel test can force, shortest first. Each is a chain of blocks that end in
    /// a conditional branch, as (block, the forced target is the TRUE one): the first block is
    /// one every iteration passes (it dominates every latch); each block's forced target is
    /// the next block, which has no other predecessor; the last block's forced target is the
    /// merge block (its other target is not).
    exits: Vec<Vec<(usize, bool)>>,
}

fn loops(m: &Module<'_>, f: &Function) -> Vec<Loop> {
    let mut out = Vec::new();
    for (h, b) in f.blocks.iter().enumerate() {
        let Some((merge, _)) = b.loop_merge else {
            continue;
        };
        if !f.reachable(h) {
            continue;
        }
        // The loop's blocks: what the header reaches without passing the merge block.
        let mut body = vec![false; f.blocks.len()];
        let mut stack = vec![h];
        body[h] = true;
        while let Some(x) = stack.pop() {
            for &s in &f.blocks[x].succ {
                if !body[s] && f.blocks[s].label != merge {
                    body[s] = true;
                    stack.push(s);
                }
            }
        }
        let latches: Vec<usize> = (0..f.blocks.len())
            .filter(|&x| body[x] && f.blocks[x].succ.contains(&h))
            .collect();
        let mut exits = Vec::new();
        for x in 0..f.blocks.len() {
            if !body[x] || !f.reachable(x) {
                continue;
            }
            let t = f.blocks[x].term;
            if m.w[t] & 0xffff != op::BRANCH_CONDITIONAL {
                continue;
            }
            let (tt, ff) = (m.w[t + 2], m.w[t + 3]);
            if (tt == merge) == (ff == merge) {
                continue;
            }
            let mut chain = vec![(x, tt == merge)];
            let mut cur = x;
            let mut ok = true;
            while !latches.iter().all(|&l| f.dominates(cur, l)) {
                // Up to the block every iteration passes: through the only predecessor, which
                // must choose `cur` by a conditional branch.
                let mut preds = (0..f.blocks.len()).filter(|&p| f.blocks[p].succ.contains(&cur));
                let (Some(p), None) = (preds.next(), preds.next()) else {
                    ok = false;
                    break;
                };
                let pt = f.blocks[p].term;
                let cl = f.blocks[cur].label;
                if cur == h
                    || !body[p]
                    || !f.reachable(p)
                    || chain.len() > f.blocks.len()
                    || m.w[pt] & 0xffff != op::BRANCH_CONDITIONAL
                    || m.w[pt + 2] == m.w[pt + 3]
                    || (m.w[pt + 2] != cl && m.w[pt + 3] != cl)
                {
                    ok = false;
                    break;
                }
                chain.push((p, m.w[pt + 2] == cl));
                cur = p;
            }
            if ok {
                chain.reverse();
                exits.push(chain);
            }
        }
        exits.sort_by_key(Vec::len);
        out.push(Loop {
            header: h,
            merge,
            latches,
            exits,
        });
    }
    out
}

/// Every cycle of the function goes through the back edge of a reachable `OpLoopMerge` loop,
/// and the call graph has no cycle.
fn check_cycles(m: &Module<'_>) -> Result<(), FuelError> {
    for f in &m.functions {
        let n = f.blocks.len();
        // 0 white, 1 on the stack, 2 done.
        let mut color = vec![0u8; n];
        let mut stack: Vec<(usize, usize)> = Vec::new();
        if n != 0 {
            stack.push((0, 0));
            color[0] = 1;
        }
        while let Some(&mut (b, ref mut i)) = stack.last_mut() {
            if let Some(&s) = f.blocks[b].succ.get(*i) {
                *i += 1;
                match color[s] {
                    0 => {
                        color[s] = 1;
                        stack.push((s, 0));
                    }
                    1 => {
                        if f.blocks[s].loop_merge.is_none() || !f.dominates(s, b) {
                            return Err(FuelError::Cycle {
                                block: f.blocks[s].label,
                            });
                        }
                    }
                    _ => {}
                }
            } else {
                color[b] = 2;
                stack.pop();
            }
        }
    }
    let index: HashMap<u32, usize> = m
        .functions
        .iter()
        .enumerate()
        .map(|(i, f)| (f.id, i))
        .collect();
    let mut color = vec![0u8; m.functions.len()];
    for root in 0..m.functions.len() {
        if color[root] != 0 {
            continue;
        }
        let mut stack = vec![(root, 0usize)];
        color[root] = 1;
        while let Some(&mut (f, ref mut i)) = stack.last_mut() {
            if let Some(c) = m.functions[f].calls.get(*i) {
                *i += 1;
                let Some(&t) = index.get(c) else {
                    return Err(FuelError::Malformed("call of an unknown function"));
                };
                match color[t] {
                    0 => {
                        color[t] = 1;
                        stack.push((t, 0));
                    }
                    1 => {
                        return Err(FuelError::Recursion {
                            function: m.functions[t].id,
                        });
                    }
                    _ => {}
                }
            } else {
                color[f] = 2;
                stack.pop();
            }
        }
    }
    Ok(())
}

fn word(opcode: u32, operands: &[u32], out: &mut Vec<u32>) {
    out.push(((operands.len() as u32 + 1) << 16) | opcode);
    out.extend_from_slice(operands);
}

/// Whether a module holds a loop (what the report binding of its layout depends on).
#[must_use]
pub fn has_loops(w: &[u32]) -> bool {
    let mut at = 5;
    while at < w.len() {
        let n = (w[at] >> 16) as usize;
        if n == 0 {
            return false;
        }
        if w[at] & 0xffff == op::LOOP_MERGE {
            return true;
        }
        at += n;
    }
    false
}

/// Gives every reachable loop of the module its fuel (the module docs). A module without
/// loops is returned as it is.
pub fn instrument(w: &[u32], cfg: &FuelConfig) -> Result<(Vec<u32>, FuelStats), FuelError> {
    let m = parse(w)?;
    check_cycles(&m)?;
    let mut stats = FuelStats {
        functions: m.functions.len() as u32,
        ..FuelStats::default()
    };
    let per_fn: Vec<Vec<Loop>> = m.functions.iter().map(|f| loops(&m, f)).collect();
    for f in &m.functions {
        stats.loops += f.blocks.iter().filter(|b| b.loop_merge.is_some()).count() as u32;
    }
    let reachable: u32 = per_fn.iter().map(|l| l.len() as u32).sum();
    stats.unreachable = stats.loops - reachable;
    if reachable == 0 {
        return Ok((w.to_vec(), stats));
    }
    let mut next = m.bound;
    let mut id = || {
        next += 1;
        next - 1
    };
    // ---- declarations (before the first function) ----
    let mut decls = Vec::new();
    let mut annots = Vec::new();
    let uint = match m.uint {
        Some(t) => t,
        None => {
            let t = id();
            word(op::TYPE_INT, &[t, 32, 0], &mut decls);
            t
        }
    };
    let boolean = match m.boolean {
        Some(t) => t,
        None => {
            let t = id();
            word(op::TYPE_BOOL, &[t], &mut decls);
            t
        }
    };
    let (c0, c1, ccap, ptr_fn) = (id(), id(), id(), id());
    word(op::CONSTANT, &[uint, c0, 0], &mut decls);
    word(op::CONSTANT, &[uint, c1, 1], &mut decls);
    word(op::CONSTANT, &[uint, ccap, cfg.cap], &mut decls);
    word(op::TYPE_POINTER, &[ptr_fn, SC_FUNCTION, uint], &mut decls);
    let report = match cfg.report_binding {
        None => None,
        Some(binding) => {
            if m.version < (1, 3) {
                return Err(FuelError::ReportVersion(m.version.0, m.version.1));
            }
            let (arr, st, ptr_st, var, ptr_word) = (id(), id(), id(), id(), id());
            word(op::TYPE_RUNTIME_ARRAY, &[arr, uint], &mut decls);
            word(op::TYPE_STRUCT, &[st, arr], &mut decls);
            word(
                op::TYPE_POINTER,
                &[ptr_st, SC_STORAGE_BUFFER, st],
                &mut decls,
            );
            word(
                op::TYPE_POINTER,
                &[ptr_word, SC_STORAGE_BUFFER, uint],
                &mut decls,
            );
            word(op::VARIABLE, &[ptr_st, var, SC_STORAGE_BUFFER], &mut decls);
            word(op::DECORATE, &[arr, 6, 4], &mut annots); // ArrayStride 4
            word(op::DECORATE, &[st, 2], &mut annots); // Block
            word(op::MEMBER_DECORATE, &[st, 0, 35, 0], &mut annots); // Offset 0
            word(op::DECORATE, &[var, 34, 0], &mut annots); // DescriptorSet 0
            word(op::DECORATE, &[var, 33, binding], &mut annots); // Binding
            stats.report = true;
            Some((var, ptr_word))
        }
    };
    // ---- per loop: the counter, the exit test, the report ----
    // Insertions before a word offset, in program order per offset.
    let mut ins: Vec<(usize, Vec<u32>)> = Vec::new();
    // Replaced condition operands: word offset -> id.
    let mut patch: Vec<(usize, u32)> = Vec::new();
    for (f, ls) in m.functions.iter().zip(&per_fn) {
        let Some(entry) = f.blocks.first() else {
            continue;
        };
        let mut vars = Vec::new();
        // Exit blocks already taken by a loop of this function (one test per block).
        let mut taken: HashSet<usize> = HashSet::new();
        for l in ls {
            let hb = &f.blocks[l.header];
            if l.latches.is_empty() {
                // No back edge: the "loop" runs its body once.
                stats.fueled += 1;
                continue;
            }
            // The header itself when it qualifies (the plain `while` shape), else the
            // shortest way out none of whose branches another loop's test already took.
            let Some(chain) = l
                .exits
                .iter()
                .find(|x| x.len() == 1 && x[0].0 == l.header)
                .or_else(|| {
                    l.exits
                        .iter()
                        .find(|x| x.iter().all(|y| !taken.contains(&y.0)))
                })
            else {
                return Err(FuelError::NoExit {
                    header: hb.label,
                    merge: l.merge,
                });
            };
            taken.extend(chain.iter().map(|x| x.0));
            if chain.len() == 1 && chain[0].0 == l.header {
                stats.exit_in_header += 1;
            }
            if chain.len() > 1 {
                stats.nested_exit += 1;
            }
            let var = id();
            word(op::VARIABLE, &[ptr_fn, var, SC_FUNCTION, c0], &mut vars);
            let (seen, n) = (id(), id());
            let mut code = Vec::new();
            word(op::LOAD, &[uint, seen, var], &mut code);
            word(op::IADD, &[uint, n, seen, c1], &mut code);
            word(op::STORE, &[var, n], &mut code);
            // Out of fuel / fuel left, defined in the first block (it dominates the others).
            let (mut out_of, mut left) = (None, None);
            if chain.iter().any(|x| x.1) {
                let t = id();
                word(
                    op::UGREATER_THAN_EQUAL,
                    &[boolean, t, seen, ccap],
                    &mut code,
                );
                out_of = Some(t);
            }
            if chain.iter().any(|x| !x.1) {
                let t = id();
                word(op::ULESS_THAN, &[boolean, t, seen, ccap], &mut code);
                left = Some(t);
            }
            for &(b, to_true) in chain {
                let eb = &f.blocks[b];
                let cond = id();
                let old = m.w[eb.term + 1];
                match (to_true, out_of, left) {
                    (true, Some(t), _) => word(op::LOGICAL_OR, &[boolean, cond, old, t], &mut code),
                    (false, _, Some(t)) => {
                        word(op::LOGICAL_AND, &[boolean, cond, old, t], &mut code)
                    }
                    _ => return Err(FuelError::Malformed("fuel test")),
                }
                ins.push((eb.merge_at.unwrap_or(eb.term), std::mem::take(&mut code)));
                patch.push((eb.term + 1, cond));
            }
            if let Some((rvar, ptr_word)) = report {
                let Some(mb) = f.blocks.iter().find(|b| b.label == l.merge) else {
                    return Err(FuelError::Malformed("merge block not in the function"));
                };
                // After the label, its phis and line info.
                let mut at = mb.start;
                loop {
                    let (_, n) = inst(m.w, at)?;
                    at += n;
                    if !matches!(m.w[at] & 0xffff, op::PHI | op::LINE | op::NO_LINE) {
                        break;
                    }
                }
                let (v, fired, idx, p) = (id(), id(), id(), id());
                let mut code = Vec::new();
                word(op::LOAD, &[uint, v, var], &mut code);
                word(op::UGREATER_THAN, &[boolean, fired, v, ccap], &mut code);
                word(op::SELECT, &[uint, idx, fired, c0, c1], &mut code);
                word(op::ACCESS_CHAIN, &[ptr_word, p, rvar, c0, idx], &mut code);
                word(op::STORE, &[p, c1], &mut code);
                ins.push((at, code));
            }
            stats.fueled += 1;
        }
        if !vars.is_empty() {
            let (_, n) = inst(m.w, entry.start)?;
            ins.push((entry.start + n, vars));
        }
    }
    ins.push((m.types_at, annots));
    ins.push((m.functions_at, decls));
    // Stable: several insertions at one offset keep their order (a block that is the exit
    // block of one loop and the merge block of another, declarations before the first function).
    ins.sort_by_key(|x| x.0);
    let mut out = Vec::with_capacity(w.len() + ins.iter().map(|x| x.1.len()).sum::<usize>() + 8);
    let mut src = w.to_vec();
    for &(at, v) in &patch {
        src[at] = v;
    }
    let mut at = 0usize;
    let mut eps = m.entry_points.iter().peekable();
    let mut k = 0usize;
    while at < src.len() {
        while k < ins.len() && ins[k].0 == at {
            out.extend_from_slice(&ins[k].1);
            k += 1;
        }
        if at < 5 {
            out.extend_from_slice(&src[..5]);
            at = 5;
            continue;
        }
        let n = (src[at] >> 16) as usize;
        if eps.peek() == Some(&&at) {
            eps.next();
            // SPIR-V 1.4+: the interface lists every global variable the entry point uses.
            if let (Some((rvar, _)), true) = (report, m.version >= (1, 4)) {
                out.push(((n as u32 + 1) << 16) | op::ENTRY_POINT);
                out.extend_from_slice(&src[at + 1..at + n]);
                out.push(rvar);
                at += n;
                continue;
            }
        }
        out.extend_from_slice(&src[at..at + n]);
        at += n;
    }
    while k < ins.len() {
        out.extend_from_slice(&ins[k].1);
        k += 1;
    }
    out[3] = next;
    Ok((out, stats))
}

/// The proof: every reachable loop of `w` carries the fuel pattern with a cap of at most
/// `max_cap`, no cycle goes around it and no function is recursive. Independent of what
/// produced `w`: an uninstrumented module with a loop fails.
pub fn verify(w: &[u32], max_cap: u32) -> Result<FuelStats, FuelError> {
    let m = parse(w)?;
    check_cycles(&m)?;
    let mut stats = FuelStats {
        functions: m.functions.len() as u32,
        ..FuelStats::default()
    };
    for f in &m.functions {
        stats.loops += f.blocks.iter().filter(|b| b.loop_merge.is_some()).count() as u32;
        let ls = loops(&m, f);
        if ls.is_empty() {
            continue;
        }
        // Per result id of the function: (opcode, operands' word offset, operand count), and
        // the block that defines it; stores and other uses of function variables.
        let mut defs: HashMap<u32, (u32, usize, usize, usize)> = HashMap::new();
        let mut fn_vars: HashSet<u32> = HashSet::new();
        let mut stores: HashMap<u32, Vec<(usize, u32)>> = HashMap::new();
        let mut other_use: HashSet<u32> = HashSet::new();
        let mut at = f.start;
        let mut bi = usize::MAX;
        while at < f.end {
            let (o, n) = inst(w, at)?;
            let a = &w[at + 1..at + n];
            match o {
                op::LABEL => {
                    bi = f
                        .blocks
                        .iter()
                        .position(|b| b.start == at)
                        .unwrap_or(usize::MAX)
                }
                op::VARIABLE if a.len() >= 3 && a[2] == SC_FUNCTION => {
                    // A fuel counter starts at zero.
                    if a.len() == 4 && m.uint_consts.get(&a[3]) == Some(&0) {
                        fn_vars.insert(a[1]);
                    }
                }
                op::LOAD
                | op::IADD
                | op::ULESS_THAN
                | op::UGREATER_THAN_EQUAL
                | op::LOGICAL_AND
                | op::LOGICAL_OR
                    if a.len() >= 3 =>
                {
                    defs.insert(a[1], (o, at + 3, n - 3, bi));
                    if o != op::LOAD {
                        other_use.extend(a[2..].iter().filter(|x| fn_vars.contains(x)));
                    }
                }
                op::STORE if a.len() >= 2 => {
                    stores.entry(a[0]).or_default().push((bi, a[1]));
                    if fn_vars.contains(&a[1]) {
                        other_use.insert(a[1]);
                    }
                }
                op::LINE | op::NO_LINE | op::UNDEF => {}
                _ => {
                    // Any other instruction that names the variable (access chains, calls,
                    // copies) could change it behind the pattern.
                    other_use.extend(a.iter().filter(|x| fn_vars.contains(x)));
                }
            }
            at += n;
        }
        let def = |id: u32, want: u32, block: usize| -> Option<&[u32]> {
            let &(o, at, n, b) = defs.get(&id)?;
            (o == want && b == block).then(|| &w[at..at + n])
        };
        for l in &ls {
            let header = f.blocks[l.header].label;
            if l.latches.is_empty() {
                stats.fueled += 1;
                continue;
            }
            let mut why = "no exit block every iteration passes";
            let mut ok = false;
            for chain in &l.exits {
                // The block every iteration passes: it holds the counter's advance and tests.
                let e = chain[0].0;
                // One operand of a combination is the fuel test (the other the loop's own):
                // the value it compares, when it is a sound test.
                let fuel_test = |t: &[u32]| -> Result<u32, &'static str> {
                    let (seen, cap) = (t[0], t[1]);
                    if m.uint_consts.get(&cap).is_none_or(|&c| c > max_cap) {
                        return Err("the cap is not a constant within the limit");
                    }
                    let Some(&[var]) = def(seen, op::LOAD, e) else {
                        return Err("the compared value is not a load in the exit block");
                    };
                    if !fn_vars.contains(&var) || other_use.contains(&var) {
                        return Err(
                            "the counter is not a zero-initialized function variable used by the pattern only",
                        );
                    }
                    // Every store to the counter advances it by one from a load of it; the
                    // exit block holds one, of the value it tests.
                    let advance = |b: usize, v: u32| {
                        def(v, op::IADD, b).is_some_and(|x| {
                            def(x[0], op::LOAD, b) == Some(&[var][..])
                                && m.uint_consts.get(&x[1]) == Some(&1)
                        })
                    };
                    let st = stores.get(&var).map_or(&[][..], Vec::as_slice);
                    if !st.iter().all(|&(b, v)| advance(b, v)) {
                        return Err("a store to the counter does not advance it");
                    }
                    if !st
                        .iter()
                        .any(|&(b, v)| b == e && def(v, op::IADD, e).is_some_and(|x| x[0] == seen))
                    {
                        return Err("the exit block does not advance the counter it tests");
                    }
                    Ok(seen)
                };
                // Every branch of the chain is forced by a test of the same counter value.
                let mut found: Result<Option<u32>, &'static str> = Ok(None);
                for &(b, to_true) in chain {
                    let cond = w[f.blocks[b].term + 1];
                    let (join, cmp) = if to_true {
                        (op::LOGICAL_OR, op::UGREATER_THAN_EQUAL)
                    } else {
                        (op::LOGICAL_AND, op::ULESS_THAN)
                    };
                    let Some(j) = def(cond, join, b) else {
                        found = Err("the exit condition is not combined with a fuel test");
                        break;
                    };
                    let mut this = Err("no fuel comparison in the exit block");
                    for t in j.iter().filter_map(|&x| def(x, cmp, e)) {
                        this = fuel_test(t);
                        if this.is_ok() {
                            break;
                        }
                    }
                    found = match (this, found) {
                        (Ok(s), Ok(None)) => Ok(Some(s)),
                        (Ok(s), Ok(Some(p))) if s == p => Ok(Some(s)),
                        (Ok(_), _) => Err("the branches of one exit test different counters"),
                        (Err(x), _) => Err(x),
                    };
                    if found.is_err() {
                        break;
                    }
                }
                match found {
                    Ok(_) => {
                        ok = true;
                        if chain.len() == 1 && e == l.header {
                            stats.exit_in_header += 1;
                        }
                        if chain.len() > 1 {
                            stats.nested_exit += 1;
                        }
                        break;
                    }
                    Err(x) => why = x,
                }
            }
            if !ok {
                return Err(FuelError::NotFueled { header, why });
            }
            stats.fueled += 1;
        }
        stats.unreachable +=
            f.blocks.iter().filter(|b| b.loop_merge.is_some()).count() as u32 - ls.len() as u32;
    }
    Ok(stats)
}

/// An upper bound of the loop iterations one invocation of any entry point of an instrumented
/// module can make with `cap` (saturating): every loop makes at most `cap` iterations per
/// activation of its function, and a function with loops calls each of its call sites at most
/// `cap` times per loop (taken for every call site of such a function, in a loop or not).
pub fn iteration_bound(w: &[u32], cap: u32) -> Result<u64, FuelError> {
    let m = parse(w)?;
    check_cycles(&m)?;
    let index: HashMap<u32, usize> = m
        .functions
        .iter()
        .enumerate()
        .map(|(i, f)| (f.id, i))
        .collect();
    fn bound(
        i: usize,
        m: &Module<'_>,
        index: &HashMap<u32, usize>,
        cap: u64,
        memo: &mut [Option<u64>],
    ) -> u64 {
        if let Some(b) = memo[i] {
            return b;
        }
        let f = &m.functions[i];
        let n = f
            .blocks
            .iter()
            .enumerate()
            .filter(|(b, x)| x.loop_merge.is_some() && f.reachable(*b))
            .count() as u64;
        let per_site = if n == 0 { 1 } else { n.saturating_mul(cap) };
        let mut total = n.saturating_mul(cap);
        for c in &f.calls {
            if let Some(&j) = index.get(c) {
                total =
                    total.saturating_add(per_site.saturating_mul(bound(j, m, index, cap, memo)));
            }
        }
        memo[i] = Some(total);
        total
    }
    let mut memo = vec![None; m.functions.len()];
    Ok((0..m.functions.len())
        .map(|i| bound(i, &m, &index, u64::from(cap), &mut memo))
        .max()
        .unwrap_or(0))
}

/// Threads of one work group of a compute module (`OpExecutionMode LocalSize`); 0 when the
/// module declares none.
#[must_use]
pub fn local_size(w: &[u32]) -> u32 {
    let mut at = 5;
    while at < w.len() {
        let n = (w[at] >> 16) as usize;
        if n == 0 || at + n > w.len() {
            break;
        }
        match w[at] & 0xffff {
            // OpExecutionMode <entry> LocalSize x y z
            16 if n == 6 && w[at + 2] == 17 => {
                return w[at + 3]
                    .saturating_mul(w[at + 4])
                    .saturating_mul(w[at + 5]);
            }
            op::FUNCTION => break,
            _ => {}
        }
        at += n;
    }
    0
}

/// The loop iterations one invocation of the module can make at most as it reaches a driver
/// in this process ([`apply`]: the cap of [`FuelConfig::from_env`]): 0 without loops,
/// `u64::MAX` when the pass is switched off or cannot bound the module.
#[must_use]
pub fn invocation_bound(w: &[u32]) -> u64 {
    if !has_loops(w) {
        return 0;
    }
    match FuelConfig::from_env() {
        Some(cap) => iteration_bound(w, cap).unwrap_or(u64::MAX),
        None => u64::MAX,
    }
}

/// What the pass did in this process ([`apply`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FuelTotals {
    /// Modules that went to a driver through [`apply`].
    pub modules: u64,
    /// Of those, modules with loops (every one capped).
    pub with_loops: u64,
    /// Loops that got the cap.
    pub loops: u64,
    /// Modules refused (never given to a driver).
    pub refused: u64,
    /// Modules that passed with the pass switched off.
    pub unprotected: u64,
}

static TOTALS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];
static ANNOUNCED: std::sync::Once = std::sync::Once::new();

/// The process totals so far (hosts log them).
#[must_use]
pub fn totals() -> FuelTotals {
    let t = |i: usize| TOTALS[i].load(std::sync::atomic::Ordering::Relaxed);
    FuelTotals {
        modules: t(0),
        with_loops: t(1),
        loops: t(2),
        refused: t(3),
        unprotected: t(4),
    }
}

/// The pass as every module meets it on its way to a driver: on unless [`CAP_ENV`] is `0`.
/// A module with loops comes back instrumented and verified ([`verify`]); a module the pass
/// cannot bound, or whose output fails the check, is an error: it never reaches a driver. The
/// first call says on stderr what is in force.
pub fn apply(w: &[u32]) -> Result<(std::borrow::Cow<'_, [u32]>, FuelStats), FuelError> {
    apply_with(w, None)
}

/// [`apply`] for a module of binding group `group` (`Stage::binding_group`): with the report on
/// ([`report_enabled`]) a fired cap stores into the report buffer at set 0, binding
/// [`REPORT_BINDING_BASE`] + `group`. A module below SPIR-V 1.3 gets the cap without the report.
pub fn apply_stage(
    w: &[u32],
    group: u32,
) -> Result<(std::borrow::Cow<'_, [u32]>, FuelStats), FuelError> {
    apply_with(w, report_enabled().then_some(REPORT_BINDING_BASE + group))
}

fn apply_with(
    w: &[u32],
    report_binding: Option<u32>,
) -> Result<(std::borrow::Cow<'_, [u32]>, FuelStats), FuelError> {
    use std::sync::atomic::Ordering::Relaxed;
    let cap = FuelConfig::from_env();
    ANNOUNCED.call_once(|| match cap {
        Some(c) => eprintln!("psvi-pipeline: loop cap {c} on every loop of every translated shader module ({CAP_ENV}; modules that cannot be capped are refused)"),
        None => eprintln!("psvi-pipeline: WARNING: {CAP_ENV}=0: translated shader loops are NOT capped; a loop that never ends hangs the GPU"),
    });
    TOTALS[0].fetch_add(1, Relaxed);
    let Some(cap) = cap else {
        TOTALS[4].fetch_add(1, Relaxed);
        return Ok((std::borrow::Cow::Borrowed(w), FuelStats::default()));
    };
    if !has_loops(w) {
        // Still no cycle of another kind and no recursion.
        let r = parse(w).and_then(|m| check_cycles(&m));
        if let Err(e) = r {
            TOTALS[3].fetch_add(1, Relaxed);
            return Err(e);
        }
        return Ok((std::borrow::Cow::Borrowed(w), FuelStats::default()));
    }
    let pass = |report_binding: Option<u32>| {
        let cfg = FuelConfig {
            cap,
            report_binding,
        };
        instrument(w, &cfg).and_then(|(out, s)| verify(&out, cap).map(|_| (out, s)))
    };
    let r = match pass(report_binding) {
        Err(FuelError::ReportVersion(..)) => pass(None),
        r => r,
    };
    match r {
        Ok((out, s)) => {
            TOTALS[1].fetch_add(1, Relaxed);
            TOTALS[2].fetch_add(u64::from(s.fueled), Relaxed);
            Ok((std::borrow::Cow::Owned(out), s))
        }
        Err(e) => {
            TOTALS[3].fetch_add(1, Relaxed);
            Err(e)
        }
    }
}

#[cfg(test)]
#[path = "fuel_tests.rs"]
mod tests;
