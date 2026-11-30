// GPL-2.0-only. BVH walk recognition (analysis only, nothing is rewritten).
//
// A guest ray walk is an ordinary shader loop around IMAGE_BVH_INTERSECT_RAY /
// IMAGE_BVH64_INTERSECT_RAY (`IrOp::BvhIntersectRay`) or IMAGE_BVH8_INTERSECT_RAY
// (`IrOp::Bvh8IntersectRay`, whose node is an offset from a 64-bit base and which also rewrites
// the ray registers for an instance node, Memory.cpp:918-938): each iteration intersects the ray with one
// node and the next node pointer comes from that result, either directly (the child pointers the
// instruction returns, `bvh_intersect` in spirvEmitterBvh.cpp:245-353) or through a short stack
// the loop pushes the children to and pops the next node from (LDS, DS_BVH_STACK_PUSH8_POP1, or
// memory on overflow). This pass finds, for every intersect, the loop that carries its node pointer
// that way, and describes the walk: how the recurrence closes, whether the ray inputs change per
// iteration, and which hit outputs the loop carries or hands out. It is the step-1 analysis for
// mapping whole walks to ray queries (cf. the reference's RayQueryTraversal.cpp, which matches far
// narrower forms).
//
// Loops are natural loops of the IR CFG (back edges to a dominating header). Data slices follow
// value operands only: the EXEC/lane condition of `Select` (and the EXEC operand of an
// intersect) is not followed, because every VALU register write is `Select(exec, new, old)`
// (Translate.cpp:325-338) and following the mask would tie every loop value to every compare.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::ir::{IrInst, IrOp, IrProgram, IrTerminator};
use crate::types::{BlockId, ValueId};

/// How the next node pointer depends on the intersect result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Recurrence {
    /// The back-edge node value is computed from the intersect result in registers.
    Direct,
    /// Popped from LDS that the loop pushes intersect results to.
    LdsStack,
    /// Popped by DS_BVH_STACK_PUSH8_POP1 from the intersect results it pushes.
    BvhStackOp,
    /// Read from memory (buffer or device address) that the loop writes intersect results to.
    Memory,
}

/// Whether an input of the intersect changes across iterations of the walk loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum InputClass {
    /// A function of values fixed for the whole loop.
    Invariant,
    /// Depends on a value the loop carries (e.g. a ray moved into object space per instance,
    /// or the closest hit distance so far).
    LoopCarried,
}

/// Ray inputs of one intersect (each the worst class of its components). BVH8 has no inverse
/// direction operand (the intersection derives it from the direction), so its `inv_dir` is the
/// class of `dir`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RayInputs {
    pub extent: InputClass,
    pub origin: InputClass,
    pub dir: InputClass,
    pub inv_dir: InputClass,
}

/// A recognised walk loop around one intersect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalkLoop {
    /// Loop header block.
    pub header: BlockId,
    /// Blocks in the loop.
    pub blocks: usize,
    /// Loops the header sits in (1 = outermost).
    pub depth: u32,
    /// How many loops out from the innermost loop around the intersect the walk loop is
    /// (0 = the innermost loop).
    pub enclosing_steps: u32,
    /// The header phi that carries the node pointer.
    pub node_phi: ValueId,
    /// `Direct` when an intersect result reaches the node in registers, else the stack class.
    pub recurrence: Recurrence,
    /// The memory (stack) class that also feeds the node pointer, if any.
    pub stack: Option<Recurrence>,
    pub ray: RayInputs,
    /// Result dwords read (bit i: dword i; BVH8 results have 17 dwords).
    pub hit_channels: u32,
    /// Header phis (other than the node phi) whose back-edge value depends on the result: the
    /// hit state the loop carries (closest t, primitive, ...).
    pub hit_state_phis: u32,
    /// A value derived from the result is used outside the loop.
    pub hit_escapes: bool,
}

impl WalkLoop {
    /// Short class for aggregate counts: recurrence, nesting, ray class.
    pub fn summary_class(&self) -> String {
        let ray = if [self.ray.origin, self.ray.dir, self.ray.inv_dir].contains(&InputClass::LoopCarried) {
            "ray carried"
        } else {
            "ray invariant"
        };
        let nest = if self.enclosing_steps == 0 { "innermost loop" } else { "enclosing loop" };
        let stack = self.stack.map_or(String::new(), |s| format!(" + {s:?}"));
        format!("{:?}{stack}, {nest}, {ray}", self.recurrence)
    }
}

/// Why an intersect is not in a recognised walk loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NotWalkReason {
    /// The intersect is not inside any loop.
    NotInLoop,
    /// The node pointer does not depend on any value a surrounding loop carries.
    NodeNotLoopCarried,
    /// The node pointer is loop-carried, but no carried value is fed by an intersect result
    /// (directly or through a stack the loop writes).
    NoNodeRecurrence,
}

impl fmt::Display for NotWalkReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotInLoop => "not in a loop",
            Self::NodeNotLoopCarried => "node pointer not loop-carried",
            Self::NoNodeRecurrence => "node pointer not fed by an intersect result",
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WalkStatus {
    Recognised(WalkLoop),
    NotRecognised(NotWalkReason),
}

/// One intersect instruction of the program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntersectSite {
    pub value: ValueId,
    pub block: BlockId,
    pub is_bvh8: bool,
    pub status: WalkStatus,
}

impl fmt::Display for IntersectSite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{} in b{}: ", self.value.0, self.block.0)?;
        match &self.status {
            WalkStatus::NotRecognised(r) => write!(f, "not recognised ({r})"),
            WalkStatus::Recognised(w) => write!(
                f,
                "walk loop b{} ({} blocks, depth {}, +{} out), node %{}, {:?} stack {:?}, ray extent/origin/dir/inv {:?}/{:?}/{:?}/{:?}, hit dwords {:#x}, hit state phis {}, escapes {}",
                w.header.0,
                w.blocks,
                w.depth,
                w.enclosing_steps,
                w.node_phi.0,
                w.recurrence,
                w.stack,
                w.ray.extent,
                w.ray.origin,
                w.ray.dir,
                w.ray.inv_dir,
                w.hit_channels,
                w.hit_state_phis,
                w.hit_escapes
            ),
        }
    }
}

/// Every intersect of a program, in block order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BvhWalkReport {
    pub sites: Vec<IntersectSite>,
}

impl BvhWalkReport {
    pub fn recognised(&self) -> usize {
        self.sites.iter().filter(|s| matches!(s.status, WalkStatus::Recognised(_))).count()
    }

    /// Distinct walk loops (headers) among the recognised sites.
    pub fn walk_loops(&self) -> usize {
        self.sites
            .iter()
            .filter_map(|s| match &s.status {
                WalkStatus::Recognised(w) => Some(w.header),
                WalkStatus::NotRecognised(_) => None,
            })
            .collect::<BTreeSet<_>>()
            .len()
    }
}

/// What feeds a carried value: an intersect result in registers, and/or a memory read of a
/// stack the loop writes intersect results to.
#[derive(Clone, Copy, Debug, Default)]
struct Feed {
    direct: bool,
    stack: Option<Recurrence>,
}

impl Feed {
    const fn any(self) -> bool {
        self.direct || self.stack.is_some()
    }
}

struct Loop {
    header: usize,
    body: BTreeSet<usize>,
    /// Predecessors of the header inside the loop (latches).
    latches: Vec<usize>,
}

struct Ctx<'a> {
    ir: &'a IrProgram,
    /// value -> (block index, instruction)
    defs: BTreeMap<ValueId, (usize, &'a IrInst)>,
    /// value -> users (block index, instruction)
    users: BTreeMap<ValueId, Vec<(usize, &'a IrInst)>>,
    /// block id -> index
    index: BTreeMap<BlockId, usize>,
    loops: Vec<Loop>,
}

/// Value operands, without the condition of a `Select` or the EXEC of an intersect (see the
/// module comment).
fn data_operands(op: &IrOp, mut f: impl FnMut(ValueId)) {
    match op {
        IrOp::Select { if_true, if_false, .. } => {
            f(*if_true);
            f(*if_false);
        }
        IrOp::BvhIntersectRay { exec, .. } | IrOp::Bvh8IntersectRay { exec, .. } => op.for_each_operand(|v| {
            if v != *exec {
                f(v);
            }
        }),
        _ => op.for_each_operand(f),
    }
}

/// The inputs of an intersect the walk analysis classifies.
struct IntersectInputs {
    /// Values the next node comes through: the node pointer (4-wide), or the node and the
    /// 64-bit base (BVH8).
    node: Vec<ValueId>,
    extent: ValueId,
    origin: [ValueId; 3],
    dir: [ValueId; 3],
    inv_dir: [ValueId; 3],
    is_bvh8: bool,
}

fn intersect_inputs(op: &IrOp) -> Option<IntersectInputs> {
    match *op {
        IrOp::BvhIntersectRay { node_ptr_lo, node_ptr_hi, ray_extent, ray_origin, ray_dir, ray_inv_dir, .. } => Some(IntersectInputs {
            node: vec![node_ptr_lo, node_ptr_hi],
            extent: ray_extent,
            origin: ray_origin,
            dir: ray_dir,
            inv_dir: ray_inv_dir,
            is_bvh8: false,
        }),
        IrOp::Bvh8IntersectRay { base, extent, origin, dir, node, .. } => Some(IntersectInputs {
            node: vec![node, base[0], base[1]],
            extent,
            origin,
            dir,
            inv_dir: dir,
            is_bvh8: true,
        }),
        _ => None,
    }
}

/// Address operands of a memory read ([`read_class`]).
fn address_operands(op: &IrOp, mut f: impl FnMut(ValueId)) {
    match op {
        IrOp::SharedLoad { byte_offset } | IrOp::SharedAtomic { byte_offset, .. } | IrOp::SharedAtomic64 { byte_offset, .. } => f(*byte_offset),
        IrOp::DsBvhStackPushPop { addr, .. } => f(*addr),
        IrOp::DeviceAddrLoad { addr_lo, addr_hi, .. } | IrOp::DeviceAddrLoadSubword { addr_lo, addr_hi, .. } => {
            f(*addr_lo);
            f(*addr_hi);
        }
        IrOp::BufferLoad { dword_offset, .. } => f(*dword_offset),
        _ => op.for_each_operand(f),
    }
}

/// Values a memory write puts into memory (not its address), `None` for non-writes.
fn stored_values(op: &IrOp) -> Option<Vec<ValueId>> {
    match op {
        IrOp::SharedStore { value, .. } | IrOp::SharedAtomic { value, .. } => Some(vec![*value]),
        IrOp::DsBvhStackPushPop { data0, data1, .. } => Some(vec![*data0, *data1]),
        IrOp::DeviceAddrStore { values, .. } | IrOp::BufferStore { values, .. } => Some(values.clone()),
        IrOp::DeviceAddrStoreSubword { .. } | IrOp::BufferStoreSubword { .. } | IrOp::SharedAtomic64 { .. } => {
            let mut v = Vec::new();
            op.for_each_operand(|x| v.push(x));
            Some(v)
        }
        _ => None,
    }
}

/// The recurrence class of a memory read, `None` for non-reads.
fn read_class(op: &IrOp) -> Option<Recurrence> {
    match op {
        IrOp::SharedLoad { .. } | IrOp::SharedAtomic { .. } | IrOp::SharedAtomic64 { .. } => Some(Recurrence::LdsStack),
        IrOp::DsBvhStackPushPop { .. } => Some(Recurrence::BvhStackOp),
        IrOp::DeviceAddrLoad { .. } | IrOp::DeviceAddrLoadSubword { .. } | IrOp::BufferLoad { .. } => Some(Recurrence::Memory),
        _ => None,
    }
}

fn successors(t: &IrTerminator) -> Vec<BlockId> {
    match t {
        IrTerminator::Branch(b) => vec![*b],
        IrTerminator::CondBranch { true_bb, false_bb, .. } => vec![*true_bb, *false_bb],
        IrTerminator::Return => Vec::new(),
    }
}

impl<'a> Ctx<'a> {
    fn new(ir: &'a IrProgram) -> Self {
        let index: BTreeMap<BlockId, usize> = ir.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let mut defs = BTreeMap::new();
        let mut users: BTreeMap<ValueId, Vec<(usize, &IrInst)>> = BTreeMap::new();
        for (bi, b) in ir.blocks.iter().enumerate() {
            for inst in &b.insts {
                defs.insert(inst.id, (bi, inst));
                inst.op.for_each_operand(|v| users.entry(v).or_default().push((bi, inst)));
            }
        }
        let n = ir.blocks.len();
        let succ: Vec<Vec<usize>> = ir
            .blocks
            .iter()
            .map(|b| successors(&b.terminator).iter().filter_map(|s| index.get(s).copied()).collect())
            .collect();
        let mut preds = vec![Vec::new(); n];
        for (b, ss) in succ.iter().enumerate() {
            for &s in ss {
                preds[s].push(b);
            }
        }
        // Reachability from the entry (block 0), then iterative dominator sets.
        let mut reach = vec![false; n];
        let mut stack = vec![0usize];
        while let Some(b) = stack.pop() {
            if b < n && !reach[b] {
                reach[b] = true;
                stack.extend(succ[b].iter().copied());
            }
        }
        let all: BTreeSet<usize> = (0..n).filter(|&b| reach[b]).collect();
        let mut dom: Vec<BTreeSet<usize>> = (0..n).map(|b| if b == 0 { BTreeSet::from([0]) } else { all.clone() }).collect();
        let mut changed = n > 0;
        while changed {
            changed = false;
            for b in 1..n {
                if !reach[b] {
                    continue;
                }
                let mut it = preds[b].iter().filter(|&&p| reach[p]);
                let Some(&first) = it.next() else { continue };
                let mut d = dom[first].clone();
                for &p in it {
                    d = d.intersection(&dom[p]).copied().collect();
                }
                d.insert(b);
                if d != dom[b] {
                    dom[b] = d;
                    changed = true;
                }
            }
        }
        // Natural loops, merged per header.
        let mut by_header: BTreeMap<usize, Loop> = BTreeMap::new();
        for b in 0..n {
            if !reach[b] {
                continue;
            }
            for &h in &succ[b] {
                if !dom[b].contains(&h) {
                    continue;
                }
                let l = by_header.entry(h).or_insert_with(|| Loop { header: h, body: BTreeSet::from([h]), latches: Vec::new() });
                l.latches.push(b);
                let mut work = vec![b];
                while let Some(x) = work.pop() {
                    if l.body.insert(x) {
                        work.extend(preds[x].iter().copied().filter(|&p| reach[p]));
                    }
                }
            }
        }
        let mut loops: Vec<Loop> = by_header.into_values().collect();
        loops.sort_by_key(|l| l.body.len());
        Self { ir, defs, users, index, loops }
    }

    /// Header phis of `l` and memory reads in `l` that `roots` depend on through data operands
    /// inside the loop (header phis end the walk; values defined outside the loop are leaves).
    fn slice(&self, l: &Loop, roots: &[ValueId]) -> (BTreeSet<ValueId>, BTreeSet<ValueId>, BTreeSet<ValueId>) {
        let mut seen = BTreeSet::new();
        let mut phis = BTreeSet::new();
        let mut reads = BTreeSet::new();
        let mut work: Vec<ValueId> = roots.to_vec();
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            let Some(&(bi, inst)) = self.defs.get(&v) else { continue };
            if !l.body.contains(&bi) {
                continue;
            }
            if bi == l.header && matches!(inst.op, IrOp::Phi { .. }) {
                // a header phi whose back edges only hand its own value around is invariant
                if !self.passes_through(l, v) {
                    phis.insert(v);
                }
                continue;
            }
            if read_class(&inst.op).is_some() {
                // the value read comes from memory: follow its address only
                reads.insert(v);
                address_operands(&inst.op, |o| work.push(o));
                continue;
            }
            data_operands(&inst.op, |o| work.push(o));
        }
        (seen, phis, reads)
    }

    /// Whether every back-edge value of header phi `phi` is `phi` itself, through phis and
    /// selects inside the loop (a register the loop body only re-merges: the translator gives
    /// loop headers a phi for every register the body may write).
    fn passes_through(&self, l: &Loop, phi: ValueId) -> bool {
        let mut seen = BTreeSet::new();
        let mut work = self.back_values(l, phi);
        while let Some(v) = work.pop() {
            if v == phi || !seen.insert(v) {
                continue;
            }
            let Some(&(bi, inst)) = self.defs.get(&v) else { return false };
            if !l.body.contains(&bi) || bi == l.header {
                return false;
            }
            match &inst.op {
                IrOp::Phi { incoming } => work.extend(incoming.iter().map(|&(_, x)| x)),
                IrOp::Select { if_true, if_false, .. } => work.extend([*if_true, *if_false]),
                _ => return false,
            }
        }
        true
    }

    /// Back-edge (latch) incoming values of a header phi of `l`.
    fn back_values(&self, l: &Loop, phi: ValueId) -> Vec<ValueId> {
        let Some(&(_, inst)) = self.defs.get(&phi) else { return Vec::new() };
        let IrOp::Phi { incoming } = &inst.op else { return Vec::new() };
        incoming
            .iter()
            .filter(|(b, _)| self.index.get(b).is_some_and(|bi| l.latches.contains(bi)))
            .map(|&(_, v)| v)
            .collect()
    }

    fn intersects_in(&self, l: &Loop) -> BTreeSet<ValueId> {
        l.body
            .iter()
            .flat_map(|&bi| self.ir.blocks[bi].insts.iter())
            .filter(|i| intersect_inputs(&i.op).is_some())
            .map(|i| i.id)
            .collect()
    }

    /// Whether a slice set contains an intersect result (the op itself: extracts slice to it).
    fn has_any(set: &BTreeSet<ValueId>, targets: &BTreeSet<ValueId>) -> bool {
        set.iter().any(|v| targets.contains(v))
    }

    /// The recurrence that makes each header phi of `l` carry intersect-derived data.
    fn carried(&self, l: &Loop) -> BTreeMap<ValueId, Feed> {
        let hits = self.intersects_in(l);
        // Memory classes whose writes in this loop store intersect-derived values.
        let mut written: BTreeSet<Recurrence> = BTreeSet::new();
        for &bi in &l.body {
            for inst in &self.ir.blocks[bi].insts {
                if let Some(vals) = stored_values(&inst.op) {
                    let (seen, _, _) = self.slice(l, &vals);
                    if Self::has_any(&seen, &hits) {
                        let class = match read_class(&inst.op) {
                            Some(c) => c,
                            None => match inst.op {
                                IrOp::SharedStore { .. } => Recurrence::LdsStack,
                                _ => Recurrence::Memory,
                            },
                        };
                        written.insert(class);
                    }
                }
            }
        }
        let header_phis: Vec<ValueId> = self.ir.blocks[l.header]
            .insts
            .iter()
            .filter(|i| matches!(i.op, IrOp::Phi { .. }))
            .map(|i| i.id)
            .collect();
        let mut direct: BTreeMap<ValueId, (Feed, BTreeSet<ValueId>)> = BTreeMap::new();
        for &p in &header_phis {
            let (seen, phis, reads) = self.slice(l, &self.back_values(l, p));
            let mut feed = Feed { direct: Self::has_any(&seen, &hits), stack: None };
            for r in &reads {
                // a read counts when the loop writes intersect-derived values to that memory
                // (DS_BVH_STACK_PUSH8_POP1 pops what it pushes: its own data operands)
                if let Some(c) = self.defs.get(r).and_then(|(_, i)| read_class(&i.op)) {
                    if written.contains(&c) {
                        feed.stack = Some(feed.stack.map_or(c, |k| k.min(c)));
                    }
                }
            }
            direct.insert(p, (feed, phis));
        }
        // Chains through other carried values (node' = f(phi2), phi2' = intersect result).
        let mut out: BTreeMap<ValueId, Feed> = direct.iter().filter(|(_, (f, _))| f.any()).map(|(p, (f, _))| (*p, *f)).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for (p, (_, phis)) in &direct {
                if out.contains_key(p) {
                    continue;
                }
                if let Some(c) = phis.iter().filter(|q| *q != p).find_map(|q| out.get(q).copied()) {
                    let c = Feed { direct: c.direct || direct[p].0.direct, stack: direct[p].0.stack.or(c.stack) };
                    out.insert(*p, c);
                    changed = true;
                }
            }
        }
        out
    }

    fn class_of(&self, l: &Loop, v: ValueId) -> InputClass {
        let (_, phis, _) = self.slice(l, &[v]);
        if phis.is_empty() { InputClass::Invariant } else { InputClass::LoopCarried }
    }

    fn worst(&self, l: &Loop, vs: &[ValueId]) -> InputClass {
        vs.iter().map(|&v| self.class_of(l, v)).max().unwrap_or(InputClass::Invariant)
    }

    /// Hit outputs: dwords read, header phis fed, uses outside the loop.
    fn hit_outputs(&self, l: &Loop, result: ValueId, node_phi: ValueId) -> (u32, u32, bool) {
        let mut channels = 0u32;
        let mut seen = BTreeSet::new();
        let mut work = vec![result];
        let mut escapes = false;
        let mut fed: BTreeSet<ValueId> = BTreeSet::new();
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            for &(bi, inst) in self.users.get(&v).map(Vec::as_slice).unwrap_or(&[]) {
                if v == result {
                    if let IrOp::ExtractElement { index, .. } | IrOp::Bvh8Extract { index, .. } = inst.op {
                        channels |= 1u32 << index.min(31);
                    }
                }
                // a Select's condition is not data (module comment)
                if let IrOp::Select { cond, if_true, if_false } = inst.op {
                    if cond == v && if_true != v && if_false != v {
                        continue;
                    }
                }
                if !l.body.contains(&bi) {
                    escapes = true;
                    continue;
                }
                if bi == l.header && matches!(inst.op, IrOp::Phi { .. }) {
                    if self.back_values(l, inst.id).contains(&v) {
                        fed.insert(inst.id);
                    }
                    continue;
                }
                work.push(inst.id);
            }
        }
        fed.remove(&node_phi);
        (channels, fed.len() as u32, escapes)
    }

    fn site(&self, bi: usize, inst: &IrInst) -> WalkStatus {
        let Some(input) = intersect_inputs(&inst.op) else {
            return WalkStatus::NotRecognised(NotWalkReason::NotInLoop);
        };
        let around: Vec<&Loop> = self.loops.iter().filter(|l| l.body.contains(&bi)).collect();
        if around.is_empty() {
            return WalkStatus::NotRecognised(NotWalkReason::NotInLoop);
        }
        let mut node_carried = false;
        for (steps, l) in around.iter().enumerate() {
            let (_, node_phis, _) = self.slice(l, &input.node);
            if node_phis.is_empty() {
                continue;
            }
            node_carried = true;
            let carried = self.carried(l);
            let Some((&node_phi, &feed)) = node_phis.iter().find_map(|p| carried.get_key_value(p)) else { continue };
            let recurrence = if feed.direct { Recurrence::Direct } else { feed.stack.unwrap_or(Recurrence::Memory) };
            let (hit_channels, hit_state_phis, hit_escapes) = self.hit_outputs(l, inst.id, node_phi);
            let depth = self.loops.iter().filter(|o| o.body.contains(&l.header)).count() as u32;
            return WalkStatus::Recognised(WalkLoop {
                header: self.ir.blocks[l.header].id,
                blocks: l.body.len(),
                depth,
                enclosing_steps: steps as u32,
                node_phi,
                recurrence,
                stack: feed.stack,
                ray: RayInputs {
                    extent: self.class_of(l, input.extent),
                    origin: self.worst(l, &input.origin),
                    dir: self.worst(l, &input.dir),
                    inv_dir: self.worst(l, &input.inv_dir),
                },
                hit_channels,
                hit_state_phis,
                hit_escapes,
            });
        }
        WalkStatus::NotRecognised(if node_carried { NotWalkReason::NoNodeRecurrence } else { NotWalkReason::NodeNotLoopCarried })
    }
}

/// Finds the walk loop of every BVH intersect in `ir`.
pub fn analyze_bvh_walks(ir: &IrProgram) -> BvhWalkReport {
    let ctx = Ctx::new(ir);
    let mut sites = Vec::new();
    for (bi, b) in ir.blocks.iter().enumerate() {
        for inst in &b.insts {
            if let Some(input) = intersect_inputs(&inst.op) {
                sites.push(IntersectSite { value: inst.id, block: b.id, is_bvh8: input.is_bvh8, status: ctx.site(bi, inst) });
            }
        }
    }
    BvhWalkReport { sites }
}
