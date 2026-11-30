// GPL-2.0-only. BVH walk recognition (analysis only, nothing is rewritten).
//
// A guest ray walk is an ordinary shader loop around IMAGE_BVH_INTERSECT_RAY /
// IMAGE_BVH64_INTERSECT_RAY (`IrOp::BvhIntersectRay`): each iteration intersects the ray with one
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
// value operands only: the EXEC/lane condition of `Select` is not followed, because every VALU
// register write is `Select(exec, new, old)` (Translate.cpp:325-338) and following the mask would
// tie every loop value to every compare.

use std::collections::BTreeSet;
use std::fmt;

use crate::ir::IrProgram;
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

/// Ray inputs of one intersect (each the worst class of its components).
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
    /// Result dwords read (bit i: dword i).
    pub hit_channels: u8,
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
    /// IMAGE_BVH8_INTERSECT_RAY: its operand layout and outputs are not modelled by the IR op.
    Bvh8NotModelled,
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
            Self::Bvh8NotModelled => "BVH8 operand layout not modelled",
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

/// Finds the walk loop of every BVH intersect in `ir` (not implemented yet).
pub fn analyze_bvh_walks(_ir: &IrProgram) -> BvhWalkReport {
    BvhWalkReport::default()
}
