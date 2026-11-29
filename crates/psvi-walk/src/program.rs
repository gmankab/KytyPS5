//! The walk program: flat, compiler-independent, validated once.
//!
//! # Evaluation model
//! Values are `u64`. An [`Operand`] is unknown, a constant, a user-data dword (zero-extended), the
//! shader base, or a node. Nodes are evaluated lazily and at most once per walk; each has a state
//! (unevaluated, running/unknown, known). A node referenced while it runs reads as unknown, which is
//! how loop-carried cycles through [`Op::Phi`] terminate. The walk body runs in this order:
//! 1. reachability: block 0 is reached; blocks are visited in index order; a reached block marks
//!    the successor its condition selects (both when the condition is unknown). Newly reaching a
//!    block at or before the current one jumps back to it; newly reaching a predecessor of a Phi
//!    that was already evaluated clears all node states and the load log and restarts the pass
//!    (reach bytes are kept);
//! 2. flat words: per reached block (all flat reads when there are no blocks) in list order; an
//!    unknown value fails the walk unless the read is `branch_only` (the word then stays 0);
//! 3. activity: a source/image listed by blocks is active when one of them is reached, otherwise
//!    always;
//! 4. descriptors: a source whose gates are not empty and of which one gate source is active (or
//!    which has [`GATE_ALWAYS`]) evaluates its words in order; an unknown word leaves it unknown;
//! 5. outputs: same gating, the value truncated to 32 bits, all ones when unknown.
//!
//! Then the fixed materialization rules (`materialize`) turn sources into resources and the
//! specialization.
//!
//! # Front end B contract (what a compiler must emit)
//! One `Program` per shader stage: `nodes`/`operands` for every value the walk computes (loads with
//! their V#-word operands and constant byte offset), `blocks` only where resource use depends on a
//! uniform branch (none: one implicit always-reached region), `flat` in the module's flattened-SRT
//! word numbering, one `Source` per descriptor the module binds (4 dwords for V#/S#, 8 for T#), and
//! `buffers`/`images`/`samplers` in the module's binding order with the static facts listed on
//! [`BufferRoot`], [`ImageRoot`], [`SamplerRoot`]. Constant folding, CSE and dead-value removal are
//! the compiler's business; the executor never re-optimises.

use crate::Error;

/// Sentinel for an index that is invalid in the source plan; using it fails the walk at run time
/// (the reference fails materialization there too).
pub const INVALID: u32 = u32::MAX;
/// A gate entry that makes a source/output always evaluated.
pub const GATE_ALWAYS: u32 = u32::MAX;
/// Upper bound on node, operand and list sizes.
pub const MAX_ITEMS: usize = 1 << 20;

#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub enum Operand {
    #[default]
    Unknown,
    Const(u64),
    UserData(u32),
    ShaderBase,
    Node(u32),
}

impl Operand {
    pub fn may_be_unknown(self) -> bool {
        matches!(self, Operand::Unknown | Operand::Node(_))
    }
}

/// Strict operations (an unknown argument makes the result unknown). Names follow the
/// reference's IR opcodes; widths are explicit.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AluOp {
    /// a | b << 32
    ConstructU64,
    /// low / high 32 bits of a 64-bit value
    ExtractLo,
    ExtractHi,
    IAdd32,
    IAdd64,
    ISub32,
    ISub64,
    IMul32,
    UMulHi,
    UMin32,
    UMax32,
    SMin32,
    SMax32,
    /// u32 (as i64) -> f32 bits
    CvtF32FromU32,
    /// f32 -> u32, saturating, NaN -> 0
    CvtU32FromF32,
    /// f32 -> i32, saturating, NaN -> 0
    CvtS32FromF32,
    FMul32,
    FTrunc32,
    /// exact reciprocal of a normal positive power of two, else unknown
    FRcpPow2,
    FIsNan32,
    FLe32 {
        flush: bool,
    },
    FGe32 {
        flush: bool,
    },
    And32,
    And64,
    Or32,
    Xor32,
    Not32,
    Shl32,
    Shl64,
    Shr32,
    Shr64,
    Sar32,
    Sar64,
    /// value, offset, width (offset + width <= 32, else unknown)
    BfeU,
    BfeS,
    /// base, insert, offset, width
    Bfi,
    Eq32,
    Ne32,
    Eq64,
    Ne64,
    UGt32,
    SGe32,
    LXor,
    LNot,
}

impl AluOp {
    pub fn arity(self) -> usize {
        use AluOp::*;
        match self {
            ExtractLo | ExtractHi | CvtF32FromU32 | CvtU32FromF32 | CvtS32FromF32 | FTrunc32
            | FRcpPow2 | FIsNan32 | Not32 | LNot => 1,
            BfeU | BfeS => 3,
            Bfi => 4,
            _ => 2,
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoadKind {
    /// args: low, high, offset. Address = ((high & 0xffff) << 32 | low & !3) + (offset & !3) +
    /// `offset`; unknown when the address has bits above 47.
    Address,
    /// args: V# word 0, word 1, byte offset, word 2 (records), word 3. Zero when
    /// offset + 4 exceeds the V# size.
    ScalarBuffer,
    /// args: lane guard, then as `ScalarBuffer`; or the guard alone (then zero when the guard is
    /// zero, else unknown). Only the uniform, unswizzled, dword-structured case is evaluated.
    VectorBuffer,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    Alu(AluOp),
    /// predicate, if-nonzero, if-zero
    Select,
    /// bound, other: other < bound (a zero bound gives false without `other`)
    ULt,
    /// bound, other: bound <= other (a zero bound gives true without `other`)
    ULe,
    /// a, b, refined: a deciding operand fixes the result; with `a` unknown, a zero `refined`
    /// (b evaluated under a as mask) gives false (And only)
    And,
    Or,
    /// args[i] flows in from block `phi_blocks[pred + i]`
    Phi {
        pred: u32,
    },
    /// one dword; `offset` is added to the address (low 2 bits ignored)
    Load {
        kind: LoadKind,
        offset: i32,
    },
    /// the value of the single argument (a node whose value folded after a cycle referenced it)
    Alias,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Node {
    pub op: Op,
    pub args: u32,
    pub nargs: u32,
}

#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub struct Range {
    pub start: u32,
    pub len: u32,
}

impl Range {
    pub fn get<T>(self, v: &[T]) -> &[T] {
        &v[self.start as usize..(self.start + self.len) as usize]
    }
}

#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub struct Block {
    pub condition: Operand,
    /// into `Program::lists`
    pub successors: Range,
    /// flat read indices, into `lists`
    pub flat: Range,
    /// Phi node ids whose predecessor this block is, into `lists`
    pub rechecks: Range,
}

#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub struct FlatRead {
    pub value: Operand,
    /// flattened-SRT word; [`INVALID`] fails the walk when reached
    pub word: u32,
    pub branch_only: bool,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Source {
    pub words: [Operand; 8],
    pub count: u32,
    /// source indices (or [`GATE_ALWAYS`]) that consume it, into `lists`; empty: never evaluated
    pub gates: Range,
    /// blocks listing it, into `lists`; empty: always active
    pub blocks: Range,
    /// [`INVALID`], or the index of its indirect-descriptor description in `Program::indirect`
    pub indirect: u32,
}

impl Default for Source {
    fn default() -> Self {
        Self {
            words: [Operand::Unknown; 8],
            count: 0,
            gates: Range::default(),
            blocks: Range::default(),
            indirect: INVALID,
        }
    }
}

/// How an indirect root's selector keys are read (`SelectorRead`, ShaderIR.h): field meanings
/// as in the reference; `rows` = (source, stride), `ranks` = (source, stride, offset).
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Selector {
    pub source: u32,
    pub stride: u32,
    pub offset: u32,
    pub first_record: u32,
    pub record_step: u32,
    pub maximum: u32,
    pub zero_above: u32,
    pub bit_offset: u32,
    pub bit_mask: u32,
    pub global: bool,
    pub bitset: bool,
    pub rows: Option<[u32; 2]>,
    pub byte_ranges: Vec<[u32; 2]>,
    pub excluded: Option<u32>,
    pub ranks: Option<[u32; 3]>,
}

/// Child pointers of a pointer table (`PointerTable`).
#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub struct PointerTable {
    pub offset: u32,
    pub stride: u32,
    pub count: u32,
    pub indexed: bool,
}

/// An indirect descriptor (`DescriptorSource::IndirectDescriptor`): the descriptor is selected
/// on the GPU from a table; the materialization rules read the table's candidates
/// (ResourceMaterialization.cpp:666-1260). Source indices are checked when used.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Indirect {
    pub selector: Option<Selector>,
    pub table_maximum: Option<u32>,
    pub pointer_table: Option<PointerTable>,
    pub table_source: u32,
    pub table_offset: u32,
    pub table_immediate: u32,
    pub table_stride: u32,
    pub table_record_bytes: u32,
    pub table_scalar: bool,
    pub indexed: bool,
    pub signed_count: bool,
    pub workgroup_axis: u32,
    pub workgroup_multiplier: u32,
    pub workgroup_shift: u32,
    pub key_count: Walked,
    pub selector_first: Walked,
    pub selector_mask: Walked,
    pub sources: Vec<u32>,
    /// Selector-key group (roots of one group share the keys read for the first of them).
    pub selector_group: u32,
}

#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub struct Output {
    pub value: Operand,
    pub gates: Range,
}

/// A walked 32-bit value as the materialization rules read it.
#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub enum Walked {
    /// no value given (rule not used)
    #[default]
    Empty,
    /// an immediate; `None` when it has no 32-bit encoding (reads as not known)
    Imm(Option<u32>),
    /// `Program::outputs[i]`
    Output(u32),
}

/// A buffer root: descriptor source and the facts the specialization rules need.
#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub struct BufferRoot {
    pub source: u32,
    pub formatted: bool,
    pub scalar: bool,
    pub written: bool,
    pub read: bool,
    /// some access is not formatted
    pub raw: bool,
    pub max_byte_extent: u32,
    /// The plan's resource has a runtime stride and no indirect root (BufferRuntimeOutOfBounds).
    pub runtime_stride: bool,
}

/// `ImageResourceClass`
pub mod image_class {
    pub const NONE: u32 = 0;
    pub const SAMPLED: u32 = 1;
    pub const STORAGE: u32 = 2;
}

#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub struct ImageRoot {
    pub source: u32,
    pub class: u32,
    pub atomic: bool,
    pub atomic64: bool,
    pub read: bool,
    pub written: bool,
    pub depth_compare: bool,
    pub unfiltered_access_only: bool,
    pub sample_access_only: bool,
    pub r128: bool,
    pub mip_dynamic: bool,
    /// specialization defaults (from the translation)
    pub numeric_class: u32,
    pub dimension: u32,
    pub mip_count: u32,
    pub conversion_format: u32,
    pub shader_swizzle: u32,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub cube: bool,
    /// some sample of it uses a mip, LOD, derivative or LOD clamp (indirect candidate checks)
    pub lod_sampled: bool,
}

#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub struct SamplerRoot {
    pub source: u32,
    pub gather_lod: bool,
}

#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub struct UniformFill {
    pub kind: u32,
    pub resource: u32,
    pub group_stride: [u32; 3],
    pub words: u32,
    pub pattern_size: Walked,
    pub element_count: Walked,
    pub values: [Walked; 4],
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Program {
    /// Every walk fails (the source plan is incomplete).
    pub always_fails: bool,
    /// `ShaderType` of the stage (3: compute) and the shader hash (heap-row requests).
    pub stage: u32,
    pub shader_hash: u64,
    /// Indirect descriptors (`Source::indirect`).
    pub indirect: Vec<Indirect>,
    /// Number of selector-key groups.
    pub selector_groups: u32,
    /// The walk fails when fewer user-data dwords are given.
    pub min_user_data: u32,
    pub nodes: Vec<Node>,
    pub operands: Vec<Operand>,
    pub phi_blocks: Vec<u32>,
    pub blocks: Vec<Block>,
    pub lists: Vec<u32>,
    pub flat: Vec<FlatRead>,
    pub flat_len: u32,
    pub sources: Vec<Source>,
    /// activity blocks per image root, into `lists`
    pub image_blocks: Vec<Range>,
    pub outputs: Vec<Output>,
    pub buffers: Vec<BufferRoot>,
    pub images: Vec<ImageRoot>,
    pub samplers: Vec<SamplerRoot>,
    /// (image root, sampler root) of each sampled pair
    pub sampled_pairs: Vec<(u32, u32)>,
    pub uniform_fill: UniformFill,
    /// Specialization reads are reported (fixed reads first, then every load).
    pub capture_reads: bool,
    pub source_reads: Vec<(u64, u64)>,
    /// Call targets the stage jumps to (S_SWAPPC / S_SETPC through walked values): (low, high)
    /// dwords of each target address, evaluated after the outputs. The host links the callee
    /// program by the address (front end A cannot fill this yet: the C interface links call
    /// programs internally).
    pub call_targets: Vec<[Operand; 2]>,
    /// Sources keyed by the dispatch's workgroup counts (indirect sources in the reference): with
    /// an indirect dispatch, specialization reads are captured, and when one of them is active
    /// the 12 argument bytes are read (and reported as a specialization read; unreadable or
    /// unaligned arguments fail the walk). ResourceMaterialization.cpp:2028-2050.
    pub workgroup_sources: Vec<u32>,
}

impl Program {
    /// Structural validation: every index in range, arities right, sizes bounded. A validated
    /// program can be executed without bounds panics.
    pub fn validate(&self) -> Result<(), Error> {
        let bad = |m: &str| Err(Error::Invalid(m.to_string()));
        let n = self.nodes.len();
        if n > MAX_ITEMS
            || self.operands.len() > MAX_ITEMS
            || self.lists.len() > MAX_ITEMS
            || self.flat.len() > MAX_ITEMS
            || self.blocks.len() > MAX_ITEMS
            || self.sources.len() > MAX_ITEMS
            || self.outputs.len() > MAX_ITEMS
            || self.phi_blocks.len() > MAX_ITEMS
            || self.flat_len as usize > MAX_ITEMS
        {
            return bad("size");
        }
        let op_ok = |o: &Operand| match *o {
            Operand::Node(i) => (i as usize) < n,
            Operand::UserData(i) => i < 1 << 16,
            _ => true,
        };
        let range_ok =
            |r: Range, len: usize| (r.start as usize).saturating_add(r.len as usize) <= len;
        for nd in &self.nodes {
            let r = Range {
                start: nd.args,
                len: nd.nargs,
            };
            if !range_ok(r, self.operands.len()) {
                return bad("node args");
            }
            let want = match nd.op {
                Op::Alu(a) => Some(a.arity()),
                Op::Select | Op::And | Op::Or => Some(3),
                Op::ULt | Op::ULe => Some(2),
                Op::Alias => Some(1),
                Op::Load { kind, .. } => match kind {
                    LoadKind::Address => Some(3),
                    LoadKind::ScalarBuffer => Some(5),
                    LoadKind::VectorBuffer => {
                        if nd.nargs != 1 && nd.nargs != 6 {
                            return bad("vector load arity");
                        }
                        None
                    }
                },
                Op::Phi { pred } => {
                    if !range_ok(
                        Range {
                            start: pred,
                            len: nd.nargs,
                        },
                        self.phi_blocks.len(),
                    ) {
                        return bad("phi blocks");
                    }
                    None
                }
            };
            if want.is_some_and(|w| w != nd.nargs as usize) {
                return bad("arity");
            }
        }
        if !self.operands.iter().all(op_ok) {
            return bad("operand");
        }
        if self
            .phi_blocks
            .iter()
            .any(|&b| b as usize >= self.blocks.len())
        {
            return bad("phi block index");
        }
        for b in &self.blocks {
            if !op_ok(&b.condition)
                || !range_ok(b.successors, self.lists.len())
                || !range_ok(b.flat, self.lists.len())
                || !range_ok(b.rechecks, self.lists.len())
            {
                return bad("block");
            }
            if b.successors
                .get(&self.lists)
                .iter()
                .any(|&s| s as usize >= self.blocks.len())
            {
                return bad("successor");
            }
            if matches!(b.condition, Operand::Const(_) | Operand::Node(_)) && b.successors.len != 2
            {
                return bad("conditional block needs two successors");
            }
            if b.flat
                .get(&self.lists)
                .iter()
                .any(|&f| f as usize >= self.flat.len())
            {
                return bad("block flat read");
            }
            if b.rechecks.get(&self.lists).iter().any(|&p| p as usize >= n) {
                return bad("recheck");
            }
        }
        for f in &self.flat {
            if !op_ok(&f.value) || (f.word != INVALID && f.word >= self.flat_len) {
                return bad("flat read");
            }
        }
        let walked_ok = |w: &Walked| match *w {
            Walked::Output(i) => (i as usize) < self.outputs.len(),
            _ => true,
        };
        for ind in &self.indirect {
            if !walked_ok(&ind.key_count)
                || !walked_ok(&ind.selector_first)
                || !walked_ok(&ind.selector_mask)
                || (ind.selector.is_some() && ind.selector_group >= self.selector_groups)
                || ind.sources.len() > MAX_ITEMS
                || ind
                    .selector
                    .as_ref()
                    .is_some_and(|s| s.byte_ranges.len() > MAX_ITEMS)
            {
                return bad("indirect");
            }
        }
        for s in &self.sources {
            if s.indirect != INVALID && s.indirect as usize >= self.indirect.len() {
                return bad("source indirect");
            }
            if s.count > 8
                || !s.words.iter().all(op_ok)
                || !range_ok(s.gates, self.lists.len())
                || !range_ok(s.blocks, self.lists.len())
            {
                return bad("source");
            }
            if s.gates
                .get(&self.lists)
                .iter()
                .any(|&g| g != GATE_ALWAYS && g as usize >= self.sources.len())
            {
                return bad("gate");
            }
            if s.blocks
                .get(&self.lists)
                .iter()
                .any(|&b| b as usize >= self.blocks.len())
            {
                return bad("source block");
            }
        }
        if self.image_blocks.len() != self.images.len() {
            return bad("image activity");
        }
        for r in &self.image_blocks {
            if !range_ok(*r, self.lists.len())
                || r.get(&self.lists)
                    .iter()
                    .any(|&b| b as usize >= self.blocks.len())
            {
                return bad("image block");
            }
        }
        for o in &self.outputs {
            if !op_ok(&o.value) || !range_ok(o.gates, self.lists.len()) {
                return bad("output");
            }
            if o.gates
                .get(&self.lists)
                .iter()
                .any(|&g| g != GATE_ALWAYS && g as usize >= self.sources.len())
            {
                return bad("output gate");
            }
        }
        if self
            .workgroup_sources
            .iter()
            .any(|&s| s as usize >= self.sources.len())
        {
            return bad("workgroup source");
        }
        if !self.call_targets.iter().flatten().all(op_ok) {
            return bad("call target");
        }
        let u = &self.uniform_fill;
        if !walked_ok(&u.pattern_size)
            || !walked_ok(&u.element_count)
            || !u.values.iter().all(walked_ok)
        {
            return bad("uniform fill");
        }
        if self.buffers.len() > 64 || self.images.len() > 128 || self.samplers.len() > 32 {
            // ShaderInfo::MaxBufferRoots / MaxImages / MaxSamplers
            return bad("resource count");
        }
        Ok(())
    }

    /// The user-data dwords the program can read (sorted, unique): the root inputs of a cache key.
    pub fn user_data_used(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self
            .operands
            .iter()
            .chain(self.blocks.iter().map(|b| &b.condition))
            .chain(self.flat.iter().map(|f| &f.value))
            .chain(self.sources.iter().flat_map(|s| s.words.iter()))
            .chain(self.outputs.iter().map(|o| &o.value))
            .chain(self.call_targets.iter().flatten())
            .filter_map(|o| match o {
                Operand::UserData(i) => Some(*i),
                _ => None,
            })
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Nodes that load guest memory.
    pub fn load_nodes(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Load { .. }))
            .count()
    }
}
