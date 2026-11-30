// GPL-2.0-only. A CPU executor of psvi-shc's IR (crate psvi-shc-ir) for one wave.
//
// Every IR op is given the meaning of the SPIR-V that psvi-shc-spirv emits for it at the tested
// commit (`Lowering::Emitter`), or the op's evident meaning (`Lowering::Intent`) for the ops the
// emitter does not lower (an unlowered op is a compile error there since bug 12 was fixed; the
// emitter's pixel input attributes read 0 and carry a gap).
// Results that SPIR-V / GLSL.std.450 leave undefined (shift counts >= 32, bit-field ranges past 32,
// float-to-int conversion of NaN or out-of-range values, FMin/FMax/FClamp with a NaN operand,
// Sqrt/InverseSqrt/Log2 of negative inputs, ...) become `Val::X(reason)` in that lane; an
// undefined value that reaches a branch condition or a memory address traps. Memory is host
// buffers: user data, LDS dwords, and a sparse guest address space for descriptors / device
// addresses. Control flow must be wave-uniform (the translator branches on votes and SCC); a
// divergent branch traps.

use psvi_shc_ir::{AtomicOp, BlockId, IrOp, IrProgram, IrTerminator, ResourceSource, Stage, ValueId};
use std::collections::{BTreeMap, HashMap};

/// One lane's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Val {
    U(u32),
    Q(u64),
    B(bool),
    /// a 2- or 4-component vector (ballots, coalesced loads)
    V(u8, [u32; 4]),
    /// undefined in SPIR-V / not modelled (reason)
    X(&'static str),
}

impl Val {
    pub fn u(self) -> Result<u32, &'static str> {
        match self {
            Val::U(x) => Ok(x),
            Val::Q(x) => Ok(x as u32),
            // legalizer: Boolean -> integer as select(b, ~0, 0) (psvi-shc README)
            Val::B(b) => Ok(if b { u32::MAX } else { 0 }),
            Val::V(_, w) => Ok(w[0]),
            Val::X(r) => Err(r),
        }
    }
    pub fn b(self) -> Result<bool, &'static str> {
        match self {
            Val::B(b) => Ok(b),
            // legalizer: integer -> Boolean as x != 0
            Val::U(x) => Ok(x != 0),
            Val::Q(x) => Ok(x != 0),
            Val::V(_, w) => Ok(w.iter().any(|&x| x != 0)),
            Val::X(r) => Err(r),
        }
    }
    pub fn is_x(self) -> bool {
        matches!(self, Val::X(_))
    }
}

/// How IR ops without an emitter lowering are executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lowering {
    /// what psvi-shc-spirv emits
    Emitter,
    /// the op's evident meaning
    Intent,
}

/// A trap: undefined behaviour that does not stay in a lane, or an unsupported construct.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trap(pub String);

/// Sparse guest memory (4 KiB pages). Reads from unmapped pages are undefined.
#[derive(Clone, Debug, Default)]
pub struct Memory {
    pages: BTreeMap<u64, Box<[u8; 4096]>>,
}

impl Memory {
    pub fn map(&mut self, addr: u64, len: u64) {
        let mut p = addr & !0xfff;
        while p < addr + len {
            self.pages.entry(p).or_insert_with(|| Box::new([0u8; 4096]));
            p += 4096;
        }
    }
    pub fn write_u32(&mut self, addr: u64, v: u32) {
        self.map(addr, 4);
        for (i, byte) in v.to_le_bytes().iter().enumerate() {
            let a = addr + i as u64;
            if let Some(pg) = self.pages.get_mut(&(a & !0xfff)) {
                pg[(a & 0xfff) as usize] = *byte;
            }
        }
    }
    pub fn read_u32(&self, addr: u64) -> Option<u32> {
        let mut out = [0u8; 4];
        for (i, o) in out.iter_mut().enumerate() {
            let a = addr.checked_add(i as u64)?;
            *o = self.pages.get(&(a & !0xfff))?[(a & 0xfff) as usize];
        }
        Some(u32::from_le_bytes(out))
    }
    pub fn mapped(&self, addr: u64) -> bool {
        self.pages.contains_key(&(addr & !0xfff))
    }
}

/// A memory write the program performed (for side-effect checks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Write {
    pub space: Space,
    pub lane: usize,
    /// byte address (guest VA for buffers/device addresses, byte offset for LDS)
    pub addr: u64,
    pub value: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Space {
    Lds,
    Buffer,
    Device,
    Image,
    Export,
    /// mesh output slot (SHCMESH): `addr` = slot * 4 + component (`psvi_shc_ir::mesh::slot`)
    Mesh,
}

/// Execution environment of one wave.
#[derive(Clone, Debug)]
pub struct Env {
    pub user: Vec<u32>,
    pub lanes: usize,
    /// host invocations that exist (bit per lane); subgroup ops see only these
    pub launched: u64,
    pub lds: Vec<u32>,
    pub mem: Memory,
    pub lowering: Lowering,
    pub workgroup_id: [u32; 3],
    pub step_limit: usize,
    /// mesh stage (SHCMESH): push dwords (draw parameters) and the local invocation index of
    /// lane 0 (the wave's position in its workgroup)
    pub push: Vec<u32>,
    pub local_base: u32,
}

impl Env {
    pub fn new(user: Vec<u32>) -> Self {
        Self {
            user,
            lanes: 64,
            launched: u64::MAX,
            lds: vec![0; 8192],
            mem: Memory::default(),
            lowering: Lowering::Emitter,
            workgroup_id: [0; 3],
            step_limit: 200_000,
            push: Vec::new(),
            local_base: 0,
        }
    }
}

/// Executed wave: every computed value, the final LDS and memory, and the write log.
pub struct Wave<'a> {
    pub ir: &'a IrProgram,
    pub env: Env,
    pub vals: HashMap<ValueId, Vec<Val>>,
    pub writes: Vec<Write>,
    /// (reason, count) of undefined lane results produced
    pub undefined: BTreeMap<&'static str, usize>,
    /// out-of-bounds or unmapped accesses (description)
    pub faults: Vec<String>,
    pub steps: usize,
    pub ops_executed: usize,
    /// names of IR ops this executor does not know (treated as producing nothing)
    pub unmodelled: std::collections::BTreeSet<String>,
}

fn lsb(v: u32) -> u32 {
    if v == 0 { u32::MAX } else { v.trailing_zeros() }
}

fn umsb(v: u32) -> u32 {
    if v == 0 { u32::MAX } else { 31 - v.leading_zeros() }
}

fn fl(x: u32) -> f32 {
    f32::from_bits(x)
}

fn fb(x: f32) -> Val {
    Val::U(x.to_bits())
}

/// GLSL packHalf2x16 component: rounding is not specified by GLSL; RADV rounds toward zero
/// (the reference notes this, spirvEmitterInstructions.h:46-48), modelled as RTZ.
fn pack_half_rtz(x: u32) -> u32 {
    crate::model::f32_to_f16_rtz(x)
}

impl<'a> Wave<'a> {
    pub fn new(ir: &'a IrProgram, env: Env) -> Self {
        Self {
            ir,
            env,
            vals: HashMap::new(),
            writes: Vec::new(),
            undefined: BTreeMap::new(),
            faults: Vec::new(),
            steps: 0,
            ops_executed: 0,
            unmodelled: std::collections::BTreeSet::new(),
        }
    }

    pub fn get(&self, v: ValueId) -> Result<&Vec<Val>, Trap> {
        self.vals.get(&v).ok_or_else(|| Trap(format!("value {v:?} used before definition")))
    }

    fn lane_active(&self, l: usize) -> bool {
        self.env.launched >> l & 1 != 0
    }

    /// Declared LDS length in dwords, as the emitter sizes it (LdsDwordCount,
    /// spirvEmitterMemoryHelpers.cpp:306-317), capped by the host allocation.
    fn lds_len(&self) -> usize {
        let declared = if let Some(m) = self.ir.mesh.as_ref() {
            m.lds_size_dwords.max(1)
        } else if self.ir.stage == Stage::Compute {
            (self.ir.resources.shared_memory_bytes / 4).max(256)
        } else if self.ir.stage == Stage::Pixel {
            self.ir.pixel.as_ref().map_or(1024, |p| p.lds_size_dwords.max(1))
        } else if self.ir.stage == Stage::Vertex {
            self.ir.vertex.as_ref().map_or(1024, |v| v.lds_size_dwords.max(1))
        } else {
            1024
        };
        (declared as usize).min(self.env.lds.len())
    }

    /// Runs the program from block 0 to a Return.
    pub fn run(&mut self) -> Result<(), Trap> {
        let ir = self.ir;
        let mut cur = 0usize;
        let mut prev: Option<BlockId> = None;
        loop {
            self.steps += 1;
            if self.steps > self.env.step_limit {
                return Err(Trap("step limit (non-terminating loop?)".into()));
            }
            let blk = ir.blocks.get(cur).ok_or_else(|| Trap(format!("branch to missing block {cur}")))?;
            let mut pred: Option<Vec<bool>> = None;
            let mut pending_pred_end = false;
            for inst in &blk.insts {
                match &inst.op {
                    IrOp::PredBegin(c) => {
                        let c = self.get(*c)?.clone();
                        let mut p = Vec::with_capacity(self.env.lanes);
                        for (l, v) in c.iter().enumerate() {
                            match v.b() {
                                Ok(x) => p.push(x),
                                Err(r) if self.lane_active(l) => {
                                    return Err(Trap(format!("undefined predicate ({r})")));
                                }
                                Err(_) => p.push(false),
                            }
                        }
                        pred = Some(p);
                        pending_pred_end = true;
                        continue;
                    }
                    IrOp::PredEnd => {
                        pred = None;
                        pending_pred_end = false;
                        continue;
                    }
                    _ => {}
                }
                self.ops_executed += 1;
                let r = self.eval(&inst.op, prev, pred.as_deref())?;
                if let Some(mut r) = r {
                    if let Some(p) = &pred {
                        for (l, x) in r.iter_mut().enumerate() {
                            if !p[l] {
                                *x = Val::U(0);
                            }
                        }
                    }
                    for x in &r {
                        if let Val::X(reason) = x {
                            *self.undefined.entry(reason).or_default() += 1;
                        }
                    }
                    self.vals.insert(inst.id, r);
                }
            }
            if pending_pred_end {
                return Err(Trap("PredBegin without PredEnd in block".into()));
            }
            prev = Some(BlockId(cur as u32));
            match &blk.terminator {
                IrTerminator::Return => return Ok(()),
                IrTerminator::Branch(t) => cur = t.0 as usize,
                IrTerminator::CondBranch { cond, true_bb, false_bb, .. } => {
                    let c = self.get(*cond)?;
                    let mut first: Option<bool> = None;
                    for (l, v) in c.iter().enumerate() {
                        if !self.lane_active(l) {
                            continue;
                        }
                        let x = v.b().map_err(|r| Trap(format!("branch on undefined value ({r})")))?;
                        match first {
                            None => first = Some(x),
                            Some(y) if y != x => {
                                return Err(Trap(format!("divergent branch condition in block {cur}")));
                            }
                            _ => {}
                        }
                    }
                    cur = if first.unwrap_or(false) { true_bb.0 as usize } else { false_bb.0 as usize };
                }
            }
        }
    }

    fn un(&self, a: ValueId, f: &dyn Fn(Val) -> Val) -> Result<Vec<Val>, Trap> {
        Ok(self.get(a)?.iter().map(|&x| if let Val::X(r) = x { Val::X(r) } else { f(x) }).collect())
    }

    fn bin(&self, a: ValueId, b: ValueId, f: &dyn Fn(Val, Val) -> Val) -> Result<Vec<Val>, Trap> {
        let (x, y) = (self.get(a)?, self.get(b)?);
        Ok(x.iter()
            .zip(y)
            .map(|(&p, &q)| match (p, q) {
                (Val::X(r), _) | (_, Val::X(r)) => Val::X(r),
                _ => f(p, q),
            })
            .collect())
    }

    fn tri(&self, a: ValueId, b: ValueId, c: ValueId, f: &dyn Fn(Val, Val, Val) -> Val) -> Result<Vec<Val>, Trap> {
        let (x, y, z) = (self.get(a)?, self.get(b)?, self.get(c)?);
        Ok((0..self.env.lanes)
            .map(|l| match (x[l], y[l], z[l]) {
                (Val::X(r), _, _) | (_, Val::X(r), _) | (_, _, Val::X(r)) => Val::X(r),
                (p, q, s) => f(p, q, s),
            })
            .collect())
    }

    fn all(&self, v: Val) -> Vec<Val> {
        vec![v; self.env.lanes]
    }

    /// Descriptor dwords of a buffer resource and the buffer's (base, size in bytes).
    fn buffer_range(&self, id: u32) -> Result<(u64, u64), String> {
        let res = self
            .ir
            .resources
            .buffers
            .get(id as usize)
            .ok_or_else(|| format!("buffer {id} not in the resource table"))?;
        let desc = self.descriptor(&res.source, 4)?;
        let base = u64::from(desc[0]) | (u64::from(desc[1] & 0xffff) << 32);
        let stride = u64::from((desc[1] >> 16) & 0x3fff);
        let records = u64::from(desc[2]);
        let size = if stride == 0 { records } else { records * stride };
        Ok((base, size))
    }

    /// Reads a descriptor through its source (user data, or a pointer chain from user data).
    pub fn descriptor(&self, src: &ResourceSource, dwords: u32) -> Result<Vec<u32>, String> {
        match src {
            ResourceSource::UserData { start_sgpr, .. } => (0..dwords)
                .map(|i| {
                    self.env
                        .user
                        .get((start_sgpr + i) as usize)
                        .copied()
                        .ok_or_else(|| format!("user data s{} missing", start_sgpr + i))
                })
                .collect(),
            ResourceSource::SrtChain { base_user_sgpr, offsets, .. } => {
                let u = |i: u32| self.env.user.get(i as usize).copied().unwrap_or(0);
                let mut ptr = u64::from(u(*base_user_sgpr)) | (u64::from(u(base_user_sgpr + 1)) << 32);
                let (last, chain) = offsets.split_last().ok_or("empty SRT chain")?;
                for off in chain {
                    let a = ptr + u64::from(*off);
                    let lo = self.env.mem.read_u32(a).ok_or_else(|| format!("SRT read at {a:#x} unmapped"))?;
                    let hi = self.env.mem.read_u32(a + 4).ok_or_else(|| format!("SRT read at {:#x} unmapped", a + 4))?;
                    ptr = (u64::from(lo) | (u64::from(hi) << 32)) & 0xffff_ffff_ffff;
                }
                (0..dwords)
                    .map(|i| {
                        let a = ptr + u64::from(*last) + u64::from(i) * 4;
                        self.env.mem.read_u32(a).ok_or_else(|| format!("descriptor read at {a:#x} unmapped"))
                    })
                    .collect()
            }
            ResourceSource::Fixed(k) => Err(format!("fixed resource {k} not modelled")),
            ResourceSource::Literal { dwords } => Ok(dwords.to_vec()),
        }
    }

    fn atomic(op: AtomicOp, old: u32, v: u32, cmp: Option<u32>) -> u32 {
        match op {
            AtomicOp::Swap => v,
            AtomicOp::CmpSwap => {
                if Some(old) == cmp {
                    v
                } else {
                    old
                }
            }
            AtomicOp::Add => old.wrapping_add(v),
            AtomicOp::Sub => old.wrapping_sub(v),
            AtomicOp::SMin => (old as i32).min(v as i32) as u32,
            AtomicOp::UMin => old.min(v),
            AtomicOp::SMax => (old as i32).max(v as i32) as u32,
            AtomicOp::UMax => old.max(v),
            AtomicOp::And => old & v,
            AtomicOp::Or => old | v,
            AtomicOp::Xor => old ^ v,
            AtomicOp::MaskedOr => (old & !cmp.unwrap_or(0)) | v,
            // DS_INC/DEC_U32 wrap at the data operand (the limit), not at u32 overflow
            // (AtomicIncrement/AtomicDecrement, spirvEmitterMemory.cpp:884-899)
            AtomicOp::Inc => {
                if old >= v {
                    0
                } else {
                    old.wrapping_add(1)
                }
            }
            AtomicOp::Dec => {
                if old == 0 || old > v {
                    v
                } else {
                    old - 1
                }
            }
            // LDS float min/max (DS_MIN_F32 / DS_MAX_F32); buffer float min/max use
            // model::float_atomic_fminmax in the BufferAtomic arm
            AtomicOp::FMin => crate::model::ds_fminmax(old, v, false),
            AtomicOp::FMax => crate::model::ds_fminmax(old, v, true),
        }
    }

    /// The atomic the emitter emits: the op itself (CmpSwap as OpAtomicCompareExchange; float
    /// min/max as the reference's compare-exchange loop, SHC7).
    fn emitted_buffer_atomic(&self, op: AtomicOp) -> AtomicOp {
        op
    }

    fn eval(&mut self, op: &IrOp, prev: Option<BlockId>, pred: Option<&[bool]>) -> Result<Option<Vec<Val>>, Trap> {
        let lanes = self.env.lanes;
        let active = |l: usize| pred.is_none_or(|p| p[l]);
        let emitter = self.env.lowering == Lowering::Emitter;
        let u = |v: Val| v.u().unwrap_or(0);
        let r = match op.clone() {
            IrOp::ConstU32(x) | IrOp::ConstF32(x) => self.all(Val::U(x)),
            IrOp::ConstU64(x) => self.all(if emitter { Val::U(x as u32) } else { Val::Q(x) }),
            IrOp::ConstBool(b) => self.all(Val::B(b)),
            IrOp::GetUserData(i) => self.all(match self.env.user.get(i as usize) {
                Some(&v) => Val::U(v),
                None => Val::X("user data register past the provided user data"),
            }),
            IrOp::GetSubgroupLocalInvocationId => (0..lanes as u32).map(Val::U).collect(),
            IrOp::GetLocalInvocationId(0) => (0..lanes as u32).map(|l| Val::U(self.env.local_base + l)).collect(),
            IrOp::GetLocalInvocationId(_) => self.all(Val::U(0)),
            IrOp::GetWorkgroupId(a) => self.all(Val::U(self.env.workgroup_id[usize::from(a.min(2))])),
            IrOp::GetGlobalInvocationId(a) => {
                let wg = self.env.workgroup_id[usize::from(a.min(2))];
                (0..lanes as u32)
                    .map(|l| Val::U(if a == 0 { wg.wrapping_mul(lanes as u32).wrapping_add(l) } else { wg }))
                    .collect()
            }
            IrOp::GetVertexId => (0..lanes as u32).map(Val::U).collect(),
            IrOp::GetInstanceId => self.all(Val::U(0)),
            IrOp::GetFragCoord(_) => self.all(Val::U(0)),
            IrOp::LoadInputAttr { .. } => {
                self.all(if emitter { Val::U(0) } else { Val::X("pixel input attributes not modelled") })
            }
            IrOp::IAdd(a, b) => self.bin(a, b, &|x, y| Val::U(u(x).wrapping_add(u(y))))?,
            IrOp::ISub(a, b) => self.bin(a, b, &|x, y| Val::U(u(x).wrapping_sub(u(y))))?,
            IrOp::IMul(a, b) => self.bin(a, b, &|x, y| Val::U(u(x).wrapping_mul(u(y))))?,
            // OpUMulExtended / OpSMulExtended high word (emitter, bug 12 fixed)
            IrOp::IMulHiU32(a, b) => self.bin(a, b, &|x, y| Val::U(((u64::from(u(x)) * u64::from(u(y))) >> 32) as u32))?,
            IrOp::IMulHiI32(a, b) => self.bin(a, b, &|x, y| {
                Val::U(((i64::from(u(x) as i32) * i64::from(u(y) as i32)) >> 32) as u32)
            })?,
            IrOp::UMin(a, b) => self.bin(a, b, &|x, y| Val::U(u(x).min(u(y))))?,
            IrOp::UMax(a, b) => self.bin(a, b, &|x, y| Val::U(u(x).max(u(y))))?,
            IrOp::SMin(a, b) => self.bin(a, b, &|x, y| Val::U((u(x) as i32).min(u(y) as i32) as u32))?,
            IrOp::SMax(a, b) => self.bin(a, b, &|x, y| Val::U((u(x) as i32).max(u(y) as i32) as u32))?,
            IrOp::BitAnd(a, b) => self.bin(a, b, &|x, y| Val::U(u(x) & u(y)))?,
            IrOp::BitOr(a, b) => self.bin(a, b, &|x, y| Val::U(u(x) | u(y)))?,
            IrOp::BitXor(a, b) => self.bin(a, b, &|x, y| Val::U(u(x) ^ u(y)))?,
            IrOp::BitNot(a) => self.un(a, &|x| Val::U(!u(x)))?,
            // OpShift*: "the result is undefined if Shift is greater than or equal to the bit
            // width of the components of Base" (SPIR-V 1.5 §3.42.14)
            IrOp::Shl(a, b) => self.bin(a, b, &|x, y| {
                if u(y) >= 32 { Val::X("OpShiftLeftLogical count >= 32") } else { Val::U(u(x) << u(y)) }
            })?,
            IrOp::LShr(a, b) => self.bin(a, b, &|x, y| {
                if u(y) >= 32 { Val::X("OpShiftRightLogical count >= 32") } else { Val::U(u(x) >> u(y)) }
            })?,
            IrOp::AShr(a, b) => self.bin(a, b, &|x, y| {
                if u(y) >= 32 {
                    Val::X("OpShiftRightArithmetic count >= 32")
                } else {
                    Val::U(((u(x) as i32) >> u(y)) as u32)
                }
            })?,
            // OpBitField*: "the result is undefined if Count or Offset or their sum is greater than
            // the number of bits in the result"
            IrOp::BitFieldExtractU { base, offset, count } => self.tri(base, offset, count, &|x, o, c| {
                let (x, o, c) = (u(x), u(o), u(c));
                if o > 32 || c > 32 || o + c > 32 {
                    Val::X("OpBitFieldUExtract offset+count > 32")
                } else if c == 0 {
                    Val::U(0)
                } else {
                    Val::U(((u64::from(x) >> o) & ((1u64 << c) - 1)) as u32)
                }
            })?,
            IrOp::BitFieldExtractS { base, offset, count } => self.tri(base, offset, count, &|x, o, c| {
                let (x, o, c) = (u(x), u(o), u(c));
                if o > 32 || c > 32 || o + c > 32 {
                    Val::X("OpBitFieldSExtract offset+count > 32")
                } else if c == 0 {
                    Val::U(0)
                } else {
                    let v = (u64::from(x) >> o) & ((1u64 << c) - 1);
                    let s = if v >> (c - 1) & 1 != 0 { v | !((1u64 << c) - 1) } else { v };
                    Val::U(s as u32)
                }
            })?,
            IrOp::BitFieldInsert { base, insert, offset, count } => {
                {
                    let (bs, is, os, cs) = (self.get(base)?, self.get(insert)?, self.get(offset)?, self.get(count)?);
                    (0..lanes)
                        .map(|l| match (bs[l].u(), is[l].u(), os[l].u(), cs[l].u()) {
                            (Ok(b), Ok(i), Ok(o), Ok(c)) => {
                                if o > 32 || c > 32 || o + c > 32 {
                                    Val::X("OpBitFieldInsert offset+count > 32")
                                } else {
                                    let m = (((1u64 << c) - 1) << o) as u32;
                                    Val::U((b & !m) | ((i << o) & m))
                                }
                            }
                            _ => Val::X("undefined operand"),
                        })
                        .collect()
                }
            }
            IrOp::BitReverse(a) => self.un(a, &|x| Val::U(u(x).reverse_bits()))?,
            IrOp::BitCount(a) => self.un(a, &|x| Val::U(u(x).count_ones()))?,
            IrOp::FindILsb(a) => self.un(a, &|x| Val::U(lsb(u(x))))?,
            IrOp::FindUMsb(a) => self.un(a, &|x| Val::U(umsb(u(x))))?,
            IrOp::FAdd(a, b) => self.bin(a, b, &|x, y| fb(fl(u(x)) + fl(u(y))))?,
            IrOp::FSub(a, b) => self.bin(a, b, &|x, y| fb(fl(u(x)) - fl(u(y))))?,
            IrOp::FMul(a, b) => self.bin(a, b, &|x, y| fb(fl(u(x)) * fl(u(y))))?,
            IrOp::FFma(a, b, c) => self.tri(a, b, c, &|x, y, z| fb(fl(u(x)).mul_add(fl(u(y)), fl(u(z)))))?,
            IrOp::FMad(a, b, c) => self.tri(a, b, c, &|x, y, z| fb(fl(u(x)) * fl(u(y)) + fl(u(z))))?,
            // the emitter's guest min/max (EmitMinMaxF32, spirvEmitterAluHelpers.cpp:96-113)
            IrOp::FMin(a, b) => self.bin(a, b, &|x, y| Val::U(crate::model::fminmax(u(x), u(y), false)))?,
            IrOp::FMax(a, b) => self.bin(a, b, &|x, y| Val::U(crate::model::fminmax(u(x), u(y), true)))?,
            IrOp::FAbs(a) => self.un(a, &|x| Val::U(u(x) & 0x7fff_ffff))?,
            IrOp::FNeg(a) => self.un(a, &|x| Val::U(u(x) ^ 0x8000_0000))?,
            // NClamp(x, 0, 1): NaN -> 0 (EmitFPSaturate32, spirvEmitterAlu.cpp:291-295)
            IrOp::FClamp(a) => self.un(a, &|x| {
                let p = fl(u(x));
                if p.is_nan() { Val::U(0) } else { fb(p.clamp(0.0, 1.0)) }
            })?,
            IrOp::FRcp(a) => self.un(a, &|x| fb(1.0 / fl(u(x))))?,
            // Sqrt / InverseSqrt / Log2 outside their domain: GLSL leaves them undefined, the reference
            // emits the same instructions and relies on the driver's IEEE results (NaN, +inf, -inf),
            // so they are modelled as IEEE here
            IrOp::FSqrt(a) => self.un(a, &|x| fb(fl(u(x)).sqrt()))?,
            IrOp::FRsq(a) => self.un(a, &|x| fb((1.0 / f64::from(fl(u(x))).sqrt()) as f32))?,
            IrOp::FExp2(a) => self.un(a, &|x| fb(f64::from(fl(u(x))).exp2() as f32))?,
            IrOp::FLog2(a) => self.un(a, &|x| fb(f64::from(fl(u(x))).log2() as f32))?,
            IrOp::FSin(a) => self.un(a, &|x| fb(f64::from(fl(u(x))).sin() as f32))?,
            IrOp::FCos(a) => self.un(a, &|x| fb(f64::from(fl(u(x))).cos() as f32))?,
            IrOp::FFloor(a) => self.un(a, &|x| fb(fl(u(x)).floor()))?,
            IrOp::FCeil(a) => self.un(a, &|x| fb(fl(u(x)).ceil()))?,
            IrOp::FTrunc(a) => self.un(a, &|x| fb(fl(u(x)).trunc()))?,
            IrOp::FRoundEven(a) => self.un(a, &|x| fb(fl(u(x)).round_ties_even()))?,
            IrOp::FFract(a) => self.un(a, &|x| {
                let p = fl(u(x));
                fb(p - p.floor())
            })?,
            // the emitter clamps before OpConvertFTo* (saturating, NaN -> 0; EmitF32ToU32,
            // spirvEmitterAlu.cpp:61-79)
            IrOp::F32ToI32(a) => self.un(a, &|x| Val::U(crate::model::cvt_f32_to_int(u(x), true)))?,
            IrOp::F32ToU32(a) => self.un(a, &|x| Val::U(crate::model::cvt_f32_to_int(u(x), false)))?,
            IrOp::I32ToF32(a) => self.un(a, &|x| fb(u(x) as i32 as f32))?,
            IrOp::U32ToF32(a) => self.un(a, &|x| fb(u(x) as f32))?,
            IrOp::F32ToF16(a) => {
                if emitter {
                    self.all(Val::U(0))
                } else {
                    self.un(a, &|x| Val::U(crate::model::f32_to_f16_rte(u(x))))?
                }
            }
            IrOp::F16ToF32(a) => {
                if emitter {
                    self.all(Val::U(0))
                } else {
                    self.un(a, &|x| Val::U(crate::model::f16_to_f32(u(x))))?
                }
            }
            IrOp::PackHalf2x16(a, b) => self.bin(a, b, &|x, y| Val::U(pack_half_rtz(u(x)) | (pack_half_rtz(u(y)) << 16)))?,
            IrOp::UnpackHalf2x16Lo(a) => self.un(a, &|x| Val::U(crate::model::f16_to_f32(u(x))))?,
            IrOp::UnpackHalf2x16Hi(a) => self.un(a, &|x| Val::U(crate::model::f16_to_f32(u(x) >> 16)))?,
            IrOp::BitcastU32ToF32(a) | IrOp::BitcastF32ToU32(a) => self.get(a)?.clone(),
            IrOp::Select { cond, if_true, if_false } => {
                let (c, t, f) = (self.get(cond)?, self.get(if_true)?, self.get(if_false)?);
                (0..lanes)
                    .map(|l| match c[l].b() {
                        Ok(true) => t[l],
                        Ok(false) => f[l],
                        Err(r) => Val::X(r),
                    })
                    .collect()
            }
            IrOp::CmpEq(a, b) => self.bin(a, b, &|x, y| Val::B(u(x) == u(y)))?,
            IrOp::CmpNe(a, b) => self.bin(a, b, &|x, y| Val::B(u(x) != u(y)))?,
            IrOp::CmpLtU(a, b) => self.bin(a, b, &|x, y| Val::B(u(x) < u(y)))?,
            IrOp::CmpLeU(a, b) => self.bin(a, b, &|x, y| Val::B(u(x) <= u(y)))?,
            IrOp::CmpGtU(a, b) => self.bin(a, b, &|x, y| Val::B(u(x) > u(y)))?,
            IrOp::CmpGeU(a, b) => self.bin(a, b, &|x, y| Val::B(u(x) >= u(y)))?,
            IrOp::CmpLtS(a, b) => self.bin(a, b, &|x, y| Val::B((u(x) as i32) < (u(y) as i32)))?,
            IrOp::CmpLeS(a, b) => self.bin(a, b, &|x, y| Val::B((u(x) as i32) <= (u(y) as i32)))?,
            IrOp::CmpGtS(a, b) => self.bin(a, b, &|x, y| Val::B((u(x) as i32) > (u(y) as i32)))?,
            IrOp::CmpGeS(a, b) => self.bin(a, b, &|x, y| Val::B((u(x) as i32) >= (u(y) as i32)))?,
            // emitter: FCmpEq OpFOrdEqual, FCmpNe OpFUnordNotEqual, the rest ordered
            IrOp::FCmpEq(a, b) => self.bin(a, b, &|x, y| Val::B(fl(u(x)) == fl(u(y))))?,
            IrOp::FCmpNe(a, b) => self.bin(a, b, &|x, y| Val::B(fl(u(x)) != fl(u(y))))?,
            IrOp::FCmpLt(a, b) => self.bin(a, b, &|x, y| Val::B(fl(u(x)) < fl(u(y))))?,
            IrOp::FCmpLe(a, b) => self.bin(a, b, &|x, y| Val::B(fl(u(x)) <= fl(u(y))))?,
            IrOp::FCmpGt(a, b) => self.bin(a, b, &|x, y| Val::B(fl(u(x)) > fl(u(y))))?,
            IrOp::FCmpGe(a, b) => self.bin(a, b, &|x, y| Val::B(fl(u(x)) >= fl(u(y))))?,
            IrOp::FCmpOrd(a, b) => {
                if emitter {
                    self.all(Val::U(0))
                } else {
                    self.bin(a, b, &|x, y| Val::B(!fl(u(x)).is_nan() && !fl(u(y)).is_nan()))?
                }
            }
            IrOp::FCmpUno(a, b) => {
                if emitter {
                    self.all(Val::U(0))
                } else {
                    self.bin(a, b, &|x, y| Val::B(fl(u(x)).is_nan() || fl(u(y)).is_nan()))?
                }
            }
            IrOp::BoolNot(a) => self.un(a, &|x| Val::B(!x.b().unwrap_or(false)))?,
            IrOp::BoolAnd(a, b) => self.bin(a, b, &|x, y| Val::B(x.b().unwrap_or(false) & y.b().unwrap_or(false)))?,
            IrOp::BoolOr(a, b) => self.bin(a, b, &|x, y| Val::B(x.b().unwrap_or(false) | y.b().unwrap_or(false)))?,
            IrOp::BoolXor(a, b) => self.bin(a, b, &|x, y| Val::B(x.b().unwrap_or(false) ^ y.b().unwrap_or(false)))?,
            // subgroup ops see the launched host invocations, not the guest's EXEC
            IrOp::SubgroupBallot(a) => {
                let v = self.get(a)?;
                let mut w = [0u32; 4];
                for (l, x) in v.iter().enumerate() {
                    if !self.lane_active(l) {
                        continue;
                    }
                    match x.b() {
                        Ok(true) => w[l / 32] |= 1 << (l % 32),
                        Ok(false) => {}
                        Err(r) => return Ok(Some(self.all(Val::X(r)))),
                    }
                }
                self.all(Val::V(4, w))
            }
            IrOp::SubgroupReadFirstLane(a) => {
                let v = self.get(a)?;
                let first = (0..lanes).find(|&l| self.lane_active(l)).unwrap_or(0);
                self.all(v[first])
            }
            IrOp::SubgroupShuffle(a, b) => {
                let (v, idx) = (self.get(a)?, self.get(b)?);
                (0..lanes)
                    .map(|l| match idx[l].u() {
                        Ok(i) if (i as usize) < lanes && self.lane_active(i as usize) => v[i as usize],
                        Ok(_) => Val::X("OpGroupNonUniformShuffle id outside the subgroup or inactive"),
                        Err(r) => Val::X(r),
                    })
                    .collect()
            }
            IrOp::ExtractElement { composite, index } => self.un(composite, &|x| match x {
                Val::V(n, w) if index < n => Val::U(w[usize::from(index)]),
                Val::Q(q) if index < 2 => Val::U((q >> (32 * u32::from(index))) as u32),
                Val::U(v) if index == 0 => Val::U(v),
                _ => Val::X("ExtractElement index outside the composite"),
            })?,
            IrOp::Phi { incoming } => {
                let p = prev.ok_or_else(|| Trap("phi in the entry block".into()))?;
                let (_, v) = incoming
                    .iter()
                    .find(|(b, _)| *b == p)
                    .ok_or_else(|| Trap(format!("phi has no incoming value for predecessor {}", p.0)))?;
                self.get(*v)?.clone()
            }
            IrOp::BufferLoad { buffer, dword_offset, count, .. } => {
                let (base, size) = self.buffer_range(buffer.0).map_err(Trap)?;
                let off = self.get(dword_offset)?.clone();
                let mut out = Vec::with_capacity(lanes);
                for (l, o) in off.iter().enumerate() {
                    let o = match o.u() {
                        Ok(o) => o,
                        Err(r) => {
                            out.push(Val::X(r));
                            continue;
                        }
                    };
                    let mut w = [0u32; 4];
                    let mut bad = None;
                    for (i, wi) in w.iter_mut().enumerate().take(usize::from(count.max(1))) {
                        let byte = (u64::from(o) + i as u64) * 4;
                        // the emitter checks each element against the bound range: 0 past it
                        // (spirvEmitterMemory.cpp:510-520, ReadConstBuffer :2232-2237)
                        if byte + 4 > size {
                            *wi = 0;
                            continue;
                        }
                        match self.env.mem.read_u32(base + byte) {
                            Some(v) => *wi = v,
                            None => {
                                bad = Some("buffer load from unmapped guest memory");
                                break;
                            }
                        }
                    }
                    if let Some(r) = bad {
                        if self.lane_active(l) {
                            self.faults.push(format!("lane {l}: {r} (buffer {}, dword {o})", buffer.0));
                        }
                        out.push(Val::X(r));
                    } else if count <= 1 {
                        out.push(Val::U(w[0]));
                    } else {
                        out.push(Val::V(count, w));
                    }
                }
                out
            }
            IrOp::BufferStore { buffer, dword_offset, values } => {
                let (base, size) = self.buffer_range(buffer.0).map_err(Trap)?;
                let off = self.get(dword_offset)?.clone();
                let vals: Vec<Vec<Val>> = values.iter().map(|v| self.get(*v).cloned()).collect::<Result<_, _>>()?;
                for l in 0..lanes {
                    if !active(l) || !self.lane_active(l) {
                        continue;
                    }
                    let o = off[l].u().map_err(|r| Trap(format!("buffer store at an undefined offset ({r})")))?;
                    for (i, v) in vals.iter().enumerate() {
                        let byte = (u64::from(o) + i as u64) * 4;
                        // past the bound range the emitter skips the store
                        if byte + 4 > size {
                            continue;
                        }
                        if !self.env.mem.mapped(base + byte) {
                            self.faults.push(format!("lane {l}: buffer store out of range (buffer {}, dword {})", buffer.0, u64::from(o) + i as u64));
                            continue;
                        }
                        let x = v[l].u().unwrap_or(0xdead_dead);
                        self.env.mem.write_u32(base + byte, x);
                        self.writes.push(Write { space: Space::Buffer, lane: l, addr: base + byte, value: x });
                    }
                }
                return Ok(None);
            }
            IrOp::BufferAtomic { buffer, dword_offset, op: aop, value, compare } => {
                let (base, size) = self.buffer_range(buffer.0).map_err(Trap)?;
                let aop = self.emitted_buffer_atomic(aop);
                let off = self.get(dword_offset)?.clone();
                let val = self.get(value)?.clone();
                let cmp = match compare {
                    Some(c) => Some(self.get(c)?.clone()),
                    None => None,
                };
                let mut out = vec![Val::U(0); lanes];
                for l in 0..lanes {
                    if !active(l) || !self.lane_active(l) {
                        continue;
                    }
                    let o = off[l].u().map_err(|r| Trap(format!("buffer atomic at an undefined offset ({r})")))?;
                    let byte = u64::from(o) * 4;
                    // past the bound range the emitter skips the atomic and returns 0
                    if byte + 4 > size {
                        out[l] = Val::U(0);
                        continue;
                    }
                    let old = self.env.mem.read_u32(base + byte).unwrap_or(0);
                    let v = val[l].u().unwrap_or(0);
                    let new = match aop {
                        // buffer float min/max order like image atomics, not like DS_MIN/MAX_F32
                        // (EmitBufferFloatAtomic spirvEmitterMemory.cpp:2134-2141)
                        AtomicOp::FMin | AtomicOp::FMax => crate::model::float_atomic_fminmax(old, v, aop == AtomicOp::FMax),
                        _ => Self::atomic(aop, old, v, cmp.as_ref().and_then(|c| c[l].u().ok())),
                    };
                    self.env.mem.write_u32(base + byte, new);
                    self.writes.push(Write { space: Space::Buffer, lane: l, addr: base + byte, value: new });
                    out[l] = Val::U(old);
                }
                out
            }
            IrOp::BufferAtomic64 { buffer, byte_offset, op: aop, value_lo, value_hi } => {
                // the qword at the byte address is atomically updated; the result is the old
                // pair as Val::V(2, ..) for ExtractElement (low dword first)
                let (base, size) = self.buffer_range(buffer.0).map_err(Trap)?;
                let off = self.get(byte_offset)?.clone();
                let vlo = self.get(value_lo)?.clone();
                let vhi = self.get(value_hi)?.clone();
                let mut out = vec![Val::V(2, [0, 0, 0, 0]); lanes];
                for l in 0..lanes {
                    if !active(l) || !self.lane_active(l) {
                        continue;
                    }
                    let byte = u64::from(off[l].u().map_err(|r| Trap(format!("buffer atomic64 at an undefined offset ({r})")))?);
                    // past the bound range the emitter skips the atomic and returns 0
                    if byte + 8 > size {
                        continue;
                    }
                    let old_lo = self.env.mem.read_u32(base + byte).unwrap_or(0);
                    let old_hi = self.env.mem.read_u32(base + byte + 4).unwrap_or(0);
                    let old = (u64::from(old_hi) << 32) | u64::from(old_lo);
                    let val = (u64::from(vhi[l].u().unwrap_or(0)) << 32) | u64::from(vlo[l].u().unwrap_or(0));
                    let new = match aop {
                        psvi_shc_ir::AtomicOp::Add => old.wrapping_add(val),
                        psvi_shc_ir::AtomicOp::UMin => old.min(val),
                        psvi_shc_ir::AtomicOp::And => old & val,
                        _ => old,
                    };
                    self.env.mem.write_u32(base + byte, new as u32);
                    self.env.mem.write_u32(base + byte + 4, (new >> 32) as u32);
                    self.writes.push(Write { space: Space::Buffer, lane: l, addr: base + byte, value: new as u32 });
                    out[l] = Val::V(2, [old as u32, (old >> 32) as u32, 0, 0]);
                }
                out
            }
            // a flattened-SRT word: the walker's read of the slot's address (48-bit, as scalar
            // reads address memory)
            IrOp::SrtRead { slot } => {
                let mut vals: Vec<u32> = Vec::new();
                let mut res = Val::X("flattened-SRT slot not evaluable");
                for (k, sl) in self.ir.srt_slots.iter().enumerate().take(slot as usize + 1) {
                    let user = |r: u32| self.env.user.get(r as usize).copied().unwrap_or(0);
                    let addr = match sl.address(&user, &vals) {
                        None => break,
                        Some(None) => {
                            vals.push(0);
                            if k == slot as usize {
                                res = Val::U(0);
                            }
                            continue;
                        }
                        Some(Some(a)) => a,
                    };
                    let Some(v) = self.env.mem.read_u32(addr) else {
                        res = Val::X("flattened-SRT read from unmapped guest memory");
                        break;
                    };
                    vals.push(v);
                    if k == slot as usize {
                        res = Val::U(v);
                    }
                }
                self.all(res)
            }
            // the specialization's stride, which matches the bound V#'s (dword1 [29:16])
            IrOp::BufferStride { buffer } => {
                let res = self.ir.resources.buffers.get(buffer.0 as usize).map(|r| r.source.clone());
                match res.map(|src| self.descriptor(&src, 4)) {
                    Some(Ok(d)) => self.all(Val::U((d[1] >> 16) & 0x3fff)),
                    _ => self.all(Val::X("buffer stride: descriptor not readable")),
                }
            }
            // CalculateBufferAddress / BufferByteAddress on the bound descriptor's stride
            // bits (spirvEmitterMemory.cpp:72-133, shaderBindings.h:37-57): the swizzled and
            // ADD_TID addressing of the V#.
            IrOp::BufferAddress { buffer, index, offset, soffset } => {
                let res = self.ir.resources.buffers.get(buffer.0 as usize).map(|r| r.source.clone());
                let Some(Ok(d)) = res.map(|src| self.descriptor(&src, 4)) else {
                    return Ok(Some(self.all(Val::X("buffer address: descriptor not readable"))));
                };
                let stride = (d[1] >> 16) & 0x3fff;
                let swizzle_en = stride != 0 && (d[1] >> 31) & 1 == 1;
                let add_tid = (d[3] >> 23) & 1 == 1;
                let index_stride = (d[3] >> 21) & 3;
                let off = self.get(offset)?.clone();
                let idx = match index {
                    Some(i) => self.get(i)?.clone(),
                    None => vec![Val::U(0); lanes],
                };
                let soff = match soffset {
                    Some(v) => self.get(v)?.clone(),
                    None => vec![Val::U(0); lanes],
                };
                let mut out = Vec::with_capacity(lanes);
                for l in 0..lanes {
                    let (Ok(mut i), Ok(o), Ok(so)) = (idx[l].u(), off[l].u(), soff[l].u()) else {
                        out.push(Val::X("buffer address: undefined operand"));
                        continue;
                    };
                    if add_tid {
                        i = i.wrapping_add(l as u32);
                    }
                    let mut a = i.wrapping_mul(stride).wrapping_add(o);
                    if swizzle_en {
                        let shift = index_stride + 3;
                        let indices = 1u32 << shift;
                        let msb = ((i >> shift).wrapping_mul(stride).wrapping_add(o & !3)).wrapping_mul(indices);
                        let lsb = ((i & (indices - 1)) << 2).wrapping_add(o & 3);
                        a = msb.wrapping_add(lsb);
                    }
                    out.push(Val::U(a.wrapping_add(so)));
                }
                out
            }
            IrOp::DeviceAddrLoad { addr_lo, addr_hi, byte_offset, count } => {
                let (lo, hi) = (self.get(addr_lo)?.clone(), self.get(addr_hi)?.clone());
                let mut out = Vec::with_capacity(lanes);
                for l in 0..lanes {
                    let (Ok(a), Ok(h)) = (lo[l].u(), hi[l].u()) else {
                        out.push(Val::X("device address undefined"));
                        continue;
                    };
                    let addr = ((u64::from(h) << 32 | u64::from(a)) & 0xffff_ffff_ffff).wrapping_add(byte_offset as i64 as u64);
                    let mut w = [0u32; 4];
                    let mut ok = true;
                    for (i, wi) in w.iter_mut().enumerate().take(usize::from(count.max(1))) {
                        match self.env.mem.read_u32(addr + 4 * i as u64) {
                            Some(v) => *wi = v,
                            None => ok = false,
                        }
                    }
                    if !ok {
                        if self.lane_active(l) {
                            self.faults.push(format!("lane {l}: device-address load from unmapped {addr:#x}"));
                        }
                        out.push(Val::X("device-address load from unmapped guest memory"));
                    } else if count <= 1 {
                        out.push(Val::U(w[0]));
                    } else {
                        out.push(Val::V(count, w));
                    }
                }
                out
            }
            IrOp::DeviceAddrStore { addr_lo, addr_hi, byte_offset, values } => {
                let (lo, hi) = (self.get(addr_lo)?.clone(), self.get(addr_hi)?.clone());
                let vals: Vec<Vec<Val>> = values.iter().map(|v| self.get(*v).cloned()).collect::<Result<_, _>>()?;
                for l in 0..lanes {
                    if !active(l) || !self.lane_active(l) {
                        continue;
                    }
                    let (a, h) = (lo[l].u().map_err(|r| Trap(format!("store address undefined ({r})")))?, hi[l].u().unwrap_or(0));
                    let addr = ((u64::from(h) << 32 | u64::from(a)) & 0xffff_ffff_ffff).wrapping_add(byte_offset as i64 as u64);
                    for (i, v) in vals.iter().enumerate() {
                        let at = addr + 4 * i as u64;
                        if !self.env.mem.mapped(at) {
                            self.faults.push(format!("lane {l}: device-address store to unmapped {at:#x}"));
                            continue;
                        }
                        let x = v[l].u().unwrap_or(0xdead_dead);
                        self.env.mem.write_u32(at, x);
                        self.writes.push(Write { space: Space::Device, lane: l, addr: at, value: x });
                    }
                }
                return Ok(None);
            }
            IrOp::SharedLoad { byte_offset } => {
                let o = self.get(byte_offset)?.clone();
                let mut out = Vec::with_capacity(lanes);
                for x in &o {
                    out.push(match x.u() {
                        // PrepareMemoryResourceAccess / EmitMemoryElementInBounds
                        // (spirvEmitterMemoryHelpers.cpp:441-467): out of range reads zero.
                        Ok(b) => {
                            let idx = (b >> 2) as usize;
                            if idx < self.lds_len() { Val::U(self.env.lds[idx]) } else { Val::U(0) }
                        }
                        Err(r) => Val::X(r),
                    });
                }
                out
            }
            IrOp::SharedStore { byte_offset, value } => {
                let (o, v) = (self.get(byte_offset)?.clone(), self.get(value)?.clone());
                for l in 0..lanes {
                    if !active(l) || !self.lane_active(l) {
                        continue;
                    }
                    let b = o[l].u().map_err(|r| Trap(format!("LDS store at an undefined address ({r})")))?;
                    let x = v[l].u().unwrap_or(0xdead_dead);
                    // Out of range the store is dropped (EmitMemoryElementInBounds,
                    // spirvEmitterMemoryHelpers.cpp:449-467).
                    let idx = (b >> 2) as usize;
                    if idx < self.lds_len() {
                        self.env.lds[idx] = x;
                        self.writes.push(Write { space: Space::Lds, lane: l, addr: u64::from(b & !3), value: x });
                    }
                }
                return Ok(None);
            }
            IrOp::SharedAtomic { byte_offset, op: aop, value, compare } => {
                let (o, v) = (self.get(byte_offset)?.clone(), self.get(value)?.clone());
                let cmp = match compare {
                    Some(c) => Some(self.get(c)?.clone()),
                    None => None,
                };
                let mut out = vec![Val::U(0); lanes];
                for l in 0..lanes {
                    if !active(l) || !self.lane_active(l) {
                        continue;
                    }
                    let b = o[l].u().map_err(|r| Trap(format!("LDS atomic at an undefined address ({r})")))?;
                    // DS atomics first truncate into the 64-KiB region, then the bounds gate
                    // drops the atomic and reads zero (spirvEmitterMemory.cpp:860-870).
                    let idx = ((b >> 2) & 0x3fff) as usize;
                    if idx >= self.lds_len() {
                        continue;
                    }
                    let old = self.env.lds[idx];
                    let new = Self::atomic(aop, old, v[l].u().unwrap_or(0), cmp.as_ref().and_then(|c| c[l].u().ok()));
                    self.env.lds[idx] = new;
                    self.writes.push(Write { space: Space::Lds, lane: l, addr: (idx as u64) * 4, value: new });
                    out[l] = Val::U(old);
                }
                out
            }
            IrOp::SharedAtomic64 { byte_offset, op: atomic_op, value_lo, value_hi, compare_lo, compare_hi } => {
                // SharedAtomicCmpSwap64 (Memory.cpp:1102): the qword at the 8-byte-aligned
                // address is compared against the compare pair; on a match the value pair is
                // stored. The result is the old pair as Val::V(2, ..) for ExtractElement.
                let (o, vlo, vhi, clo, chi) = (
                    self.get(byte_offset)?.clone(),
                    self.get(value_lo)?.clone(),
                    self.get(value_hi)?.clone(),
                    self.get(compare_lo)?.clone(),
                    self.get(compare_hi)?.clone(),
                );
                let mut out = vec![Val::V(2, [0, 0, 0, 0]); lanes];
                for l in 0..lanes {
                    if !active(l) || !self.lane_active(l) {
                        continue;
                    }
                    let b = o[l].u().map_err(|r| Trap(format!("LDS atomic64 at an undefined address ({r})")))?;
                    // emitter: index = (byte_address & 0xfff8) >> 3 qwords
                    // (spirvEmitterMemory.cpp:2086-2089); qword q is dwords 2q, 2q+1
                    let q = ((b & 0xfff8) >> 3) as usize;
                    if q >= self.lds_len() / 2 {
                        continue;
                    }
                    let i0 = q * 2;
                    let i1 = i0 + 1;
                    let (old_lo, old_hi) = (self.env.lds[i0], self.env.lds[i1]);
                    let (new_lo, new_hi) = (vlo[l].u().unwrap_or(0), vhi[l].u().unwrap_or(0));
                    let (update, new_lo, new_hi) = match atomic_op {
                        AtomicOp::CmpSwap => {
                            let matched = match (clo[l].u(), chi[l].u()) {
                                (Ok(c0), Ok(c1)) => old_lo == c0 && old_hi == c1,
                                _ => false,
                            };
                            (matched, new_lo, new_hi)
                        }
                        AtomicOp::Add => {
                            let old = (u64::from(old_hi) << 32) | u64::from(old_lo);
                            let new = old.wrapping_add((u64::from(new_hi) << 32) | u64::from(new_lo));
                            (true, new as u32, (new >> 32) as u32)
                        }
                        AtomicOp::Or => (true, old_lo | new_lo, old_hi | new_hi),
                        AtomicOp::UMax => {
                            let old = (u64::from(old_hi) << 32) | u64::from(old_lo);
                            let new = old.max((u64::from(new_hi) << 32) | u64::from(new_lo));
                            (true, new as u32, (new >> 32) as u32)
                        }
                        _ => (false, new_lo, new_hi),
                    };
                    if update {
                        self.env.lds[i0] = new_lo;
                        self.env.lds[i1] = new_hi;
                        let base = u64::from(b & !7);
                        self.writes.push(Write { space: Space::Lds, lane: l, addr: base, value: new_lo });
                        self.writes.push(Write { space: Space::Lds, lane: l, addr: base + 4, value: new_hi });
                    }
                    out[l] = Val::V(2, [old_lo, old_hi, 0, 0]);
                }
                out
            }
            IrOp::Barrier { .. } => return Ok(None),
            // images: deterministic stand-ins (a pure function of the coordinates); stores logged
            IrOp::ImageLoad { image, coords, .. }
            | IrOp::ImageSample { image, coords, .. }
            | IrOp::ImageGather4 { image, coords, .. }
            | IrOp::ImageQueryLod { image, coords, .. } => {
                let cs: Vec<Vec<Val>> = coords.iter().map(|c| self.get(*c).cloned()).collect::<Result<_, _>>()?;
                (0..lanes)
                    .map(|l| {
                        let mut h = 0x9e37_79b9u32 ^ image.0;
                        for c in &cs {
                            match c[l].u() {
                                Ok(x) => h = (h ^ x).wrapping_mul(0x0100_0193),
                                Err(r) => return Val::X(r),
                            }
                        }
                        Val::V(4, [h, h.rotate_left(8), h.rotate_left(16), h.rotate_left(24)])
                    })
                    .collect()
            }
            IrOp::ImageQuerySize { .. } => self.all(Val::V(4, [64, 64, 1, 1])),
            IrOp::ImageStore { image, coords, values, .. } => {
                let cs: Vec<Vec<Val>> = coords.iter().map(|c| self.get(*c).cloned()).collect::<Result<_, _>>()?;
                let vs: Vec<Vec<Val>> = values.iter().map(|c| self.get(*c).cloned()).collect::<Result<_, _>>()?;
                for l in 0..lanes {
                    if !active(l) || !self.lane_active(l) {
                        continue;
                    }
                    let mut addr = u64::from(image.0) << 48;
                    for (i, c) in cs.iter().enumerate() {
                        addr ^= u64::from(c[l].u().unwrap_or(0)) << (16 * i.min(2));
                    }
                    for v in &vs {
                        self.writes.push(Write { space: Space::Image, lane: l, addr, value: v[l].u().unwrap_or(0) });
                    }
                }
                return Ok(None);
            }
            IrOp::ImageAtomic { .. } => {
                for l in 0..lanes {
                    if active(l) && self.lane_active(l) {
                        self.writes.push(Write { space: Space::Image, lane: l, addr: 0, value: 0 });
                    }
                }
                self.all(Val::X("image atomic not modelled"))
            }
            IrOp::BvhIntersectRay { descriptor, node_ptr_lo, node_ptr_hi, ray_extent, ray_origin, ray_dir, ray_inv_dir, exec } => {
                // the reference's intersection (spirvEmitterBvh.cpp:245-381) through its CPU model;
                // a node block on an unmapped page gives the invalid result, as the reference's
                // GetBdaPointer returning 0 does, and is reported like an unmapped load
                let mut ids = descriptor.to_vec();
                ids.extend([node_ptr_lo, node_ptr_hi, ray_extent]);
                ids.extend(ray_origin.iter().chain(&ray_dir).chain(&ray_inv_dir));
                let ops: Vec<Vec<Val>> = ids.iter().map(|v| self.get(*v).cloned()).collect::<Result<_, _>>()?;
                let ex = self.get(exec)?.clone();
                let mut out = Vec::with_capacity(lanes);
                let mut faults = Vec::new();
                for l in 0..lanes {
                    let Ok(on) = ex[l].b() else {
                        out.push(Val::X("BVH intersection: undefined EXEC"));
                        continue;
                    };
                    if !on {
                        out.push(Val::V(4, [0; 4]));
                        continue;
                    }
                    let Ok(d) = ops.iter().map(|o| o[l].u()).collect::<Result<Vec<u32>, _>>() else {
                        out.push(Val::X("BVH intersection: undefined operand"));
                        continue;
                    };
                    use psvi_shc_ir::bvh_model;
                    let node = u64::from(d[4]) | u64::from(d[5]) << 32;
                    let ray = bvh_model::Ray::from_bits(d[6], [d[7], d[8], d[9]], [d[10], d[11], d[12]], [d[13], d[14], d[15]]);
                    let desc = [d[0], d[1], d[2], d[3]];
                    let mem = &self.env.mem;
                    if let Some(f) = bvh_model::node_fetch(desc, node, &ray) {
                        for a in std::iter::once(f.first).chain(f.second) {
                            if mem.read_u32(a).is_none() && self.lane_active(l) {
                                faults.push(format!("lane {l}: BVH node fetch from unmapped {a:#x}"));
                            }
                        }
                    }
                    let r = bvh_model::intersect(desc, node, &ray, &mut |a| mem.read_u32(a));
                    out.push(Val::V(4, r));
                }
                self.faults.extend(faults);
                out
            }
            IrOp::Bvh8IntersectRay { .. } | IrOp::Bvh8Extract { .. } => self.all(Val::X("BVH8 intersection not modelled")),
            IrOp::RayQueryValid { .. }
            | IrOp::RayQueryInitialize { .. }
            | IrOp::RayQueryProceed { .. }
            | IrOp::RayQueryCandidate { .. }
            | IrOp::RayQueryCandidateInstance { .. }
            | IrOp::RayQueryCandidateFrontFace { .. }
            | IrOp::RayQueryConfirm { .. } => self.all(Val::X("ray query not modelled")),
            IrOp::DsBvhStackPushPop { .. } => return Err(Trap("DS BVH stack not modelled".into())),
            IrOp::ExportPosition(v) | IrOp::ExportParam { values: v, .. } | IrOp::ExportColor { values: v, .. } => {
                for x in v {
                    let vals = self.get(x)?.clone();
                    for (l, val) in vals.iter().enumerate() {
                        self.writes.push(Write { space: Space::Export, lane: l, addr: 0, value: val.u().unwrap_or(0) });
                    }
                }
                return Ok(None);
            }
            IrOp::ExportDepth(_) | IrOp::Discard => return Ok(None),
            // mesh stage (SHCMESH), as psvi-shc-spirv's mesh.rs emits them: a push dword, and a
            // store of four raw dwords into the invocation's private slot copy
            IrOp::MeshDrawParameter(n) => self.all(match self.env.push.get(n as usize) {
                Some(&v) => Val::U(v),
                None => Val::X("push dword not provided"),
            }),
            IrOp::MeshExport { slot, values } => {
                let vals: Vec<Vec<Val>> = values.iter().map(|v| self.get(*v).cloned()).collect::<Result<_, _>>()?;
                for l in 0..lanes {
                    if !active(l) || !self.lane_active(l) {
                        continue;
                    }
                    for (c, v) in vals.iter().enumerate() {
                        let x = v[l].u().map_err(|r| Trap(format!("mesh export of an undefined value ({r})")))?;
                        self.writes.push(Write { space: Space::Mesh, lane: l, addr: u64::from(slot) * 4 + c as u64, value: x });
                    }
                }
                return Ok(None);
            }
            IrOp::PredBegin(_) | IrOp::PredEnd => return Ok(None),
            // ops added to the IR after this executor was written (the compiler crates move under
            // it): they produce no value here; a use of their result traps as "used before
            // definition", and their names are recorded
            #[allow(unreachable_patterns)]
            other => {
                let name = format!("{other:?}");
                let name = name.split(['(', ' ', '{']).next().unwrap_or("?").to_string();
                self.unmodelled.insert(name);
                return Ok(None);
            }
        };
        Ok(Some(r))
    }
}
