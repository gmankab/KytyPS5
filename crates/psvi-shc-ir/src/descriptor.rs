// GPL-2.0-only. Descriptor value analysis: structural equivalence and runtime validity.
//
// The reference identifies a resource by its descriptor dwords' values under structural
// equivalence (EquivalentValue, Program.cpp:97-136; Phi webs with one leaf resolve,
// ResolveInvariantPhi Program.cpp:227-256) and registers a resource only for a descriptor whose
// dwords are valid runtime values, i.e. values the host walker can compute from user data and
// guest memory (ValidateSource ResourceTracking.cpp:1700-1711, RuntimeValidator
// SrtWalker.cpp:274-460). A descriptor that is not one is GPU-selected: buffer loads through it
// read guest memory by its base address (`ResourceKind::IndirectBuffer`,
// ResourceTracking.cpp:5789-5795), and no buffer resource exists for it.

use crate::ir::{IrOp, IrProgram};
use crate::types::{Uniformity, ValueId};
use std::collections::{HashMap, HashSet};

/// Structural value equivalence over one program (see the module comment): `get(v)` is the
/// canonical representative of `v`'s class.
pub struct Canon<'a> {
    ops: HashMap<u32, &'a IrOp>,
    tys: HashMap<u32, crate::types::IrType>,
    memo: HashMap<u32, u32>,
    table: HashMap<String, u32>,
    active: HashSet<u32>,
}

impl<'a> Canon<'a> {
    pub fn new(program: &'a IrProgram) -> Self {
        let mut ops = HashMap::new();
        let mut tys = HashMap::new();
        for block in &program.blocks {
            for inst in &block.insts {
                ops.insert(inst.id.0, &inst.op);
                tys.insert(inst.id.0, inst.ty);
            }
        }
        Self { ops, tys, memo: HashMap::new(), table: HashMap::new(), active: HashSet::new() }
    }

    pub fn op(&self, v: u32) -> Option<&'a IrOp> {
        self.ops.get(&v).copied()
    }

    /// Canonical representative of `v`.
    pub fn get(&mut self, v: u32) -> u32 {
        self.get_depth(v, 0)
    }

    fn get_depth(&mut self, v: u32, depth: u32) -> u32 {
        if let Some(&c) = self.memo.get(&v) {
            // a Phi resolved inside a cycle may have recorded the cycle's head, which
            // resolved later: follow the chain
            let mut c = c;
            let mut hops = 0;
            while let Some(&n) = self.memo.get(&c) {
                if n == c || hops > 64 {
                    break;
                }
                c = n;
                hops += 1;
            }
            return c;
        }
        if depth > 48 || !self.active.insert(v) {
            return v;
        }
        let is_zero = |s: &Self, x: ValueId| matches!(s.ops.get(&x.0), Some(IrOp::ConstU32(0)));
        let c = match self.ops.get(&v).copied() {
            None => v,
            // `x | 0` and `x + 0` are x (resolved lane reads are written as `x | 0`)
            Some(IrOp::BitOr(a, b) | IrOp::IAdd(a, b)) if is_zero(self, *b) => self.get_depth(a.0, depth + 1),
            Some(IrOp::Phi { .. }) => {
                // A web of Phis whose only non-Phi operands are one value is that value (the
                // reference's SSA rewrite leaves no such Phis; loop headers merge registers
                // the body never writes into Phi cycles here).
                let (web, leaves) = self.web(v);
                let canon: HashSet<u32> = if web.len() > 4096 {
                    HashSet::from([v, u32::MAX])
                } else {
                    leaves.into_iter().map(|x| self.get_depth(x, depth + 1)).collect()
                };
                if canon.len() == 1 {
                    let x = canon.into_iter().next().unwrap_or(v);
                    for &p in &web {
                        if p != v {
                            self.memo.insert(p, x);
                        }
                    }
                    x
                } else {
                    v
                }
            }
            Some(op) => {
                let dbg = format!("{op:?}");
                let mut key = format!("{:?}|", self.tys.get(&v));
                let mut rest = dbg.as_str();
                while let Some(p) = rest.find("ValueId(") {
                    key.push_str(&rest[..p]);
                    let tail = &rest[p + 8..];
                    let end = tail.find(')').unwrap_or(tail.len());
                    let n: u32 = tail[..end].parse().unwrap_or(u32::MAX);
                    let cn = if n == u32::MAX { n } else { self.get_depth(n, depth + 1) };
                    key.push_str(&format!("V{cn}"));
                    rest = tail.get(end + 1..).unwrap_or("");
                }
                key.push_str(rest);
                *self.table.entry(key).or_insert(v)
            }
        };
        self.active.remove(&v);
        self.memo.insert(v, c);
        c
    }

    /// The Phi web of `v` (Phis reachable through Phi operands) and its non-Phi leaves.
    pub fn web(&self, v: u32) -> (Vec<u32>, HashSet<u32>) {
        let mut web: Vec<u32> = vec![v];
        let mut in_web: HashSet<u32> = HashSet::from([v]);
        let mut leaves: HashSet<u32> = HashSet::new();
        let mut i = 0;
        while i < web.len() && web.len() <= 4096 {
            if let Some(IrOp::Phi { incoming }) = self.ops.get(&web[i]).copied() {
                for &(_, x) in incoming {
                    if matches!(self.ops.get(&x.0), Some(IrOp::Phi { .. })) {
                        if in_web.insert(x.0) {
                            web.push(x.0);
                        }
                    } else {
                        leaves.insert(x.0);
                    }
                }
            }
            i += 1;
        }
        (web, leaves)
    }
}

/// Runtime validity of descriptor values (RuntimeValidator, SrtWalker.cpp:274-460, type Any):
/// constants, user data in range, uniform scalar reads (s_load / s_buffer_load) whose address
/// and descriptor are valid, the reference's runtime-uniform operations (IsRuntimeUniformOpImpl,
/// SrtWalker.cpp:86-143) over valid operands, a Phi web with one equivalent leaf that is valid,
/// and a lane read of a lane-valid value. Everything else (thread ids, vector loads, LDS, image
/// results, loop-carried Phis) is not.
pub struct Validity<'c, 'a> {
    canon: &'c mut Canon<'a>,
    uniform: HashMap<u32, Uniformity>,
    buffer_ok: Vec<Option<bool>>,
    buffer_identity: Vec<Vec<u32>>,
    user_lo: u32,
    user_hi: u32,
    memo: HashMap<(u32, bool), bool>,
    visiting: HashSet<(u32, bool)>,
}

impl<'c, 'a> Validity<'c, 'a> {
    pub fn new(program: &IrProgram, canon: &'c mut Canon<'a>) -> Self {
        let uniform = program.blocks.iter().flat_map(|b| b.insts.iter().map(|i| (i.id.0, i.uniformity))).collect();
        Self {
            canon,
            uniform,
            buffer_ok: vec![None; program.resources.buffers.len()],
            buffer_identity: program.resources.buffers.iter().map(|b| b.identity.clone()).collect(),
            user_lo: program.user_data_base,
            user_hi: program.user_data_base + program.user_data_count.max(16),
            memo: HashMap::new(),
            visiting: HashSet::new(),
        }
    }

    pub fn canon(&mut self) -> &mut Canon<'a> {
        self.canon
    }

    /// Whether every dword of buffer `b`'s descriptor is a valid runtime value.
    pub fn buffer(&mut self, b: usize) -> bool {
        if let Some(Some(v)) = self.buffer_ok.get(b) {
            return *v;
        }
        // a buffer whose descriptor depends on itself is not valid
        if let Some(slot) = self.buffer_ok.get_mut(b) {
            *slot = Some(false);
        }
        let ids = self.buffer_identity.get(b).cloned().unwrap_or_default();
        let ok = !ids.is_empty() && ids.iter().all(|&v| self.valid(v));
        if let Some(slot) = self.buffer_ok.get_mut(b) {
            *slot = Some(ok);
        }
        ok
    }

    /// Whether `v` is a valid runtime value.
    pub fn valid(&mut self, v: u32) -> bool {
        self.check(v, false)
    }

    /// `lane`: the value may vary per lane as long as each lane's value is walkable (operand of
    /// a lane read under its EXEC mask: SrtWalker.cpp:394-409).
    fn check(&mut self, v: u32, lane: bool) -> bool {
        let key = (v, lane);
        if let Some(&r) = self.memo.get(&key) {
            return r;
        }
        if !self.visiting.insert(key) {
            return false;
        }
        let r = self.compute(v, lane);
        self.visiting.remove(&key);
        self.memo.insert(key, r);
        r
    }

    fn compute(&mut self, v: u32, lane: bool) -> bool {
        let Some(op) = self.canon.op(v) else { return false };
        let uniform = self.uniform.get(&v).copied() == Some(Uniformity::Uniform);
        let args_ok = |s: &mut Self, op: &IrOp| {
            let mut ids = Vec::new();
            op.for_each_operand(|x| ids.push(x.0));
            ids.into_iter().all(|x| s.check(x, lane))
        };
        match op {
            IrOp::ConstU32(_) | IrOp::ConstU64(_) | IrOp::ConstF32(_) | IrOp::ConstBool(_) => true,
            IrOp::GetUserData(r) => (self.user_lo..self.user_hi).contains(r),
            IrOp::Phi { .. } => {
                let c = self.canon.get(v);
                c != v && self.check(c, lane)
            }
            IrOp::DeviceAddrLoad { .. } => (uniform || lane) && args_ok(self, op),
            IrOp::BufferLoad { buffer, .. } => {
                (uniform || lane) && self.buffer(buffer.0 as usize) && args_ok(self, op)
            }
            IrOp::SubgroupReadFirstLane(x) => self.check(x.0, true),
            IrOp::IAdd(..)
            | IrOp::ISub(..)
            | IrOp::IMul(..)
            | IrOp::IMulHiU32(..)
            | IrOp::UMin(..)
            | IrOp::UMax(..)
            | IrOp::SMin(..)
            | IrOp::SMax(..)
            | IrOp::BitAnd(..)
            | IrOp::BitOr(..)
            | IrOp::BitXor(..)
            | IrOp::BitNot(..)
            | IrOp::Shl(..)
            | IrOp::LShr(..)
            | IrOp::AShr(..)
            | IrOp::BitFieldExtractU { .. }
            | IrOp::BitFieldExtractS { .. }
            | IrOp::BitFieldInsert { .. }
            | IrOp::Select { .. }
            | IrOp::CmpEq(..)
            | IrOp::CmpNe(..)
            | IrOp::CmpLtU(..)
            | IrOp::CmpLeU(..)
            | IrOp::CmpGtU(..)
            | IrOp::CmpGeS(..)
            | IrOp::CmpGeU(..)
            | IrOp::CmpLtS(..)
            | IrOp::CmpLeS(..)
            | IrOp::CmpGtS(..)
            | IrOp::BoolNot(..)
            | IrOp::BoolAnd(..)
            | IrOp::BoolOr(..)
            | IrOp::BoolXor(..)
            | IrOp::BitcastU32ToF32(..)
            | IrOp::BitcastF32ToU32(..)
            | IrOp::U32ToF32(..)
            | IrOp::I32ToF32(..)
            | IrOp::F32ToU32(..)
            | IrOp::FMul(..)
            | IrOp::FTrunc(..)
            | IrOp::FCmpLe(..)
            | IrOp::FCmpGe(..)
            | IrOp::FCmpUno(..)
            | IrOp::ExtractElement { .. } => args_ok(self, op),
            _ => false,
        }
    }
}

/// Per buffer resource: whether its descriptor is a valid runtime value.
pub fn buffer_descriptor_validity(program: &IrProgram) -> Vec<bool> {
    let mut canon = Canon::new(program);
    let mut val = Validity::new(program, &mut canon);
    (0..program.resources.buffers.len()).map(|b| val.buffer(b)).collect()
}

/// Buffer loads through a descriptor that is not a valid runtime value read guest memory by the
/// descriptor's base address, as the reference's `ResourceKind::IndirectBuffer`
/// (ResourceTracking.cpp:5789-5795; GetHandle :5500-5521 returns false for such a V#), so no
/// buffer resource exists for them: each `BufferLoad` becomes a `DeviceAddrLoad` at
/// `base + byte offset` (base = dword 0 | (dword 1 & 0xffff) << 32) and a `BufferStride` of such
/// a buffer reads the stride field of dword 1 (bits 16..29). Writes through such a descriptor
/// take the one bound buffer whose descriptor every dword's Phi web carries (CarriedBufferSource
/// :5536-5555). Formatted loads and other writes keep their (GPU-selected) buffer. Returns the
/// number of rewritten operations.
pub fn lower_gpu_selected_buffers(program: &mut IrProgram) -> usize {
    use crate::ir::IrInst;
    use crate::types::{BufferId, IrType};
    let n = program.resources.buffers.len();
    if n == 0 {
        return 0;
    }
    let (valid, carried) = {
        let mut canon = Canon::new(program);
        let mut val = Validity::new(program, &mut canon);
        let valid: Vec<bool> = (0..n).map(|b| val.buffer(b)).collect();
        // CarriedBufferSource: per invalid buffer, the unique valid buffer each of whose dwords
        // is equivalent to some node of the corresponding dword's Phi web
        let mut carried: Vec<Option<u32>> = vec![None; n];
        let identities: Vec<Vec<u32>> = program.resources.buffers.iter().map(|b| b.identity.clone()).collect();
        let canon = val.canon();
        for b in (0..n).filter(|&b| !valid[b]) {
            let id = &identities[b];
            if id.len() != 4 {
                continue;
            }
            let webs: Vec<HashSet<u32>> = id
                .iter()
                .map(|&w| {
                    let (web, leaves) = canon.web(w);
                    let mut s: HashSet<u32> = web.into_iter().chain(leaves).collect();
                    s.insert(w);
                    s.into_iter().map(|x| canon.get(x)).collect()
                })
                .collect();
            let mut found: Vec<u32> = Vec::new();
            for c in (0..n).filter(|&c| valid[c] && identities[c].len() == 4) {
                if (0..4).all(|k| webs[k].contains(&canon.get(identities[c][k]))) {
                    found.push(c as u32);
                }
            }
            if found.len() == 1 {
                carried[b] = Some(found[0]);
            }
        }
        (valid, carried)
    };
    if valid.iter().all(|&v| v) {
        return 0;
    }
    let identities: Vec<Vec<u32>> = program.resources.buffers.iter().map(|b| b.identity.clone()).collect();
    // byte-address values of `x >> 2` dword offsets (the emitter's MUBUF form)
    let mut shr2: HashMap<u32, ValueId> = HashMap::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();
    for b in &program.blocks {
        for i in &b.insts {
            if let IrOp::ConstU32(c) = i.op {
                consts.insert(i.id.0, c);
            }
        }
    }
    for b in &program.blocks {
        for i in &b.insts {
            if let IrOp::LShr(x, s) = i.op {
                if consts.get(&s.0) == Some(&2) {
                    shr2.insert(i.id.0, x);
                }
            }
        }
    }
    let mut next = program.next_value_id;
    let mut new_types: Vec<(u32, IrType)> = Vec::new();
    let mut rewritten = 0usize;
    for block in &mut program.blocks {
        let old = std::mem::take(&mut block.insts);
        let mut out: Vec<IrInst> = Vec::with_capacity(old.len());
        for inst in old {
            let mut emit = |out: &mut Vec<IrInst>, ty: IrType, u: Uniformity, op: IrOp| {
                let id = ValueId(next);
                next += 1;
                new_types.push((id.0, ty));
                out.push(IrInst { id, ty, uniformity: u, op });
                id
            };
            let gpu = |b: &BufferId| (b.0 as usize) < n && !valid[b.0 as usize];
            match &inst.op {
                IrOp::BufferLoad { buffer, dword_offset, count, .. } if gpu(buffer) && identities[buffer.0 as usize].len() >= 2 => {
                    let d = &identities[buffer.0 as usize];
                    let (d0, d1) = (ValueId(d[0]), ValueId(d[1]));
                    let u = inst.uniformity;
                    let byte = match shr2.get(&dword_offset.0) {
                        Some(&x) => x,
                        None => {
                            let two = emit(&mut out, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
                            emit(&mut out, IrType::U32, u, IrOp::Shl(*dword_offset, two))
                        }
                    };
                    let lo = emit(&mut out, IrType::U32, u, IrOp::IAdd(d0, byte));
                    let carry = emit(&mut out, IrType::Bool, u, IrOp::CmpLtU(lo, d0));
                    let one = emit(&mut out, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(1));
                    let zero = emit(&mut out, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
                    let c = emit(&mut out, IrType::U32, u, IrOp::Select { cond: carry, if_true: one, if_false: zero });
                    let m = emit(&mut out, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0xffff));
                    let h16 = emit(&mut out, IrType::U32, u, IrOp::BitAnd(d1, m));
                    let hi = emit(&mut out, IrType::U32, u, IrOp::IAdd(h16, c));
                    out.push(IrInst {
                        id: inst.id,
                        ty: inst.ty,
                        uniformity: inst.uniformity,
                        op: IrOp::DeviceAddrLoad { addr_lo: lo, addr_hi: hi, byte_offset: 0, count: *count },
                    });
                    rewritten += 1;
                }
                IrOp::BufferStride { buffer } if gpu(buffer) && carried[buffer.0 as usize].is_none() && identities[buffer.0 as usize].len() >= 2 => {
                    let d1 = ValueId(identities[buffer.0 as usize][1]);
                    let off = emit(&mut out, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(16));
                    let cnt = emit(&mut out, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(14));
                    out.push(IrInst {
                        id: inst.id,
                        ty: inst.ty,
                        uniformity: inst.uniformity,
                        op: IrOp::BitFieldExtractU { base: d1, offset: off, count: cnt },
                    });
                    rewritten += 1;
                }
                _ => {
                    let mut inst = inst;
                    match &mut inst.op {
                        IrOp::BufferStore { buffer, .. }
                        | IrOp::BufferAtomic { buffer, .. }
                        | IrOp::BufferAtomic64 { buffer, .. }
                        | IrOp::BufferStoreFormat { buffer, .. }
                        | IrOp::BufferStoreSubword { buffer, .. }
                        | IrOp::BufferStride { buffer } => {
                            if let Some(Some(c)) = carried.get(buffer.0 as usize) {
                                *buffer = BufferId(*c);
                                rewritten += 1;
                            }
                        }
                        _ => {}
                    }
                    out.push(inst);
                }
            }
        }
        block.insts = out;
    }
    program.next_value_id = next;
    for (id, ty) in new_types {
        if program.value_types.len() <= id as usize {
            program.value_types.resize(id as usize + 1, IrType::U32);
        }
        program.value_types[id as usize] = ty;
    }
    rewritten
}

/// Per image resource: `Some((table buffer, first dword offset))` when its descriptor is not a
/// valid runtime value and every dword is a scalar buffer read of one descriptor table at
/// `dynamic + constant` dword offsets with consecutive constants: the reference plans such a
/// handle as an indirect descriptor (TryMakeTableDescriptor / MatchDescriptorReads,
/// ResourceTracking.cpp:3746-3832, :4015) whose source holds the table, offset and stride but
/// not the key (InternSource :1713-1767), so every image read from the same table position is
/// one resource.
pub fn image_table_sources(program: &IrProgram) -> Vec<Option<(u32, u32, Vec<u32>)>> {
    let ids: Vec<Vec<u32>> = program.resources.images.iter().map(|i| i.identity.clone()).collect();
    table_sources(program, &ids, false)
}

/// [`image_table_sources`] for samplers (sampler handles are planned the same way, :5474-5477),
/// The reference plans samplers as finite descriptors first (:5459, one source per candidate),
/// which is not ported; the third field is the key's shape when requested.
pub fn sampler_table_sources(program: &IrProgram) -> Vec<Option<(u32, u32, Vec<u32>)>> {
    let ids: Vec<Vec<u32>> = program.resources.samplers.iter().map(|i| i.identity.clone()).collect();
    // measured on the sample: keeping the key (table position of a key read from a table)
    // separates more samplers than the reference (finite descriptors not ported); without it
    // fewer: the keyless rule matches more modules
    table_sources(program, &ids, false)
}

/// Border-clamp bits of sampler dword 0 (ResourceTracking.cpp:31): when none is set, dword 3
/// is unused and the reference's MakeSource replaces it with literal 0 (:1457-1462).
const SAMPLER_BORDER_CLAMP: u32 = (1 << 2) | (1 << 5) | (1 << 8);
/// Canonical-id sentinel for literal 0 when the program has no `ConstU32(0)` to canonicalize
/// to; value ids never reach it.
const ZERO_SENT: u32 = u32::MAX - 6;

/// The canonical id of literal 0 for [`normalized_sampler_ids`]: the canonical representative
/// of a `ConstU32(0)` instruction, or [`ZERO_SENT`] when the program has none.
pub fn sampler_zero(canon: &mut Canon<'_>, program: &IrProgram) -> u32 {
    for b in &program.blocks {
        for i in &b.insts {
            if matches!(i.op, IrOp::ConstU32(0)) {
                return canon.get(i.id.0);
            }
        }
    }
    ZERO_SENT
}

/// Canonical ids of a sampler identity's four dwords after the border-clamp normalization
/// (ResourceTracking.cpp:1457-1462).
pub fn normalized_sampler_ids(canon: &mut Canon<'_>, zero: u32, ids: &[u32]) -> Vec<u32> {
    let nids: Vec<u32> = ids.iter().map(|&v| canon.get(v)).collect();
    if nids.len() == 4 {
        if let Some(IrOp::ConstU32(c0)) = canon.op(nids[0]) {
            if *c0 & SAMPLER_BORDER_CLAMP == 0 {
                let mut n = nids.clone();
                n[3] = zero;
                return n;
            }
        }
    }
    nids
}

/// The literal descriptor `[u32; 4]` of a sampler identity when every normalized dword is a
/// constant (dword 3 forced to 0 by the border rule counts), else `None`.
pub fn sampler_literal(canon: &mut Canon<'_>, zero: u32, ids: &[u32]) -> Option<[u32; 4]> {
    let n = normalized_sampler_ids(canon, zero, ids);
    if n.len() != 4 {
        return None;
    }
    let mut q = [0u32; 4];
    for (w, &v) in n.iter().enumerate() {
        q[w] = if v == ZERO_SENT {
            0
        } else {
            match canon.op(v) {
                Some(IrOp::ConstU32(c)) => *c,
                _ => return None,
            }
        };
    }
    Some(q)
}

/// Finite sampler descriptors (TryMakeFiniteDescriptor, ResourceTracking.cpp:4869-5008),
/// restricted to samplers: when a sampler handle's four dwords are not all valid runtime
/// values and every invalid dword is a `Select` or `Phi` choice whose arms lead, through
/// further choices, to descriptors of four literal U32 dwords, the reference interns one
/// finite source whose leaf list (in discovery order) is the sampler's identity — handles
/// with the same ordered leaf set merge into one root sampler whose `indirect_resources`
/// are the leaf samplers (AddSampler :5879-5904). Returns per sampler the ordered leaf
/// literal descriptors (`[u32; 4]` constant dwords), or `None` when the reference would not
/// plan it finitely. Divergence notes: lane reads (`ReadFirstLane`) never occur in our IR,
/// switch-edge impossibility and `AvailableBefore` anchor ordering are not modelled, and the
/// adjusted-sample (`image_sample_*_a`) use restriction is not tracked.
pub fn sampler_finite_sources(program: &IrProgram) -> Vec<Option<Vec<[u32; 4]>>> {
    let n = program.resources.samplers.len();
    let mut out = vec![None; n];
    if n == 0 {
        return out;
    }
    // Every use of the handle must be a plain sample (ImageSampleRaw); gathers and LOD
    // queries keep the ordinary planning path (ResourceTracking.cpp:4874-4879).
    let mut sample_only = vec![true; n];
    for b in &program.blocks {
        for i in &b.insts {
            match &i.op {
                IrOp::ImageGather4 { sampler, .. } | IrOp::ImageQueryLod { sampler, .. }
                    if (sampler.0 as usize) < n =>
                {
                    sample_only[sampler.0 as usize] = false;
                }
                _ => {}
            }
        }
    }
    let block_of: HashMap<u32, usize> = program
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(bi, b)| b.insts.iter().map(move |i| (i.id.0, bi)))
        .collect();
    let mut canon = Canon::new(program);
    let zero = sampler_zero(&mut canon, program);
    let mut val = Validity::new(program, &mut canon);
    for (idx, s) in program.resources.samplers.iter().enumerate() {
        let id = &s.identity;
        if !sample_only[idx] || id.len() != 4 || id.is_empty() {
            continue;
        }
        let nids = normalized_sampler_ids(val.canon(), zero, id);
        let Ok(nids) = <[u32; 4]>::try_from(nids.as_slice()) else { continue };
        let mut w = FiniteWalk {
            val: Validity::new(program, val.canon()),
            block_of: &block_of,
            nodes: Vec::new(),
            seen: HashMap::new(),
            leaves: Vec::new(),
            leaf_set: HashSet::new(),
        };
        // a fully valid descriptor is never a finite plan (the reference's visit returns a
        // lone leaf and TryMakeFiniteDescriptor rejects it, :4962)
        if (0..4).all(|k| w.dvalid(nids[k])) {
            continue;
        }
        if let Some(root) = w.visit(nids) {
            if root != 0 || w.nodes[root as usize].leaf {
                continue;
            }
            out[idx] = Some(w.leaves);
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FiniteKind {
    Select,
    Phi,
}

struct FiniteNode {
    leaf: bool,
    children: Vec<u32>,
}

/// The choice-tree enumeration of [`sampler_finite_sources`] (the `visit` lambda of
/// TryMakeFiniteDescriptor, :4889-4958).
struct FiniteWalk<'c, 'a> {
    val: Validity<'c, 'a>,
    block_of: &'c HashMap<u32, usize>,
    nodes: Vec<FiniteNode>,
    seen: HashMap<[u32; 4], u32>,
    leaves: Vec<[u32; 4]>,
    leaf_set: HashSet<[u32; 4]>,
}

impl FiniteWalk<'_, '_> {
    fn dvalid(&mut self, v: u32) -> bool {
        v == ZERO_SENT || self.val.valid(v)
    }

    fn literal(&mut self, v: u32) -> Option<u32> {
        if v == ZERO_SENT {
            return Some(0);
        }
        match self.val.canon().op(v) {
            Some(IrOp::ConstU32(c)) => Some(*c),
            _ => None,
        }
    }

    /// Returns the choice index for descriptor dwords `d`, or `None` when the reference
    /// would reject the plan (`UINT32_MAX` propagates to the root).
    fn visit(&mut self, d: [u32; 4]) -> Option<u32> {
        if let Some(&i) = self.seen.get(&d) {
            return Some(i);
        }
        if self.nodes.len() >= 4096 {
            return None;
        }
        let idx = self.nodes.len() as u32;
        self.seen.insert(d, idx);
        self.nodes.push(FiniteNode { leaf: false, children: Vec::new() });
        let bad = (0..4).find(|&w| !self.dvalid(d[w]));
        let Some(bad) = bad else {
            let mut quad = [0u32; 4];
            for w in 0..4 {
                quad[w] = self.literal(d[w])?;
            }
            if self.leaf_set.insert(quad) {
                self.leaves.push(quad);
            }
            self.nodes[idx as usize].leaf = true;
            return Some(idx);
        };
        let b = d[bad];
        let (kind, count) = match self.val.canon().op(b) {
            Some(IrOp::Select { .. }) => (FiniteKind::Select, 2usize),
            Some(IrOp::Phi { incoming }) if !incoming.is_empty() => (FiniteKind::Phi, incoming.len()),
            _ => return None,
        };
        let bblock = *self.block_of.get(&b)?;
        // the non-value operand every selected word must share: the select condition, or
        // (for Phis) only the arm count and parent block are constrained (:4918-4930)
        let bcond = match (kind, self.val.canon().op(b)) {
            (FiniteKind::Select, Some(IrOp::Select { cond, .. })) => self.val.canon().get(cond.0),
            _ => 0,
        };
        let b_arms: Vec<(u32, u32)> = match (kind, self.val.canon().op(b)) {
            (FiniteKind::Phi, Some(IrOp::Phi { incoming })) => {
                incoming.iter().map(|(blk, v)| (blk.0, v.0)).collect()
            }
            _ => Vec::new(),
        };
        let mut selected = [false; 4];
        for w in 0..4 {
            let dw = d[w];
            let same = match (kind, self.val.canon().op(dw)) {
                (FiniteKind::Select, Some(IrOp::Select { cond, .. })) => {
                    self.block_of.get(&dw) == Some(&bblock) && {
                        let c = self.val.canon().get(cond.0);
                        c == bcond
                    }
                }
                (FiniteKind::Phi, Some(IrOp::Phi { incoming })) => {
                    self.block_of.get(&dw) == Some(&bblock) && incoming.len() == count
                }
                _ => false,
            };
            if same {
                selected[w] = true;
            } else if !self.dvalid(dw) {
                return None;
            }
        }
        let mut children = Vec::with_capacity(count);
        for arm in 0..count {
            let mut child = d;
            for w in 0..4 {
                if !selected[w] {
                    continue;
                }
                let sw = d[w];
                let nv = match kind {
                    FiniteKind::Select => {
                        let (t, f) = match self.val.canon().op(sw) {
                            Some(IrOp::Select { if_true, if_false, .. }) => (*if_true, *if_false),
                            _ => return None,
                        };
                        self.val.canon().get(if arm == 0 { t.0 } else { f.0 })
                    }
                    FiniteKind::Phi => {
                        let want = b_arms.get(arm).map(|a| a.0)?;
                        let inc = match self.val.canon().op(sw) {
                            Some(IrOp::Phi { incoming }) => incoming,
                            _ => return None,
                        };
                        let found = inc.iter().find(|(blk, _)| blk.0 == want).map(|(_, v)| v.0)?;
                        self.val.canon().get(found)
                    }
                };
                child[w] = nv;
            }
            children.push(self.visit(child)?);
        }
        self.nodes[idx as usize].children = children;
        Some(idx)
    }
}

fn table_sources(program: &IrProgram, ids: &[Vec<u32>], with_key: bool) -> Vec<Option<(u32, u32, Vec<u32>)>> {
    let mut canon = Canon::new(program);
    let mut consts: HashMap<u32, u32> = HashMap::new();
    for b in &program.blocks {
        for i in &b.insts {
            if let IrOp::ConstU32(c) = i.op {
                consts.insert(i.id.0, c);
            }
        }
    }
    let mut val = Validity::new(program, &mut canon);
    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        if id.is_empty() || id.iter().all(|&v| val.valid(v)) {
            out.push(None);
            continue;
        }
        let mut table: Option<(u32, u32)> = None;
        let mut keys: Vec<u32> = Vec::new();
        let mut ok = true;
        for (k, &w) in id.iter().enumerate() {
            let w = val.canon().get(w);
            let Some(IrOp::BufferLoad { buffer, dword_offset, .. }) = val.canon().op(w) else {
                ok = false;
                break;
            };
            let Some((c, stride, key)) = table_offset(val.canon(), &consts, dword_offset.0, 0) else {
                ok = false;
                break;
            };
            let c = c.wrapping_add(stride.wrapping_mul(1 << 20));
            if with_key {
                keys.push(key);
            }
            match table {
                None if k == 0 => table = Some((buffer.0, c)),
                Some((b, c0)) if b == buffer.0 && c == c0 + k as u32 => {}
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        keys.dedup();
        let key: Vec<u32> = if !with_key {
            Vec::new()
        } else if keys.len() == 1 {
            // a key read from a table itself: its table position (one level, as the image rule)
            let k = val.canon().get(keys[0]);
            match val.canon().op(k) {
                Some(IrOp::BufferLoad { buffer, dword_offset, .. }) => {
                    let (b, d) = (buffer.0, dword_offset.0);
                    match table_offset(val.canon(), &consts, d, 0) {
                        Some((o, st, _)) => vec![u32::MAX - 2, b, o, st],
                        None => vec![k],
                    }
                }
                _ => vec![k],
            }
        } else {
            ok = false;
            Vec::new()
        };
        out.push(if ok { table.map(|(b, c)| (b, c, key)) } else { None });
    }
    out
}

/// MatchTableOffset (ResourceTracking.cpp:1961-1995) on a dword offset: (constant offset,
/// stride) of `key * stride + offset` through adds of constants, shifts and multiplies by
/// constants and masks; the key itself is not part of the indirect source.
fn table_offset(canon: &mut Canon<'_>, consts: &HashMap<u32, u32>, v: u32, depth: u32) -> Option<(u32, u32, u32)> {
    if depth > 16 {
        return Some((0, 1, v));
    }
    let v = canon.get(v);
    let op = canon.op(v);
    let k = |x: &ValueId| const_eval(canon, consts, x.0, 0);
    Some(match op {
        Some(IrOp::ConstU32(c)) => (*c, 0, u32::MAX),
        Some(IrOp::IAdd(a, b)) => match (k(a), k(b)) {
            (_, Some(c)) => {
                let (o, s, key) = table_offset(canon, consts, a.0, depth + 1)?;
                (o.wrapping_add(c), s, key)
            }
            (Some(c), _) => {
                let (o, s, key) = table_offset(canon, consts, b.0, depth + 1)?;
                (o.wrapping_add(c), s, key)
            }
            _ => (0, 1, v),
        },
        Some(IrOp::Shl(a, b)) if k(b).is_some() => {
            let n = k(b).unwrap_or(0) & 31;
            let (o, s, key) = table_offset(canon, consts, a.0, depth + 1)?;
            (o << n, s << n, key)
        }
        Some(IrOp::LShr(a, b)) if k(b).is_some() => {
            let n = k(b).unwrap_or(0) & 31;
            let (o, s, key) = table_offset(canon, consts, a.0, depth + 1)?;
            (o >> n, s >> n, key)
        }
        Some(IrOp::IMul(a, b)) if k(b).is_some() => {
            let m = k(b).unwrap_or(1);
            let (o, s, key) = table_offset(canon, consts, a.0, depth + 1)?;
            (o.wrapping_mul(m), s.wrapping_mul(m), key)
        }
        Some(IrOp::BitAnd(a, b)) if k(b).is_some() => table_offset(canon, consts, a.0, depth + 1)?,
        _ => (0, 1, v),
    })
}

/// The constant a value folds to (constants under integer ALU ops), if any.
fn const_eval(canon: &Canon<'_>, consts: &HashMap<u32, u32>, v: u32, depth: u32) -> Option<u32> {
    if let Some(&c) = consts.get(&v) {
        return Some(c);
    }
    if depth > 8 {
        return None;
    }
    let e = |x: &ValueId| const_eval(canon, consts, x.0, depth + 1);
    match canon.op(v)? {
        IrOp::BitAnd(a, b) => Some(e(a)? & e(b)?),
        IrOp::BitOr(a, b) => Some(e(a)? | e(b)?),
        IrOp::IAdd(a, b) => Some(e(a)?.wrapping_add(e(b)?)),
        IrOp::ISub(a, b) => Some(e(a)?.wrapping_sub(e(b)?)),
        IrOp::IMul(a, b) => Some(e(a)?.wrapping_mul(e(b)?)),
        IrOp::Shl(a, b) => Some(e(a)?.wrapping_shl(e(b)? & 31)),
        IrOp::LShr(a, b) => Some(e(a)?.wrapping_shr(e(b)? & 31)),
        _ => None,
    }
}
