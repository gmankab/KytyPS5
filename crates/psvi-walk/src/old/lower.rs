//! Lowering of a decoded plan to a walk program: the static half of the reference's
//! `WalkerCompiler` (SrtWalker.cpp:640-1020: `Consume`, `Evaluate`, `Analyze`, `AnalyzeRead`,
//! `MarkForwardedReads`, `MarkBranchReads`, thunk selection), so that executing the program
//! repeats what the JIT code does, load order included.

use super::decode::{Plan, Val, kind, ty};
use super::op;
use super::opcodes::OPCODES;
use crate::program::{
    AluOp, Block, BufferRoot, FlatRead, GATE_ALWAYS, INVALID, ImageRoot, Indirect, LoadKind, Node,
    Op, Operand, Output, PointerTable, Program, Range, SamplerRoot, Selector, Source, UniformFill,
    Walked,
};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

/// Why a plan is not lowered (the reference walker stays in charge of it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Coverage {
    Covered,
    IndirectDescriptor,
    ImageHeap,
    BlockShape,
    Malformed,
}

impl Coverage {
    pub fn name(self) -> &'static str {
        match self {
            Coverage::Covered => "covered",
            Coverage::IndirectDescriptor => "indirect descriptor root",
            Coverage::ImageHeap => "image heap root",
            Coverage::BlockShape => "block shape",
            Coverage::Malformed => "malformed plan",
        }
    }
}

#[derive(Clone, Debug, Default)]
struct ANode {
    inst: u32,
    ctx: u32,
    result: Operand,
    args: Vec<Operand>,
    pending: bool,
    referenced: bool,
    masked: bool,
    forward: bool,
    branch: bool,
}

struct Lw<'a> {
    p: &'a Plan,
    masks: Vec<Val>,
    nodes: Vec<ANode>,
    /// (context, instruction) -> analysis node + 1 (0: none), one dense row per context
    memo: Vec<Vec<u32>>,
    /// control Phis (instructions with predecessor blocks)
    malformed: bool,
}

fn is_select(o: u16) -> bool {
    o == op::SelectU1 || o == op::SelectU32 || o == op::SelectF32
}

fn is_uniform_op(o: u16) -> bool {
    use op::*;
    [
        ConditionRef,
        BitCastU32F32,
        BitCastF32U32,
        ConvertU32F32,
        ConvertS32F32,
        ConvertF32U32,
        CompositeConstructU64,
        CompositeExtractU64,
        CompositeConstructU32x2,
        CompositeExtractU32x2,
        BitFieldInsert,
        BitFieldUExtract,
        BitFieldSExtract,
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
        ShiftLeftLogical32,
        ShiftLeftLogical64,
        ShiftRightLogical32,
        ShiftRightLogical64,
        ShiftRightArithmetic32,
        ShiftRightArithmetic64,
        BitwiseAnd32,
        BitwiseAnd64,
        BitwiseOr32,
        BitwiseXor32,
        BitwiseNot32,
        SelectU1,
        SelectU32,
        SelectF32,
        ULessThan32,
        ULessThanEqual32,
        IEqual32,
        IEqual64,
        UGreaterThan32,
        SGreaterThanEqual32,
        INotEqual32,
        INotEqual64,
        LogicalOr,
        LogicalAnd,
        LogicalXor,
        LogicalNot,
        FPOrdLessThanEqual32,
        FPOrdGreaterThanEqual32,
        FPIsNan32,
        FPMul32,
        FPRecipIFlag32,
        FPTrunc32,
    ]
    .contains(&o)
}

fn is_read(o: u16) -> bool {
    o == op::LoadAddressU32 || o == op::ReadConstBuffer || o == op::LoadBufferU32
}

fn imm_bits(v: Val) -> Option<u64> {
    match v {
        Val::Imm { ty: t, bits }
            if [ty::U1, ty::U8, ty::U16, ty::U32, ty::U64, ty::F32].contains(&t) =>
        {
            Some(bits)
        }
        _ => None,
    }
}

const U32_ZERO: Val = Val::Imm {
    ty: ty::U32,
    bits: 0,
};

impl<'a> Lw<'a> {
    fn inst(&self, i: u32) -> &'a super::decode::Inst {
        &self.p.insts[i as usize]
    }

    fn arg(&self, i: u32, k: usize) -> Val {
        self.inst(i).args.get(k).copied().unwrap_or(Val::Void)
    }

    /// Value::Resolve: follows Identity (bounded against cycles in damaged plans).
    fn resolve(&self, mut v: Val) -> Val {
        for _ in 0..=self.p.insts.len() {
            match v {
                Val::Inst(i) if self.inst(i).op == op::IDENTITY => v = self.arg(i, 0),
                _ => return v,
            }
        }
        Val::Void
    }

    fn val_type(&self, v: Val) -> u32 {
        let mut v = v;
        for _ in 0..=self.p.insts.len() {
            match v {
                Val::Void => return ty::VOID,
                Val::Imm { ty, .. } => return ty,
                Val::Inst(i) => {
                    let ins = self.inst(i);
                    if ins.op == op::PHI {
                        return ins.flags as u32;
                    }
                    if ins.op == op::IDENTITY {
                        v = self.arg(i, 0);
                        continue;
                    }
                    return OPCODES[ins.op as usize].1;
                }
            }
        }
        ty::VOID
    }

    fn mem_index(&self, i: u32) -> Option<usize> {
        let idx = (self.inst(i).flags & 0xffff_ffff) as usize;
        (idx < self.p.memory_info.len()).then_some(idx)
    }

    /// IsRawRead (SrtWalker.cpp:44-69).
    fn is_raw_read(&self, i: u32) -> bool {
        let ins = self.inst(i);
        if !is_read(ins.op) {
            return false;
        }
        let Some(idx) = self.mem_index(i) else {
            return false;
        };
        let m = &self.p.memory_info[idx];
        if ins.op != op::LoadBufferU32 {
            return (ins.op == op::LoadAddressU32 && m.kind == kind::SCALAR_ADDRESS)
                || (ins.op == op::ReadConstBuffer && m.kind == kind::SCALAR_BUFFER);
        }
        if ins.args.len() != 5
            || m.kind != kind::BUFFER
            || m.typed()
            || m.formatted()
            || m.coherent()
            || m.data_bits() != 32
            || m.data_dwords() != 1
            || m.idxen()
            || m.offen()
            || m.offset() != 0
            || self.val_type(ins.args[4]) != ty::U1
        {
            return false;
        }
        (1..=3).all(|k| self.resolve(ins.args[k]) == U32_ZERO)
    }

    /// EquivalentValue (Program.cpp:97-136, 196-213).
    fn equivalent(&self, l: Val, r: Val, visited: &mut HashSet<(u32, u32)>) -> bool {
        let (l, r) = (self.resolve(l), self.resolve(r));
        if l == r {
            return true;
        }
        let (Val::Inst(a), Val::Inst(b)) = (l, r) else {
            return false;
        };
        if self.val_type(l) != self.val_type(r) {
            return false;
        }
        let (x, y) = (self.inst(a), self.inst(b));
        if x.op != y.op || x.args.len() != y.args.len() {
            return false;
        }
        if !visited.insert((a, b)) {
            return true;
        }
        let runtime_read = x.op == op::ReadConstBuffer
            || x.op == op::LoadAddressU8
            || x.op == op::LoadAddressU16
            || x.op == op::LoadAddressU32;
        if runtime_read {
            match (self.mem_index(a), self.mem_index(b)) {
                (Some(i), Some(j)) if self.p.memory_info[i] == self.p.memory_info[j] => {}
                _ => return false,
            }
        } else if x.op != op::ReadConst && x.flags != y.flags {
            return false;
        }
        (0..x.args.len()).all(|k| self.equivalent(x.args[k], y.args[k], visited))
    }

    /// ResolveInvariantPhi (Program.cpp:227-256).
    fn invariant_phi(&self, v: Val) -> Val {
        let v = self.resolve(v);
        let Val::Inst(root) = v else { return v };
        if self.inst(root).op != op::PHI {
            return v;
        }
        let mut invariant = Val::Void;
        let mut pending = vec![v];
        let mut visited = HashSet::default();
        while let Some(c) = pending.pop() {
            let c = self.resolve(c);
            if let Val::Inst(i) = c
                && self.inst(i).op == op::PHI
            {
                if !visited.insert(i) {
                    continue;
                }
                pending.extend(self.inst(i).args.iter().copied());
                continue;
            }
            if invariant == Val::Void {
                invariant = c;
            } else if !self.equivalent(invariant, c, &mut HashSet::default()) {
                return Val::Void;
            }
        }
        invariant
    }

    fn context(&mut self, mask: Val) -> u32 {
        let mask = self.resolve(mask);
        if let Some(k) = self.masks.iter().position(|m| *m == mask) {
            return k as u32;
        }
        self.masks.push(mask);
        (self.masks.len() - 1) as u32
    }

    /// Evaluate (SrtWalker.cpp:698-759): (operand, masked).
    fn evaluate(&mut self, v: Val, ctx: u32) -> (Operand, bool) {
        let v = self.resolve(v);
        let i = match v {
            Val::Void => return (Operand::Unknown, false),
            Val::Imm { .. } => {
                return (imm_bits(v).map_or(Operand::Unknown, Operand::Const), false);
            }
            Val::Inst(i) => i,
        };
        let mask = self.masks[ctx as usize];
        if ctx != 0 && v == mask {
            return (Operand::Const(1), true);
        }
        let o = self.inst(i).op;
        if ctx != 0
            && is_select(o)
            && self.inst(i).args.len() == 3
            && self.resolve(self.arg(i, 0)) == mask
        {
            return (self.evaluate(self.arg(i, 1), ctx).0, true);
        }
        match o {
            _ if o == op::BitCastU32F32 || o == op::BitCastF32U32 || o == op::ConditionRef => {
                return self.evaluate(self.arg(i, 0), ctx);
            }
            _ if o == op::CompositeExtractU32x2 => {
                let src = self.resolve(self.arg(i, 0));
                let index = self.resolve(self.arg(i, 1));
                let Val::Inst(s) = src else {
                    self.malformed = true;
                    return (Operand::Unknown, false);
                };
                return match index {
                    Val::Imm { ty: ty::U32, bits }
                        if bits < 2 && self.inst(s).op == op::CompositeConstructU32x2 =>
                    {
                        self.evaluate(self.arg(s, bits as usize), ctx)
                    }
                    _ => (Operand::Unknown, false),
                };
            }
            _ if o == op::ReadFirstLane => {
                let c = self.context(self.arg(i, 1));
                return (self.evaluate(self.arg(i, 0), c).0, false);
            }
            _ if o == op::GetUserData => {
                let Val::Imm {
                    ty: ty::SCALAR_REG,
                    bits,
                } = self.arg(i, 0)
                else {
                    self.malformed = true;
                    return (Operand::Unknown, false);
                };
                let reg = bits as u32;
                let (base, count) = (self.p.user_data_base, self.p.user_data_count);
                if reg < base || reg - base >= count {
                    return (Operand::Unknown, false);
                }
                return (Operand::UserData(reg - base), false);
            }
            _ if o == op::GetShaderBase => return (Operand::ShaderBase, false),
            _ if o == op::PHI && self.inst(i).phi_blocks.is_empty() => {
                let inv = self.invariant_phi(v);
                if inv == Val::Void {
                    return (Operand::Unknown, false);
                }
                return self.evaluate(inv, ctx);
            }
            _ => {}
        }
        let next = self.nodes.len() as u32;
        let c = ctx as usize;
        if self.memo.len() <= c {
            self.memo.resize_with(c + 1, Vec::new);
        }
        if self.memo[c].is_empty() {
            self.memo[c] = vec![0; self.p.insts.len()];
        }
        if let Some(idx) = self.memo[c][i as usize].checked_sub(1) {
            let n = &mut self.nodes[idx as usize];
            if !n.pending {
                return (n.result, n.masked);
            }
            n.referenced = true;
            return (Operand::Node(idx), ctx != 0);
        }
        self.memo[c][i as usize] = next + 1;
        self.nodes.push(ANode {
            inst: i,
            ctx,
            pending: true,
            ..Default::default()
        });
        let r = self.analyze(next);
        let n = &mut self.nodes[next as usize];
        n.result = r;
        n.pending = false;
        if ctx != 0 && !n.masked && !n.referenced {
            let r0 = self.evaluate(v, 0).0;
            self.nodes[next as usize].result = r0;
            return (r0, false);
        }
        let n = &self.nodes[next as usize];
        (n.result, n.masked)
    }

    fn arg_of(&mut self, idx: u32, v: Val) -> Operand {
        let ctx = self.nodes[idx as usize].ctx;
        let (o, m) = self.evaluate(v, ctx);
        self.nodes[idx as usize].masked |= m;
        o
    }

    fn push_arg(&mut self, idx: u32, o: Operand) {
        self.nodes[idx as usize].args.push(o);
    }

    /// Analyze (SrtWalker.cpp:761-845).
    fn analyze(&mut self, idx: u32) -> Operand {
        let i = self.nodes[idx as usize].inst;
        let ins = self.inst(i);
        let o = ins.op;
        let me = Operand::Node(idx);
        let c = Operand::Const;
        if o == op::PHI {
            let mut known = false;
            for k in 0..ins.args.len() {
                let a = self.arg_of(idx, ins.args[k]);
                self.push_arg(idx, a);
                known |= a != Operand::Unknown;
            }
            return if known { me } else { Operand::Unknown };
        }
        if is_read(o) {
            return self.analyze_read(idx);
        }
        if is_select(o) {
            if ins.args.len() != 3 {
                self.malformed = true;
                return Operand::Unknown;
            }
            let pred = self.arg_of(idx, ins.args[0]);
            match pred {
                Operand::Unknown => return Operand::Unknown,
                Operand::Const(v) => return self.arg_of(idx, ins.args[if v != 0 { 1 } else { 2 }]),
                _ => {}
            }
            let a = self.arg_of(idx, ins.args[1]);
            let b = self.arg_of(idx, ins.args[2]);
            self.nodes[idx as usize].args = vec![pred, a, b];
            return if a == Operand::Unknown && b == Operand::Unknown {
                Operand::Unknown
            } else {
                me
            };
        }
        if o == op::ULessThan32 || o == op::ULessThanEqual32 {
            let less = o == op::ULessThan32;
            let bound = self.arg_of(idx, ins.args[if less { 1 } else { 0 }]);
            match bound {
                Operand::Unknown => return Operand::Unknown,
                Operand::Const(v) if v as u32 == 0 => return c(u64::from(!less)),
                _ => {}
            }
            let other = self.arg_of(idx, ins.args[if less { 0 } else { 1 }]);
            self.nodes[idx as usize].args = vec![bound, other];
            return if other == Operand::Unknown && matches!(bound, Operand::Const(_)) {
                Operand::Unknown
            } else {
                me
            };
        }
        if o == op::LogicalOr || o == op::LogicalAnd {
            let conj = o == op::LogicalAnd;
            let decides = |x: Operand| matches!(x, Operand::Const(v) if (v == 0) == conj);
            let a = self.arg_of(idx, ins.args[0]);
            if decides(a) {
                return c(u64::from(!conj));
            }
            let b = self.arg_of(idx, ins.args[1]);
            if decides(b) {
                return c(u64::from(!conj));
            }
            let (ac, bc) = (
                matches!(a, Operand::Const(_)),
                matches!(b, Operand::Const(_)),
            );
            if ac && bc {
                return c(u64::from(conj));
            }
            if ac && b == Operand::Unknown {
                return Operand::Unknown;
            }
            let mut refined = Operand::Unknown;
            if conj && a.may_be_unknown() {
                let cx = self.context(ins.args[0]);
                refined = self.evaluate(ins.args[1], cx).0;
                if refined == b || matches!(refined, Operand::Const(v) if v != 0) {
                    refined = Operand::Unknown;
                }
                if a == Operand::Unknown && matches!(refined, Operand::Const(_)) {
                    return c(0);
                }
            }
            if a == Operand::Unknown && refined == Operand::Unknown && (b == Operand::Unknown || bc)
            {
                return Operand::Unknown;
            }
            self.nodes[idx as usize].args = vec![a, b, refined];
            return me;
        }
        if o == op::CompositeExtractU64 {
            match self.resolve(ins.args.get(1).copied().unwrap_or_default()) {
                Val::Imm { ty: ty::U32, bits } if bits < 2 => {}
                _ => return Operand::Unknown,
            }
        }
        if !is_uniform_op(o) || o == op::CompositeConstructU32x2 {
            return Operand::Unknown;
        }
        for k in 0..ins.args.len() {
            let a = self.arg_of(idx, ins.args[k]);
            self.push_arg(idx, a);
            if a == Operand::Unknown {
                return Operand::Unknown;
            }
        }
        me
    }

    /// AnalyzeRead (SrtWalker.cpp:847-874).
    fn analyze_read(&mut self, idx: u32) -> Operand {
        let i = self.nodes[idx as usize].inst;
        let ins = self.inst(i);
        let handle = match self.resolve(ins.args.first().copied().unwrap_or_default()) {
            Val::Inst(h) => h,
            _ => return Operand::Unknown,
        };
        if !self.is_raw_read(i) {
            return Operand::Unknown;
        }
        let vector = ins.op == op::LoadBufferU32;
        if vector {
            let g = self.arg_of(idx, ins.args[4]);
            match g {
                Operand::Unknown => return Operand::Unknown,
                Operand::Const(0) => return Operand::Const(0),
                _ => {}
            }
            self.push_arg(idx, g);
        }
        let buffer = ins.op != op::LoadAddressU32;
        let Some(mi) = self.mem_index(i) else {
            return Operand::Unknown;
        };
        let offset = self.p.memory_info[mi].offset() as i32;
        let h = self.inst(handle);
        let mut failed = buffer && (h.args.len() != 4 || offset < 0);
        let words = [
            h.args.first().copied().unwrap_or_default(),
            h.args.get(1).copied().unwrap_or_default(),
            ins.args.get(1).copied().unwrap_or_default(),
        ];
        for w in words {
            let a = self.arg_of(idx, w);
            self.push_arg(idx, a);
            failed |= a == Operand::Unknown;
        }
        let mut word = 2;
        while buffer && !failed && word < 4 {
            let a = self.arg_of(idx, h.args[word]);
            self.push_arg(idx, a);
            failed |= a == Operand::Unknown;
            word += 1;
        }
        if !failed {
            return Operand::Node(idx);
        }
        if !vector || matches!(self.nodes[idx as usize].args[0], Operand::Const(_)) {
            return Operand::Unknown;
        }
        self.nodes[idx as usize].args.truncate(1);
        Operand::Node(idx)
    }

    fn thunk(&self, k: usize) -> bool {
        let n = &self.nodes[k];
        n.referenced || n.result == Operand::Node(k as u32)
    }

    fn is_read_node(&self, k: usize) -> bool {
        is_read(self.inst(self.nodes[k].inst).op)
    }

    /// MarkForwardedReads + MarkBranchReads (SrtWalker.cpp:878-984).
    fn mark_reads(
        &mut self,
        conditions: &[Operand],
        reads: &[Operand],
        descriptors: &[Vec<Operand>],
        outputs: &[Operand],
    ) {
        let n = self.nodes.len();
        let node_of = |o: &Operand| match *o {
            Operand::Node(v) if (v as usize) < n => Some(v as usize),
            _ => None,
        };
        let srt = &self.p.srt_reads;
        let mut uses = vec![0u32; n];
        let mut flat_uses = vec![0u32; n];
        let mut flat = vec![0u32; n];
        for (k, nd) in self.nodes.iter().enumerate() {
            for a in &nd.args {
                if let Some(v) = node_of(a) {
                    uses[v] += 1;
                }
            }
            if let Some(v) = node_of(&nd.result)
                && v != k
            {
                uses[v] += 1;
            }
        }
        for o in conditions
            .iter()
            .chain(descriptors.iter().flatten())
            .chain(outputs)
        {
            if let Some(v) = node_of(o) {
                uses[v] += 1;
            }
        }
        for (slot, o) in reads.iter().enumerate().take(srt.len()) {
            if let Some(v) = node_of(o) {
                flat_uses[v] += 1;
                flat[v] = srt[slot].1;
            }
        }
        for k in 0..n {
            let nd = &self.nodes[k];
            if self.is_read_node(k)
                && uses[k] == 0
                && flat_uses[k] == 1
                && !nd.referenced
                && nd.result == Operand::Node(k as u32)
                && (flat[k] as usize) < reads.len()
                && flat[k] < u32::MAX - 1
            {
                self.nodes[k].forward = true;
            }
        }
        // MarkBranchReads
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut condition_root = vec![false; n];
        let mut other_root = vec![false; n];
        let mut flat_words: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (k, nd) in self.nodes.iter().enumerate() {
            for a in &nd.args {
                if let Some(v) = node_of(a) {
                    users[v].push(k as u32);
                }
            }
            if let Some(v) = node_of(&nd.result)
                && v != k
            {
                users[v].push(k as u32);
            }
        }
        for o in conditions {
            if let Some(v) = node_of(o) {
                condition_root[v] = true;
            }
        }
        for o in descriptors.iter().flatten().chain(outputs) {
            if let Some(v) = node_of(o) {
                other_root[v] = true;
            }
        }
        for (slot, o) in reads.iter().enumerate().take(srt.len()) {
            if let Some(v) = node_of(o) {
                flat_words[v].push(srt[slot].1);
            }
        }
        let mut cond_only = vec![true; n];
        for k in 0..n {
            if other_root[k] || !flat_words[k].is_empty() || self.nodes[k].referenced {
                cond_only[k] = false;
            }
        }
        // Fixpoint "a node is condition-only while all its users are" by a worklist over the
        // users relation reversed (each node's operands): same result as repeated passes.
        let mut work: Vec<u32> = (0..n as u32).filter(|&k| !cond_only[k as usize]).collect();
        while let Some(u) = work.pop() {
            let nd = &self.nodes[u as usize];
            let res = node_of(&nd.result).filter(|&v| v != u as usize);
            for v in nd.args.iter().filter_map(node_of).chain(res) {
                if cond_only[v] {
                    cond_only[v] = false;
                    work.push(v as u32);
                }
            }
        }
        for k in 0..n {
            let nd = &self.nodes[k];
            if !self.is_read_node(k)
                || nd.forward
                || nd.referenced
                || other_root[k]
                || nd.result != Operand::Node(k as u32)
                || (users[k].is_empty() && !condition_root[k])
            {
                continue;
            }
            if !users[k].iter().all(|&u| cond_only[u as usize]) {
                continue;
            }
            if flat_words[k].iter().all(|&w| (w as usize) < reads.len()) {
                self.nodes[k].branch = true;
            }
        }
    }
}

fn alu_of(o: u16, flags: u64, args: &[Val], lw: &Lw<'_>) -> Option<AluOp> {
    use AluOp as A;
    use op::*;
    let flush = flags & 0xff != 0;
    Some(match o {
        _ if o == CompositeConstructU64 => A::ConstructU64,
        _ if o == CompositeExtractU64 => match lw.resolve(args.get(1).copied().unwrap_or_default())
        {
            Val::Imm { bits: 0, .. } => A::ExtractLo,
            _ => A::ExtractHi,
        },
        _ if o == IAdd32 => A::IAdd32,
        _ if o == IAdd64 => A::IAdd64,
        _ if o == ISub32 => A::ISub32,
        _ if o == ISub64 => A::ISub64,
        _ if o == IMul32 => A::IMul32,
        _ if o == UMulHi => A::UMulHi,
        _ if o == UMin32 => A::UMin32,
        _ if o == UMax32 => A::UMax32,
        _ if o == SMin32 => A::SMin32,
        _ if o == SMax32 => A::SMax32,
        _ if o == ConvertF32U32 => A::CvtF32FromU32,
        _ if o == ConvertU32F32 => A::CvtU32FromF32,
        _ if o == ConvertS32F32 => A::CvtS32FromF32,
        _ if o == FPMul32 => A::FMul32,
        _ if o == FPTrunc32 => A::FTrunc32,
        _ if o == FPRecipIFlag32 => A::FRcpPow2,
        _ if o == FPIsNan32 => A::FIsNan32,
        _ if o == FPOrdLessThanEqual32 => A::FLe32 { flush },
        _ if o == FPOrdGreaterThanEqual32 => A::FGe32 { flush },
        _ if o == BitwiseAnd32 => A::And32,
        _ if o == BitwiseAnd64 => A::And64,
        _ if o == BitwiseOr32 => A::Or32,
        _ if o == BitwiseXor32 => A::Xor32,
        _ if o == BitwiseNot32 => A::Not32,
        _ if o == ShiftLeftLogical32 => A::Shl32,
        _ if o == ShiftLeftLogical64 => A::Shl64,
        _ if o == ShiftRightLogical32 => A::Shr32,
        _ if o == ShiftRightLogical64 => A::Shr64,
        _ if o == ShiftRightArithmetic32 => A::Sar32,
        _ if o == ShiftRightArithmetic64 => A::Sar64,
        _ if o == BitFieldUExtract => A::BfeU,
        _ if o == BitFieldSExtract => A::BfeS,
        _ if o == BitFieldInsert => A::Bfi,
        _ if o == IEqual32 => A::Eq32,
        _ if o == INotEqual32 => A::Ne32,
        _ if o == IEqual64 => A::Eq64,
        _ if o == INotEqual64 => A::Ne64,
        _ if o == UGreaterThan32 => A::UGt32,
        _ if o == SGreaterThanEqual32 => A::SGe32,
        _ if o == LogicalXor => A::LXor,
        _ if o == LogicalNot => A::LNot,
        _ => return None,
    })
}

/// Lowers a decoded plan. `Err` names why the reference walker must be used instead.
pub fn lower(p: &Plan) -> Result<Program, Coverage> {
    if !p.resource_tracking_complete || !p.srt_plan_complete {
        return Ok(Program {
            always_fails: true,
            ..Default::default()
        });
    }
    let srcs = &p.descriptor_sources;
    if srcs.iter().any(|s| s.dword_count > 8) || p.uniform_fill.words > 4 {
        return Err(Coverage::Malformed);
    }
    let mut lw = Lw {
        p,
        masks: vec![Val::Void],
        nodes: Vec::new(),
        memo: Vec::new(),
        malformed: false,
    };
    // Consume (SrtWalker.cpp:655-696): descriptor gates and walked outputs, in the reference's
    // order (outputs deduplicated by instruction, gates accumulated).
    let mut gates: Vec<Vec<u32>> = vec![Vec::new(); srcs.len()];
    let mut out_values: Vec<Val> = Vec::new();
    let mut out_gates: Vec<Vec<u32>> = Vec::new();
    let mut out_index: HashMap<u32, u32> = HashMap::default();
    let mut add_output = |v: Val, gate: u32, lw: &Lw<'_>| {
        if let Val::Inst(i) = lw.resolve(v) {
            let k = *out_index.entry(i).or_insert_with(|| {
                out_values.push(Val::Inst(i));
                out_gates.push(Vec::new());
                (out_values.len() - 1) as u32
            });
            out_gates[k as usize].push(gate);
        }
    };
    let consume = |root: u32, gates: &mut Vec<Vec<u32>>, add_output: &mut dyn FnMut(Val, u32)| {
        let Some(src) = srcs.get(root as usize) else {
            return;
        };
        let Some(ind) = &src.indirect else {
            gates[root as usize].push(root);
            return;
        };
        let mut add = |s: u32| {
            if (s as usize) < srcs.len() {
                gates[s as usize].push(root);
            }
        };
        if ind.sources.is_empty() {
            add(ind.table_source);
            if let Some(sel) = &ind.selector {
                add(sel.source);
                if let Some(rows) = sel.rows {
                    add(rows[0]);
                }
            }
        }
        for &s in &ind.sources {
            add(s);
        }
        add_output(ind.key_count, root);
        add_output(ind.selector_first, root);
        add_output(ind.selector_mask, root);
    };
    {
        let mut ao = |v: Val, g: u32| add_output(v, g, &lw);
        for b in &p.buffers {
            consume(b.source, &mut gates, &mut ao);
        }
        for i in &p.images {
            consume(i.source, &mut gates, &mut ao);
        }
        for s in &p.samplers {
            let ind = srcs
                .get(s.source as usize)
                .and_then(|d| d.indirect.as_ref());
            match ind {
                Some(ind) if !ind.sources.is_empty() => {
                    let s0 = ind.sources[0];
                    if (s0 as usize) < srcs.len() {
                        gates[s0 as usize].push(s0);
                    }
                }
                _ => consume(s.source, &mut gates, &mut ao),
            }
        }
        let fill = &p.uniform_fill;
        if fill.words != 0 {
            for v in [fill.pattern_size, fill.element_count]
                .into_iter()
                .chain(fill.values)
            {
                ao(v, GATE_ALWAYS);
            }
        }
    }
    // Roots in the reference's order.
    let conditions: Vec<Operand> = p
        .control_flow
        .iter()
        .map(|b| lw.evaluate(b.condition, 0).0)
        .collect();
    let reads: Vec<Operand> = p.srt_reads.iter().map(|r| lw.evaluate(r.0, 0).0).collect();
    let mut descriptors: Vec<Vec<Operand>> = vec![Vec::new(); srcs.len()];
    for (s, d) in srcs.iter().enumerate() {
        if gates[s].is_empty() {
            continue;
        }
        for w in 0..d.dword_count as usize {
            let o = lw.evaluate(d.dwords[w], 0).0;
            descriptors[s].push(o);
        }
    }
    let outputs: Vec<Operand> = out_values.iter().map(|v| lw.evaluate(*v, 0).0).collect();
    if lw.malformed {
        return Err(Coverage::Malformed);
    }
    lw.mark_reads(&conditions, &reads, &descriptors, &outputs);

    // Thunk nodes become program nodes.
    let n = lw.nodes.len();
    let mut map = vec![u32::MAX; n];
    let mut count = 0u32;
    for (k, m) in map.iter_mut().enumerate() {
        if lw.thunk(k) {
            *m = count;
            count += 1;
        }
    }
    let mut bad = false;
    let mut remap = |o: Operand| -> Operand {
        match o {
            Operand::Node(v) => {
                let m = map.get(v as usize).copied().unwrap_or(u32::MAX);
                if m == u32::MAX {
                    bad = true;
                    Operand::Unknown
                } else {
                    Operand::Node(m)
                }
            }
            x => x,
        }
    };
    let mut prog = Program {
        flat_len: p.srt_reads.len() as u32,
        ..Default::default()
    };
    let mut user_data_max = 0u32;
    let note_ud = |o: Operand, m: &mut u32| {
        if let Operand::UserData(i) = o {
            *m = (*m).max(i + 1);
        }
    };
    let mut phi_nodes: Vec<(u32, u32)> = Vec::new(); // (analysis node, inst)
    for k in 0..n {
        if !lw.thunk(k) {
            continue;
        }
        let nd = lw.nodes[k].clone();
        let ins = lw.inst(nd.inst);
        let start = prog.operands.len() as u32;
        let push = |prog: &mut Program, o: Operand| prog.operands.push(o);
        let opk = if nd.result != Operand::Node(k as u32) {
            let r = remap(nd.result);
            note_ud(nd.result, &mut user_data_max);
            push(&mut prog, r);
            Op::Alias
        } else if ins.op == op::PHI {
            if ins.phi_blocks.len() != nd.args.len()
                || ins
                    .phi_blocks
                    .iter()
                    .any(|&b| b as usize >= p.control_flow.len())
            {
                return Err(Coverage::Malformed);
            }
            let pred = prog.phi_blocks.len() as u32;
            prog.phi_blocks.extend_from_slice(&ins.phi_blocks);
            for &a in &nd.args {
                note_ud(a, &mut user_data_max);
                let r = remap(a);
                push(&mut prog, r);
            }
            phi_nodes.push((k as u32, nd.inst));
            Op::Phi { pred }
        } else if is_read(ins.op) {
            let kind = if ins.op == op::LoadAddressU32 {
                LoadKind::Address
            } else if ins.op == op::ReadConstBuffer {
                LoadKind::ScalarBuffer
            } else {
                LoadKind::VectorBuffer
            };
            let offset = lw
                .mem_index(nd.inst)
                .map_or(0, |m| p.memory_info[m].offset() as i32);
            let skip = usize::from(kind == LoadKind::VectorBuffer);
            for (j, &a) in nd.args.iter().enumerate() {
                // A scalar load never reads V# word 3 (EmitRead loads it for vector loads only).
                if !(kind == LoadKind::ScalarBuffer && j == 4)
                    && !(j == 2 + skip && matches!(a, Operand::Const(_)))
                {
                    note_ud(a, &mut user_data_max);
                }
                let r = remap(a);
                push(&mut prog, r);
            }
            Op::Load { kind, offset }
        } else if is_select(ins.op) {
            for &a in &nd.args {
                note_ud(a, &mut user_data_max);
                let r = remap(a);
                push(&mut prog, r);
            }
            Op::Select
        } else if ins.op == op::ULessThan32 || ins.op == op::ULessThanEqual32 {
            for &a in &nd.args {
                note_ud(a, &mut user_data_max);
                let r = remap(a);
                push(&mut prog, r);
            }
            if ins.op == op::ULessThan32 {
                Op::ULt
            } else {
                Op::ULe
            }
        } else if ins.op == op::LogicalAnd || ins.op == op::LogicalOr {
            for &a in &nd.args {
                note_ud(a, &mut user_data_max);
                let r = remap(a);
                push(&mut prog, r);
            }
            if ins.op == op::LogicalAnd {
                Op::And
            } else {
                Op::Or
            }
        } else {
            let Some(a) = alu_of(ins.op, ins.flags, &ins.args, &lw) else {
                return Err(Coverage::Malformed);
            };
            let take = a.arity();
            if nd.args.len() < take {
                return Err(Coverage::Malformed);
            }
            for &x in nd.args.iter().take(take) {
                note_ud(x, &mut user_data_max);
                let r = remap(x);
                push(&mut prog, r);
            }
            Op::Alu(a)
        };
        prog.nodes.push(Node {
            op: opk,
            args: start,
            nargs: prog.operands.len() as u32 - start,
        });
    }
    // Blocks, rechecks, flat reads.
    let nb = p.control_flow.len();
    let mut rechecks: Vec<Vec<u32>> = vec![Vec::new(); nb];
    for &(k, inst) in &phi_nodes {
        for &b in &lw.inst(inst).phi_blocks {
            rechecks[b as usize].push(map[k as usize]);
        }
    }
    let invalid_flat = p.srt_reads.len() as u32;
    // Inverted block lists (blocks in index order): flat slots, sources and images.
    let inverse = |n: usize, of: &dyn Fn(&super::decode::ResourceBlock) -> &Vec<u32>| {
        let mut inv: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (b, blk) in p.control_flow.iter().enumerate() {
            for &x in of(blk) {
                if let Some(v) = inv.get_mut(x as usize)
                    && v.last() != Some(&(b as u32))
                {
                    v.push(b as u32);
                }
            }
        }
        inv
    };
    let slot_blocks = inverse(p.srt_reads.len(), &|b| &b.srt_reads);
    let source_blocks = inverse(srcs.len(), &|b| &b.sources);
    let image_blocks = inverse(p.images.len(), &|b| &b.images);
    for (slot, r) in p.srt_reads.iter().enumerate() {
        let v = reads[slot];
        let branch_only = matches!(v, Operand::Node(j) if lw.nodes[j as usize].branch);
        // With blocks, only the slots some block lists are walked (Compile's `flat`).
        if nb == 0 || !slot_blocks[slot].is_empty() {
            note_ud(v, &mut user_data_max);
        }
        let value = remap(v);
        prog.flat.push(FlatRead {
            value,
            word: if (r.1 as usize) < p.srt_reads.len() {
                r.1
            } else {
                INVALID
            },
            branch_only,
        });
    }
    prog.flat.push(FlatRead {
        value: Operand::Unknown,
        word: INVALID,
        branch_only: false,
    });
    let list = |prog: &mut Program, items: &[u32]| -> Range {
        let start = prog.lists.len() as u32;
        prog.lists.extend_from_slice(items);
        Range {
            start,
            len: items.len() as u32,
        }
    };
    for (bi, b) in p.control_flow.iter().enumerate() {
        let cond = conditions[bi];
        if b.successors.iter().any(|&s| s as usize >= nb)
            || (matches!(cond, Operand::Const(_) | Operand::Node(_)) && b.successors.len() != 2)
        {
            return Err(Coverage::BlockShape);
        }
        if matches!(cond, Operand::UserData(_) | Operand::ShaderBase) && b.successors.len() != 2 {
            return Err(Coverage::BlockShape);
        }
        note_ud(cond, &mut user_data_max);
        let condition = remap(cond);
        let successors = list(&mut prog, &b.successors);
        let flats: Vec<u32> = b
            .srt_reads
            .iter()
            .map(|&s| {
                if (s as usize) < p.srt_reads.len() {
                    s
                } else {
                    invalid_flat
                }
            })
            .collect();
        let flat = list(&mut prog, &flats);
        let rc = list(&mut prog, &rechecks[bi]);
        prog.blocks.push(Block {
            condition,
            successors,
            flat,
            rechecks: rc,
        });
    }
    if nb == 0 {
        // Without blocks every flat read runs in slot order; the sentinel is not one of them.
        prog.flat.pop();
    }
    // Sources, activity, outputs.
    let walked = |v: Val| -> Walked {
        let r = lw.resolve(v);
        match r {
            Val::Void => Walked::Empty,
            Val::Imm { .. } => Walked::Imm(imm_bits(r).map(|b| b as u32)),
            Val::Inst(i) => out_index
                .get(&i)
                .map_or(Walked::Empty, |&k| Walked::Output(k)),
        }
    };
    for (s, d) in srcs.iter().enumerate() {
        let mut words = [Operand::Unknown; 8];
        for (w, o) in descriptors[s].iter().enumerate() {
            note_ud(*o, &mut user_data_max);
            words[w] = remap(*o);
        }
        let g = gates[s].clone();
        let gr = list(&mut prog, &g);
        let br = list(&mut prog, &source_blocks[s]);
        let indirect = match &d.indirect {
            Some(ind) => {
                prog.indirect.push(Indirect {
                    selector: ind.selector.as_ref().map(|q| Selector {
                        source: q.source,
                        stride: q.stride,
                        offset: q.offset,
                        first_record: q.first_record,
                        record_step: q.record_step,
                        maximum: q.maximum,
                        zero_above: q.zero_above,
                        bit_offset: q.bit_offset,
                        bit_mask: q.bit_mask,
                        global: q.global,
                        bitset: q.bitset,
                        rows: q.rows,
                        byte_ranges: q.byte_ranges.clone(),
                        excluded: q.excluded,
                        ranks: q.ranks,
                    }),
                    table_maximum: ind.table_maximum,
                    pointer_table: ind.pointer_table.map(|t| PointerTable {
                        offset: t.offset,
                        stride: t.stride,
                        count: t.count,
                        indexed: t.indexed,
                    }),
                    table_source: ind.table_source,
                    table_offset: ind.table_offset,
                    table_immediate: ind.table_immediate,
                    table_stride: ind.table_stride,
                    table_record_bytes: ind.table_record_bytes,
                    table_scalar: ind.table_scalar,
                    indexed: ind.indexed,
                    signed_count: ind.signed_count,
                    workgroup_axis: ind.workgroup_axis,
                    workgroup_multiplier: ind.workgroup_multiplier,
                    workgroup_shift: ind.workgroup_shift,
                    key_count: walked(ind.key_count),
                    selector_first: walked(ind.selector_first),
                    selector_mask: walked(ind.selector_mask),
                    sources: ind.sources.clone(),
                    selector_group: p.selector_groups.get(s).copied().unwrap_or(u32::MAX),
                });
                (prog.indirect.len() - 1) as u32
            }
            None => INVALID,
        };
        prog.sources.push(Source {
            words,
            count: d.dword_count,
            gates: gr,
            blocks: br,
            indirect,
        });
    }
    for im in 0..p.images.len() as u32 {
        let r = list(&mut prog, &image_blocks[im as usize]);
        prog.image_blocks.push(r);
    }
    for (k, o) in outputs.iter().enumerate() {
        note_ud(*o, &mut user_data_max);
        let value = remap(*o);
        let gates = list(&mut prog, &out_gates[k]);
        prog.outputs.push(Output { value, gates });
    }
    let fill = &p.uniform_fill;
    prog.uniform_fill = UniformFill {
        kind: fill.kind as u32,
        resource: fill.resource,
        group_stride: fill.group_stride,
        words: fill.words,
        pattern_size: walked(fill.pattern_size),
        element_count: walked(fill.element_count),
        values: fill.values.map(walked),
    };
    // Resources.
    let src_or_invalid = |s: u32| {
        if (s as usize) < srcs.len() {
            s
        } else {
            INVALID
        }
    };
    prog.buffers = p
        .buffers
        .iter()
        .map(|b| BufferRoot {
            source: src_or_invalid(b.source),
            formatted: b.formatted(),
            scalar: b.scalar(),
            written: b.written(),
            read: b.read(),
            raw: b.raw(),
            max_byte_extent: b.max_byte_extent(),
            runtime_stride: b.w[3] & (1 << 31) != 0 && b.indirect_root == u32::MAX,
        })
        .collect();
    let lod_sampled = |root: usize| {
        p.memory_info.iter().any(|m| {
            m.kind == kind::IMAGE
                && m.resource() as usize == root
                && (m.image_has_mip() || m.image_sample_flags() & 0x45 != 0)
        })
    };
    prog.images = p
        .images
        .iter()
        .enumerate()
        .map(|(k, i)| ImageRoot {
            lod_sampled: lod_sampled(k),
            source: src_or_invalid(i.source),
            class: i.resource_class as u32,
            read: i.b[0],
            written: i.b[1],
            atomic: i.b[2],
            atomic64: i.b[3],
            unfiltered_access_only: i.b[4],
            sample_access_only: i.b[5],
            depth_compare: i.b[6],
            cube: i.b[8],
            r128: i.b[9],
            mip_dynamic: i.mip_mode == 1,
            numeric_class: i.numeric_class as u32,
            dimension: i.dimension,
            mip_count: i.mip_count,
            conversion_format: i.conversion_format,
            shader_swizzle: i.shader_swizzle,
            indirect_root: i.indirect_root,
            indirect_mapping_offset: i.indirect_mapping_offset,
            indirect_search_iterations: i.indirect_search_iterations,
        })
        .collect();
    prog.samplers = p
        .samplers
        .iter()
        .map(|s| SamplerRoot {
            source: src_or_invalid(s.source),
            gather_lod: s.b[3],
        })
        .collect();
    prog.sampled_pairs = p.sampled_pairs.iter().map(|q| (q[0], q[1])).collect();
    prog.capture_reads = p.capture_specialization_reads || !p.source_reads.is_empty();
    prog.workgroup_sources = srcs
        .iter()
        .enumerate()
        .filter(|(_, d)| {
            d.indirect
                .as_ref()
                .is_some_and(|i| i.workgroup_axis != u32::MAX)
        })
        .map(|(k, _)| k as u32)
        .collect();
    prog.source_reads = p.source_reads.clone();
    prog.stage = p.stage as u32;
    prog.shader_hash = p.shader_hash;
    prog.selector_groups = p
        .selector_groups
        .iter()
        .filter(|&&g| g != u32::MAX)
        .map(|&g| g + 1)
        .max()
        .unwrap_or(0);
    prog.min_user_data = user_data_max;
    if bad {
        return Err(Coverage::Malformed);
    }
    prog.validate().map_err(|_| Coverage::Malformed)?;
    Ok(prog)
}
