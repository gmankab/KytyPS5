// GPL-2.0-only. SPIR-V type legalization of an emitted module.
//
// Guest registers are untyped 32-bit values; the IR does not always give a value the type its user
// expects (a float image texel extracted as an integer, a per-lane Boolean used by integer bit
// operations, an integer used as a branch condition, ...). This pass works on the emitted words,
// where every id's real type is known, and inserts the conversion register semantics imply:
//   - 32-bit integer <-> 32-bit float, signed <-> unsigned: OpBitcast (bits unchanged);
//   - Boolean -> integer: OpSelect(b, 0xFFFFFFFF, 0) (the translator's lane-mask convention);
//   - integer -> Boolean: OpINotEqual(x, 0); float <-> Boolean through the integer form.
// Result types the operands determine (OpCompositeExtract, OpLoad) are corrected to the real type
// first; their users are then converted. Phi operands are converted at the end of the predecessor.
// This makes the module valid; it does not make a wrong IR type semantically right (the review's
// exec-mask and lane-mask issues are open and are not hidden by this pass: see the README).

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum T {
    Bool,
    Int { width: u32, signed: bool },
    Float { width: u32 },
    Vec { comp: u32, n: u32 },
    Ptr { pointee: u32 },
    Composite,
    Other,
}

struct Module {
    bound: u32,
    header: [u32; 5],
    globals: Vec<Vec<u32>>,
    functions: Vec<Vec<u32>>,
    types: HashMap<u32, T>,
    /// id -> type id
    value_ty: HashMap<u32, u32>,
    /// member/element types of composites for OpCompositeExtract
    composite: HashMap<u32, Vec<u32>>,
    consts: HashMap<(u32, u32), u32>,
    glsl: Option<u32>,
    added: Vec<Vec<u32>>,
}

fn inst(op: u16, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(operands.len() + 1);
    v.push(((operands.len() as u32 + 1) << 16) | u32::from(op));
    v.extend_from_slice(operands);
    v
}

const OP_BITCAST: u16 = 124;
const OP_SELECT: u16 = 169;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_CONSTANT: u16 = 43;

impl Module {
    fn parse(words: &[u32]) -> Option<Self> {
        if words.len() < 5 {
            return None;
        }
        let mut m = Module {
            bound: words[3],
            header: [words[0], words[1], words[2], words[3], words[4]],
            globals: Vec::new(),
            functions: Vec::new(),
            types: HashMap::new(),
            value_ty: HashMap::new(),
            composite: HashMap::new(),
            consts: HashMap::new(),
            glsl: None,
            added: Vec::new(),
        };
        let mut i = 5;
        let mut in_fn = false;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if wc == 0 || i + wc > words.len() {
                return None;
            }
            let w = words[i..i + wc].to_vec();
            if (w[0] & 0xffff) == 54 {
                in_fn = true;
            }
            if in_fn {
                m.functions.push(w);
            } else {
                m.globals.push(w);
            }
            i += wc;
        }
        for w in &m.globals {
            let op = (w[0] & 0xffff) as u16;
            match op {
                11 if w.len() >= 3 => {
                    let name: Vec<u8> = w[2..].iter().flat_map(|x| x.to_le_bytes()).take_while(|&c| c != 0).collect();
                    if name == b"GLSL.std.450" {
                        m.glsl = Some(w[1]);
                    }
                }
                20 => {
                    m.types.insert(w[1], T::Bool);
                }
                21 if w.len() >= 4 => {
                    m.types.insert(w[1], T::Int { width: w[2], signed: w[3] != 0 });
                }
                22 if w.len() >= 3 => {
                    m.types.insert(w[1], T::Float { width: w[2] });
                }
                23 if w.len() >= 4 => {
                    m.types.insert(w[1], T::Vec { comp: w[2], n: w[3] });
                    m.composite.insert(w[1], vec![w[2]; w[3] as usize]);
                }
                28 | 29 if w.len() >= 3 => {
                    m.types.insert(w[1], T::Composite);
                    m.composite.insert(w[1], vec![w[2]]); // any index -> element
                }
                30 => {
                    m.types.insert(w[1], T::Composite);
                    m.composite.insert(w[1], w[2..].to_vec());
                }
                32 if w.len() >= 4 => {
                    m.types.insert(w[1], T::Ptr { pointee: w[3] });
                }
                19 | 24..=27 | 33 => {
                    m.types.insert(w[1], T::Other);
                }
                41 | 42 | 43 | 44 | 46 | 59 | 1 if w.len() >= 3 => {
                    m.value_ty.insert(w[2], w[1]);
                    if op == OP_CONSTANT && w.len() == 4 {
                        m.consts.entry((w[1], w[3])).or_insert(w[2]);
                    }
                }
                _ => {}
            }
        }
        Some(m)
    }

    fn alloc(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    fn find_type(&self, t: T) -> Option<u32> {
        let mut v: Vec<(&u32, &T)> = self.types.iter().filter(|(_, x)| **x == t).collect();
        v.sort_by_key(|(k, _)| **k);
        v.first().map(|(k, _)| **k)
    }

    fn type_id(&mut self, t: T) -> u32 {
        if let Some(id) = self.find_type(t) {
            return id;
        }
        let id = self.alloc();
        let w = match t {
            T::Bool => inst(20, &[id]),
            T::Int { width, signed } => inst(21, &[id, width, u32::from(signed)]),
            T::Float { width } => inst(22, &[id, width]),
            _ => return 0,
        };
        self.added.push(w);
        self.types.insert(id, t);
        id
    }

    fn constant(&mut self, ty: u32, value: u32) -> u32 {
        if let Some(&id) = self.consts.get(&(ty, value)) {
            return id;
        }
        let id = self.alloc();
        self.added.push(inst(OP_CONSTANT, &[ty, id, value]));
        self.consts.insert((ty, value), id);
        self.value_ty.insert(id, ty);
        id
    }

    fn ty(&self, id: u32) -> Option<T> {
        self.types.get(&id).copied()
    }

    fn is_int(&self, ty: u32) -> bool {
        matches!(self.ty(ty), Some(T::Int { .. }))
    }

    fn is_float(&self, ty: u32) -> bool {
        matches!(self.ty(ty), Some(T::Float { .. }))
    }

    fn is_scalar(&self, ty: u32) -> bool {
        matches!(self.ty(ty), Some(T::Bool | T::Int { width: 32, .. } | T::Float { width: 32 }))
    }

    /// Instructions converting `src` (of type `from`) to type `to`, and the converted id.
    fn convert(&mut self, src: u32, from: u32, to: u32, out: &mut Vec<Vec<u32>>) -> Option<u32> {
        if from == to {
            return Some(src);
        }
        let (tf, tt) = (self.ty(from)?, self.ty(to)?);
        match (tf, tt) {
            (T::Int { width: 32, .. } | T::Float { width: 32 }, T::Int { width: 32, .. } | T::Float { width: 32 }) => {
                let id = self.alloc();
                out.push(inst(OP_BITCAST, &[to, id, src]));
                Some(id)
            }
            (T::Vec { comp: ca, n: na }, T::Vec { comp: cb, n: nb })
                if na == nb && !matches!(self.ty(ca), Some(T::Bool)) && !matches!(self.ty(cb), Some(T::Bool)) =>
            {
                let id = self.alloc();
                out.push(inst(OP_BITCAST, &[to, id, src]));
                Some(id)
            }
            (T::Bool, T::Int { width: 32, .. }) => {
                let ones = self.constant(to, u32::MAX);
                let zero = self.constant(to, 0);
                let id = self.alloc();
                out.push(inst(OP_SELECT, &[to, id, src, ones, zero]));
                Some(id)
            }
            (T::Bool, T::Float { width: 32 }) => {
                let u = self.type_id(T::Int { width: 32, signed: false });
                let i = self.convert(src, from, u, out)?;
                self.convert(i, u, to, out)
            }
            (T::Int { width: 32, .. }, T::Bool) => {
                let zero = self.constant(from, 0);
                let id = self.alloc();
                out.push(inst(OP_I_NOT_EQUAL, &[to, id, src, zero]));
                Some(id)
            }
            (T::Float { width: 32 }, T::Bool) => {
                let u = self.type_id(T::Int { width: 32, signed: false });
                let i = self.convert(src, from, u, out)?;
                self.convert(i, u, to, out)
            }
            _ => None,
        }
    }

    /// Converts operand word `idx` of `w` to type `to` if its type differs.
    fn fix(&mut self, w: &mut [u32], idx: usize, to: u32, out: &mut Vec<Vec<u32>>) {
        let Some(&src) = w.get(idx) else { return };
        let Some(&from) = self.value_ty.get(&src) else { return };
        if from == to || to == 0 {
            return;
        }
        if let Some(id) = self.convert(src, from, to, out) {
            w[idx] = id;
        }
    }

    /// Converts operand `idx` to an integer type if it is not one (to `fallback`).
    fn fix_int(&mut self, w: &mut [u32], idx: usize, fallback: u32, out: &mut Vec<Vec<u32>>) {
        let Some(&src) = w.get(idx) else { return };
        let Some(&from) = self.value_ty.get(&src) else { return };
        if !self.is_int(from) {
            self.fix(w, idx, fallback, out);
        }
    }

    fn fix_float(&mut self, w: &mut [u32], idx: usize, fallback: u32, out: &mut Vec<Vec<u32>>) {
        let Some(&src) = w.get(idx) else { return };
        let Some(&from) = self.value_ty.get(&src) else { return };
        if !self.is_float(from) {
            self.fix(w, idx, fallback, out);
        }
    }

    /// Pass 1: types of all function-local results, with operand-determined result types fixed.
    fn type_results(&mut self) {
        let mut fns = std::mem::take(&mut self.functions);
        for w in &mut fns {
            let op = (w[0] & 0xffff) as u16;
            match op {
                // OpCompositeExtract: result type = type at the indices
                81 if w.len() >= 5 => {
                    if let Some(&ct) = self.value_ty.get(&w[3]) {
                        let mut t = ct;
                        let mut ok = true;
                        for &ix in &w[4..] {
                            match self.composite.get(&t) {
                                Some(m) if m.len() == 1 => t = m[0],
                                Some(m) if (ix as usize) < m.len() => t = m[ix as usize],
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok && t != w[1] {
                            w[1] = t;
                        }
                    }
                }
                // OpLoad: result type = pointee type
                61 if w.len() >= 4 => {
                    if let Some(&pt) = self.value_ty.get(&w[3]) {
                        if let Some(T::Ptr { pointee }) = self.ty(pt) {
                            w[1] = pointee;
                        }
                    }
                }
                _ => {}
            }
            if has_result_type(op) && w.len() >= 3 {
                self.value_ty.insert(w[2], w[1]);
            }
        }
        self.functions = fns;
    }

    fn run(&mut self) {
        self.type_results();
        let u32t = self.type_id(T::Int { width: 32, signed: false });
        let f32t = self.type_id(T::Float { width: 32 });
        let boolt = self.type_id(T::Bool);
        let fns = std::mem::take(&mut self.functions);
        let mut out: Vec<Vec<u32>> = Vec::with_capacity(fns.len() + fns.len() / 8);
        // predecessor label -> conversions to append before its terminator
        let mut at_end: HashMap<u32, Vec<Vec<u32>>> = HashMap::new();
        for mut w in fns {
            let op = (w[0] & 0xffff) as u16;
            let mut pre: Vec<Vec<u32>> = Vec::new();
            let rt = if has_result_type(op) && w.len() >= 3 { w[1] } else { 0 };
            match op {
                // operands = result type
                126..=141 | 166..=168 | 164 | 165 | 197..=200 | 204 if w.len() >= 4 => {
                    if self.is_scalar(rt) {
                        for i in 3..w.len() {
                            self.fix(&mut w, i, rt, &mut pre);
                        }
                    }
                }
                // shifts: base = result type, shift amount integer
                194..=196 if w.len() >= 5 => {
                    if self.is_scalar(rt) {
                        self.fix(&mut w, 3, rt, &mut pre);
                        self.fix_int(&mut w, 4, rt, &mut pre);
                    }
                }
                201 if w.len() >= 7 && self.is_scalar(rt) => {
                    self.fix(&mut w, 3, rt, &mut pre);
                    self.fix(&mut w, 4, rt, &mut pre);
                    self.fix_int(&mut w, 5, u32t, &mut pre);
                    self.fix_int(&mut w, 6, u32t, &mut pre);
                }
                202 | 203 if w.len() >= 6 && self.is_scalar(rt) => {
                    self.fix(&mut w, 3, rt, &mut pre);
                    self.fix_int(&mut w, 4, u32t, &mut pre);
                    self.fix_int(&mut w, 5, u32t, &mut pre);
                }
                205 if w.len() >= 4 => self.fix_int(&mut w, 3, u32t, &mut pre),
                OP_SELECT if w.len() >= 6 => {
                    if self.is_scalar(rt) {
                        self.fix(&mut w, 3, boolt, &mut pre);
                        self.fix(&mut w, 4, rt, &mut pre);
                        self.fix(&mut w, 5, rt, &mut pre);
                    }
                }
                // integer comparisons
                170..=179 if w.len() >= 5 => {
                    let a = self.value_ty.get(&w[3]).copied().unwrap_or(0);
                    let b = self.value_ty.get(&w[4]).copied().unwrap_or(0);
                    let target = if self.is_int(a) && a == b {
                        0
                    } else if self.is_int(a) {
                        a
                    } else if self.is_int(b) {
                        b
                    } else {
                        u32t
                    };
                    if target != 0 {
                        self.fix(&mut w, 3, target, &mut pre);
                        self.fix(&mut w, 4, target, &mut pre);
                    }
                }
                // float comparisons
                180..=191 if w.len() >= 5 => {
                    self.fix_float(&mut w, 3, f32t, &mut pre);
                    self.fix_float(&mut w, 4, f32t, &mut pre);
                }
                109 | 110 if w.len() >= 4 => self.fix_float(&mut w, 3, f32t, &mut pre),
                111 | 112 if w.len() >= 4 => self.fix_int(&mut w, 3, u32t, &mut pre),
                OP_BITCAST if w.len() >= 4 => {
                    let a = self.value_ty.get(&w[3]).copied().unwrap_or(0);
                    if matches!(self.ty(a), Some(T::Bool)) {
                        self.fix(&mut w, 3, u32t, &mut pre);
                    }
                    let a = self.value_ty.get(&w[3]).copied().unwrap_or(0);
                    if a == rt {
                        // a no-op bitcast is invalid only for some types; keep it as a copy via
                        // OpCopyObject so the id stays defined
                        w = inst(83, &[w[1], w[2], w[3]]);
                    }
                }
                // OpPhi: incoming values = result type, converted in the predecessor
                245 if w.len() >= 5 => {
                    let mut i = 3;
                    while i + 1 < w.len() {
                        let mut conv = Vec::new();
                        self.fix(&mut w, i, rt, &mut conv);
                        if !conv.is_empty() {
                            at_end.entry(w[i + 1]).or_default().extend(conv);
                        }
                        i += 2;
                    }
                }
                // OpStore: value = pointee type
                62 if w.len() >= 3 => {
                    if let Some(&pt) = self.value_ty.get(&w[1]) {
                        if let Some(T::Ptr { pointee }) = self.ty(pt) {
                            if self.is_scalar(pointee) {
                                self.fix(&mut w, 2, pointee, &mut pre);
                            }
                        }
                    }
                }
                250 if w.len() >= 4 => self.fix(&mut w, 1, boolt, &mut pre),
                80 if w.len() >= 4 => {
                    if let Some(T::Vec { comp, .. }) = self.ty(rt) {
                        if self.is_scalar(comp) {
                            for i in 3..w.len() {
                                let a = self.value_ty.get(&w[i]).copied().unwrap_or(0);
                                if self.is_scalar(a) {
                                    self.fix(&mut w, i, comp, &mut pre);
                                }
                            }
                        }
                    }
                }
                // group operations: value = result type, predicates Boolean, ids/lanes integer
                334 | 335 | 339 if w.len() >= 5 => self.fix(&mut w, 4, boolt, &mut pre),
                337 | 345..=348 | 365 | 366 if w.len() >= 6 => {
                    if self.is_scalar(rt) {
                        self.fix(&mut w, 4, rt, &mut pre);
                    }
                    self.fix_int(&mut w, 5, u32t, &mut pre);
                }
                338 if w.len() >= 5 && self.is_scalar(rt) => self.fix(&mut w, 4, rt, &mut pre),
                349..=364 if w.len() >= 6 && self.is_scalar(rt) => self.fix(&mut w, 5, rt, &mut pre),
                // GLSL.std.450
                12 if w.len() >= 5 && Some(w[3]) == self.glsl => {
                    let e = w[4];
                    match e {
                        60..=64 => self.fix(&mut w, 5, u32t, &mut pre),
                        53 => {
                            if self.is_scalar(rt) {
                                self.fix(&mut w, 5, rt, &mut pre);
                                self.fix_int(&mut w, 6, u32t, &mut pre);
                            }
                        }
                        73..=75 => {
                            if self.is_scalar(rt) {
                                self.fix_int(&mut w, 5, rt, &mut pre);
                            }
                        }
                        54..=59 | 52 => {}
                        _ => {
                            if self.is_scalar(rt) {
                                for i in 5..w.len() {
                                    let a = self.value_ty.get(&w[i]).copied().unwrap_or(0);
                                    if self.is_scalar(a) {
                                        self.fix(&mut w, i, rt, &mut pre);
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            // a conversion for a branch condition goes before the merge instruction, which must
            // stay second-to-last in its block
            let last_is_merge = out.last().is_some_and(|l| matches!((l[0] & 0xffff) as u16, 246 | 247));
            if op == 250 && !pre.is_empty() && last_is_merge {
                let merge = out.pop();
                out.extend(pre);
                out.extend(merge);
            } else {
                out.extend(pre);
            }
            out.push(w);
        }
        // Insert phi conversions before each predecessor's merge/terminator.
        if !at_end.is_empty() {
            let mut fin: Vec<Vec<u32>> = Vec::with_capacity(out.len() + 16);
            let mut cur_label = 0u32;
            for w in out {
                let op = (w[0] & 0xffff) as u16;
                if op == 248 && w.len() >= 2 {
                    cur_label = w[1];
                }
                let is_term = matches!(op, 249..=255 | 4416);
                let is_merge = matches!(op, 246 | 247);
                if is_merge || is_term {
                    if let Some(conv) = at_end.remove(&cur_label) {
                        fin.extend(conv);
                    }
                }
                fin.push(w);
            }
            out = fin;
        }
        self.functions = out;
    }

    /// Fragment shaders: integer Input variables need the Flat decoration (Vulkan
    /// VUID-StandaloneSpirv-Flat-04744).
    fn add_flat(&mut self) {
        let fragment = self.globals.iter().any(|w| (w[0] & 0xffff) == 15 && w.get(1) == Some(&4));
        if !fragment {
            return;
        }
        let mut flat: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut last_deco = None;
        for (i, w) in self.globals.iter().enumerate() {
            if matches!(w[0] & 0xffff, 71 | 72) {
                last_deco = Some(i);
            }
            if (w[0] & 0xffff) == 71 && w.len() >= 3 && w[2] == 14 {
                flat.insert(w[1]);
            }
        }
        let mut need = Vec::new();
        for w in &self.globals {
            if (w[0] & 0xffff) == 59 && w.len() >= 4 && w[3] == 1 && !flat.contains(&w[2]) {
                if let Some(T::Ptr { pointee }) = self.ty(w[1]) {
                    let base = match self.ty(pointee) {
                        Some(T::Vec { comp, .. }) => comp,
                        _ => pointee,
                    };
                    if self.is_int(base) {
                        need.push(w[2]);
                    }
                }
            }
        }
        let at = last_deco.map_or(0, |i| i + 1);
        for (k, id) in need.into_iter().enumerate() {
            self.globals.insert(at + k, inst(71, &[id, 14]));
        }
    }

    fn finish(mut self) -> Vec<u32> {
        let mut words = Vec::new();
        self.header[3] = self.bound;
        words.extend_from_slice(&self.header);
        // new types/constants go right after the existing globals (before the first function)
        for g in self.globals.iter().chain(self.added.iter()).chain(self.functions.iter()) {
            words.extend_from_slice(g);
        }
        words
    }
}

/// Whether an opcode has (result type, result id) as its first two operands. Covers the core
/// value-producing opcodes this emitter uses; others are left untyped (and unconverted).
fn has_result_type(op: u16) -> bool {
    matches!(op,
        1 | 12 | 41..=46 | 59..=61 | 65 | 66 | 67 | 77..=83 | 86..=98 | 100..=107 | 109..=124 | 126..=205
        | 207..=215 | 227 | 229..=242 | 245 | 333..=366 | 4421 | 5571..=5573)
}

/// Inserts the conversions register semantics imply wherever an operand's type differs from the
/// type its instruction requires. Returns the input unchanged if it cannot be parsed.
pub fn legalize_types(words: &[u32]) -> Vec<u32> {
    let Some(mut m) = Module::parse(words) else { return words.to_vec() };
    m.run();
    m.add_flat();
    m.finish()
}
