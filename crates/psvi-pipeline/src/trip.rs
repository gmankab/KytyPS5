//! Trip counts the host can read before a dispatch: a module whose only loop counts a uniform
//! counter `i = 0, 1, ..` and continues only while `i < N`, with `N` a flattened-SRT word (plus a
//! constant), runs at most `max(N, 0) + 1` iterations per invocation. The flattened SRT is
//! written by the host (the walk's words, uploaded as they are), so the bound is exact for the
//! op that binds those words, and far below the loop cap the loop budget otherwise charges
//! ([`crate::fuel::invocation_bound`]: one cap per invocation).
//!
//! The shape is the translator's structured loop over the execution mask: the counter is a
//! header phi of the constants 0 and `i + 1`, and every branch into the continue block is taken
//! only when `any(lane flag)` holds, where the lane flag is a conjunction that contains
//! `i < N`. The counter and `N` are the same in every lane, so `any` of such flags still implies
//! `i < N`. Anything else (several loops, function calls, another exit condition, `N` from guest
//! memory) is not recognised: `None`, and the cap stays.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Where the trip count of the module's loop comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SrtTrip {
    /// `N` is a constant: at most `n` header passes (`N + 1`, at least 1).
    Constant(u64),
    /// `N` is flattened-SRT dword `word` plus `addend`, compared signed or unsigned.
    Srt { word: u32, addend: i32, signed: bool },
}

impl SrtTrip {
    fn n_plus_one(v: u32, signed: bool) -> u64 {
        let n = if signed {
            u64::try_from((v as i32).max(0)).unwrap_or(0)
        } else {
            u64::from(v)
        };
        n + 1
    }

    /// Iterations one invocation can make at most with these flattened-SRT words (`None`: the
    /// word is not there).
    #[must_use]
    pub fn bound(&self, flat_srt: &[u32]) -> Option<u64> {
        match *self {
            SrtTrip::Constant(n) => Some(n),
            SrtTrip::Srt { word, addend, signed } => {
                let v = flat_srt.get(word as usize)?.wrapping_add(addend as u32);
                Some(Self::n_plus_one(v, signed))
            }
        }
    }
}

mod op {
    pub const CONSTANT: u32 = 43;
    pub const FUNCTION_CALL: u32 = 57;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const IADD: u32 = 128;
    pub const LOGICAL_AND: u32 = 167;
    pub const LOGICAL_NOT: u32 = 168;
    pub const UGREATER_THAN: u32 = 172;
    pub const SGREATER_THAN: u32 = 173;
    pub const ULESS_THAN: u32 = 176;
    pub const SLESS_THAN: u32 = 177;
    pub const PHI: u32 = 245;
    pub const LOOP_MERGE: u32 = 246;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const SWITCH: u32 = 251;
    pub const GROUP_NON_UNIFORM_ANY: u32 = 335;
}

const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_UNIFORM: u32 = 2;

/// One value instruction: opcode, operands after the result id, position in the module.
struct Def {
    opcode: u32,
    ops: Vec<u32>,
    at: usize,
}

/// The module's [`SrtTrip`] (`None`: not the recognised shape, or unreadable).
#[must_use]
pub fn srt_trip(w: &[u32]) -> Option<SrtTrip> {
    if w.len() < 5 || w[0] != 0x0723_0203 {
        return None;
    }
    let mut defs: HashMap<u32, Def> = HashMap::new();
    let mut binding: HashMap<u32, u32> = HashMap::new();
    let mut set: HashMap<u32, u32> = HashMap::new();
    // Block label -> its terminator (opcode, operands); label position.
    let mut terms: Vec<(u32, u32, Vec<u32>)> = Vec::new();
    let mut label_at: HashMap<u32, usize> = HashMap::new();
    let mut loop_merge: Option<(u32, u32, u32)> = None; // (header, merge, continue)
    let mut loops = 0u32;
    let mut cur_label = 0u32;
    let mut at = 5usize;
    let mut idx = 0usize;
    while at < w.len() {
        let n = (w[at] >> 16) as usize;
        let opcode = w[at] & 0xffff;
        if n == 0 || at + n > w.len() {
            return None;
        }
        let o = &w[at + 1..at + n];
        idx += 1;
        match opcode {
            op::DECORATE if o.len() >= 3 => match o[1] {
                DECORATION_BINDING => {
                    binding.insert(o[0], o[2]);
                }
                DECORATION_DESCRIPTOR_SET => {
                    set.insert(o[0], o[2]);
                }
                _ => {}
            },
            op::FUNCTION_CALL => return None,
            op::LABEL if !o.is_empty() => {
                cur_label = o[0];
                label_at.insert(cur_label, idx);
            }
            op::LOOP_MERGE if o.len() >= 2 => {
                loops += 1;
                loop_merge = Some((cur_label, o[0], o[1]));
            }
            op::BRANCH | op::BRANCH_CONDITIONAL | op::SWITCH => {
                terms.push((cur_label, opcode, o.to_vec()));
            }
            op::CONSTANT
            | op::VARIABLE
            | op::LOAD
            | op::ACCESS_CHAIN
            | op::IADD
            | op::LOGICAL_AND
            | op::LOGICAL_NOT
            | op::UGREATER_THAN
            | op::SGREATER_THAN
            | op::ULESS_THAN
            | op::SLESS_THAN
            | op::PHI
            | op::GROUP_NON_UNIFORM_ANY
                if o.len() >= 2 =>
            {
                defs.insert(
                    o[1],
                    Def {
                        opcode,
                        ops: o[2..].to_vec(),
                        at: idx,
                    },
                );
            }
            _ => {}
        }
        at += n;
    }
    if loops != 1 {
        return None;
    }
    let (header, _merge, _cont) = loop_merge?;
    let header_at = *label_at.get(&header)?;
    let constant = |id: u32| -> Option<u32> {
        let d = defs.get(&id)?;
        (d.opcode == op::CONSTANT && d.ops.len() == 1).then(|| d.ops[0])
    };
    // The counter: a header phi of 0 (from before the loop) and `i + 1` (from the latch, the
    // loop's one block that branches back).
    let mut latch = None;
    let mut counted: Vec<u32> = Vec::new();
    for (&i, d) in &defs {
        // Phis of the header follow its label directly.
        if d.opcode != op::PHI || d.ops.len() != 4 || d.at <= header_at || d.at > header_at + 64 {
            continue;
        }
        let pairs = [(d.ops[0], d.ops[1]), (d.ops[2], d.ops[3])];
        let after = |l: u32| label_at.get(&l).is_some_and(|&a| a > header_at);
        let (Some(init), Some(back)) = (
            pairs.iter().find(|p| !after(p.1)),
            pairs.iter().find(|p| after(p.1)),
        ) else {
            continue;
        };
        if constant(init.0) != Some(0) {
            continue;
        }
        let Some(step) = defs.get(&back.0) else { continue };
        let one = |x: u32| constant(x) == Some(1);
        if step.opcode == op::IADD
            && step.ops.len() == 2
            && ((step.ops[0] == i && one(step.ops[1])) || (step.ops[1] == i && one(step.ops[0])))
        {
            if latch.is_some_and(|l| l != back.1) {
                return None;
            }
            latch = Some(back.1);
            counted.extend([i, back.0]);
        }
    }
    let latch = latch?;
    // Comparisons `i < N` or `i + 1 < N` with `N` defined before the loop.
    let mut cmp: HashMap<u32, (u32, bool)> = HashMap::new();
    for (&id, d) in &defs {
        if d.at <= header_at || d.ops.len() != 2 {
            continue;
        }
        let (lhs, rhs, signed) = match d.opcode {
            op::SLESS_THAN => (d.ops[0], d.ops[1], true),
            op::ULESS_THAN => (d.ops[0], d.ops[1], false),
            op::SGREATER_THAN => (d.ops[1], d.ops[0], true),
            op::UGREATER_THAN => (d.ops[1], d.ops[0], false),
            _ => continue,
        };
        if counted.contains(&lhs) && defs.get(&rhs).is_some_and(|n| n.at < header_at) {
            cmp.insert(id, (rhs, signed));
        }
    }
    // The comparison (`N`, signed) a lane flag implies: it is one, or a conjunction with one.
    fn implies(defs: &HashMap<u32, Def>, cmp: &HashMap<u32, (u32, bool)>, x: u32, depth: u32) -> Option<(u32, bool)> {
        if let Some(&c) = cmp.get(&x) {
            return Some(c);
        }
        if depth == 0 {
            return None;
        }
        match defs.get(&x) {
            Some(d) if d.opcode == op::LOGICAL_AND && d.ops.len() == 2 => {
                implies(defs, cmp, d.ops[0], depth - 1).or_else(|| implies(defs, cmp, d.ops[1], depth - 1))
            }
            _ => None,
        }
    }
    // The comparison the conditional branch `o` needs to go to `target`.
    let guarded = |o: &[u32], target: u32| -> Option<(u32, bool)> {
        if o.len() < 3 || o[1] == o[2] {
            return None;
        }
        let (mut c, mut want) = (o[0], o[1] == target);
        while let Some(d) = defs.get(&c).filter(|d| d.opcode == op::LOGICAL_NOT && d.ops.len() == 1) {
            c = d.ops[0];
            want = !want;
        }
        let pred = match defs.get(&c) {
            Some(d) if d.opcode == op::GROUP_NON_UNIFORM_ANY && d.ops.len() == 2 => d.ops[1],
            _ => c,
        };
        if !want {
            return None;
        }
        implies(&defs, &cmp, pred, 16)
    };
    let targets = |opcode: u32, o: &[u32], t: u32| match opcode {
        op::BRANCH => o.first() == Some(&t),
        op::BRANCH_CONDITIONAL => o.len() >= 3 && (o[1] == t || o[2] == t),
        op::SWITCH => o.iter().skip(1).any(|&x| x == t),
        _ => false,
    };
    // The back edge needs the condition: the latch's own branch, or every branch into a latch
    // that goes back unconditionally.
    let (_, latch_op, latch_o) = terms.iter().find(|t| t.0 == latch)?;
    let (n, signed) = match *latch_op {
        op::BRANCH_CONDITIONAL => guarded(latch_o, header)?,
        op::BRANCH if latch_o.first() == Some(&header) => {
            // Every entry needs a comparison against the same N.
            let mut found = None;
            for (_, opcode, o) in &terms {
                if !targets(*opcode, o, latch) {
                    continue;
                }
                if *opcode != op::BRANCH_CONDITIONAL {
                    return None;
                }
                let c = guarded(o, latch)?;
                if found.is_some_and(|f| f != c) {
                    return None;
                }
                found = Some(c);
            }
            found?
        }
        _ => return None,
    };
    if let Some(c) = constant(n) {
        return Some(SrtTrip::Constant(SrtTrip::n_plus_one(c, signed)));
    }
    // N = load(flattened SRT[word]) (+ constant).
    let (load, addend) = match defs.get(&n) {
        Some(d) if d.opcode == op::IADD && d.ops.len() == 2 => {
            if let Some(c) = constant(d.ops[1]) {
                (d.ops[0], c as i32)
            } else {
                (d.ops[1], constant(d.ops[0])? as i32)
            }
        }
        _ => (n, 0),
    };
    let l = defs.get(&load).filter(|d| d.opcode == op::LOAD && !d.ops.is_empty())?;
    let chain = defs
        .get(&l.ops[0])
        .filter(|d| d.opcode == op::ACCESS_CHAIN && d.ops.len() == 3)?;
    let var = defs.get(&chain.ops[0]).filter(|d| d.opcode == op::VARIABLE)?;
    if !matches!(var.ops.first(), Some(&SC_STORAGE_BUFFER | &SC_UNIFORM))
        || set.get(&chain.ops[0]).copied().unwrap_or(0) != 0
        || binding.get(&chain.ops[0])? % crate::layout::BINDING_KIND_COUNT as u32
            != crate::layout::KIND_FLATTENED_SRT
        || constant(chain.ops[1]) != Some(0)
    {
        return None;
    }
    Some(SrtTrip::Srt {
        word: constant(chain.ops[2])?,
        addend,
        signed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny module in the translator's shape: binding 55 storage buffer, one loop over
    /// `i < srt[176] - 1` guarded by `any`.
    struct B {
        w: Vec<u32>,
    }
    impl B {
        fn i(&mut self, opcode: u32, ops: &[u32]) {
            self.w.push(((ops.len() as u32 + 1) << 16) | opcode);
            self.w.extend_from_slice(ops);
        }
    }

    fn module(binding: u32, cond_into_cont: bool, extra_entry: bool, word: u32) -> Vec<u32> {
        let mut b = B {
            w: vec![0x0723_0203, 0x0001_0500, 0, 200, 0],
        };
        // ids: 1 uint, 2 bool, 3 c0, 4 c1, 5 cword, 6 c_minus1, 7 var, 8 ptr type(unused)
        b.i(op::DECORATE, &[7, DECORATION_DESCRIPTOR_SET, 0]);
        b.i(op::DECORATE, &[7, DECORATION_BINDING, binding]);
        b.i(op::CONSTANT, &[1, 3, 0]);
        b.i(op::CONSTANT, &[1, 4, 1]);
        b.i(op::CONSTANT, &[1, 5, word]);
        b.i(op::CONSTANT, &[1, 6, u32::MAX]);
        b.i(op::VARIABLE, &[8, 7, SC_STORAGE_BUFFER]);
        // entry block 10
        b.i(op::LABEL, &[10]);
        b.i(op::ACCESS_CHAIN, &[8, 11, 7, 3, 5]);
        b.i(op::LOAD, &[1, 12, 11]);
        b.i(op::IADD, &[1, 13, 12, 6]);
        b.i(op::BRANCH, &[20]);
        // header 20: i = phi(0 @10, i+1 @40); active = phi(true-ish 14 @10, 33 @40)
        b.i(op::LABEL, &[20]);
        b.i(op::PHI, &[1, 21, 3, 10, 41, 40]);
        b.i(op::LOOP_MERGE, &[50, 40, 0]);
        b.i(op::BRANCH, &[30]);
        b.i(op::LABEL, &[30]);
        b.i(op::SLESS_THAN, &[2, 31, 21, 13]);
        b.i(op::LOGICAL_AND, &[2, 33, 32, 31]);
        b.i(op::GROUP_NON_UNIFORM_ANY, &[2, 34, 3, 33]);
        b.i(op::LOGICAL_NOT, &[2, 35, 34]);
        if cond_into_cont {
            b.i(op::BRANCH_CONDITIONAL, &[35, 50, 40]);
        } else {
            b.i(op::BRANCH_CONDITIONAL, &[34, 50, 40]);
        }
        if extra_entry {
            b.i(op::LABEL, &[36]);
            b.i(op::BRANCH, &[40]);
        }
        b.i(op::LABEL, &[40]);
        b.i(op::IADD, &[1, 41, 21, 4]);
        b.i(op::BRANCH, &[20]);
        b.i(op::LABEL, &[50]);
        b.w
    }

    #[test]
    fn reads_the_trip_count_word() {
        let t = srt_trip(&module(55, true, false, 176)).expect("recognised");
        assert_eq!(
            t,
            SrtTrip::Srt {
                word: 176,
                addend: -1,
                signed: true
            }
        );
        let mut srt = vec![0u32; 177];
        srt[176] = 33;
        assert_eq!(t.bound(&srt), Some(33));
        srt[176] = 0; // N = -1: one pass through the header
        assert_eq!(t.bound(&srt), Some(1));
        assert_eq!(t.bound(&srt[..10]), None);
        // Another stage group's flattened SRT binding is fine too.
        assert!(srt_trip(&module(55 + 58, true, false, 176)).is_some());
    }

    /// The latch branches back itself while `any(i + 1 < 32)` (the second world root's
    /// module): at most 32 header passes.
    fn module_const(bound: u32, polarity_back: bool) -> Vec<u32> {
        let mut b = B {
            w: vec![0x0723_0203, 0x0001_0500, 0, 200, 0],
        };
        b.i(op::CONSTANT, &[1, 3, 0]);
        b.i(op::CONSTANT, &[1, 4, 1]);
        b.i(op::CONSTANT, &[1, 5, bound]);
        b.i(op::LABEL, &[10]);
        b.i(op::BRANCH, &[20]);
        b.i(op::LABEL, &[20]);
        b.i(op::PHI, &[1, 21, 3, 10, 41, 40]);
        b.i(op::LOOP_MERGE, &[50, 30, 0]);
        b.i(op::BRANCH, &[30]);
        b.i(op::LABEL, &[30]);
        b.i(op::BRANCH, &[40]);
        b.i(op::LABEL, &[40]);
        b.i(op::IADD, &[1, 41, 21, 4]);
        b.i(op::ULESS_THAN, &[2, 42, 41, 5]);
        b.i(op::GROUP_NON_UNIFORM_ANY, &[2, 43, 3, 42]);
        if polarity_back {
            b.i(op::BRANCH_CONDITIONAL, &[43, 20, 50]);
        } else {
            b.i(op::BRANCH_CONDITIONAL, &[43, 50, 20]);
        }
        b.i(op::LABEL, &[50]);
        b.w
    }

    #[test]
    fn constant_trip_counts_on_the_latch() {
        let t = srt_trip(&module_const(32, true)).expect("recognised");
        assert_eq!(t, SrtTrip::Constant(33));
        assert_eq!(t.bound(&[]), Some(33));
        assert_eq!(srt_trip(&module_const(32, false)), None);
    }

    #[test]
    fn other_shapes_keep_the_cap() {
        // A plain storage buffer, not the flattened SRT.
        assert_eq!(srt_trip(&module(0, true, false, 176)), None);
        // Continuing when any lane has i < N is false: the opposite polarity.
        assert_eq!(srt_trip(&module(55, false, false, 176)), None);
        // An unconditional way into the continue block.
        assert_eq!(srt_trip(&module(55, true, true, 176)), None);
        assert_eq!(srt_trip(&[1, 2, 3]), None);
    }
}
