//! The scan's register file per queue: values plus "written since start" bits for the context,
//! SH and user-config files, with the same semantics and hash as `psvi_pm4::RegisterShadow`
//! (kept separate so the hot write path inlines; a test checks both agree).
//!
//! Hash (also the oracle comparison format, see README): XXH3-64 (seed 0) over the
//! concatenation, for each file in the order context, SH, user config and each written register
//! in ascending offset, of the 12 bytes `u32 LE file index (0, 1, 2)`, `u32 LE offset`,
//! `u32 LE value`.

use psvi_pm4::RegisterShadow;
use psvi_pm4::decode::Packet;
use psvi_pm4::regs::{self, RegSpace, reset_queue_op};

pub const WORDS: [usize; 3] = [regs::CX_NUM / 64, regs::SH_NUM / 64, regs::UC_NUM / 64];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegFile {
    values: [Vec<u32>; 3],
    written: [Vec<u64>; 3],
    saved_context: Option<(Vec<u32>, Vec<u64>)>,
}

impl Default for RegFile {
    fn default() -> Self {
        Self::new()
    }
}

/// Sets bits `[lo, hi)`.
#[inline]
pub fn set_range(words: &mut [u64], lo: usize, hi: usize) {
    let mut i = lo;
    while i < hi {
        let w = i / 64;
        let b = i % 64;
        let n = (64 - b).min(hi - i);
        let m = if n == 64 { !0 } else { ((1u64 << n) - 1) << b };
        words[w] |= m;
        i += n;
    }
}

impl RegFile {
    pub fn new() -> Self {
        Self {
            values: [
                vec![0; regs::CX_NUM],
                vec![0; regs::SH_NUM],
                vec![0; regs::UC_NUM],
            ],
            written: [vec![0; WORDS[0]], vec![0; WORDS[1]], vec![0; WORDS[2]]],
            saved_context: None,
        }
    }

    #[inline]
    pub fn get(&self, space: RegSpace, offset: u32) -> u32 {
        self.values[space.index()]
            .get(offset as usize)
            .copied()
            .unwrap_or(0)
    }

    #[inline]
    pub fn values(&self, space: RegSpace) -> &[u32] {
        &self.values[space.index()]
    }

    #[inline]
    pub fn written(&self, space: RegSpace) -> &[u64] {
        &self.written[space.index()]
    }

    pub fn is_written(&self, space: RegSpace, offset: u32) -> bool {
        let o = offset as usize;
        o < space.size() && self.written[space.index()][o / 64] & (1 << (o % 64)) != 0
    }

    /// Writes `values` from `offset`; returns how many fit in the file.
    #[inline]
    pub fn write_run(&mut self, space: RegSpace, offset: u32, values: &[u32]) -> usize {
        let s = space.index();
        let o = offset as usize;
        let fit = space.size().saturating_sub(o).min(values.len());
        if fit > 0 {
            self.values[s][o..o + fit].copy_from_slice(&values[..fit]);
            set_range(&mut self.written[s], o, o + fit);
        }
        fit
    }

    /// Writes one register already known to be in range.
    #[inline]
    pub fn write_in_range(&mut self, space: RegSpace, offset: u32, value: u32) {
        let s = space.index();
        let o = offset as usize;
        self.values[s][o] = value;
        self.written[s][o / 64] |= 1 << (o % 64);
    }

    /// Stores (offset, value) pairs whose offsets are known to be in range (written bits are
    /// set separately with [`Self::mark_written`]).
    #[inline]
    pub fn write_pairs(&mut self, space: RegSpace, pairs: &[(u32, u32)]) {
        let vals = &mut self.values[space.index()];
        for &(o, v) in pairs {
            if let Some(x) = vals.get_mut(o as usize) {
                *x = v;
            }
        }
    }

    /// Sets written bits given as (word, mask) pairs.
    #[inline]
    pub fn mark_written(&mut self, space: RegSpace, masks: &[(u32, u64)]) {
        let w = &mut self.written[space.index()];
        for &(i, m) in masks {
            if let Some(x) = w.get_mut(i as usize) {
                *x |= m;
            }
        }
    }

    pub fn reset(&mut self, space: RegSpace) {
        let s = space.index();
        self.values[s].fill(0);
        self.written[s].fill(0);
    }

    fn push_context(&mut self) {
        self.saved_context = Some((self.values[0].clone(), self.written[0].clone()));
    }

    fn pop_context(&mut self) {
        if let Some((v, w)) = self.saved_context.take() {
            self.values[0] = v;
            self.written[0] = w;
        }
    }

    /// Applies a state-reset packet (queue reset, CLEAR_STATE, context state op) as
    /// `RegisterShadow::apply` does. Returns whether it was one.
    pub fn apply_reset(&mut self, packet: &Packet<'_>) -> bool {
        match *packet {
            Packet::ResetQueue { op } => {
                if op & reset_queue_op::POP_CONTEXT != 0 {
                    self.pop_context();
                }
                if op & reset_queue_op::CX_STATE != 0 {
                    self.reset(RegSpace::Context);
                }
                if op & reset_queue_op::SH_STATE != 0 {
                    self.reset(RegSpace::Sh);
                }
                if op & reset_queue_op::UC_STATE != 0 {
                    self.reset(RegSpace::Uconfig);
                }
            }
            Packet::ClearState { .. } => self.reset(RegSpace::Context),
            Packet::ContextState { op, .. } => match op {
                0 => self.reset(RegSpace::Context),
                1 => self.push_context(),
                2 => self.pop_context(),
                3 => {
                    self.push_context();
                    self.reset(RegSpace::Context);
                }
                _ => {}
            },
            _ => return false,
        }
        true
    }

    /// The register-file hash (module docs).
    pub fn hash(&self) -> u64 {
        let mut h = xxhash_rust::xxh3::Xxh3::new();
        let mut buf = [0u8; 12 * 64];
        let mut n = 0;
        for space in RegSpace::ALL {
            let s = space.index();
            for (w, &word) in self.written[s].iter().enumerate() {
                let mut m = word;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let o = w * 64 + b;
                    let rec = &mut buf[n * 12..n * 12 + 12];
                    rec[0..4].copy_from_slice(&(s as u32).to_le_bytes());
                    rec[4..8].copy_from_slice(&(o as u32).to_le_bytes());
                    rec[8..12].copy_from_slice(&self.values[s][o].to_le_bytes());
                    n += 1;
                    if n == 64 {
                        h.update(&buf);
                        n = 0;
                    }
                }
            }
        }
        h.update(&buf[..n * 12]);
        h.digest()
    }

    /// Every written register as (space, offset, value), in hash order.
    pub fn written_registers(&self) -> impl Iterator<Item = (RegSpace, u32, u32)> + '_ {
        RegSpace::ALL.into_iter().flat_map(move |space| {
            let s = space.index();
            self.written[s]
                .iter()
                .enumerate()
                .flat_map(move |(w, &word)| {
                    let mut m = word;
                    std::iter::from_fn(move || {
                        if m == 0 {
                            return None;
                        }
                        let b = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let o = w * 64 + b;
                        Some((space, o as u32, self.values[s][o]))
                    })
                })
        })
    }

    /// The same state as a `RegisterShadow` (for its diff tools).
    pub fn to_shadow(&self) -> RegisterShadow {
        let mut sh = RegisterShadow::new();
        for (space, o, v) in self.written_registers() {
            sh.write(space, o, v);
        }
        sh
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_register_shadow() {
        let mut a = RegFile::new();
        let mut b = RegisterShadow::new();
        let mut x = 0x1234_5678u64;
        for _ in 0..5000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let space = RegSpace::ALL[(x % 3) as usize];
            let o = ((x >> 8) % space.size() as u64) as u32;
            let v = (x >> 32) as u32;
            a.write_run(space, o, &[v]);
            b.write(space, o, v);
        }
        assert_eq!(a.hash(), b.hash());
        assert_eq!(a.to_shadow().hash(), b.hash());
        let p = Packet::ContextState {
            op: 3,
            payload: &[3, 0],
        };
        a.apply_reset(&p);
        b.apply(&p, None);
        assert_eq!(a.hash(), b.hash());
        let p = Packet::ContextState {
            op: 2,
            payload: &[2, 0],
        };
        a.apply_reset(&p);
        b.apply(&p, None);
        assert_eq!(a.hash(), b.hash());
        let mut w = [0u64; 3];
        set_range(&mut w, 60, 130);
        assert_eq!(w[0], 0xf << 60);
        assert_eq!(w[1], !0);
        assert_eq!(w[2], 0b11);
        assert_eq!(a.write_run(RegSpace::Context, 0x3fe, &[1, 2, 3, 4]), 2);
    }
}
