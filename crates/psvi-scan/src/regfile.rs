//! The scan's register file per queue: values plus "written since start" bits for the context,
//! SH and user-config files, with the write semantics of `psvi_pm4::RegisterShadow` (kept
//! separate so the hot write path inlines; a test checks both agree).
//!
//! [`RegFile::hashes`] uses the oracle dump's definition (PSVIORACLE format v1 §1.1, see
//! [`psvi_ir::RegHashes`]); each file's hash is cached and recomputed only after it changed.
//! [`RegFile::shadow_hash`] is `RegisterShadow::hash` (written registers only), kept for the
//! cross-check with psvi-pm4.

use psvi_ir::RegHashes;
use psvi_pm4::RegisterShadow;
use psvi_pm4::decode::Packet;
use psvi_pm4::regs::{self, RegSpace, reset_queue_op};

pub const WORDS: [usize; 3] = [regs::CX_NUM / 64, regs::SH_NUM / 64, regs::UC_NUM / 64];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegFile {
    values: [Vec<u32>; 3],
    written: [Vec<u64>; 3],
    saved_context: Option<(Vec<u32>, Vec<u64>)>,
    /// Files whose values changed since their hash was cached, and whether the written set did.
    dirty: [bool; 3],
    written_dirty: bool,
    cached: RegHashes,
    scratch: Vec<u8>,
}

impl Default for RegFile {
    fn default() -> Self {
        Self::new()
    }
}

/// Sets bits `[lo, hi)`; returns whether any was clear.
#[inline]
pub fn set_range(words: &mut [u64], lo: usize, hi: usize) -> bool {
    let mut i = lo;
    let mut new = false;
    while i < hi {
        let w = i / 64;
        let b = i % 64;
        let n = (64 - b).min(hi - i);
        let m = if n == 64 { !0 } else { ((1u64 << n) - 1) << b };
        new |= words[w] & m != m;
        words[w] |= m;
        i += n;
    }
    new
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
            dirty: [true; 3],
            written_dirty: true,
            cached: RegHashes::default(),
            scratch: Vec::new(),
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
            self.written_dirty |= set_range(&mut self.written[s], o, o + fit);
            self.dirty[s] = true;
        }
        fit
    }

    /// Writes one register already known to be in range.
    #[inline]
    pub fn write_in_range(&mut self, space: RegSpace, offset: u32, value: u32) {
        let s = space.index();
        let o = offset as usize;
        self.values[s][o] = value;
        let m = 1 << (o % 64);
        self.written_dirty |= self.written[s][o / 64] & m == 0;
        self.written[s][o / 64] |= m;
        self.dirty[s] = true;
    }

    /// Stores (offset, value) pairs whose offsets are known to be in range (written bits are
    /// set separately with [`Self::mark_written`]).
    #[inline]
    pub fn write_pairs(&mut self, space: RegSpace, pairs: &[(u32, u32)]) {
        self.dirty[space.index()] |= !pairs.is_empty();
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
                self.written_dirty |= *x & m != m;
                *x |= m;
            }
        }
    }

    pub fn reset(&mut self, space: RegSpace) {
        let s = space.index();
        self.values[s].fill(0);
        self.written[s].fill(0);
        self.dirty[s] = true;
        self.written_dirty = true;
    }

    fn push_context(&mut self) {
        self.saved_context = Some((self.values[0].clone(), self.written[0].clone()));
    }

    fn pop_context(&mut self) {
        if let Some((v, w)) = self.saved_context.take() {
            self.values[0] = v;
            self.written[0] = w;
            self.dirty[0] = true;
            self.written_dirty = true;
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

    /// The oracle-format hashes (module docs), recomputing only what changed.
    pub fn hashes(&mut self) -> RegHashes {
        let mut h = [self.cached.cx, self.cached.sh, self.cached.uc];
        for (s, hs) in h.iter_mut().enumerate() {
            if self.dirty[s] {
                *hs = hash_dwords(&self.values[s]);
                self.dirty[s] = false;
            }
        }
        if self.written_dirty {
            self.scratch.clear();
            for (s, words) in self.written.iter().enumerate() {
                let n = RegSpace::ALL[s].size();
                for o in 0..n {
                    self.scratch.push(((words[o / 64] >> (o % 64)) & 1) as u8);
                }
            }
            self.cached.written = xxhash_rust::xxh3::xxh3_64(&self.scratch);
            self.written_dirty = false;
        }
        (self.cached.cx, self.cached.sh, self.cached.uc) = (h[0], h[1], h[2]);
        self.cached
    }

    /// The oracle-format hashes computed from scratch (for tests and tools).
    pub fn hashes_uncached(&self) -> RegHashes {
        let mut c = self.clone();
        c.dirty = [true; 3];
        c.written_dirty = true;
        c.hashes()
    }

    /// `RegisterShadow::hash` of the same state (module docs).
    pub fn shadow_hash(&self) -> u64 {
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

/// XXH3-64 of dwords as little-endian bytes. On little-endian hosts the dwords are hashed in
/// place (one-shot, no copy); elsewhere they are converted in fixed-size chunks.
pub fn hash_dwords(values: &[u32]) -> u64 {
    #[cfg(target_endian = "little")]
    {
        xxhash_rust::xxh3::xxh3_64(bytemuck::cast_slice(values))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut h = xxhash_rust::xxh3::Xxh3::new();
        let mut buf = [0u8; 4096];
        for chunk in values.chunks(1024) {
            for (b, v) in buf.chunks_exact_mut(4).zip(chunk) {
                b.copy_from_slice(&v.to_le_bytes());
            }
            h.update(&buf[..chunk.len() * 4]);
        }
        h.digest()
    }
}

/// The oracle-format hashes of a `RegisterShadow` (reference implementation for tests).
pub fn oracle_hashes(sh: &RegisterShadow) -> RegHashes {
    let bytes = |v: &[u32]| v.iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<u8>>();
    let x = |b: &[u8]| xxhash_rust::xxh3::xxh3_64(b);
    let mut written = Vec::new();
    for space in RegSpace::ALL {
        for o in 0..space.size() as u32 {
            written.push(u8::from(sh.is_written(space, o)));
        }
    }
    RegHashes {
        cx: x(&bytes(sh.values(RegSpace::Context))),
        sh: x(&bytes(sh.values(RegSpace::Sh))),
        uc: x(&bytes(sh.values(RegSpace::Uconfig))),
        written: x(&written),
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
        assert_eq!(a.shadow_hash(), b.hash());
        assert_eq!(a.to_shadow().hash(), b.hash());
        assert_eq!(a.hashes(), a.hashes_uncached());
        assert_eq!(a.hashes(), oracle_hashes(&b));
        let p = Packet::ContextState {
            op: 3,
            payload: &[3, 0],
        };
        a.apply_reset(&p);
        b.apply(&p, None);
        assert_eq!(a.shadow_hash(), b.hash());
        let p = Packet::ContextState {
            op: 2,
            payload: &[2, 0],
        };
        a.apply_reset(&p);
        b.apply(&p, None);
        assert_eq!(a.shadow_hash(), b.hash());
        assert_eq!(a.hashes(), a.hashes_uncached());
        assert_eq!(a.hashes(), oracle_hashes(&b));
        let mut w = [0u64; 3];
        assert!(set_range(&mut w, 60, 130));
        assert!(!set_range(&mut w, 61, 129));
        assert_eq!(w[0], 0xf << 60);
        assert_eq!(w[1], !0);
        assert_eq!(w[2], 0b11);
        assert_eq!(a.write_run(RegSpace::Context, 0x3fe, &[1, 2, 3, 4]), 2);
    }
}
