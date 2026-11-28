//! A shadow of the GPU register files (context, SH, user config) as PM4 writes them, with
//! "ever written" and dirty bitmaps, snapshots, diffs and a stable hash.
//!
//! Semantics follow KytyPS5's command processor: offsets are normalised (selector bits
//! cleared), the NOP register of a file skips a whole direct packet, indirect table entries with
//! offset 0xFFFFFFFF or the NOP register are skipped, out-of-range offsets are counted and
//! ignored. Queue resets and context state operations reset files to zero (KytyPS5 resets to
//! its register defaults, which this shadow does not model) and clear their written bits.

use crate::decode::Packet;
use crate::regs::{self, RegSpace, Stage, reset_queue_op};
use crate::walk::CommandMemory;

#[derive(Clone, PartialEq, Eq)]
struct RegFile {
    values: Box<[u32]>,
    written: Box<[u64]>,
    dirty: Box<[u64]>,
}

impl RegFile {
    fn new(n: usize) -> Self {
        let words = n.div_ceil(64);
        Self {
            values: vec![0; n].into_boxed_slice(),
            written: vec![0; words].into_boxed_slice(),
            dirty: vec![0; words].into_boxed_slice(),
        }
    }

    fn reset(&mut self) {
        self.values.fill(0);
        self.written.fill(0);
        self.dirty.fill(0);
    }

    #[inline]
    fn set(&mut self, off: usize, v: u32) {
        self.values[off] = v;
        self.written[off / 64] |= 1 << (off % 64);
        self.dirty[off / 64] |= 1 << (off % 64);
    }

    fn written_iter(&self) -> impl Iterator<Item = usize> + '_ {
        bits(&self.written)
    }
}

fn bits(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    words.iter().enumerate().flat_map(|(w, &word)| {
        let mut m = word;
        std::iter::from_fn(move || {
            if m == 0 {
                return None;
            }
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            Some(w * 64 + b)
        })
    })
}

/// Counts of what one `apply` did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApplyStats {
    /// Registers written from packet values.
    pub direct: u32,
    /// Registers written from an indirect table.
    pub indirect: u32,
    /// Entries / packets skipped as NOP register or sentinel.
    pub skipped: u32,
    /// Offsets beyond the modelled file.
    pub out_of_range: u32,
    /// The indirect table could not be read.
    pub table_fault: bool,
}

/// One register that differs between two shadows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegChange {
    pub space: RegSpace,
    pub offset: u32,
    /// `None`: not written in that shadow.
    pub old: Option<u32>,
    pub new: Option<u32>,
}

/// The register shadow.
#[derive(Clone)]
pub struct RegisterShadow {
    files: [RegFile; 3],
    /// Context saved by a context-state push.
    saved_context: Option<Box<RegFile>>,
    table: Vec<u32>,
}

impl std::fmt::Debug for RegisterShadow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisterShadow")
            .field("written_cx", &self.written_count(RegSpace::Context))
            .field("written_sh", &self.written_count(RegSpace::Sh))
            .field("written_uc", &self.written_count(RegSpace::Uconfig))
            .field("hash", &format_args!("{:016x}", self.hash()))
            .finish()
    }
}

impl PartialEq for RegisterShadow {
    fn eq(&self, other: &Self) -> bool {
        self.files == other.files && self.saved_context == other.saved_context
    }
}

impl Eq for RegisterShadow {}

impl Default for RegisterShadow {
    fn default() -> Self {
        Self::new()
    }
}

impl RegisterShadow {
    pub fn new() -> Self {
        Self {
            files: [RegFile::new(regs::CX_NUM), RegFile::new(regs::SH_NUM), RegFile::new(regs::UC_NUM)],
            saved_context: None,
            table: Vec::new(),
        }
    }

    fn file(&self, space: RegSpace) -> &RegFile {
        &self.files[space.index()]
    }

    /// The register's current value (0 if never written).
    pub fn get(&self, space: RegSpace, offset: u32) -> u32 {
        self.file(space).values.get(offset as usize).copied().unwrap_or(0)
    }

    pub fn is_written(&self, space: RegSpace, offset: u32) -> bool {
        let o = offset as usize;
        o < space.size() && self.file(space).written[o / 64] & (1 << (o % 64)) != 0
    }

    pub fn written_count(&self, space: RegSpace) -> usize {
        self.file(space).written.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// The whole register file (values).
    pub fn values(&self, space: RegSpace) -> &[u32] {
        &self.file(space).values
    }

    /// Writes one register; `false` if the offset is outside the file.
    #[inline]
    pub fn write(&mut self, space: RegSpace, offset: u32, value: u32) -> bool {
        let o = offset as usize;
        if o >= space.size() {
            return false;
        }
        self.files[space.index()].set(o, value);
        true
    }

    /// Offsets written since the last [`Self::clear_dirty`].
    pub fn dirty(&self, space: RegSpace) -> impl Iterator<Item = u32> + '_ {
        bits(&self.file(space).dirty).map(|o| o as u32)
    }

    pub fn clear_dirty(&mut self) {
        for f in &mut self.files {
            f.dirty.fill(0);
        }
    }

    /// Resets a register file to zero and forgets that it was written.
    pub fn reset(&mut self, space: RegSpace) {
        self.files[space.index()].reset();
    }

    /// The shader program address of a stage: (PGM_LO | PGM_HI << 32) << 8.
    pub fn program_address(&self, stage: Stage) -> u64 {
        let lo = self.get(RegSpace::Sh, stage.pgm_lo());
        let hi = self.get(RegSpace::Sh, stage.pgm_lo() + 1);
        (u64::from(lo) | (u64::from(hi) << 32)) << 8
    }

    /// Applies the register effect of `packet`. Indirect tables are read from `mem` (without it
    /// they count as a fault).
    pub fn apply(&mut self, packet: &Packet<'_>, mem: Option<&dyn CommandMemory>) -> ApplyStats {
        let mut st = ApplyStats::default();
        match *packet {
            Packet::SetReg { space, offset, values, .. } => {
                if offset == space.nop_offset() {
                    st.skipped += 1;
                    return st;
                }
                let file = &mut self.files[space.index()];
                for (i, &v) in values.iter().enumerate() {
                    let o = offset as usize + i;
                    if o < space.size() {
                        file.set(o, v);
                        st.direct += 1;
                    } else {
                        st.out_of_range += 1;
                    }
                }
            }
            Packet::SetRegIndirect { space, table, count } => {
                if count == 0 {
                    return st;
                }
                let Some(mem) = mem else {
                    st.table_fault = true;
                    return st;
                };
                self.table.clear();
                self.table.resize(count as usize * 2, 0);
                if mem.read_dwords(table, &mut self.table).is_err() {
                    st.table_fault = true;
                    return st;
                }
                let file = &mut self.files[space.index()];
                for pair in self.table.chunks_exact(2) {
                    let raw = pair[0];
                    let o = regs::normalize_offset(raw);
                    if raw == u32::MAX || o == space.nop_offset() {
                        st.skipped += 1;
                    } else if (o as usize) < space.size() {
                        file.set(o as usize, pair[1]);
                        st.indirect += 1;
                    } else {
                        st.out_of_range += 1;
                    }
                }
            }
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
                1 => self.saved_context = Some(Box::new(self.files[0].clone())),
                2 => self.pop_context(),
                3 => {
                    self.saved_context = Some(Box::new(self.files[0].clone()));
                    self.reset(RegSpace::Context);
                }
                _ => {}
            },
            _ => {}
        }
        st
    }

    fn pop_context(&mut self) {
        if let Some(saved) = self.saved_context.take() {
            self.files[0] = *saved;
        }
    }

    /// A stable 64-bit hash of every written register (space, offset, value), in order.
    pub fn hash(&self) -> u64 {
        let mut h = xxhash_rust::xxh3::Xxh3::new();
        let mut buf = [0u8; 12 * 64];
        let mut n = 0;
        for space in RegSpace::ALL {
            let f = self.file(space);
            for o in f.written_iter() {
                let rec = &mut buf[n * 12..n * 12 + 12];
                rec[0..4].copy_from_slice(&(space.index() as u32).to_le_bytes());
                rec[4..8].copy_from_slice(&(o as u32).to_le_bytes());
                rec[8..12].copy_from_slice(&f.values[o].to_le_bytes());
                n += 1;
                if n == 64 {
                    h.update(&buf);
                    n = 0;
                }
            }
        }
        h.update(&buf[..n * 12]);
        h.digest()
    }

    /// A copy of the register state (values and written bits) without the scratch buffers.
    pub fn snapshot(&self) -> RegisterShadow {
        RegisterShadow { files: self.files.clone(), saved_context: self.saved_context.clone(), table: Vec::new() }
    }

    /// Registers whose written state or value differ from `old` (in space, offset order).
    pub fn diff(&self, old: &RegisterShadow) -> Vec<RegChange> {
        let mut out = Vec::new();
        for space in RegSpace::ALL {
            let (a, b) = (old.file(space), self.file(space));
            for w in 0..a.written.len() {
                let either = a.written[w] | b.written[w];
                let mut m = either;
                while m != 0 {
                    let bit = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let o = w * 64 + bit;
                    let was = (a.written[w] >> bit) & 1 != 0;
                    let is = (b.written[w] >> bit) & 1 != 0;
                    let old_v = was.then(|| a.values[o]);
                    let new_v = is.then(|| b.values[o]);
                    if old_v != new_v {
                        out.push(RegChange { space, offset: o as u32, old: old_v, new: new_v });
                    }
                }
            }
        }
        out
    }
}
