//! The command-processor write overlay for the live path (`ResolveStage::cp_overlay`).
//!
//! Offline drives apply each command-processor write to their memory view in stream order and
//! report it with `ResolveStage::cp_wrote_applied`. Live, such writes land in guest memory only
//! when the GPU-ordered emulator path completes them, so a walk at release would read the old
//! bytes. The DATA of an immediate write is in the stream: WRITE_DATA payloads (memory
//! destinations), RELEASE_MEM immediate data, DMA_DATA fills. The stage collects these from each
//! scan segment ([`collect`]) and a walk of the op at stream position `p` reads guest memory
//! through [`OverlayMem`], which patches in every entry positioned before `p`, in order. Copies
//! are not overlaid (their source may be GPU-written: the consumer keeps reporting them through
//! `cp_wrote`).
//!
//! Entries leave the overlay when (a) a later-committed shader write positioned after them
//! overlaps them (the bytes are the GPU's again: `ResolveStage::cut_overlay`), or (b) the
//! consumer reports that the real writes up to a segment have landed
//! (`ResolveStage::retire_cp_overlay`).
//!
//! GPU dependence: load bytes an overlay entry visible to the op covers are CPU-known (the entry
//! survived every later shader write committed so far). In the restructured post-pass they are
//! still checked against the writes of earlier ops of the same batch (conservative); in the
//! serial post-pass, which commits op by op, they are dropped from the dependence check.

use crate::derive::GuestBytes;
use crate::heap::TableReader;
use psvi_ir::{DataSource, Op, SegmentOutput};
use psvi_shader::GuestReader;

/// One CPU-known command-processor write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OvEntry {
    /// Stream position (segment seq, op index in the segment).
    pub pos: (u32, u32),
    pub address: u64,
    pub data: Vec<u8>,
    /// No shader write committed after it overlaps it (its bytes are CPU-known).
    pub trusted: bool,
    /// The image heap was told about the range (when it became visible).
    pub heaped: bool,
    /// A memory-to-memory copy (source, bytes) whose data is read when it becomes visible,
    /// if its source is CPU-known then (else it stays empty: GPU-written).
    pub copy: Option<(u64, u32)>,
}

impl OvEntry {
    pub fn end(&self) -> u64 {
        self.address + self.data.len() as u64
    }
}

/// The CPU-known command-processor writes of one scan segment, in stream order.
pub fn collect(seg: &SegmentOutput) -> Vec<OvEntry> {
    let mut v = Vec::new();
    for (op, id) in seg.ops.iter().zip(seg.op_ids()) {
        let pos = (id.segment, id.op);
        match *op {
            Op::WriteData {
                dst_sel: 2 | 5,
                control,
                address,
                payload_start,
                len,
                ..
            } => {
                let s = payload_start as usize;
                let Some(words) = seg.payload.get(s..s + len as usize) else {
                    continue;
                };
                if words.is_empty() {
                    continue;
                }
                // WR_ONE_ADDR: every dword to the same address (the last one stays).
                let words = if control & (1 << 16) != 0 {
                    &words[words.len() - 1..]
                } else {
                    words
                };
                v.push(OvEntry {
                    pos,
                    address,
                    data: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                    trusted: true,
                    heaped: false,
                    copy: None,
                });
            }
            Op::LabelWrite { address, data, .. } if address != 0 => {
                let data = match data {
                    DataSource::Imm32(x) => x.to_le_bytes().to_vec(),
                    DataSource::Imm64(x) => x.to_le_bytes().to_vec(),
                    _ => continue,
                };
                v.push(OvEntry {
                    pos,
                    address,
                    data,
                    trusted: true,
                    heaped: false,
                    copy: None,
                });
            }
            Op::DmaData {
                src_sel: 2,
                dst_sel: 0 | 3,
                src,
                dst,
                bytes,
                ..
            } if bytes > 0 && bytes <= 1 << 20 => {
                let value = (src as u32).to_le_bytes();
                v.push(OvEntry {
                    pos,
                    address: dst,
                    data: (0..bytes as usize).map(|i| value[i % 4]).collect(),
                    trusted: true,
                    heaped: false,
                    copy: None,
                });
            }
            Op::DmaData {
                src_sel: 0 | 3,
                dst_sel: 0 | 3,
                src,
                dst,
                bytes,
                ..
            } if bytes > 0 && bytes <= 1 << 20 => v.push(OvEntry {
                pos,
                address: dst,
                data: Vec::new(),
                trusted: true,
                heaped: false,
                copy: Some((src, bytes)),
            }),
            Op::CopyData {
                src_sel,
                dst_sel: 2 | 4,
                src,
                dst,
                control,
                ..
            } => {
                let bytes = if (control >> 16) & 1 != 0 { 8 } else { 4 };
                match src_sel {
                    2 | 4 | 5 => v.push(OvEntry {
                        pos,
                        address: dst,
                        data: Vec::new(),
                        trusted: true,
                        heaped: false,
                        copy: Some((src, bytes)),
                    }),
                    10 | 11 => v.push(OvEntry {
                        pos,
                        address: dst,
                        data: (src as u32).to_le_bytes().to_vec(),
                        trusted: true,
                        heaped: false,
                        copy: None,
                    }),
                    _ => {}
                }
            }
            _ => {}
        }
    }
    v
}

/// Overlay bytes every future op sees (entries positioned before every op still to be
/// resolved, newest wins): disjoint intervals by start address.
#[derive(Clone, Debug, Default)]
pub struct Settled {
    map: std::collections::BTreeMap<u64, Vec<u8>>,
}

impl Settled {
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Removes the bytes of `[a, b)` (splitting intervals at the edges).
    pub fn remove(&mut self, a: u64, b: u64) {
        let hits: Vec<u64> = self
            .map
            .range(..b)
            .rev()
            .take_while(|(s, d)| **s + d.len() as u64 > a)
            .map(|(s, _)| *s)
            .collect();
        for s in hits {
            let d = self.map.remove(&s).unwrap_or_default();
            let e = s + d.len() as u64;
            if s < a {
                self.map.insert(s, d[..(a - s) as usize].to_vec());
            }
            if b < e {
                self.map.insert(b, d[(b - s) as usize..].to_vec());
            }
        }
    }

    /// Newer bytes at `a`.
    pub fn insert(&mut self, a: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.remove(a, a + data.len() as u64);
        self.map.insert(a, data.to_vec());
    }

    fn overlapping(&self, a: u64, b: u64) -> impl Iterator<Item = (u64, &Vec<u8>)> + '_ {
        self.map
            .range(..b)
            .rev()
            .take_while(move |(s, d)| **s + d.len() as u64 > a)
            .map(|(s, d)| (*s, d))
    }
}

/// The overlay as the parallel phase reads it.
#[derive(Clone, Copy)]
pub struct OvRefs<'a> {
    pub settled: &'a Settled,
    /// Settled bytes no later shader write overlaps (CPU-known).
    pub trust: &'a Settled,
    pub pending: &'a [OvEntry],
}

impl OvRefs<'_> {
    /// Anything visible to the op at `upto`.
    pub fn active(&self, upto: (u32, u32)) -> bool {
        !self.settled.is_empty() || self.pending.iter().any(|e| e.pos < upto)
    }
}

/// Guest memory as an op at stream position `upto` sees it: `inner` patched with the settled
/// overlay bytes, then the pending entries positioned before it, in order.
pub struct OverlayMem<'a> {
    pub inner: &'a dyn crate::work::StageMemory,
    pub settled: &'a Settled,
    pub entries: &'a [OvEntry],
    pub upto: (u32, u32),
}

impl OverlayMem<'_> {
    fn visible(&self) -> impl Iterator<Item = &OvEntry> + '_ {
        self.entries.iter().filter(move |e| e.pos < self.upto)
    }

    fn patch(&self, address: u64, out: &mut [u8]) {
        let end = address + out.len() as u64;
        let mut put = |s: u64, d: &[u8]| {
            let e = s + d.len() as u64;
            if s < end && address < e {
                let lo = s.max(address);
                let hi = e.min(end);
                out[(lo - address) as usize..(hi - address) as usize]
                    .copy_from_slice(&d[(lo - s) as usize..(hi - s) as usize]);
            }
        };
        for (s, d) in self.settled.overlapping(address, end) {
            put(s, d);
        }
        for e in self.visible() {
            put(e.address, &e.data);
        }
    }

    fn touches(&self, address: u64, bytes: u64) -> bool {
        let end = address.saturating_add(bytes);
        self.settled.overlapping(address, end).next().is_some()
            || self.visible().any(|e| e.address < end && address < e.end())
    }
}

impl GuestBytes for OverlayMem<'_> {
    fn read(&self, address: u64, out: &mut [u8]) -> bool {
        if !GuestBytes::read(self.inner, address, out) {
            return false;
        }
        self.patch(address, out);
        true
    }
    fn page(&self, page: u64) -> Option<&[u32; 1024]> {
        if self.touches(page, 4096) {
            None
        } else {
            self.inner.page(page)
        }
    }
}

impl GuestReader for OverlayMem<'_> {
    fn read(&self, address: u64, out: &mut [u32]) -> bool {
        if !GuestReader::read(self.inner, address, out) {
            return false;
        }
        if self.touches(address, 4 * out.len() as u64) {
            let mut b: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.patch(address, &mut b);
            for (w, c) in out.iter_mut().zip(b.chunks_exact(4)) {
                *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        true
    }
}

impl TableReader for OverlayMem<'_> {
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        GuestReader::read(self, address, out)
    }
    fn mapped(&self, address: u64, bytes: u64) -> bool {
        self.inner.mapped(address, bytes)
    }
}

/// Splits `(address, bytes)` into the pieces neither the settled bytes nor an entry visible at
/// `upto` cover (appended to `out`); returns whether anything was covered.
pub fn uncovered(
    settled: &Settled,
    entries: &[OvEntry],
    upto: (u32, u32),
    address: u64,
    bytes: u64,
    out: &mut Vec<(u64, u64)>,
) -> bool {
    let end = address.saturating_add(bytes);
    let mut pieces = vec![(address, end)];
    let mut covered = false;
    let settled_iv: Vec<(u64, u64)> = settled
        .overlapping(address, end)
        .map(|(s, d)| (s, s + d.len() as u64))
        .collect();
    let pending = entries
        .iter()
        .filter(|e| e.pos < upto && e.trusted)
        .map(|e| (e.address, e.end()));
    for (ea, eb) in settled_iv.into_iter().chain(pending) {
        let mut next = Vec::with_capacity(pieces.len() + 1);
        for (a, b) in pieces {
            if ea < b && a < eb {
                covered = true;
                if a < ea {
                    next.push((a, ea));
                }
                if eb < b {
                    next.push((eb, b));
                }
            } else {
                next.push((a, b));
            }
        }
        pieces = next;
    }
    out.extend(pieces.into_iter().map(|(a, b)| (a, b - a)));
    covered
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Flat(Vec<u8>);
    impl GuestBytes for Flat {
        fn read(&self, a: u64, out: &mut [u8]) -> bool {
            let a = a as usize;
            match self.0.get(a..a + out.len()) {
                Some(s) => {
                    out.copy_from_slice(s);
                    true
                }
                None => false,
            }
        }
    }
    impl GuestReader for Flat {
        fn read(&self, a: u64, out: &mut [u32]) -> bool {
            let mut b = vec![0u8; out.len() * 4];
            if !GuestBytes::read(self, a, &mut b) {
                return false;
            }
            for (w, c) in out.iter_mut().zip(b.chunks_exact(4)) {
                *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            true
        }
    }
    impl TableReader for Flat {
        fn read_dwords(&self, a: u64, out: &mut [u32]) -> bool {
            GuestReader::read(self, a, out)
        }
        fn mapped(&self, a: u64, n: u64) -> bool {
            (a + n) as usize <= self.0.len()
        }
    }

    #[test]
    fn overlay_is_ordered_and_positional() {
        let mem = Flat(vec![0u8; 64]);
        let e = |pos, address, v: u32| OvEntry {
            pos,
            address,
            data: v.to_le_bytes().to_vec(),
            trusted: true,
            heaped: false,
            copy: None,
        };
        let entries = vec![e((1, 2), 8, 0x11), e((1, 5), 8, 0x22), e((2, 0), 12, 0x33)];
        let settled = Settled::default();
        let view = |upto| OverlayMem {
            inner: &mem,
            settled: &settled,
            entries: &entries,
            upto,
        };
        let mut w = [0u32; 2];
        // Before every write: memory.
        assert!(GuestReader::read(&view((1, 2)), 8, &mut w));
        assert_eq!(w, [0, 0]);
        // After the first, before the second.
        assert!(GuestReader::read(&view((1, 3)), 8, &mut w));
        assert_eq!(w, [0x11, 0]);
        // Later writes win; the next segment's write is visible only after it.
        assert!(GuestReader::read(&view((1, 9)), 8, &mut w));
        assert_eq!(w, [0x22, 0]);
        assert!(GuestReader::read(&view((2, 1)), 8, &mut w));
        assert_eq!(w, [0x22, 0x33]);
        let mut out = Vec::new();
        assert!(uncovered(&settled, &entries, (2, 1), 4, 16, &mut out));
        assert_eq!(out, vec![(4, 4), (16, 4)]);
        out.clear();
        assert!(!uncovered(&settled, &entries, (1, 0), 4, 16, &mut out));
        assert_eq!(out, vec![(4, 16)]);
        // Settled: newest wins, removal splits.
        let mut st = Settled::default();
        st.insert(0, &[1; 8]);
        st.insert(4, &[2; 8]);
        st.remove(2, 6);
        let v = OverlayMem {
            inner: &mem,
            settled: &st,
            entries: &[],
            upto: (0, 0),
        };
        let mut b = [9u8; 12];
        assert!(GuestBytes::read(&v, 0, &mut b));
        assert_eq!(b, [1, 1, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2]);
    }
}
