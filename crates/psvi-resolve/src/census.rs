//! Memory census (ARCHITECTURE §7): which guest pages one frame's walks and command-chain scan
//! read, by region (command-chunk pool vs other), and whether the CPU changed them in the frame.

use psvi_capture::{Call, Capture, format::iter_pages};
use std::collections::BTreeSet;

pub const PAGE: u64 = 4096;

/// The command-chunk pool as the capture shows it (globals read from guest memory; their
/// addresses come from `psvi-title`).
#[derive(Clone, Copy, Debug, Default)]
pub struct PoolBounds {
    pub base: u64,
    pub total: u64,
    pub count: u32,
    pub chunk_size: u32,
}

impl PoolBounds {
    /// The pool from the title's globals in the capture's memory as of call `ordinal`, else
    /// from `PSVI_CHUNK_POOL=<base>+<bytes>` (hex; captures that do not hold the title's data
    /// pages read the globals as zero: give the range the live log names, "command-chunk pool
    /// ... is cpu_only").
    pub fn read(cap: &Capture, ordinal: u32) -> Option<Self> {
        Self::from_globals(cap, ordinal).or_else(Self::from_env)
    }

    fn from_env() -> Option<Self> {
        let v = std::env::var("PSVI_CHUNK_POOL").ok()?;
        let (b, n) = v.split_once('+')?;
        let hex = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        let (base, total) = psvi_title::pool_extent(hex(b)?, hex(n)?, 0, 0)?;
        Some(Self {
            base,
            total,
            count: 0,
            chunk_size: 0,
        })
    }

    fn from_globals(cap: &Capture, ordinal: u32) -> Option<Self> {
        let m = cap.memory_at(ordinal);
        let g = psvi_title::POOL_GLOBALS;
        let base = m.read_u64(psvi_title::guest(g.base)).ok()?;
        let total = m.read_u64(psvi_title::guest(g.total_u64)).ok()?;
        let count = m.read_u32(psvi_title::guest(g.count_u32)).ok()?;
        let chunk_size = m.read_u32(psvi_title::guest(g.chunk_size_u32)).ok()?;
        let (base, total) = psvi_title::pool_extent(base, total, count, chunk_size)?;
        Some(Self {
            base,
            total,
            count,
            chunk_size,
        })
    }

    /// The pool as a CPU-only range `(start, end)` (`ResolveStage::cpu_only`).
    pub fn cpu_only(&self) -> (u64, u64) {
        (self.base, self.base + self.total)
    }

    pub fn contains(&self, addr: u64) -> bool {
        addr >= self.base && addr < self.base + self.total
    }
}

/// Guest pages written by the memory records of calls in `calls`.
pub fn written_pages(
    cap: &Capture,
    calls: std::ops::Range<u32>,
) -> Result<BTreeSet<u64>, psvi_capture::Error> {
    let mut out = BTreeSet::new();
    for i in calls {
        if cap.call_kind(i) != Some(psvi_capture::CallKind::Memory) {
            continue;
        }
        let rec = cap.call(i)?;
        if !matches!(rec.call(), Call::Memory { .. }) {
            continue;
        }
        let blob = rec.blob()?;
        for p in iter_pages(&blob) {
            let p = p?;
            if p.data.is_empty() {
                continue;
            }
            let mut a = p.address & !(PAGE - 1);
            let last = (p.address + p.data.len() as u64 - 1) & !(PAGE - 1);
            while a <= last {
                out.insert(a);
                a += PAGE;
            }
        }
    }
    Ok(out)
}

/// Counts of one class.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bucket {
    pub pages: u64,
    /// Maximal runs of consecutive pages.
    pub ranges: u64,
}

/// The census of one page set.
#[derive(Clone, Debug, Default)]
pub struct Census {
    /// [pool, other] x [changed, unchanged].
    pub buckets: [[Bucket; 2]; 2],
}

impl Census {
    pub fn build(pages: &BTreeSet<u64>, pool: Option<PoolBounds>, written: &BTreeSet<u64>) -> Self {
        let mut c = Census::default();
        let mut prev: Option<(u64, usize, usize)> = None;
        for &p in pages {
            let r = usize::from(!pool.is_some_and(|b| b.contains(p)));
            let w = usize::from(!written.contains(&p));
            let b = &mut c.buckets[r][w];
            b.pages += 1;
            if prev != Some((p.wrapping_sub(PAGE), r, w)) {
                b.ranges += 1;
            }
            prev = Some((p, r, w));
        }
        c
    }

    pub fn print(&self, title: &str) {
        let tot: u64 = self.buckets.iter().flatten().map(|b| b.pages).sum();
        println!(
            "  {title}: {tot} pages ({:.1} MiB)",
            tot as f64 * PAGE as f64 / 1048576.0
        );
        for (r, rn) in ["pool ", "other"].iter().enumerate() {
            for (w, wn) in ["CPU-changed this frame", "unchanged this frame  "]
                .iter()
                .enumerate()
            {
                let b = self.buckets[r][w];
                println!(
                    "    {rn} {wn}: {:>7} pages {:>8.1} MiB in {:>6} ranges",
                    b.pages,
                    b.pages as f64 * PAGE as f64 / 1048576.0,
                    b.ranges
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_and_ranges() {
        let pool = PoolBounds {
            base: 0x10000,
            total: 0x4000,
            count: 4,
            chunk_size: 0x1000,
        };
        let pages: BTreeSet<u64> = [0x10000, 0x11000, 0x13000, 0x20000, 0x21000]
            .into_iter()
            .collect();
        let written: BTreeSet<u64> = [0x11000, 0x21000].into_iter().collect();
        let c = Census::build(&pages, Some(pool), &written);
        assert_eq!(c.buckets[0][0].pages, 1); // pool changed: 0x11000
        assert_eq!(c.buckets[0][1].pages, 2); // pool unchanged: 0x10000, 0x13000
        assert_eq!(c.buckets[0][1].ranges, 2);
        assert_eq!(c.buckets[1][0].pages, 1);
        assert_eq!(c.buckets[1][1].pages, 1);
    }
}
