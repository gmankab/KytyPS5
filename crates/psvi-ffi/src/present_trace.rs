//! `PSVI_PRESENT_TRACE=1` (off by default): one log line per title flip on the live path, to
//! tell window-level flicker from content that really alternates.
//!
//! Per flip the live renderer logs the flip number, display-buffer index and guest address, the
//! renderer's target, a hash and a mean brightness of the pixels handed to the window, the
//! smallest period the recent hashes repeat with, and a probe of the renderer's persistent
//! arena: how many guest extents it holds whose bytes in guest memory changed since the last
//! flip. The arena only re-reads guest bytes the host reports as CPU-written; without a write
//! source (Windows has none: the coherence thread is Linux-only) a changed extent means the GPU
//! copy is stale. The window presenter adds one line per present (psvi-window, same switch):
//! swapchain image index, acquire and present results.
//!
//! `PSVI_PRESENT_TRACE_STALE_MIB` bounds the bytes the probe reads per flip (default 64, 0 = no
//! probe); the smallest extents are checked first (per-frame constants live there).

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

/// Whether `PSVI_PRESENT_TRACE=1`.
pub fn enabled() -> bool {
    std::env::var("PSVI_PRESENT_TRACE").as_deref() == Ok("1")
}

/// Hash of the presented pixels.
pub fn pixels_hash(rgba: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(rgba)
}

/// Mean of (R + G + B) / 3 over every 8th pixel of every 8th row (0..255).
pub fn luma(rgba: &[u8], width: u32, height: u32) -> f32 {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return 0.0;
    }
    let (mut sum, mut n) = (0u64, 0u64);
    for y in (0..h).step_by(8) {
        let row = &rgba[y * w * 4..(y + 1) * w * 4];
        for p in row.chunks_exact(4).step_by(8) {
            sum += u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]);
            n += 3;
        }
    }
    sum as f32 / n.max(1) as f32
}

/// The smallest period `p` (1..=6) the newest hashes repeat with: the last `3 * p` entries all
/// satisfy `h[i] == h[i - p]`. 1 = the picture does not change; `None` = no short cycle.
pub fn period(hist: &VecDeque<u64>) -> Option<usize> {
    let n = hist.len();
    (1..=6usize).find(|&p| n >= 3 * p && (n - 2 * p..n).all(|i| hist[i] == hist[i - p]))
}

/// What one arena probe found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StaleReport {
    /// Extents hashed now / their bytes.
    pub checked: usize,
    pub checked_bytes: u64,
    /// Checked extents seen at the previous probe whose guest bytes changed since.
    pub changed: usize,
    pub changed_bytes: u64,
    /// Extents seen for the first time (nothing to compare yet).
    pub new: usize,
    /// Extents left out (over the byte budget) / not readable.
    pub skipped: usize,
    pub unreadable: usize,
    /// A few changed extents (guest address, bytes).
    pub examples: Vec<(u64, u64)>,
}

impl std::fmt::Display for StaleReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "arena_probe checked={} ({} KiB) guest_changed={} ({} KiB) new={} skipped={} unreadable={}",
            self.checked,
            self.checked_bytes >> 10,
            self.changed,
            self.changed_bytes >> 10,
            self.new,
            self.skipped,
            self.unreadable
        )?;
        if !self.examples.is_empty() {
            let ex: Vec<String> = self.examples.iter().map(|(a, n)| format!("{a:#x}+{n:#x}")).collect();
            write!(f, " changed_at=[{}]", ex.join(" "))?;
        }
        Ok(())
    }
}

/// Hashes the guest bytes under the arena's live extents and compares with the previous probe.
pub struct StaleProbe {
    budget: u64,
    seen: HashMap<(u64, u64), u64>,
    buf: Vec<u8>,
}

impl StaleProbe {
    pub fn new(budget: u64) -> Self {
        Self {
            budget,
            seen: HashMap::new(),
            buf: Vec::new(),
        }
    }

    /// `extents`: (canonical guest address, bytes, arena offset) as `Arena::guest_copies` lists
    /// them; `read` fills a buffer from guest memory (false: unreadable).
    pub fn check(
        &mut self,
        extents: &[(u64, u64, u64)],
        mut read: impl FnMut(u64, &mut [u8]) -> bool,
    ) -> StaleReport {
        let mut r = StaleReport::default();
        if self.budget == 0 {
            return r;
        }
        let mut order: Vec<(u64, u64)> = extents.iter().map(|&(a, n, _)| (a, n)).collect();
        order.sort_by_key(|&(a, n)| (n, a));
        order.dedup();
        let mut left = self.budget;
        let mut now: HashMap<(u64, u64), u64> = HashMap::with_capacity(order.len());
        const CHUNK: u64 = 1 << 20;
        for (a, n) in order {
            if n == 0 {
                continue;
            }
            if n > left {
                r.skipped += 1;
                // Keep its old hash: a later probe with budget may still compare it.
                if let Some(&h) = self.seen.get(&(a, n)) {
                    now.insert((a, n), h);
                }
                continue;
            }
            left -= n;
            let mut h = xxhash_rust::xxh3::Xxh3::new();
            let mut ok = true;
            let mut off = 0;
            while off < n {
                let len = (n - off).min(CHUNK) as usize;
                self.buf.resize(len, 0);
                if !read(a + off, &mut self.buf[..len]) {
                    ok = false;
                    break;
                }
                h.update(&self.buf[..len]);
                off += len as u64;
            }
            if !ok {
                r.unreadable += 1;
                continue;
            }
            let h = h.digest();
            r.checked += 1;
            r.checked_bytes += n;
            match self.seen.get(&(a, n)) {
                Some(&old) if old != h => {
                    r.changed += 1;
                    r.changed_bytes += n;
                    if r.examples.len() < 4 {
                        r.examples.push((a, n));
                    }
                }
                Some(_) => {}
                None => r.new += 1,
            }
            now.insert((a, n), h);
        }
        self.seen = now;
        r
    }
}

/// The live renderer's trace state.
pub struct PresentTrace {
    pub probe: StaleProbe,
    pub hashes: VecDeque<u64>,
    pub last: Option<Instant>,
}

impl PresentTrace {
    /// `Some` when `PSVI_PRESENT_TRACE=1`.
    pub fn from_env() -> Option<Self> {
        if !enabled() {
            return None;
        }
        let mib = std::env::var("PSVI_PRESENT_TRACE_STALE_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(64);
        Some(Self {
            probe: StaleProbe::new(mib << 20),
            hashes: VecDeque::new(),
            last: None,
        })
    }

    /// Records a presented hash; returns (milliseconds since the previous flip, period).
    pub fn note(&mut self, hash: u64) -> (f64, Option<usize>) {
        let now = Instant::now();
        let dt = self.last.map_or(0.0, |t| now.duration_since(t).as_secs_f64() * 1000.0);
        self.last = Some(now);
        self.hashes.push_back(hash);
        if self.hashes.len() > 24 {
            self.hashes.pop_front();
        }
        (dt, period(&self.hashes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hist(v: &[u64]) -> VecDeque<u64> {
        v.iter().copied().collect()
    }

    #[test]
    fn periods() {
        assert_eq!(period(&hist(&[7, 7, 7])), Some(1));
        assert_eq!(period(&hist(&[7, 7])), None, "too short to call static");
        // none / dim / bright, the stars screen's suspected 3-cycle.
        assert_eq!(period(&hist(&[1, 2, 3, 1, 2, 3, 1, 2, 3])), Some(3));
        assert_eq!(period(&hist(&[9, 1, 2, 3, 1, 2, 3, 1, 2, 3])), Some(3));
        assert_eq!(period(&hist(&[1, 2, 1, 2, 1, 2])), Some(2));
        assert_eq!(period(&hist(&[1, 2, 3, 4, 5, 6, 7])), None);
        // Static after a change: period 1 once three equal entries are newest.
        assert_eq!(period(&hist(&[1, 2, 3, 4, 4, 4])), Some(1));
    }

    #[test]
    fn luma_and_hash() {
        let (w, h) = (16u32, 16u32);
        let black = vec![0u8; (w * h * 4) as usize];
        let mut grey = black.clone();
        for p in grey.chunks_exact_mut(4) {
            p.copy_from_slice(&[30, 60, 90, 255]);
        }
        assert_eq!(luma(&black, w, h), 0.0);
        assert!((luma(&grey, w, h) - 60.0).abs() < 1e-3);
        assert_ne!(pixels_hash(&black), pixels_hash(&grey));
        assert_eq!(luma(&grey[..8], w, h), 0.0, "short buffer");
    }

    #[test]
    fn probe_finds_guest_changes() {
        let mut mem = vec![0u8; 1 << 16];
        let ext = [(0x1000u64, 0x100u64, 0u64), (0x4000, 0x2000, 0x100)];
        let mut p = StaleProbe::new(1 << 20);
        let rd = |m: &Vec<u8>| {
            let m = m.clone();
            move |a: u64, out: &mut [u8]| {
                let a = a as usize;
                match m.get(a..a + out.len()) {
                    Some(s) => {
                        out.copy_from_slice(s);
                        true
                    }
                    None => false,
                }
            }
        };
        let r = p.check(&ext, rd(&mem));
        assert_eq!((r.checked, r.new, r.changed), (2, 2, 0));
        let r = p.check(&ext, rd(&mem));
        assert_eq!((r.checked, r.new, r.changed), (2, 0, 0));
        mem[0x1010] = 5; // the CPU rewrites the small extent (a per-frame constant)
        let r = p.check(&ext, rd(&mem));
        assert_eq!((r.changed, r.changed_bytes), (1, 0x100));
        assert_eq!(r.examples, vec![(0x1000, 0x100)]);
        assert!(r.to_string().contains("guest_changed=1"));
        // Budget: only the small extent fits; the large one keeps its hash.
        let mut q = StaleProbe::new(0x200);
        let r = q.check(&ext, rd(&mem));
        assert_eq!((r.checked, r.skipped), (1, 1));
        // Unreadable extent.
        let r = p.check(&[(0xffff_0000, 0x10, 0)], rd(&mem));
        assert_eq!(r.unreadable, 1);
        // Off.
        assert_eq!(StaleProbe::new(0).check(&ext, rd(&mem)), StaleReport::default());
    }
}
