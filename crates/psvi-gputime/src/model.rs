//! Aggregation and report lines, independent of Vulkan.
//!
//! A port of the unmerged KytyPS5 GPU-timing work (`workers/GPUTIME/GPUTIME.patch`,
//! `gpuTiming.cpp`): `Resolve` (end-to-end attribution of the time between consecutive stamps
//! of a buffer to the region open there), `Union` (busy time as the union of buffer intervals,
//! idle gaps), `Report` (`[gpu-time]`, `[gpu-time-cat]`, `[gpu-time-hist]`, `[gpu-time-top]`,
//! `[gpu-time-total]`, `[gpu-time-total-top]`), with the same line formats so the patch's
//! `gtsum.py` reads PSVI logs.

use std::collections::HashMap;
use std::fmt::Write;

use serde::{Deserialize, Serialize};

/// Region categories, in the reference's order and names (`CategoryNames`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Category {
    /// Work outside a named region: barriers, binds, cache flushes, small copies.
    EmuOther,
    /// A guest draw, keyed by program hash.
    GuestDraw,
    /// A guest dispatch, keyed by program hash.
    GuestDispatch,
    Readback,
    Upload,
    Detile,
    ImageCopy,
    Clear,
    RayTracing,
    IndirectPrepass,
    FaultTracking,
    Upscaler,
}

pub const CATEGORY_COUNT: usize = 12;

impl Category {
    pub const ALL: [Category; CATEGORY_COUNT] = [
        Self::EmuOther,
        Self::GuestDraw,
        Self::GuestDispatch,
        Self::Readback,
        Self::Upload,
        Self::Detile,
        Self::ImageCopy,
        Self::Clear,
        Self::RayTracing,
        Self::IndirectPrepass,
        Self::FaultTracking,
        Self::Upscaler,
    ];

    /// The report key (gpuTiming.cpp `CategoryNames`).
    pub fn name(self) -> &'static str {
        [
            "emu_other",
            "guest_draw",
            "guest_disp",
            "readback",
            "upload",
            "detile",
            "img_copy",
            "clear",
            "raytrace",
            "ind_prepass",
            "fault_track",
            "upscaler",
        ][self as usize]
    }

    pub fn is_guest(self) -> bool {
        matches!(self, Self::GuestDraw | Self::GuestDispatch)
    }

    /// Histogram group: guest_draw, guest_disp, emu_named, emu_other.
    fn group(self) -> usize {
        match self {
            Self::GuestDraw => 0,
            Self::GuestDispatch => 1,
            Self::EmuOther => 3,
            _ => 2,
        }
    }
}

/// Command buffer kinds (gpuTiming.h `BufferKind`); `CopyQueue` buffers run on the copy queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BufferKind {
    Main,
    Detached,
    CopyQueue,
}

impl BufferKind {
    pub const ALL: [BufferKind; 3] = [Self::Main, Self::Detached, Self::CopyQueue];

    pub fn name(self) -> &'static str {
        ["main", "detached", "copyq"][self as usize]
    }

    fn queue(self) -> usize {
        usize::from(self == Self::CopyQueue)
    }
}

/// The region a stamp opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Op {
    pub category: Category,
    pub hash: u64,
}

/// One finished command buffer: `ticks[i]` is stamp `i` (unwrapped), `ops[i]` the region it
/// opens. The last op is the closing stamp's (never attributed).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedBuffer {
    pub kind: BufferKind,
    /// Recorded with per-op marks on.
    pub marks: bool,
    pub ops: Vec<Op>,
    pub ticks: Vec<u64>,
    /// Marks dropped because the buffer's pool was full.
    pub dropped: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Program {
    pub ticks: u64,
    pub count: u64,
    pub draw: bool,
}

/// What one report window collected.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Window {
    pub intervals: [Vec<(u64, u64)>; 2],
    pub category_ticks: [u64; CATEGORY_COUNT],
    pub category_ops: [u64; CATEGORY_COUNT],
    pub kind_ticks: [u64; 3],
    pub kind_buffers: [u64; 3],
    pub programs: HashMap<u64, Program>,
    pub bare_buffers: u64,
    pub bare_ticks: u64,
    pub stamps: u64,
    pub dropped: u64,
    pub ops_on: u64,
    pub ops_off: u64,
    pub hist_ticks: [[u64; 5]; 4],
    pub hist_count: [[u64; 5]; 4],
}

impl Window {
    /// `Resolve` (gpuTiming.cpp) for one buffer. `hist_edges`: ticks of 5 us, 20 us, 100 us,
    /// 1 ms.
    pub fn add(&mut self, b: &ResolvedBuffer, hist_edges: &[u64; 4]) {
        let used = b.ticks.len().min(b.ops.len());
        if used < 2 {
            return;
        }
        let start = b.ticks[0];
        let end = b.ticks[used - 1].max(start);
        let kind = b.kind as usize;
        self.intervals[b.kind.queue()].push((start, end));
        self.kind_ticks[kind] += end - start;
        self.kind_buffers[kind] += 1;
        self.stamps += used as u64;
        self.dropped += u64::from(b.dropped);
        if b.marks {
            self.ops_on += 1;
        } else {
            self.ops_off += 1;
        }
        if b.kind == BufferKind::Main && used == 2 && b.marks {
            self.bare_buffers += 1;
            self.bare_ticks += end - start;
        }
        for i in 0..used - 1 {
            let delta = b.ticks[i + 1].saturating_sub(b.ticks[i]);
            let op = b.ops[i];
            let c = op.category as usize;
            self.category_ticks[c] += delta;
            if i != 0 {
                self.category_ops[c] += 1;
                let g = op.category.group();
                let bucket = hist_edges.iter().take_while(|&&e| delta >= e).count();
                self.hist_ticks[g][bucket] += delta;
                self.hist_count[g][bucket] += 1;
            }
            if op.category.is_guest() {
                let p = self.programs.entry(op.hash).or_default();
                p.ticks += delta;
                p.count += 1;
                p.draw = op.category == Category::GuestDraw;
            }
        }
    }
}

/// `Busy` / `Union` (gpuTiming.cpp).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Busy {
    pub busy: u64,
    pub gaps: u64,
    pub gap_count: u64,
    pub gap_big: u64,
    pub gap_max: u64,
}

pub fn union(mut intervals: Vec<(u64, u64)>, half_ms_ticks: u64) -> Busy {
    let mut busy = Busy::default();
    if intervals.is_empty() {
        return busy;
    }
    intervals.sort_unstable();
    let (mut begin, mut end) = intervals[0];
    for &(s, e) in &intervals[1..] {
        if s > end {
            busy.busy += end - begin;
            let gap = s - end;
            busy.gaps += gap;
            busy.gap_max = busy.gap_max.max(gap);
            if gap >= half_ms_ticks {
                busy.gap_count += 1;
                busy.gap_big += gap;
            }
            begin = s;
            end = e;
        } else {
            end = end.max(e);
        }
    }
    busy.busy += end - begin;
    busy
}

/// Report state: the current window, run totals, names.
#[derive(Clone, Debug)]
pub struct Reporter {
    /// Nanoseconds per tick (`timestampPeriod`).
    pub period_ns: f64,
    /// Totals cover windows from this many seconds on (`KYTY_GPU_TIMING_TOTAL_FROM`, default 70).
    pub total_from: f64,
    /// Entries in the `[gpu-time-top]` list (reference: 10) and the total list (20).
    pub top: usize,
    pub total_top: usize,
    /// Program names (hash -> name). Names are title-identifying: load them only at run time.
    pub names: HashMap<u64, String>,
    hist_edges: [u64; 4],
    window: Window,
    total_programs: HashMap<u64, Program>,
    total_categories: [u64; CATEGORY_COUNT],
    total_frames: u64,
    /// Buffers without a pool, marks on unknown buffers (reported and reset per window).
    pub unmeasured: u64,
    pub unknown_marks: u64,
}

impl Reporter {
    pub fn new(period_ns: f64) -> Self {
        let period_ns = if period_ns > 0.0 { period_ns } else { 1.0 };
        let us = 1000.0 / period_ns;
        Self {
            period_ns,
            total_from: 70.0,
            top: 10,
            total_top: 20,
            names: HashMap::new(),
            hist_edges: [
                (5.0 * us) as u64,
                (20.0 * us) as u64,
                (100.0 * us) as u64,
                (1000.0 * us) as u64,
            ],
            window: Window::default(),
            total_programs: HashMap::new(),
            total_categories: [0; CATEGORY_COUNT],
            total_frames: 0,
            unmeasured: 0,
            unknown_marks: 0,
        }
    }

    pub fn add(&mut self, b: &ResolvedBuffer) {
        let edges = self.hist_edges;
        self.window.add(b, &edges);
    }

    pub fn window(&self) -> &Window {
        &self.window
    }

    fn name(&self, hash: u64) -> &str {
        self.names.get(&hash).map_or("?", String::as_str)
    }

    /// The report of the window that ends now (`seconds` long, `frames` flips, at `t` seconds
    /// since start), then a new window. Lines end with a newline.
    pub fn report(&mut self, seconds: f64, frames: u64, t: f64) -> String {
        let w = std::mem::take(&mut self.window);
        let f = frames.max(1) as f64;
        let period = self.period_ns;
        let ms = |ticks: u64| ticks as f64 * period / 1e6 / f;
        let half_ms = (500_000.0 / period) as u64;
        let gfx = union(w.intervals[0].clone(), half_ms);
        let cq = union(w.intervals[1].clone(), half_ms);
        let mut all_iv = w.intervals[0].clone();
        all_iv.extend_from_slice(&w.intervals[1]);
        let all = union(all_iv, half_ms);
        let ops = if w.ops_off == 0 {
            "on"
        } else if w.ops_on == 0 {
            "off"
        } else {
            "mixed"
        };
        let frame_ms = if frames != 0 {
            seconds * 1000.0 / frames as f64
        } else {
            0.0
        };
        let mut out = String::new();
        let _ = write!(
            out,
            "[gpu-time] t={t:.0} secs={seconds:.1} frames={frames} frame_ms={frame_ms:.2} ops={ops} | gfx busy={:.2} ms/f \
             idle_in_span={:.2} gaps>=0.5ms={:.2}/f ({:.2} ms/f) max_gap={:.2}ms | copyq busy={:.2} \
             | all busy={:.2} | spans",
            ms(gfx.busy),
            ms(gfx.gaps),
            gfx.gap_count as f64 / f,
            ms(gfx.gap_big),
            gfx.gap_max as f64 * period / 1e6,
            ms(cq.busy),
            ms(all.busy)
        );
        for k in BufferKind::ALL {
            let _ = write!(
                out,
                " {}={:.2}ms/{:.1}buf",
                k.name(),
                ms(w.kind_ticks[k as usize]),
                w.kind_buffers[k as usize] as f64 / f
            );
        }
        let _ = writeln!(
            out,
            " | bare_main={:.2}ms/{:.1}buf stamps={:.0}/f dropped={} unmeasured={} unknown_marks={}",
            ms(w.bare_ticks),
            w.bare_buffers as f64 / f,
            w.stamps as f64 / f,
            w.dropped,
            std::mem::take(&mut self.unmeasured),
            std::mem::take(&mut self.unknown_marks)
        );
        let _ = write!(out, "[gpu-time-cat] t={t:.0} (ms/f, regions/f)");
        for c in Category::ALL {
            let _ = write!(
                out,
                " {}={:.2}/{:.0}",
                c.name(),
                ms(w.category_ticks[c as usize]),
                w.category_ops[c as usize] as f64 / f
            );
        }
        out.push('\n');
        let _ = write!(out, "[gpu-time-hist] t={t:.0} (ms/f, regions/f)");
        const GROUPS: [&str; 4] = ["guest_draw", "guest_disp", "emu_named", "emu_other"];
        const BUCKETS: [&str; 5] = ["<5us", "5-20us", "20-100us", "0.1-1ms", ">1ms"];
        for (g, gname) in GROUPS.iter().enumerate() {
            let _ = write!(out, " | {gname}");
            for (b, bname) in BUCKETS.iter().enumerate() {
                let _ = write!(
                    out,
                    " {bname}={:.2}/{:.0}",
                    ms(w.hist_ticks[g][b]),
                    w.hist_count[g][b] as f64 / f
                );
            }
        }
        out.push('\n');
        let guest = w.category_ticks[Category::GuestDraw as usize]
            + w.category_ticks[Category::GuestDispatch as usize];
        for (i, (hash, p)) in top_programs(&w.programs, self.top).into_iter().enumerate() {
            let _ = writeln!(
                out,
                "[gpu-time-top] t={t:.0} #{} {hash:016x} {} {:.2} ms/f ({:.1}% of guest) n={:.1}/f avg={:.1}us {}",
                i + 1,
                if p.draw { "draw" } else { "disp" },
                ms(p.ticks),
                if guest != 0 {
                    100.0 * p.ticks as f64 / guest as f64
                } else {
                    0.0
                },
                p.count as f64 / f,
                if p.count != 0 {
                    p.ticks as f64 * period / 1e3 / p.count as f64
                } else {
                    0.0
                },
                self.name(hash)
            );
        }
        if t >= self.total_from && w.ops_off == 0 && w.ops_on != 0 && frames != 0 {
            self.total_frames += frames;
            for (h, p) in &w.programs {
                let q = self.total_programs.entry(*h).or_default();
                q.ticks += p.ticks;
                q.count += p.count;
                q.draw = p.draw;
            }
            for c in 0..CATEGORY_COUNT {
                self.total_categories[c] += w.category_ticks[c];
            }
            let tf = self.total_frames as f64;
            let tms = |ticks: u64| ticks as f64 * period / 1e6 / tf;
            let _ = write!(
                out,
                "[gpu-time-total] t={t:.0} frames={} (ms/f since t={:.0}, ops on)",
                self.total_frames, self.total_from
            );
            for c in Category::ALL {
                let _ = write!(
                    out,
                    " {}={:.2}",
                    c.name(),
                    tms(self.total_categories[c as usize])
                );
            }
            out.push('\n');
            for (i, (hash, p)) in top_programs(&self.total_programs, self.total_top)
                .into_iter()
                .enumerate()
            {
                let _ = writeln!(
                    out,
                    "[gpu-time-total-top] t={t:.0} #{} {hash:016x} {} {:.2} ms/f n={:.1}/f avg={:.1}us {}",
                    i + 1,
                    if p.draw { "draw" } else { "disp" },
                    tms(p.ticks),
                    p.count as f64 / tf,
                    if p.count != 0 {
                        p.ticks as f64 * period / 1e3 / p.count as f64
                    } else {
                        0.0
                    },
                    self.name(hash)
                );
            }
        }
        out
    }
}

/// The `n` programs with the most ticks (ties by hash, for stable output).
pub fn top_programs(programs: &HashMap<u64, Program>, n: usize) -> Vec<(u64, Program)> {
    let mut v: Vec<(u64, Program)> = programs.iter().map(|(h, p)| (*h, *p)).collect();
    v.sort_unstable_by(|a, b| b.1.ticks.cmp(&a.1.ticks).then(a.0.cmp(&b.0)));
    v.truncate(n);
    v
}

/// Unwraps timestamps with fewer than 64 valid bits into a monotonic 64-bit count
/// (gpuTiming.cpp `Unwrapper`). One per timer, fed in completion order.
#[derive(Clone, Copy, Debug)]
pub struct Unwrapper {
    mask: u64,
    have: bool,
    last_raw: u64,
    last_abs: u64,
}

impl Unwrapper {
    pub fn new(valid_bits: u32) -> Self {
        let mask = if valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << valid_bits) - 1
        };
        Self {
            mask,
            have: false,
            last_raw: 0,
            last_abs: 0,
        }
    }

    pub fn unwrap(&mut self, raw: u64) -> u64 {
        let raw = raw & self.mask;
        if self.mask == u64::MAX {
            return raw;
        }
        if !self.have {
            self.have = true;
            self.last_raw = raw;
            self.last_abs = raw;
            return raw;
        }
        let forward = raw.wrapping_sub(self.last_raw) & self.mask;
        if forward <= self.mask / 2 {
            self.last_abs += forward;
            self.last_raw = raw;
            return self.last_abs;
        }
        self.last_abs - (self.last_raw.wrapping_sub(raw) & self.mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(category: Category, hash: u64) -> Op {
        Op { category, hash }
    }

    #[test]
    fn attribution_adds_up() {
        let b = ResolvedBuffer {
            kind: BufferKind::Main,
            marks: true,
            ops: vec![
                op(Category::EmuOther, 0),
                op(Category::GuestDispatch, 0xabc),
                op(Category::EmuOther, 0),
                op(Category::GuestDraw, 0xdef),
                op(Category::EmuOther, 0),
            ],
            ticks: vec![1000, 1100, 6100, 6200, 9200],
            dropped: 0,
        };
        let mut w = Window::default();
        w.add(&b, &[5000, 20000, 100000, 1000000]);
        assert_eq!(w.category_ticks.iter().sum::<u64>(), 8200);
        assert_eq!(w.kind_ticks[0], 8200);
        assert_eq!(w.category_ticks[Category::GuestDispatch as usize], 5000);
        assert_eq!(w.category_ticks[Category::GuestDraw as usize], 3000);
        assert_eq!(w.category_ticks[Category::EmuOther as usize], 200);
        assert_eq!(w.category_ops[Category::EmuOther as usize], 1);
        assert_eq!(
            w.programs[&0xabc],
            Program {
                ticks: 5000,
                count: 1,
                draw: false
            }
        );
        assert_eq!(w.hist_count[1][1], 1);
    }

    #[test]
    fn union_and_gaps() {
        let b = union(vec![(0, 10), (5, 20), (1_000_030, 1_000_040)], 500_000);
        assert_eq!(b.busy, 30);
        assert_eq!(b.gaps, 1_000_010);
        assert_eq!(b.gap_count, 1);
    }

    #[test]
    fn unwrap_wraps() {
        let mut u = Unwrapper::new(8);
        assert_eq!(u.unwrap(250), 250);
        assert_eq!(u.unwrap(4), 260);
        assert_eq!(u.unwrap(2), 258);
    }

    #[test]
    fn report_lines() {
        let mut r = Reporter::new(1.0);
        r.total_from = 0.0;
        r.add(&ResolvedBuffer {
            kind: BufferKind::Main,
            marks: true,
            ops: vec![
                op(Category::EmuOther, 0),
                op(Category::GuestDraw, 7),
                op(Category::EmuOther, 0),
            ],
            ticks: vec![0, 1_000_000, 3_000_000],
            dropped: 0,
        });
        let s = r.report(1.0, 2, 5.0);
        let lines: Vec<&str> = s.lines().collect();
        assert!(lines[0].starts_with(
            "[gpu-time] t=5 secs=1.0 frames=2 frame_ms=500.00 ops=on | gfx busy=1.50 ms/f"
        ));
        assert!(lines[1].starts_with(
            "[gpu-time-cat] t=5 (ms/f, regions/f) emu_other=0.50/0 guest_draw=1.00/0"
        ));
        assert!(lines[2].starts_with("[gpu-time-hist] t=5"));
        assert_eq!(
            lines[3],
            "[gpu-time-top] t=5 #1 0000000000000007 draw 1.00 ms/f (100.0% of guest) n=0.5/f avg=2000.0us ?"
        );
        assert!(lines[4].starts_with(
            "[gpu-time-total] t=5 frames=2 (ms/f since t=0, ops on) emu_other=0.50 guest_draw=1.00"
        ));
        assert!(lines[5].starts_with("[gpu-time-total-top] t=5 #1 0000000000000007 draw"));
    }
}
