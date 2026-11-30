//! Diagnostic `PSVI_RENDER_TEX_SOURCES=1`: per frame, the sampled textures whose contents
//! neither a seed (live has none) nor PSVI's rendering supply. The renderer binds a sampled
//! surface with no render target, seed or shared heap image from guest memory
//! (`psvi_backend::render::GuestSample`). Classes:
//! - `psvi`: a frame-table image an op of this frame binds as a storage image (PSVI wrote it:
//!   a PSVI source after all);
//! - `gpu`: its bytes are in resolve's GPU-written set (a GPU op or a command-processor write
//!   wrote them; PSVI's results are in its own images or arena, not in guest memory);
//! - `pre`: a layout only GPU writes produce (`GuestSample::gpu_layout`: 64 KiB render-target /
//!   depth swizzle) that the set does not know: written before PSVI saw the stream;
//! - `cpu`: a CPU-written texture; guest memory holds it.
//!
//! `gpu` and `pre` have neither source as far as PSVI knows; for each, whether its guest bytes
//! are all zero (nothing there) is counted too, and for `gpu` the last op whose resolved
//! accesses wrote it (`writer`). Counts are distinct surfaces (address, width, height) per
//! frame; heap elements are counted once when admitted (the heap keeps them across frames).

use psvi_backend::render::GuestSample;
use std::collections::{BTreeMap, HashSet};

/// Classes of a guest-sourced sampled surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Gpu,
    Pre,
    Cpu,
    Psvi,
}

const N: usize = 4;

impl Class {
    pub fn of(g: &GuestSample, gpu_written: bool) -> Self {
        if g.psvi_written {
            Self::Psvi
        } else if gpu_written {
            Self::Gpu
        } else if g.gpu_layout() {
            Self::Pre
        } else {
            Self::Cpu
        }
    }
    fn index(self) -> usize {
        self as usize
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::Pre => "pre",
            Self::Cpu => "cpu",
            Self::Psvi => "psvi",
        }
    }
    /// Neither a seed nor PSVI supplies it.
    pub fn neither(self) -> bool {
        matches!(self, Self::Gpu | Self::Pre)
    }
}

/// What a host knows of one sampled surface besides its class.
#[derive(Clone, Debug, Default)]
pub struct Facts {
    /// Guest bytes (the first MiB) all zero (`None`: not read).
    pub zero: Option<bool>,
    /// The last op writing it: (kind, frame, rendered, tag).
    pub writer: Option<(&'static str, u32, bool, u64)>,
}

/// One example surface.
#[derive(Clone, Debug)]
pub struct Example {
    pub what: &'static str,
    pub frame: u32,
    pub class: Class,
    pub g: GuestSample,
    pub facts: Facts,
}

/// Per-frame counts of [`Class`] (distinct surfaces).
#[derive(Default)]
pub struct TexSources {
    frame: Option<u32>,
    cur: [HashSet<(u64, u32, u32)>; N],
    cur_zero: [u64; N],
    /// Frames rolled over.
    pub frames: u64,
    /// Sum, max and last value of the per-frame counts, by class.
    pub sum: [u64; N],
    pub max: [u64; N],
    pub last: [u64; N],
    /// Frames with at least one `gpu` or `pre` surface.
    pub frames_with_neither: u64,
    /// Of the per-frame counts: surfaces whose guest bytes were all zero, summed over frames.
    pub zero: [u64; N],
    /// `gpu` surfaces by writer ("<kind> <this|earlier> frame <rendered|refused>" or "none
    /// seen"), summed over frames.
    pub writers: BTreeMap<String, u64>,
    /// Heap elements admitted from guest memory, by class (cumulative), and of them all-zero.
    pub heap: [u64; N],
    pub heap_zero: [u64; N],
    /// Example surfaces (capped).
    pub examples: Vec<Example>,
    /// Heap elements of the `gpu` and `pre` classes (capped at [`KEPT`]): the host checks at
    /// each report whether a render target holds them by now.
    pub heap_neither: Vec<GuestSample>,
    /// Of the counted surfaces, those with a render target of the same extent at the binding
    /// (not taken), by class.
    pub target_same_extent: [u64; N],
}

/// Most heap elements kept for the later target check.
pub const KEPT: usize = 8192;
/// Most example lines kept between two reports.
const EXAMPLES: usize = 24;

impl TexSources {
    /// Whether `(frame, g)` is a surface not counted yet in this frame (the host then gathers
    /// its [`Facts`] and calls [`Self::note`]).
    pub fn is_new(&self, frame: u32, g: &GuestSample, c: Class) -> bool {
        self.frame != Some(frame) || !self.cur[c.index()].contains(&(g.address, g.width, g.height))
    }

    /// One sampled binding of `frame`. Returns the finished frame's line when `frame` starts a
    /// new one.
    pub fn note(&mut self, frame: u32, g: &GuestSample, c: Class, facts: Facts) -> Option<String> {
        let done = self.start(frame);
        if self.cur[c.index()].insert((g.address, g.width, g.height)) {
            if g.target_same_extent {
                self.target_same_extent[c.index()] += 1;
            }
            if facts.zero == Some(true) {
                self.cur_zero[c.index()] += 1;
            }
            if c == Class::Gpu {
                let k = match facts.writer {
                    Some((kind, f, rendered, _)) => format!(
                        "{kind} {} {}",
                        if f == frame { "this-frame" } else { "earlier-frame" },
                        if rendered { "rendered" } else { "refused" }
                    ),
                    None => "none-seen".to_string(),
                };
                *self.writers.entry(k).or_default() += 1;
            }
            self.example("bound", frame, c, g, facts);
        }
        done
    }

    /// One heap element admitted from guest memory.
    pub fn note_heap(&mut self, g: &GuestSample, c: Class, facts: Facts) {
        self.heap[c.index()] += 1;
        if facts.zero == Some(true) {
            self.heap_zero[c.index()] += 1;
        }
        if g.target_same_extent {
            self.target_same_extent[c.index()] += 1;
        }
        if c.neither() && self.heap_neither.len() < KEPT {
            self.heap_neither.push(*g);
        }
        let f = self.frame.unwrap_or(0);
        self.example("heap", f, c, g, facts);
    }

    fn example(&mut self, what: &'static str, frame: u32, class: Class, g: &GuestSample, facts: Facts) {
        if class.neither() && self.examples.len() < EXAMPLES {
            self.examples.push(Example { what, frame, class, g: *g, facts });
        }
    }

    /// An example's line; `target`: the render target at its address now (width, height,
    /// format).
    pub fn example_line(e: &Example, target: Option<(u32, u32, String)>) -> String {
        let g = &e.g;
        format!(
            "[texsrc] frame {} {} {} {:#x} {}x{} levels {} tile {:#x} format {} bytes {} path {} zero {:?} writer {:?} target_same_extent_at_bind {} target_now {}",
            e.frame,
            e.what,
            e.class.name(),
            g.address,
            g.width,
            g.height,
            g.levels,
            g.tile,
            g.format,
            g.bytes,
            if g.cached { "cache" } else { "frame-table" },
            e.facts.zero,
            e.facts.writer,
            g.target_same_extent,
            target.map_or("none".to_string(), |(w, h, f)| format!("{w}x{h} {f}"))
        )
    }

    /// Ends the current frame when `frame` differs; returns its line.
    pub fn start(&mut self, frame: u32) -> Option<String> {
        if self.frame == Some(frame) {
            return None;
        }
        let prev = self.frame.replace(frame)?;
        let n: [u64; N] = std::array::from_fn(|i| self.cur[i].len() as u64);
        let z = self.cur_zero;
        for (i, set) in self.cur.iter_mut().enumerate() {
            self.sum[i] += n[i];
            self.max[i] = self.max[i].max(n[i]);
            self.last[i] = n[i];
            self.zero[i] += z[i];
            set.clear();
        }
        self.cur_zero = [0; N];
        self.frames += 1;
        let neither = n[Class::Gpu.index()] + n[Class::Pre.index()];
        if neither > 0 {
            self.frames_with_neither += 1;
        }
        Some(format!(
            "[texsrc] frame {prev}: sampled from guest memory without a PSVI or seed source: {neither} (gpu-written {} of them all-zero {}, pre-start {} of them all-zero {}); psvi-written frame-table {}; cpu-written {}",
            n[Class::Gpu.index()],
            z[Class::Gpu.index()],
            n[Class::Pre.index()],
            z[Class::Pre.index()],
            n[Class::Psvi.index()],
            n[Class::Cpu.index()]
        ))
    }

    /// Report-line part: per-frame averages and maxima.
    pub fn summary(&self) -> String {
        let f = self.frames.max(1) as f64;
        let (g, p, c, s) = (
            Class::Gpu.index(),
            Class::Pre.index(),
            Class::Cpu.index(),
            Class::Psvi.index(),
        );
        let writers: Vec<String> = self.writers.iter().map(|(k, v)| format!("{k}={v}")).collect();
        format!(
            "texsrc/frame neither={:.2} (gpu={:.2} pre={:.2}) max={} frames_with_neither={} last(gpu={} pre={}) zero(gpu={} pre={}) psvi={:.2} cpu={:.2} gpu_writers[{}] heap(gpu={} pre={} cpu={}) heap_zero(gpu={} pre={}) target_same_extent(gpu={} pre={} cpu={}) frames={}",
            (self.sum[g] + self.sum[p]) as f64 / f,
            self.sum[g] as f64 / f,
            self.sum[p] as f64 / f,
            self.max[g].max(self.max[p]),
            self.frames_with_neither,
            self.last[g],
            self.last[p],
            self.zero[g],
            self.zero[p],
            self.sum[s] as f64 / f,
            self.sum[c] as f64 / f,
            writers.join(" "),
            self.heap[g],
            self.heap[p],
            self.heap[c],
            self.heap_zero[g],
            self.heap_zero[p],
            self.target_same_extent[g],
            self.target_same_extent[p],
            self.target_same_extent[c],
            self.frames
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(address: u64, tile: u8) -> GuestSample {
        GuestSample {
            address,
            bytes: 0x4_0000,
            width: 256,
            height: 256,
            tile,
            format: 10,
            levels: 1,
            target_same_extent: false,
            cached: true,
            psvi_written: false,
        }
    }

    /// Classes: PSVI-written beats GPU-written beats layout; the RT and depth swizzles are
    /// GPU-only layouts.
    #[test]
    fn classes() {
        let mut p = g(0x1000, 0x1b);
        p.psvi_written = true;
        assert_eq!(Class::of(&p, true), Class::Psvi);
        assert_eq!(Class::of(&g(0x1000, 0x09), true), Class::Gpu);
        assert_eq!(Class::of(&g(0x1000, 0x1b), true), Class::Gpu);
        assert_eq!(Class::of(&g(0x1000, 0x1b), false), Class::Pre);
        assert_eq!(Class::of(&g(0x1000, 0x18), false), Class::Pre);
        assert_eq!(Class::of(&g(0x1000, 0x09), false), Class::Cpu);
        assert_eq!(Class::of(&g(0x1000, 0x00), false), Class::Cpu);
        assert!(Class::Gpu.neither() && Class::Pre.neither());
        assert!(!Class::Cpu.neither() && !Class::Psvi.neither());
    }

    /// Distinct surfaces per frame; a frame's line comes when the next one starts; zero and
    /// writer facts are counted once per surface and frame.
    #[test]
    fn per_frame_distinct_counts() {
        let mut t = TexSources::default();
        let zero = Facts { zero: Some(true), writer: None };
        let written = Facts { zero: Some(false), writer: Some(("storage-image", 1, true, 7)) };
        let (a, b, c) = (g(0x1000, 0x1b), g(0x2000, 0x09), g(0x3000, 0x09));
        assert!(t.is_new(1, &a, Class::Pre));
        assert!(t.note(1, &a, Class::Pre, zero.clone()).is_none());
        assert!(!t.is_new(1, &a, Class::Pre));
        assert!(t.note(1, &a, Class::Pre, zero.clone()).is_none());
        assert!(t.note(1, &b, Class::Gpu, written).is_none());
        assert!(t.note(1, &c, Class::Cpu, Facts::default()).is_none());
        let line = t.note(2, &a, Class::Pre, zero).expect("frame 1 line");
        assert!(
            line.contains("frame 1:")
                && line.contains(": 2 (gpu-written 1 of them all-zero 0, pre-start 1 of them all-zero 1)")
                && line.ends_with("cpu-written 1"),
            "{line}"
        );
        assert_eq!((t.frames, t.last, t.zero), (1, [1, 1, 1, 0], [0, 1, 0, 0]));
        assert_eq!(t.writers.get("storage-image this-frame rendered"), Some(&1));
        t.start(3);
        assert_eq!((t.frames, t.last, t.sum, t.zero), (2, [0, 1, 0, 0], [1, 2, 1, 0], [0, 2, 0, 0]));
        assert_eq!(t.frames_with_neither, 2);
        // Frame 1: one pre-start and one GPU-written surface; frame 2: the pre-start one again.
        assert_eq!(t.examples.len(), 3, "cpu surfaces are not examples");
    }
}
