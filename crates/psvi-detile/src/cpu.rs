//! CPU detiler: table-driven address computation (the in-block offset is an XOR of one term
//! per coordinate, so each mip needs one table per axis), parallel over levels, slices and row
//! bands with scoped threads. Fast paths with the same output: a surface whose guest bytes are
//! already the packed linear layout is one copy, linear rows are row copies, and tiled rows
//! copy whole contiguous element runs ([`contiguous_run`]) instead of single elements.

use crate::layout::{LinearLayout, SurfaceLayout};
use crate::{Detiler, Error};

/// Reference CPU implementation of [`Detiler`].
#[derive(Clone, Copy, Debug)]
pub struct CpuDetiler {
    /// Worker threads (1 = run on the caller).
    pub threads: usize,
}

impl Default for CpuDetiler {
    fn default() -> Self {
        Self {
            threads: std::thread::available_parallelism().map_or(1, |n| n.get().min(8)),
        }
    }
}

/// Output bytes below which the detile runs on the caller.
const PARALLEL_MIN: u64 = 256 * 1024;
/// Output bytes per worker of a linear surface (row copies: memory bound, few threads).
const LINEAR_PER_THREAD: u64 = 4 << 20;

/// Per-level address tables.
struct Tables {
    /// In-block offset contribution of x (indexed by x + tail_x within the block).
    x: Vec<u32>,
    y: Vec<u32>,
    /// Block-column byte offset of x (x / block_width * block_size).
    xcol: Vec<u64>,
    /// Elements per contiguous run ([`contiguous_run`]).
    run: u32,
}

fn tables(layout: &SurfaceLayout, level: u32) -> Option<Tables> {
    let b = layout.block?;
    let m = layout.mips[level as usize];
    let (w, h, s) = layout.desc.mip_elements(level);
    let x: Vec<u32> = (0..w).map(|i| b.offset(i + m.tail_x, 0, 0)).collect();
    let y: Vec<u32> = (0..h).map(|j| b.offset(0, j + m.tail_y, 0)).collect();
    let xcol: Vec<u64> = (0..w)
        .map(|i| u64::from(i / b.width) * u64::from(b.size))
        .collect();
    let z: Vec<u32> = (0..s).map(|k| b.offset(0, 0, k)).collect();
    let run = contiguous_run(b.width, layout.desc.element_bytes, &x, &y, &xcol, &z);
    Some(Tables { x, y, xcol, run })
}

/// The largest power of two `run <= block_width` such that every group of `run` elements of a
/// row starting at a multiple of `run` is one contiguous byte run in the guest layout, for
/// every row and slice (1: none). The element address is `row_base(y) + xcol[x] + (x[x] ^ y[y]
/// ^ z[s])`; a group qualifies when its x terms step by `bpe` from a base aligned to
/// `run * bpe` and no y or z term has a bit below `run * bpe`: the XOR then leaves the low bits
/// (the step) alone, so `(x[x0 + k] ^ yz) = (x[x0] ^ yz) + k * bpe`.
fn contiguous_run(block_width: u32, bpe: u32, x: &[u32], y: &[u32], xcol: &[u64], z: &[u32]) -> u32 {
    let bpe64 = u64::from(bpe);
    let mut run = block_width.max(1);
    while run > 1 {
        let Some(mask) = run.checked_mul(bpe).map(|m| m - 1) else {
            run /= 2;
            continue;
        };
        let ok = y.iter().chain(z).all(|&t| t & mask == 0)
            && (0..x.len()).all(|i| {
                if i % run as usize == 0 {
                    x[i] & mask == 0
                } else {
                    xcol[i] + u64::from(x[i]) == xcol[i - 1] + u64::from(x[i - 1]) + bpe64
                }
            });
        if ok {
            return run;
        }
        run /= 2;
    }
    1
}

/// One unit of work: rows `y0..y1` of `slice` at `level`, writing into `dst` (exactly those rows).
struct Job<'a> {
    level: u32,
    slice: u32,
    y0: u32,
    y1: u32,
    dst: &'a mut [u8],
}

fn check_sizes(
    layout: &SurfaceLayout,
    tiled_len: usize,
    linear_len: usize,
) -> Result<LinearLayout, Error> {
    if !layout.addressable() {
        return Err(Error::Unsupported("MSAA surfaces are not detiled".into()));
    }
    let lin = layout.linear();
    if (tiled_len as u64) < layout.total_size {
        return Err(Error::ShortBuffer {
            need: layout.total_size,
            have: tiled_len as u64,
        });
    }
    if (linear_len as u64) < lin.size {
        return Err(Error::ShortBuffer {
            need: lin.size,
            have: linear_len as u64,
        });
    }
    Ok(lin)
}

fn run_rows(layout: &SurfaceLayout, t: Option<&Tables>, src: &[u8], job: Job<'_>) {
    let d = &layout.desc;
    let bpe = d.element_bytes as usize;
    let m = layout.mips[job.level as usize];
    let (w, _, _) = d.mip_elements(job.level);
    let row_bytes = w as usize * bpe;
    match (layout.block, t) {
        (Some(b), Some(t)) => {
            let bz = u64::from(job.slice / b.depth);
            let zoff = b.offset(0, 0, job.slice);
            let cols = u64::from(m.pitch.div_ceil(b.width));
            let base = bz * layout.slice_stride + m.offset;
            let run = t.run as usize;
            for (r, y) in (job.y0..job.y1).enumerate() {
                let row_base = base + u64::from(y / b.height) * cols * u64::from(b.size);
                let yo = t.y[y as usize] ^ zoff;
                let out = &mut job.dst[r * row_bytes..(r + 1) * row_bytes];
                if run > 1 {
                    // Whole runs (the last one may be short: still contiguous).
                    for (g, o) in out.chunks_mut(run * bpe).enumerate() {
                        let x = g * run;
                        let a = (row_base + t.xcol[x] + u64::from(t.x[x] ^ yo)) as usize;
                        o.copy_from_slice(&src[a..a + o.len()]);
                    }
                } else {
                    for (x, o) in out.chunks_exact_mut(bpe).enumerate() {
                        let a = (row_base + t.xcol[x] + u64::from(t.x[x] ^ yo)) as usize;
                        o.copy_from_slice(&src[a..a + bpe]);
                    }
                }
            }
        }
        _ => {
            let base = u64::from(job.slice) * layout.slice_stride + m.offset;
            let pitch = u64::from(m.pitch) * bpe as u64;
            for (r, y) in (job.y0..job.y1).enumerate() {
                let a = (base + u64::from(y) * pitch) as usize;
                job.dst[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&src[a..a + row_bytes]);
            }
        }
    }
}

impl Detiler for CpuDetiler {
    fn detile(&self, layout: &SurfaceLayout, tiled: &[u8], linear: &mut [u8]) -> Result<(), Error> {
        let lin = check_sizes(layout, tiled.len(), linear.len())?;
        if layout.linear_identity() {
            let n = lin.size as usize;
            linear[..n].copy_from_slice(&tiled[..n]);
            return Ok(());
        }
        let tabs: Vec<Option<Tables>> =
            (0..layout.desc.levels).map(|l| tables(layout, l)).collect();
        // Split the output into row bands of about 64 KiB, in layout order.
        let mut jobs = Vec::new();
        let mut rest: &mut [u8] = &mut linear[..lin.size as usize];
        for (l, lv) in lin.levels.iter().enumerate() {
            let band = ((65536 / lv.row_bytes.max(1)) as u32).max(1);
            for s in 0..lv.slices {
                let mut y = 0;
                while y < lv.height {
                    let y1 = (y + band).min(lv.height);
                    let n = (u64::from(y1 - y) * lv.row_bytes) as usize;
                    let (head, tail) = std::mem::take(&mut rest).split_at_mut(n);
                    rest = tail;
                    jobs.push(Job {
                        level: l as u32,
                        slice: s,
                        y0: y,
                        y1,
                        dst: head,
                    });
                    y = y1;
                }
            }
        }
        let mut threads = self.threads.max(1).min(jobs.len().max(1));
        if layout.block.is_none() {
            threads = threads.min(lin.size.div_ceil(LINEAR_PER_THREAD) as usize).max(1);
        }
        if threads == 1 || lin.size < PARALLEL_MIN {
            for j in jobs {
                let t = tabs[j.level as usize].as_ref();
                run_rows(layout, t, tiled, j);
            }
            return Ok(());
        }
        let per = jobs.len().div_ceil(threads);
        let mut groups: Vec<Vec<Job<'_>>> = Vec::new();
        let mut it = jobs.into_iter().peekable();
        while it.peek().is_some() {
            groups.push(it.by_ref().take(per).collect());
        }
        std::thread::scope(|sc| {
            for g in groups {
                let tabs = &tabs;
                sc.spawn(move || {
                    for j in g {
                        let t = tabs[j.level as usize].as_ref();
                        run_rows(layout, t, tiled, j);
                    }
                });
            }
        });
        Ok(())
    }

    fn tile(&self, layout: &SurfaceLayout, linear: &[u8], tiled: &mut [u8]) -> Result<(), Error> {
        let lin = check_sizes(layout, tiled.len(), linear.len())?;
        let bpe = layout.desc.element_bytes as usize;
        for (l, lv) in lin.levels.iter().enumerate() {
            for s in 0..lv.slices {
                for y in 0..lv.height {
                    for x in 0..lv.width {
                        let a = layout.element_offset(l as u32, x, y, s)? as usize;
                        let o = (lv.offset
                            + u64::from(s) * lv.slice_bytes
                            + u64::from(y) * lv.row_bytes) as usize
                            + x as usize * bpe;
                        tiled[a..a + bpe].copy_from_slice(&linear[o..o + bpe]);
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{Mode, SurfaceDesc, surface_layout};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn fill(&mut self, b: &mut [u8]) {
            for c in b.chunks_mut(8) {
                let v = self.next().to_le_bytes();
                c.copy_from_slice(&v[..c.len()]);
            }
        }
    }

    /// The element-wise detile the fast paths must equal: one `element_offset` per element.
    fn reference(layout: &SurfaceLayout, tiled: &[u8]) -> Vec<u8> {
        let lin = layout.linear();
        let bpe = layout.desc.element_bytes as usize;
        let mut out = vec![0u8; lin.size as usize];
        for (l, lv) in lin.levels.iter().enumerate() {
            for s in 0..lv.slices {
                for y in 0..lv.height {
                    for x in 0..lv.width {
                        let a = layout.element_offset(l as u32, x, y, s).unwrap() as usize;
                        let o = (lv.offset + u64::from(s) * lv.slice_bytes + u64::from(y) * lv.row_bytes)
                            as usize
                            + x as usize * bpe;
                        out[o..o + bpe].copy_from_slice(&tiled[a..a + bpe]);
                    }
                }
            }
        }
        out
    }

    /// (volume, width, height, depth, levels, layers)
    const CLASSES: &[(bool, u32, u32, u32, u32, u32)] = &[
        (false, 1, 1, 1, 1, 1),
        (false, 37, 19, 1, 1, 1),
        (false, 300, 170, 1, 9, 1),
        (false, 256, 256, 1, 9, 1),
        (false, 1030, 3, 1, 3, 1),
        (false, 64, 48, 1, 4, 5),
        (false, 64, 64, 1, 1, 3),
        (false, 32, 32, 1, 6, 6),
        (true, 40, 24, 9, 4, 1),
        (true, 16, 16, 16, 5, 1),
        // A Bink chroma plane shape (R8), and a wide one over the parallel threshold.
        (false, 1920, 1080, 1, 1, 1),
    ];

    #[test]
    fn fast_paths_match_the_element_wise_detile() {
        let mut rng = Rng(11);
        let (mut runs, mut identity, mut checked) = (0, 0, 0);
        for mode in Mode::ALL {
            for bpe in [1u32, 2, 4, 8, 16] {
                for &(volume, w, h, d, levels, layers) in CLASSES {
                    if w * h > 4096 && bpe > 1 && mode != Mode::Linear && mode != Mode::Standard4KB {
                        continue;
                    }
                    let desc = SurfaceDesc {
                        element_bytes: bpe,
                        texel_dim: 1,
                        mode,
                        volume,
                        width: w,
                        height: h,
                        depth: d,
                        levels,
                        layers,
                        samples: 1,
                    };
                    let Ok(layout) = surface_layout(&desc) else {
                        continue;
                    };
                    let mut tiled = vec![0u8; layout.total_size as usize];
                    rng.fill(&mut tiled);
                    let want = reference(&layout, &tiled);
                    for threads in [1, 8] {
                        let mut got = vec![0xa5u8; want.len()];
                        CpuDetiler { threads }.detile(&layout, &tiled, &mut got).unwrap();
                        assert!(
                            got == want,
                            "{mode:?} bpe {bpe} {w}x{h}x{d} levels {levels} layers {layers} threads {threads}"
                        );
                    }
                    if layout.linear_identity() {
                        identity += 1;
                        assert_eq!(&tiled[..want.len()], &want[..], "{mode:?} identity");
                    }
                    runs += (0..levels)
                        .filter_map(|l| tables(&layout, l))
                        .filter(|t| t.run > 1)
                        .count();
                    checked += 1;
                }
            }
        }
        assert!(checked > 200, "{checked}");
        assert!(runs > 50, "the run path was exercised {runs} times");
        assert!(identity > 5, "the identity path was exercised {identity} times");
    }

    #[test]
    fn standard_4kb_r8_copies_16_byte_runs() {
        let layout = surface_layout(&SurfaceDesc::new_2d(1, 1, Mode::Standard4KB, 1920, 1080, 1, 1)).unwrap();
        assert_eq!(tables(&layout, 0).unwrap().run, 16);
        let lin = surface_layout(&SurfaceDesc::new_2d(1, 1, Mode::Linear, 3840, 2160, 1, 1)).unwrap();
        // A linear 4K R8 plane is the identity only without row padding.
        assert_eq!(lin.linear_identity(), lin.mips[0].pitch == 3840);
    }

    #[test]
    fn contiguous_run_rejects_low_y_bits() {
        // x steps by 1 byte inside groups of 4, but a y term flips bit 1: runs of 2 at most.
        let x: Vec<u32> = (0..8).collect();
        let xcol = vec![0u64; 8];
        assert_eq!(contiguous_run(8, 1, &x, &[0, 4, 8], &xcol, &[0]), 4);
        assert_eq!(contiguous_run(8, 1, &x, &[0, 2], &xcol, &[0]), 2);
        assert_eq!(contiguous_run(8, 1, &x, &[0, 1], &xcol, &[0]), 1);
        assert_eq!(contiguous_run(8, 1, &x, &[0], &xcol, &[0, 2]), 2);
        // x out of order: no run.
        let xr: Vec<u32> = (0..8).rev().collect();
        assert_eq!(contiguous_run(8, 1, &xr, &[0], &xcol, &[0]), 1);
    }
}
