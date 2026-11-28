//! CPU detiler: table-driven address computation (the in-block offset is an XOR of one term
//! per coordinate, so each mip needs one table per axis), parallel over levels, slices and row
//! bands with scoped threads.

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

/// Per-level address tables.
struct Tables {
    /// In-block offset contribution of x (indexed by x + tail_x within the block).
    x: Vec<u32>,
    y: Vec<u32>,
    /// Block-column byte offset of x (x / block_width * block_size).
    xcol: Vec<u64>,
}

fn tables(layout: &SurfaceLayout, level: u32) -> Option<Tables> {
    let b = layout.block?;
    let m = layout.mips[level as usize];
    let (w, h, _) = layout.desc.mip_elements(level);
    let x = (0..w).map(|i| b.offset(i + m.tail_x, 0, 0)).collect();
    let y = (0..h).map(|j| b.offset(0, j + m.tail_y, 0)).collect();
    let xcol = (0..w)
        .map(|i| u64::from(i / b.width) * u64::from(b.size))
        .collect();
    Some(Tables { x, y, xcol })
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
            for (r, y) in (job.y0..job.y1).enumerate() {
                let row_base = base + u64::from(y / b.height) * cols * u64::from(b.size);
                let yo = t.y[y as usize] ^ zoff;
                let out = &mut job.dst[r * row_bytes..(r + 1) * row_bytes];
                for (x, o) in out.chunks_exact_mut(bpe).enumerate() {
                    let a = (row_base + t.xcol[x] + u64::from(t.x[x] ^ yo)) as usize;
                    o.copy_from_slice(&src[a..a + bpe]);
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
        let threads = self.threads.max(1).min(jobs.len().max(1));
        if threads == 1 || lin.size < 256 * 1024 {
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
