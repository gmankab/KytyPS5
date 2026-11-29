//! Uniform-fill compute dispatches: the reference renderer consumes a dispatch whose walk proves
//! it writes one value to every element of one buffer (or of one 8-bit stencil image) instead of
//! executing it (renderCompute.cpp `TryConsumeComputeFill`, called at :1427-1431 when the walk had
//! no specialization reads; buffer guards in `ResolveComputeBufferFill` :113-160, image guards
//! :170-199, `FillSourcesDisjoint` :69-79; oracle status 14 `ComputeConsumed`).
//!
//! [`detect`] applies every guard that depends only on the dispatch, its registers and the walk.
//! What depends on the renderer's caches stays with the consumer: buffer kind — whether the range
//! backs a cached image (`ClearImageFromBuffer`, then an image clear), is registered with the
//! texture cache (then the reference executes the dispatch), or is unmapped / unaligned (executed);
//! image kind — whether the descriptor's image is a single-sample D32S8 image whose stencil plane
//! is exactly that range with matching view extents (then a stencil clear; else executed). The
//! meta-clear consumption (`TryConsumeComputeMetaClear`, texture-cache metadata state) is not
//! covered at all.

use crate::resolve::vsharp_range;

/// Which reference path consumes the dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillKind {
    /// FillBuffer / ClearImageFromBuffer over `[base, base + bytes)` with the packed value.
    Buffer,
    /// Stencil clear of the image the T# names (`tsharp`); `base`/`bytes` its guest range.
    Image,
}

/// A dispatch the reference consumes as a fill (subject to the cache checks named above).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeFill {
    pub kind: FillKind,
    pub base: u64,
    pub bytes: u64,
    pub value: u32,
    /// Image kind: the T# (and the view extents width, height, layers).
    pub tsharp: [u32; 8],
    pub extents: [u32; 3],
}

/// The walk's uniform-fill result (`kyty_shader_uniform_fill`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UniformFill {
    pub kind: u32,
    pub resource: u32,
    pub group_stride: [u32; 3],
    pub words: u32,
    pub value: u32,
    pub bounded_elements: u32,
}

/// The dispatch as the reference's command processor sees it.
#[derive(Clone, Copy, Debug)]
pub struct Dispatch {
    /// DISPATCH_INITIATOR (the reference's `mode`).
    pub initiator: u32,
    /// Group counts as dispatched (thread counts in thread-dimension mode), CPU-known.
    pub groups: [u32; 3],
    /// COMPUTE_NUM_THREAD_X/Y/Z.
    pub threads: [u32; 3],
}

const DIMS: u32 = 1 << 5;
const FORMATS: [u32; 4] = [20, 62, 72, 75]; // k32UInt, k32_32UInt, k32_32_32UInt, k32_32_32_32UInt
const BUF_K8_UINT: u32 = 5;
const IMAGE_COLOR_2D_ARRAY: u32 = 13;

fn disjoint(buffers: &[[u32; 4]], base: u64, bytes: u64, skip: usize) -> bool {
    buffers.iter().enumerate().all(|(i, d)| {
        if i == skip {
            return true;
        }
        let (b, n) = vsharp_range(&[d[0], d[1], d[2], d[3], 0, 0, 0, 0]);
        !(b < base + bytes && base < b + n)
    })
}

/// The fill the reference would consume this dispatch as, or `None`. `spec_reads`: the walk had
/// specialization reads (the reference then never consumes).
pub fn detect(
    uf: &UniformFill,
    buffers: &[[u32; 4]],
    images: &[[u32; 8]],
    d: &Dispatch,
    spec_reads: bool,
) -> Option<ComputeFill> {
    if spec_reads {
        return None;
    }
    let dims = d.initiator & DIMS != 0;
    match uf.kind {
        1 => {
            // ResolveComputeBufferFill.
            if !(1..=4).contains(&uf.words) {
                return None;
            }
            let v = *buffers.get(uf.resource as usize)?;
            let stride = (v[1] >> 16) & 0x3fff;
            let swizzle = (v[1] >> 31) & 1 != 0;
            let records = v[2];
            let add_tid = (v[3] >> 23) & 1 != 0;
            let index_stride = (v[3] >> 21) & 3;
            let format = (v[3] >> 12) & 0x7f;
            let oob = (v[3] >> 28) & 3;
            let base = (u64::from(v[0]) | (u64::from(v[1]) << 32)) & 0xffff_ffff_ffff;
            if stride != uf.words * 4
                || format != FORMATS[uf.words as usize - 1]
                || swizzle
                || index_stride != 0
                || add_tid
                || oob == 3
                || base == 0
            {
                return None;
            }
            let [gx, gy, gz] = d.groups;
            if d.threads[0] == 0
                || d.threads[0] != uf.group_stride[0]
                || d.threads[1] != 1
                || d.threads[2] != 1
                || gx == 0
                || gy != 1
                || gz != 1
                || d.initiator != if dims { 0x61 } else { 0x41 }
            {
                return None;
            }
            let invocations = if dims {
                u64::from(gx)
            } else {
                u64::from(gx) * u64::from(d.threads[0])
            };
            let size = if stride == 0 {
                u64::from(records)
            } else {
                u64::from(stride) * u64::from(records)
            };
            let elements = u64::from(records);
            let covered = if uf.bounded_elements != 0 {
                u64::from(uf.bounded_elements) == elements && invocations >= elements
            } else {
                invocations == elements
            };
            // (dispatch_threads_num == groups in thread-dimension mode by construction.)
            if !covered
                || invocations > u64::from(u32::MAX) + 1
                || size == 0
                || size > u64::from(u32::MAX)
                || (dims && gx % d.threads[0] != 0)
            {
                return None;
            }
            disjoint(buffers, base, size, uf.resource as usize).then_some(ComputeFill {
                kind: FillKind::Buffer,
                base,
                bytes: size,
                value: uf.value,
                tsharp: [0; 8],
                extents: [0; 3],
            })
        }
        2 => {
            // TryConsumeComputeFill, image kind (descriptor guards).
            if d.initiator != 0x41 || dims || uf.value > 255 || d.threads[2] != 1 {
                return None;
            }
            let t = *images.first()?;
            let base40 = ((u64::from(t[0]) | (u64::from(t[1]) << 32)) & 0xff_ffff_ffff) << 8;
            let format = (t[1] >> 20) & 0x1ff;
            let ty = (t[3] >> 28) & 0xf;
            let meta_compress = (t[6] >> 21) & 1 != 0;
            let write_compress = (t[6] >> 20) & 1 != 0;
            let base_level = (t[3] >> 12) & 0xf;
            let last_level = (t[3] >> 16) & 0xf;
            let max_mip = (t[5] >> 4) & 0xf;
            let depth = t[4] & 0x1fff;
            let base_array = (t[4] >> 16) & 0x1fff;
            let dst_sel_x = t[3] & 7;
            let width = ((t[1] >> 30) & 3) | ((t[2] & 0xfff) << 2);
            let height = (t[2] >> 14) & 0x3fff;
            if base40 == 0
                || format != BUF_K8_UINT
                || ty != IMAGE_COLOR_2D_ARRAY
                || meta_compress
                || write_compress
                || base_level > last_level
                || base_level > max_mip
                || base_array > depth
                || dst_sel_x != 4
            {
                return None;
            }
            let extents = [
                ((width + 1) >> base_level).max(1),
                ((height + 1) >> base_level).max(1),
                depth - base_array + 1,
            ];
            #[allow(clippy::needless_range_loop)]
            for a in 0..3 {
                let th = u64::from(d.threads[a]);
                let e = u64::from(extents[a]);
                if th == 0
                    || d.threads[a] != uf.group_stride[a]
                    || u64::from(d.groups[a]) != e.div_ceil(th)
                    || u64::from(d.groups[a]) * th > u64::from(u32::MAX)
                {
                    return None;
                }
            }
            // The image's guest range: one byte per texel of the selected mips/layers is the
            // consumer's to decode exactly (the reference compares the stencil plane of the
            // cached image); here the base and a lower bound for the disjointness check.
            let bytes = u64::from(extents[0]) * u64::from(extents[1]) * u64::from(extents[2]);
            disjoint(buffers, base40, bytes, usize::MAX).then_some(ComputeFill {
                kind: FillKind::Image,
                base: base40,
                bytes,
                value: uf.value,
                tsharp: t,
                extents,
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_fill_guards() {
        // 1 dword per element, 4096 elements, k32UInt, stride 4.
        let v = [0x1000_0000, (4 << 16) | 0x10, 4096, 20 << 12];
        let uf = UniformFill {
            kind: 1,
            resource: 0,
            group_stride: [64, 1, 1],
            words: 1,
            value: 7,
            bounded_elements: 0,
        };
        let d = Dispatch {
            initiator: 0x41,
            groups: [64, 1, 1],
            threads: [64, 1, 1],
        };
        let f = detect(&uf, &[v], &[], &d, false).unwrap();
        assert_eq!(
            (f.kind, f.base, f.bytes, f.value),
            (FillKind::Buffer, 0x10_1000_0000, 16384, 7)
        );
        assert!(detect(&uf, &[v], &[], &d, true).is_none());
        let short = Dispatch {
            groups: [63, 1, 1],
            ..d
        };
        assert!(detect(&uf, &[v], &[], &short, false).is_none());
        let other = [0x1000_1000, (4 << 16) | 0x10, 16, 20 << 12];
        assert!(detect(&uf, &[v, other], &[], &d, false).is_none());
        let dims = Dispatch {
            initiator: 0x61,
            groups: [4096, 1, 1],
            ..d
        };
        assert!(detect(&uf, &[v], &[], &dims, false).is_some());
    }
}
