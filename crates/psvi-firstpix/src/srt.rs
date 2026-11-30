//! Flattened SRTs against the reference's (oracle snapshots): the oracle data of the SRT guard
//! that keeps a stage whose descriptor walk read other memory than the reference's off the GPU.
//!
//! The comparison itself is the renderer's ONE implementation,
//! [`psvi_backend::render::assist::srt_pointer_mismatch`]: only POINTER-LIKE word pairs count
//! (guest addresses), the image heap's slot-address words (host addresses) are masked. This
//! module supplies the reference's words and the masked indices, and adapts the result.

use std::collections::HashMap;

/// The reference's flattened SRT of one stage and its masked word indices (heap slot words).
#[derive(Clone, Debug, Default)]
pub struct ReferenceSrt {
    pub flat: Vec<u32>,
    pub masked: Vec<usize>,
    /// The reference's SPECIALIZATION section (the oracle's all-u32 layout): what selected its
    /// module ([`specialization_diff`]).
    pub specialization: Vec<u8>,
    /// The reference's bound V#s.
    pub buffers: Vec<[u32; 4]>,
}

/// Field names of the oracle's SPECIALIZATION layout (`u32 nb, ni, ns`, then 9 / 14 / 3 u32 per
/// buffer / image / sampler: `psvi_shader::Specialization::to_oracle_bytes`).
const BUFFER_FIELDS: [&str; 9] = [
    "packed_stride",
    "descriptor_format",
    "descriptor_swizzle",
    "zero_stride_oob",
    "scalar_empty",
    "indirect_root",
    "indirect_mapping_offset",
    "indirect_search_iterations",
    "heap_rows",
];
const IMAGE_FIELDS: [&str; 14] = [
    "numeric_class",
    "dimension",
    "mip_count",
    "conversion_format",
    "shader_swizzle",
    "srgb_decode",
    "indirect_root",
    "indirect_mapping_offset",
    "indirect_search_iterations",
    "cube",
    "skip_degamma",
    "fmask",
    "heap",
    "clamp_half_float",
];
const SAMPLER_FIELDS: [&str; 3] = ["indirect_root", "indirect_mapping_offset", "indirect_search_iterations"];

/// What makes two specializations (oracle layout) select different modules: every differing
/// field as `buffer 8 zero_stride_oob: ours 0, reference 1`; a count difference or a malformed
/// blob is one line. Empty: the bytes are equal. Pure diagnostics: a module that is not the
/// reference's is explained by the descriptor property behind it.
pub fn specialization_diff(ours: &[u8], reference: &[u8]) -> Vec<String> {
    if ours == reference {
        return Vec::new();
    }
    let words = |b: &[u8]| -> Vec<u32> {
        b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let (a, b) = (words(ours), words(reference));
    let counts = |w: &[u32]| -> Option<[usize; 3]> {
        let c = [*w.first()? as usize, *w.get(1)? as usize, *w.get(2)? as usize];
        (ours.len() % 4 == 0 && w.len() == 3 + 9 * c[0] + 14 * c[1] + 3 * c[2]).then_some(c)
    };
    let (Some(ca), Some(cb)) = (counts(&a), counts(&b)) else {
        return vec![format!("layout (ours {} bytes, reference {} bytes)", ours.len(), reference.len())];
    };
    if ca != cb {
        return vec![format!(
            "counts: ours {}/{}/{} buffers/images/samplers, reference {}/{}/{}",
            ca[0], ca[1], ca[2], cb[0], cb[1], cb[2]
        )];
    }
    let mut out = Vec::new();
    let mut at = 3;
    for (kind, n, fields) in
        [("buffer", ca[0], &BUFFER_FIELDS[..]), ("image", ca[1], &IMAGE_FIELDS[..]), ("sampler", ca[2], &SAMPLER_FIELDS[..])]
    {
        for i in 0..n {
            for (k, f) in fields.iter().enumerate() {
                let (x, y) = (a[at + k], b[at + k]);
                if x != y {
                    out.push(format!("{kind} {i} {f}: ours {x:#x}, reference {y:#x}"));
                }
            }
            at += fields.len();
        }
    }
    out
}

/// The reference's flattened SRT per (oracle ordinal, stage slot).
pub type ReferenceSrts = HashMap<(u64, u32), ReferenceSrt>;

/// Every flattened SRT of the oracle's snapshots (empty when the oracle has none).
pub fn reference_srts(oracle: &psvi_oracle::OracleDump) -> ReferenceSrts {
    let mut out = HashMap::new();
    if let Ok(b) = oracle.snapshot_bytes() {
        let _ = psvi_oracle::for_each_snapshot(&b, |s| {
            let Ok(c) = s.decode_core() else { return };
            // The same masking as the live entry's oracle guard (psvi-ffi oracle_guard).
            let masked = psvi_shader::Specialization::decode(s.specialization)
                .map(|sp| {
                    sp.images
                        .iter()
                        .filter(|i| i.heap)
                        .flat_map(|i| {
                            let o = i.indirect_mapping_offset as usize;
                            [o + 1, o + 2]
                        })
                        .collect()
                })
                .unwrap_or_default();
            let buffers = c
                .buffers
                .iter()
                .map(|d| [d.words[0], d.words[1], d.words[2], d.words[3]])
                .collect();
            out.insert(
                (s.op, s.slot),
                ReferenceSrt { flat: c.flat, masked, specialization: s.specialization.to_vec(), buffers },
            );
        });
    }
    out
}

/// The first pointer-like word at which `ours` differs from the reference's:
/// `Some((word index, our address, reference address))` (addresses 0 where the pair is no
/// guest pointer). `mapped(a)`: `a` is mapped guest memory.
pub fn pointer_diff(ours: &[u32], r: &ReferenceSrt, mapped: &dyn Fn(u64) -> bool) -> Option<(usize, u64, u64)> {
    let i = psvi_backend::render::assist::srt_pointer_mismatch(ours, &r.flat, &r.masked, mapped)?;
    let ptr = |w: &[u32]| match (w.get(i), w.get(i + 1)) {
        (Some(&lo), Some(&hi)) => psvi_backend::render::assist::guest_pointer(lo, hi).unwrap_or(0),
        _ => 0,
    };
    Some((i, ptr(ours), ptr(&r.flat)))
}

/// [`pointer_diff`] for a stage resolved on words the run's own GPU produced
/// ([`psvi_backend::render::assist::srt_pointer_mismatch_own_words`]: the reference's bits only
/// report there; validity is the guard): (differing pointers accepted as valid GPU-built
/// descriptors of this run, the first difference that refuses).
pub fn pointer_diff_own_words(
    ours: &[u32],
    r: &ReferenceSrt,
    mapped: &dyn Fn(u64) -> bool,
) -> (u32, Option<(usize, u64, u64)>) {
    pointer_diff_own_words_addressed(ours, r, mapped, &|_| true)
}

/// [`pointer_diff_own_words`] knowing which guest addresses the op addresses
/// ([`psvi_backend::render::assist::srt_pointer_mismatch_own_words_addressed`]: a pointer-like
/// pair only in our words that the op never addresses is GPU-computed data, not a pointer).
pub fn pointer_diff_own_words_addressed(
    ours: &[u32],
    r: &ReferenceSrt,
    mapped: &dyn Fn(u64) -> bool,
    addressed: &dyn Fn(u64) -> bool,
) -> (u32, Option<(usize, u64, u64)>) {
    let (accepted, k) = psvi_backend::render::assist::srt_pointer_mismatch_own_words_addressed(
        ours, &r.flat, &r.masked, mapped, addressed,
    );
    let ptr = |w: &[u32], i: usize| match (w.get(i), w.get(i + 1)) {
        (Some(&lo), Some(&hi)) => psvi_backend::render::assist::guest_pointer(lo, hi).unwrap_or(0),
        _ => 0,
    };
    (accepted, k.map(|i| (i, ptr(ours, i), ptr(&r.flat, i))))
}

/// A refusal text for a pointer-like difference of stage `slot`.
pub fn describe(slot: u8, d: (usize, u64, u64), gpu_dependent: bool) -> String {
    format!(
        "slot {slot} flat SRT pointer word {} differs from the reference's (ours {:#x}, reference {:#x}){}",
        d.0,
        d.1,
        d.2,
        if gpu_dependent { ", GPU-dependent walk" } else { "" }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(flat: &[u32]) -> ReferenceSrt {
        ReferenceSrt { flat: flat.to_vec(), ..Default::default() }
    }

    #[test]
    fn specialization_diff_names_the_field() {
        use psvi_shader::{BufferSpec, Specialization};
        let spec = |oob: &[bool]| Specialization {
            buffers: oob.iter().map(|&z| BufferSpec { zero_stride_oob: z, ..Default::default() }).collect(),
            ..Default::default()
        }
        .to_oracle_bytes();
        let (a, b) = (spec(&[false, true, false]), spec(&[false, true, true]));
        assert!(specialization_diff(&a, &a).is_empty());
        assert_eq!(specialization_diff(&a, &b), vec!["buffer 2 zero_stride_oob: ours 0x0, reference 0x1".to_string()]);
        // Another number of resources is one line, garbage is one line: never a panic.
        assert_eq!(specialization_diff(&a, &spec(&[false])).len(), 1);
        assert_eq!(specialization_diff(&a, &[1, 2, 3]).len(), 1);
        assert_eq!(specialization_diff(&[], &b).len(), 1);
    }

    #[test]
    fn host_words_are_ignored() {
        assert_eq!(pointer_diff(&[1, 2, 0, 0x5107], &r(&[1, 2, 0x6d73_2000, 0xffff_8002]), &|_| true), None);
    }

    #[test]
    fn guest_pointer_difference_is_found() {
        // The op-1464 case: a V# base in guest memory against small bogus words.
        let d = pointer_diff(&[0xda9, 0xdaa, 0x1c], &r(&[0x90d3_59dc, 0x10, 0x137]), &|_| true);
        assert_eq!(d, Some((0, 0, 0x10_90d3_59dc)));
    }

    #[test]
    fn own_words_report_instead_of_refusing() {
        // Run-06 op 1888: the V# base the run's allocator chose against the reference's.
        let reference = r(&[0x8856_0980, 0x0040_0010, 0x240, 0x16204]);
        let ours = [0x8856_1b40, 0x0040_0010, 0x240, 0x16204];
        assert_eq!(pointer_diff(&ours, &reference, &|_| true), Some((0, 0x10_8856_1b40, 0x10_8856_0980)));
        assert_eq!(pointer_diff_own_words(&ours, &reference, &|_| true), (1, None));
        // Garbage still refuses.
        let bad = [0xda9, 0xdaa, 0x240, 0x16204];
        assert_eq!(pointer_diff_own_words(&bad, &reference, &|_| true), (0, Some((0, 0, 0x10_8856_0980))));
    }

    #[test]
    fn masked_words_are_ignored() {
        let mut x = r(&[7, 0x90d3_59dc, 0x10]);
        x.masked = vec![1, 2];
        assert_eq!(pointer_diff(&[7, 0x1234, 0x20], &x, &|_| true), None);
    }
}
