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
            out.insert((s.op, s.slot), ReferenceSrt { flat: c.flat, masked });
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
        ReferenceSrt { flat: flat.to_vec(), masked: Vec::new() }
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
    fn masked_words_are_ignored() {
        let mut x = r(&[7, 0x90d3_59dc, 0x10]);
        x.masked = vec![1, 2];
        assert_eq!(pointer_diff(&[7, 0x1234, 0x20], &x, &|_| true), None);
    }
}
