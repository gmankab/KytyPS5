//! Offline-only shortcuts as a plug-in: the offline replay implements [`Assist`]; the live
//! configuration uses [`NoAssist`], so none of it exists there.
//!
//! | Shortcut | Offline (replay) | Live |
//! |---|---|---|
//! | late memory: GPU-dependent walks re-resolved over frame-end memory | the host's resolve input did it; [`Assist::late_memory`] vouches, so `gpu_dependent` ops are rendered | refused (`GpuDependentPolicy::Refuse`) |
//! | oracle check: modules equal the reference's (GPU rule 1) | [`Assist::check`] refuses mismatches | absent |
//! | harness pass semantics: a pass with a refused op is not rendered, its targets get golden end images | [`Assist::atomic_groups`], [`Assist::skipped_group`] | absent (per-op refusal + taint) |
//!
//! [`super::Renderer::push_group`] applies them around the shared per-op path.

use super::OpIn;

/// A render target the host names (address, extent, attachment view / depth format, colour).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetDecl {
    pub address: u64,
    pub width: u32,
    pub height: u32,
    pub format: ash::vk::Format,
    pub color: bool,
    /// The array layer the contents are (0 for a plain target).
    pub layer: u32,
}

/// Offline-only shortcuts (see the module docs).
pub trait Assist {
    /// Checks an op before it is lowered (oracle: module equality with the reference);
    /// `Some(why)` refuses it (its writes taint later readers).
    fn check(&self, _op: &OpIn<'_>) -> Option<String> {
        None
    }
    /// The host's resolve input re-resolved GPU-dependent walks over late memory and checked
    /// their modules: such ops may be rendered.
    fn late_memory(&self) -> bool {
        false
    }
    /// A group (golden pass) with a refused op is not rendered at all.
    fn atomic_groups(&self) -> bool {
        false
    }
    /// Contents for the targets of a group that was not rendered: (target, aspect bit, bytes).
    fn skipped_group(&self, _group: u64) -> Vec<(TargetDecl, u8, Vec<u8>)> {
        Vec::new()
    }
}

/// The live configuration: no shortcut.
pub struct NoAssist;
impl Assist for NoAssist {}

/// What [`super::Renderer::push_group`] did with a group.
#[derive(Clone, Debug, Default)]
pub struct GroupOutcome {
    pub ops: u32,
    pub refused: u32,
    /// The first refusal (`op tag: why`).
    pub first: Option<String>,
    /// The group was dropped as a whole (atomic groups).
    pub skipped: bool,
    /// Refusals by the assist's check.
    pub checks_failed: u32,
}

/// The 48-bit guest address of a (low, high) dword pair when it looks like a guest pointer
/// (high dword's low 16 bits in `0x10..=0xff`: guest memory lives at 64 GiB..1 TiB; a V#'s
/// word 1 carries the stride above them).
#[must_use]
pub fn guest_pointer(lo: u32, hi: u32) -> Option<u64> {
    let h = hi & 0xffff;
    (0x10..=0xff)
        .contains(&h)
        .then(|| u64::from(lo) | (u64::from(h) << 32))
}

/// Offline SRT check (oracle): the first word index where a pointer-like pair of the
/// reference's flattened SRT (or ours) differs from ours (or is missing), ignoring the word
/// indices in `masked` (host-specific addresses: the image heap's slot address). Pointer-like:
/// [`guest_pointer`] and `mapped` (the address is mapped guest memory; counters such as
/// `ffff8001 0000006a` are not pointers). A difference means resolve's walk read other memory
/// than the reference's did (e.g. a descriptor table the GPU wrote earlier in the frame).
#[must_use]
pub fn srt_pointer_mismatch(
    ours: &[u32],
    reference: &[u32],
    masked: &[usize],
    mapped: &dyn Fn(u64) -> bool,
) -> Option<usize> {
    let n = ours.len().max(reference.len());
    let mut i = 0;
    while i + 1 < n {
        if masked.contains(&i) || masked.contains(&(i + 1)) {
            i += 1;
            continue;
        }
        let pair = |v: &[u32]| match (v.get(i), v.get(i + 1)) {
            (Some(&a), Some(&b)) => Some((a, b)),
            _ => None,
        };
        let (a, b) = (pair(ours), pair(reference));
        let pa = a.and_then(|(l, h)| guest_pointer(l, h)).filter(|&p| mapped(p));
        let pb = b.and_then(|(l, h)| guest_pointer(l, h)).filter(|&p| mapped(p));
        if pa.is_some() || pb.is_some() {
            if pa != pb {
                return Some(i);
            }
            // A matching pointer: its high dword is consumed.
            i += 2;
            continue;
        }
        i += 1;
    }
    None
}

/// SRT check of a stage whose walk read descriptors the GPU built in THIS run (the live path's
/// re-resolved walks, the offline replay's ops resolved on the run's own GPU words).
///
/// There the reference's bits are no guard: a GPU-side allocator or a count the GPU computed
/// puts a descriptor at another offset than in the reference's run while it is equally valid, so
/// a comparison with the reference's pointer only reports. What stays a guard is validity: a
/// pointer-like pair that differs is accepted when it is a mapped guest pointer on BOTH sides
/// (ours points into guest memory where the reference has a pointer too); garbage (ours or the
/// reference's is no mapped pointer: the walk read something else than a descriptor) refuses.
///
/// Returns (accepted differing pointer pairs, the first word index that refuses).
#[must_use]
pub fn srt_pointer_mismatch_own_words(
    ours: &[u32],
    reference: &[u32],
    masked: &[usize],
    mapped: &dyn Fn(u64) -> bool,
) -> (u32, Option<usize>) {
    srt_pointer_mismatch_own_words_addressed(ours, reference, masked, mapped, &|_| true)
}

/// Whether an op with these resolved accesses can use guest address `p` as an address: one of
/// its access ranges holds it, or it addresses memory through the page table (device
/// addresses: any word may be one).
#[must_use]
pub fn op_addresses(accesses: &[psvi_ir::resolved::GuestAccess], p: u64) -> bool {
    accesses.iter().any(|a| {
        matches!(a.usage, psvi_ir::resolved::AccessUsage::PageTable)
            || (a.range.address..a.range.address.saturating_add(a.range.bytes.max(1))).contains(&p)
    })
}

/// [`srt_pointer_mismatch_own_words`] with what the op addresses: `addressed(p)` says whether
/// the op can use guest address `p` (a resolved access range holds it, or the stage addresses
/// memory through the page table). A pair that is a mapped guest pointer only in OUR words,
/// where the reference's pair is no pointer at all, and that the op does not address is data
/// the GPU computed (counts such as `37a 10` next to the reference's `3a2 b`: the high count
/// reached the pointer range): accepted like a valid pointer. A pointer the op does address,
/// or the reference's pointer against our non-pointer, still refuses.
#[must_use]
pub fn srt_pointer_mismatch_own_words_addressed(
    ours: &[u32],
    reference: &[u32],
    masked: &[usize],
    mapped: &dyn Fn(u64) -> bool,
    addressed: &dyn Fn(u64) -> bool,
) -> (u32, Option<usize>) {
    let mut masked = masked.to_vec();
    let mut accepted = 0u32;
    while let Some(k) = srt_pointer_mismatch(ours, reference, &masked, mapped) {
        let ptr = |v: &[u32]| match (v.get(k), v.get(k + 1)) {
            (Some(&l), Some(&h)) => guest_pointer(l, h).filter(|&p| mapped(p)),
            _ => None,
        };
        let (a, b) = (ptr(ours), ptr(reference));
        let data = a.is_some_and(|p| !addressed(p)) && b.is_none() && reference.len() > k + 1;
        if (a.is_some() && b.is_some()) || data {
            accepted += 1;
            // A data pair: only its first word is consumed (the next pair starts at its high
            // word, as in the comparison itself for non-pointers).
            masked.push(k);
            if !data {
                masked.push(k + 1);
            }
            continue;
        }
        return (accepted, Some(k));
    }
    (accepted, None)
}

/// Buffer check of a stage whose walk read descriptors the GPU built in THIS run (see
/// [`srt_pointer_mismatch_own_words`]): a V# whose base differs from the reference's is accepted
/// when its shape is the reference's (stride and element count; word 3, the format and
/// out-of-bounds bits, may differ: the reference's own walk may have read the block before its
/// GPU wrote it) and its base is mapped guest memory. Another shape or an unmapped base refuses.
///
/// Returns (accepted V#s, the first buffer index that refuses).
#[must_use]
pub fn buffer_base_mismatch_own_words(
    ours: &[[u32; 4]],
    reference: &[[u32; 4]],
    mapped: &dyn Fn(u64) -> bool,
) -> (u32, Option<usize>) {
    let mut accepted = 0u32;
    for (k, (a, b)) in ours.iter().zip(reference).enumerate() {
        if vsharp_base(a) == vsharp_base(b) {
            continue;
        }
        let same_shape = a[1] >> 16 == b[1] >> 16 && a[2] == b[2];
        if same_shape && mapped(vsharp_base(a)) {
            accepted += 1;
            continue;
        }
        return (accepted, Some(k));
    }
    (accepted, None)
}

/// The 48-bit base of a V# (words 0 and 1).
#[must_use]
pub fn vsharp_base(v: &[u32]) -> u64 {
    u64::from(v.first().copied().unwrap_or(0)) | (u64::from(v.get(1).copied().unwrap_or(0) & 0xffff) << 32)
}

/// Offline buffer check (oracle): the first buffer index whose V# base differs from the
/// reference's. Ours may have fewer buffers (resolve gives the module's); extra reference
/// entries are not compared.
#[must_use]
pub fn buffer_base_mismatch(ours: &[[u32; 4]], reference: &[[u32; 4]]) -> Option<usize> {
    ours.iter()
        .zip(reference)
        .position(|(a, b)| vsharp_base(a) != vsharp_base(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointer_words_of_the_harness_case_differ() {
        let all = |_: u64| true;
        // Op 1464 (harness, stale descriptor table): ours vs the reference's flattened SRT.
        let ours = [0xda9, 0xdaa, 0x1c, 0xda7, 0xda8, 0xdab, 0x10, 0x136, 0x90d36d4c, 0x10];
        let reference = [0x90d359dc, 0x10, 0x137, 0x90d35500, 0x10, 0x90d37700, 0x10, 0x136, 0x90d36d4c, 0x10];
        assert_eq!(srt_pointer_mismatch(&ours, &reference, &[], &all), Some(0));
        assert_eq!(srt_pointer_mismatch(&reference, &reference, &[], &all), None);
        // Non-pointer words may differ (counts, constants).
        let mut r2 = reference;
        r2[2] = 0x138;
        assert_eq!(srt_pointer_mismatch(&reference, &r2, &[], &all), None);
        // A differing pointer later on; masked words are ignored.
        let mut r3 = reference;
        r3[8] = 0x90d30000;
        assert_eq!(srt_pointer_mismatch(&reference, &r3, &[], &all), Some(8));
        assert_eq!(srt_pointer_mismatch(&reference, &r3, &[8, 9], &all), None);
        // A V# word 1 with a stride above the high address bits is still a pointer.
        assert_eq!(guest_pointer(0x1000, 0x0010_0010), Some(0x10_0000_1000));
        assert_eq!(guest_pointer(0x1000, 0x0000_0002), None);
        // Unmapped "pointers" (counters) are not compared.
        let lo = |p: u64| p < 0x20_0000_0000;
        assert_eq!(srt_pointer_mismatch(&[0xffff8001, 0x6a], &[0xffff8002, 0x6a], &[], &lo), None);
        assert_eq!(srt_pointer_mismatch(&[0x1000, 0x10], &[0x2000, 0x10], &[], &lo), Some(0));
        // Length differences on a pointer count.
        assert_eq!(srt_pointer_mismatch(&reference[..4], &reference, &[], &all), Some(3));
    }

    #[test]
    fn own_words_accept_valid_pointers_and_refuse_garbage() {
        let mapped = |p: u64| (0x10_0000_0000..0x20_0000_0000).contains(&p);
        // A V# in the flattened SRT whose base the run's GPU allocator put elsewhere in the same
        // scratch buffer (run-06 op 1888: ours 0x1088561b40, the reference's 0x1088560980).
        let reference = [0x1b0d_eec0, 0x0078_0010, 2, 0x5204, 0x8856_0980, 0x0040_0010, 0x240, 0x16204];
        let mut ours = reference;
        ours[4] = 0x8856_1b40;
        assert_eq!(srt_pointer_mismatch(&ours, &reference, &[], &mapped), Some(4));
        assert_eq!(srt_pointer_mismatch_own_words(&ours, &reference, &[], &mapped), (1, None));
        // Equal words: nothing to accept.
        assert_eq!(srt_pointer_mismatch_own_words(&reference, &reference, &[], &mapped), (0, None));
        // Two differing pointers are both accepted.
        ours[0] = 0x1b0d_0000;
        assert_eq!(srt_pointer_mismatch_own_words(&ours, &reference, &[], &mapped), (2, None));
        // Garbage where the reference has a pointer (a stale table: small integers) refuses.
        let mut bad = reference;
        bad[4] = 0xda9;
        bad[5] = 0xdaa;
        assert_eq!(srt_pointer_mismatch_own_words(&bad, &reference, &[], &mapped), (0, Some(4)));
        // An unmapped address where the reference's is mapped refuses too.
        let mut far = reference;
        far[5] = 0x0040_00fb;
        assert_eq!(srt_pointer_mismatch_own_words(&far, &reference, &[], &mapped), (0, Some(4)));
        // A pointer where the reference has none refuses.
        let mut extra = reference;
        extra[2] = 0x8856_0000;
        extra[3] = 0x10;
        assert_eq!(srt_pointer_mismatch_own_words(&extra, &reference, &[], &mapped).1, Some(2));
        // An accepted pair before a refusing one is still counted.
        let mut mix = ours;
        mix[4] = 0xda9;
        mix[5] = 0xdaa;
        assert_eq!(srt_pointer_mismatch_own_words(&mix, &reference, &[], &mapped), (1, Some(4)));
    }

    #[test]
    fn own_words_counts_in_the_pointer_range_are_data_unless_addressed() {
        let mapped = |p: u64| (0x10_0000_0000..0x20_0000_0000).contains(&p);
        // gold-1d op 2164: three counts a GPU op of the pass computed; ours `37a 10` looks like
        // the guest pointer 0x10_0000037a, the reference's `3a2 b` is no pointer.
        let (ours, reference) = ([0x340, 0x37a, 0x10], [0x368, 0x3a2, 0xb]);
        assert_eq!(srt_pointer_mismatch_own_words(&ours, &reference, &[], &mapped), (0, Some(1)));
        assert_eq!(srt_pointer_mismatch_own_words_addressed(&ours, &reference, &[], &mapped, &|_| false), (1, None));
        // The op addresses it (an access range holds it, or the page table): refused.
        assert_eq!(srt_pointer_mismatch_own_words_addressed(&ours, &reference, &[], &mapped, &|_| true), (0, Some(1)));
        // The reference's pointer against our non-pointer still refuses.
        assert_eq!(
            srt_pointer_mismatch_own_words_addressed(&reference, &[0x368, 0x3a2, 0x10], &[], &mapped, &|_| false),
            (0, Some(1))
        );
        // A missing reference pair is a length difference: refused.
        assert_eq!(srt_pointer_mismatch_own_words_addressed(&ours, &[0x368], &[], &mapped, &|_| false), (0, Some(1)));
    }

    #[test]
    fn op_addresses_by_range_or_page_table() {
        use psvi_ir::resolved::{AccessUsage, GuestAccess, GuestRange};
        let acc = |usage, address, bytes| GuestAccess {
            range: GuestRange { address, bytes },
            read: true,
            write: false,
            usage,
            stages: Default::default(),
            host_only: false,
            image: None,
        };
        let a = [acc(AccessUsage::StorageBuffer, 0x10_0000_1000, 0x100)];
        assert!(op_addresses(&a, 0x10_0000_10ff));
        assert!(!op_addresses(&a, 0x10_0000_1100));
        assert!(op_addresses(&[acc(AccessUsage::PageTable, 0, 0)], 0x10_0000_037a));
    }

    #[test]
    fn own_words_buffers_need_the_reference_shape() {
        let mapped = |p: u64| (0x10_0000_0000..0x20_0000_0000).contains(&p);
        let reference = [[0x8856_0980, 0x0040_0010, 0x240, 0x16204], [0x8856_ab80, 0x0004_0010, 0x240, 0x16204]];
        let mut ours = reference;
        assert_eq!(buffer_base_mismatch_own_words(&ours, &reference, &mapped), (0, None));
        // Another base, same stride and count (word 3 may differ): accepted.
        ours[0][0] = 0x8856_1b40;
        ours[0][3] = 0x5204;
        assert_eq!(buffer_base_mismatch_own_words(&ours, &reference, &mapped), (1, None));
        // Another count with another base: refused.
        ours[1][0] = 0x8856_bd40;
        ours[1][2] = 0x100;
        assert_eq!(buffer_base_mismatch_own_words(&ours, &reference, &mapped), (1, Some(1)));
        // An unmapped base: refused.
        let mut far = reference;
        far[0][1] = 0x0040_00fb;
        assert_eq!(buffer_base_mismatch_own_words(&far, &reference, &mapped), (0, Some(0)));
    }

    #[test]
    fn buffer_bases_compare_by_index() {
        let a = [[0x100, 0x10, 16, 0], [0x200, 0x10 | (4 << 16), 16, 0]];
        let mut b = a;
        b[1][2] = 99; // size differences are not base differences
        assert_eq!(buffer_base_mismatch(&a, &b), None);
        b[1][0] = 0x300;
        assert_eq!(buffer_base_mismatch(&a, &b), Some(1));
        assert_eq!(vsharp_base(&[0xda9, 0xdaa]), 0xdaa_0000_0da9);
    }
}
