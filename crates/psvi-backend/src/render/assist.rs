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
