//! Title-specific facts, and nothing else.
//!
//! Every constant carries the evidence tag it comes from (`K1 §1` etc., see ARCHITECTURE.md). Addresses
//! are eboot virtual addresses ([`va`]); [`guest`] converts them to guest addresses. Values that the
//! evidence calls runtime values (pool geometry, label array location) are *globals to read at run
//! time*, never assumed: only their addresses are here, and [`observed`] keeps what the captures
//! showed, for cross-checks only.
//!
//! The stages take this crate's data as configuration ([`ScanProfile`]); they never hard-code it.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// The title id of the build these facts were taken from.
pub const TITLE_ID: &str = "PPSA38500"; // ARCHITECTURE header
/// The build version.
pub const TITLE_VERSION: &str = "01.002.001"; // ARCHITECTURE header

/// Guest address = eboot va + this. // ARCHITECTURE header ("Addresses are eboot va")
pub const EBOOT_GUEST_BASE: u64 = 0x9_0000_0000;

/// The guest address of an eboot virtual address.
pub const fn guest(va: u64) -> u64 {
    va + EBOOT_GUEST_BASE
}

/// Eboot virtual addresses of functions, call sites and globals.
pub mod va {
    // --- Submission (K1 §1, K2 §2C) ---
    /// The submit function: patches the tail EOP, links the node, releases the previous REWIND.
    pub const SUBMIT_FN: u64 = 0xb44e0; // K1 §1
    /// The only `sceAgcJumpPatchSetTarget` that touches a released tail.
    pub const JUMP_PATCH_CALL: u64 = 0xb4841; // K1 §1, K2 §2C
    /// The only `sceAgcRewindPatchSetRewindState` call site: the release point.
    pub const REWIND_RELEASE_CALL: u64 = 0xb484e; // K1 §1
    /// The only `sceAgcDriverSubmitDcb` call site (first submission only).
    pub const SUBMIT_DCB_CALL: u64 = 0xb4911; // K1 §1
    /// Global (u64): address of the newest unreleased tail REWIND (0 before the first submit).
    pub const PREV_REWIND_GLOBAL: u64 = 0xE3BF1A0; // K1 §1
    /// Global (u16): REWIND packet size in bytes; the patched JUMP is at `prev + this`.
    pub const REWIND_SIZE_GLOBAL: u64 = 0xE3F5814; // K1 §1
    /// Segment close (writes the tail slot), and the mid-record node split.
    pub const SEGMENT_CLOSE_FN: u64 = 0x2546e0; // K1 §1, K2 §2B
    pub const NODE_SPLIT_FN: u64 = 0x11f5120; // K1 §1 (c)
    /// Kick / new list: re-emits all engine-tracked state on the next draw.
    pub const KICK_FN: u64 = 0x11f7180; // K3 §3
    /// Barrier flush (emits the drain idiom and internal blit draws).
    pub const BARRIER_FLUSH_FN: u64 = 0x227e0; // K3 §3, K4 S4

    // --- Timeline labels (K4 §1) ---
    /// Global (u64 pointer): the label array; label id `n` is at `*ptr + 32*n` (u64).
    pub const LABEL_ARRAY_PTR: u64 = 0xE3BF118; // K4 §1.2, K1 §1
    /// Global (u64[8]): last timeline value handed out per hardware id.
    pub const TIMELINE_LAST_VALUE: u64 = 0xE3BED00; // K4 §1.4
    /// Global (u64 pointer): per-context DCB self-labels used by the drain idiom (u32, 32-byte slots).
    pub const CTX_SELF_LABEL_PTR: u64 = 0xE3BF120; // K4 §0 S4
    /// Global (u64 pointer): fence words (u32, 32-byte slots), cross-queue only.
    pub const FENCE_WORDS_PTR: u64 = 0xE3BEF00; // K4 §0 S5, §3
    /// The CPU timeline wait (MWAITX 100 us loop).
    pub const LABEL_WAIT_FN: u64 = 0x255cc0; // K4 §1
    /// Frame end: waits for the previous frame's last label.
    pub const FRAME_END_FN: u64 = 0x2de7c10; // K4 §1.5, §5
    /// Global (u32): frame epoch, +1 per frame end.
    pub const FRAME_EPOCH: u64 = 0xE7BB964; // K4 §8, K1 §4.4

    // --- Command-chunk pool (K1 §4) ---
    /// Pool init function (called once from device init).
    pub const POOL_INIT_FN: u64 = 0x851d9f0; // K1 §4.1
    /// Global (u64): pool base address.
    pub const POOL_BASE: u64 = 0xE3BED90; // K1 §4.1
    /// Global (u64): descriptor array (count x 0x50 bytes).
    pub const POOL_DESCRIPTORS: u64 = 0xE3BED98; // K1 §4.1
    /// Global (u32): chunk count.
    pub const POOL_COUNT: u64 = 0xE3BEDA0; // K1 §4.1
    /// Global (u32): chunk size in bytes.
    pub const POOL_CHUNK_SIZE: u64 = 0xE3BEDA4; // K1 §4.1
    /// Global (u64): total pool bytes.
    pub const POOL_TOTAL: u64 = 0xE3BEDA8; // K1 §4.1
    /// Globals: retired-chunk FIFO tail / head.
    pub const POOL_FIFO_TAIL: u64 = 0xE3BEDB0; // K1 §4.1
    pub const POOL_FIFO_HEAD: u64 = 0xE3BEDB8; // K1 §4.1
}

/// Layout of the chunk-pool globals: read these at run time (the static default 32 x 256 KiB is
/// overridden at run time by an untraced writer). // K1 §4.1, ARCHITECTURE §15
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolGlobals {
    pub base: u64,
    pub count_u32: u64,
    pub chunk_size_u32: u64,
    pub total_u64: u64,
}

pub const POOL_GLOBALS: PoolGlobals = PoolGlobals {
    base: va::POOL_BASE,
    count_u32: va::POOL_COUNT,
    chunk_size_u32: va::POOL_CHUNK_SIZE,
    total_u64: va::POOL_TOTAL,
};

/// The command-chunk pool's guest range `(base, bytes)` from the values of its globals
/// ([`POOL_GLOBALS`]): the total, else count x chunk size; `None` before the title created it
/// (or for values that are not a pool). The one rule the live renderer and the offline tools
/// use to mark the pool CPU-only (memory class A: no shader writes it).
pub fn pool_extent(base: u64, total: u64, count: u32, chunk_size: u32) -> Option<(u64, u64)> {
    let bytes = if total != 0 {
        total
    } else {
        u64::from(count) * u64::from(chunk_size)
    };
    (base != 0 && bytes != 0 && bytes < (1 << 32)).then_some((base, bytes))
}

/// Bindless descriptor pools, created once by device init (0x8517ca0 at 0x851a3b4-0x851a4d4):
/// descriptors (count x element bytes) followed by a u32 free list; edited in place by the
/// texture streamer and texture create/free (LIFO slot reuse). Read the globals at run time.
/// // engine notes §6.1; K6 §B1; stores verified at 0x851a3ee/0x851a404/0x851a40e (T#) and
/// // 0x851a47c/0x851a48f/0x851a499 (16-byte pool)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DescriptorPoolGlobals {
    /// Global (u64): pool base.
    pub base_u64: u64,
    /// Global (u32): element size (32 for T#s, 16 for buffer views).
    pub element_u32: u64,
    /// Global (u32): element count.
    pub count_u32: u64,
}

/// Texture descriptors (T#, 32 bytes; 131,072 at run time).
pub const TEXTURE_DESCRIPTOR_POOL: DescriptorPoolGlobals = DescriptorPoolGlobals {
    base_u64: 0xE3BEC30,
    element_u32: 0xE3BEC40,
    count_u32: 0xE3BEC44,
};

/// 16-byte descriptors (buffer views; 196,608 at run time).
pub const BUFFER_DESCRIPTOR_POOL: DescriptorPoolGlobals = DescriptorPoolGlobals {
    base_u64: 0xE3BEC80,
    element_u32: 0xE3BEC90,
    count_u32: 0xE3BEC94,
};

/// Dynamic resources: `lock(dynres = rdi, lockinfo = rsi)` picks buffer `frame % (2|3)` and
/// returns its address (lockinfo +0), size (u32 +0x18) and resource object (+0x30; object
/// +0x10 type bits, +0x18 base); the CPU then rewrites that buffer with its descriptor unchanged.
/// 97 call sites in 39 functions; one `ret` (0x133e6e2). // K6 §A3; KUNAMAP dc/0x133e600.c
pub const DYNAMIC_LOCK_FN: u64 = 0x133e600;

/// Timeline label value semantics. // K4 §1.1, §1.4
pub mod timeline {
    /// Values are 56-bit counters; the hardware id is the top byte.
    pub const VALUE_BITS: u32 = 56; // K4 §1.1
    /// Label slot stride in the label array.
    pub const SLOT_STRIDE: u64 = 32; // K4 §1.2
    /// The graphics timeline id (the only hardware label left with the async patch). // K4 §0 S1
    pub const GRAPHICS_ID: u8 = 0;
    /// "Nothing to wait for". // K4 §1.1
    pub const NO_WAIT: u64 = u64::MAX;

    /// The game's predicate: `label >= target`, wrap-aware over 56 bits. // K4 §1.1
    pub const fn reached(label: u64, target: u64) -> bool {
        label.wrapping_sub(target) & (1 << 55) == 0
    }

    /// The hardware id of a value.
    pub const fn id(value: u64) -> u8 {
        (value >> 56) as u8
    }
}

/// The end-of-segment `RELEASE_MEM` the segment close records and the submit patches.
/// // K4 §2.1, K2 §2B/§2C, K1 §1 (a)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailPattern {
    /// Bottom-of-pipe event.
    pub event_type: u32, // K4 §2.1: 0x28
    /// 64-bit immediate data.
    pub data_sel: u32, // K4 §2.1: data_sel 2
    /// Cache write-back / invalidate actions.
    pub gcr_cntl: u32, // K4 §2.1: 0x30e
    /// The value recorded at close time; it is always patched before release, so seeing it in a
    /// released segment means the bytes were read too early. // K4 §2.1, K2 §2B
    pub placeholder: u64,
}

pub const TAIL: TailPattern = TailPattern {
    event_type: 0x28,
    data_sel: 2,
    gcr_cntl: 0x30e,
    placeholder: 0xFFFF_FFFF_FFFF_FFFE,
};

/// The barrier flush's GPU-side drain idiom: `RELEASE_MEM label=N`, AGC wait-begin marker,
/// `WAIT_REG_MEM label == N` on the same queue, AGC wait-end marker, then usually `ACQUIRE_MEM`.
/// // K4 §0 S4, E3 §1 ("dominant sync idiom", 640-881 per frame)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrainPattern {
    /// WAIT_REG_MEM compare function `==`. // K4 §0 S4
    pub function: u32,
    /// The wait polls memory (not a register).
    pub memory_space: bool,
    /// AGC user-data markers, NOPs and fillers may sit between the release and the wait; any other
    /// packet breaks the pattern. // E3 §1
    pub allow_markers_between: bool,
}

pub const DRAIN: DrainPattern = DrainPattern {
    function: 3,
    memory_space: true,
    allow_markers_between: true,
};

/// Packet kinds the evidence never saw (7 frames, 3 scenes). The scan asserts on them: each one
/// that appears is counted and turned into an `Unsupported` op. Names are the stable packet names
/// of the PM4 decoder. // E3 §1 ("no multi-draw packets, no IB calls, no COND_EXEC, no
/// predication and no 14-dw branches"), K2 §2E (COND_EXEC predicate never written)
pub const EXPECTED_ABSENT: &[&str] = &[
    "COND_EXEC",                 // E3 §1, K2 §2E
    "SET_PREDICATION",           // E3 §1
    "INDIRECT_BUFFER(call)",     // E3 §1, K1 §3
    "INDIRECT_BUFFER(branch)",   // E3 §1
    "DRAW_INDIRECT_MULTI",       // E3 §1
    "DRAW_INDEX_INDIRECT_MULTI", // E3 §1
    "DRAW_INDEX_MULTI_INST",     // E3 §1
    "DRAW_INDEX_OFFSET_2",       // E3 §1
];

/// What the captures showed (not to be relied on at run time; for cross-checks and tests).
pub mod observed {
    /// The chunk pool in the captures: 216 x 128 KiB at this guest address. // E3 §2
    pub const POOL_GUEST_BASE: u64 = 0x0010_4ae0_0000;
    pub const POOL_BYTES: u64 = 0x1b0_0000;
    pub const POOL_CHUNKS: u64 = 216;
    pub const POOL_CHUNK_BYTES: u64 = 128 << 10;
    /// Most tail stubs (RELEASE_MEM + REWIND + chain) live in this range. // E3 §2
    pub const STUB_RANGE: (u64, u64) = (0x0010_4c90_0000, 0xa830_0000);
    /// Persistent indirect register tables live in this range (92-94% of uses). // E3 §2
    pub const TABLE_RANGE: (u64, u64) = (0x10_0000_0000, 0x4ae0_0000);
    /// Per-frame figures of the bench-world capture, frame 0. // E3 §1-§3
    pub const BENCH_F0_DRAWS_DISPATCHES: u64 = 9_827;
    pub const BENCH_F0_PACKETS: u64 = 55_647;
    pub const BENCH_F0_REG_WRITES: u64 = 166_701;
    pub const BENCH_F0_DRAW_INDIRECT: u64 = 4_164;
    pub const BENCH_F0_DRAINS: u64 = 881;
    pub const BENCH_F0_RT_CHANGES: u64 = 97;
    pub const BENCH_F0_SEGMENTS: u64 = 254;
}

/// The title facts the scan stage consumes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanProfile {
    /// The segment tail, if the title has one (validates the end-of-pipe label of each segment).
    pub tail: Option<TailPattern>,
    pub drain: DrainPattern,
    /// Packet names that must not appear.
    pub expected_absent: Vec<String>,
}

impl ScanProfile {
    /// This title's profile.
    pub fn title() -> Self {
        Self {
            tail: Some(TAIL),
            drain: DRAIN,
            expected_absent: EXPECTED_ABSENT.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    /// No title knowledge: no tail validation, the generic drain rule, nothing expected absent.
    pub fn generic() -> Self {
        Self {
            tail: None,
            drain: DRAIN,
            expected_absent: Vec::new(),
        }
    }
}

impl Default for ScanProfile {
    fn default() -> Self {
        Self::title()
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn pool_extent_takes_the_total_else_count_times_size() {
        assert_eq!(pool_extent(0x1000, 0x2000, 4, 0x100), Some((0x1000, 0x2000)));
        assert_eq!(pool_extent(0x1000, 0, 4, 0x100), Some((0x1000, 0x400)));
        assert_eq!(pool_extent(0, 0x2000, 4, 0x100), None);
        assert_eq!(pool_extent(0x1000, 0, 0, 0x100), None);
        assert_eq!(pool_extent(0x1000, 1 << 32, 0, 0), None);
    }
    use super::*;

    #[test]
    fn wrap_aware_compare() {
        assert!(timeline::reached(5, 5));
        assert!(timeline::reached(6, 5));
        assert!(!timeline::reached(4, 5));
        // Wrap across 2^56.
        let max = (1u64 << 56) - 1;
        assert!(timeline::reached(1, max));
        assert!(!timeline::reached(max, 1));
        assert_eq!(timeline::id(0x0300_0000_0000_0001), 3);
    }

    #[test]
    fn guest_addresses() {
        assert_eq!(guest(va::LABEL_ARRAY_PTR), 0x9_0E3B_F118);
        assert_eq!(
            ScanProfile::title().expected_absent.len(),
            EXPECTED_ABSENT.len()
        );
    }
}
