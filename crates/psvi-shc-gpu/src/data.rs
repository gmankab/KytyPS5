//! Deterministic input data: every dword a small integer (0..=63) from a hash of (seed, stream,
//! index), so loop counts and indices derived from the data stay small.
//!
//! History: the first version mixed in floats in [-4, 4]; their bit patterns read as integers are
//! about 1e9, and the stored reference module 7c457dbbf363997e (loop `i < user data word 0`) ran
//! 1e9 iterations and timed the gfx ring out (2026-11-29 13:10, ring reset). [`word_mixed`] keeps
//! that generator for programs proven to take no trip counts from their inputs.

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Word `index` of stream `seed` (0..=63).
#[must_use]
pub fn word(seed: u64, index: u64) -> u32 {
    (mix(mix(seed) ^ index) >> 8) as u32 & 63
}

/// Word `index` of stream `seed`: a small integer or a float in [-4, 4] (hang risk, see above).
#[must_use]
pub fn word_mixed(seed: u64, index: u64) -> u32 {
    let h = mix(mix(seed) ^ index);
    if h & 1 == 0 {
        ((h >> 8) & 0xff) as u32
    } else {
        let f = ((h >> 16) & 0xffff) as f32 / 65535.0 * 8.0 - 4.0;
        f.to_bits()
    }
}

/// `bytes` bytes (rounded down to dwords) of stream (`seed`, `stream`).
#[must_use]
pub fn fill(seed: u64, stream: u64, bytes: u64) -> Vec<u8> {
    let s = mix(seed ^ mix(stream.wrapping_add(1)));
    (0..bytes / 4).flat_map(|i| word(s, i).to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_bounded() {
        assert_eq!(fill(1, 2, 64), fill(1, 2, 64));
        assert_ne!(fill(1, 2, 64), fill(1, 3, 64));
        for i in 0..1000 {
            assert!(word(7, i) <= 63);
            let w = word_mixed(7, i);
            assert!(w <= 255 || f32::from_bits(w).abs() <= 4.0);
        }
    }
}
