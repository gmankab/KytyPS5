//! Deterministic input data. Every dword is either a small integer (0..=255) or a float in
//! [-4, 4], chosen by a hash of (seed, stream, index): loop counts and indices derived from the
//! data stay small (a hang risk otherwise), float paths still see ordinary values.

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Word `index` of stream `seed`.
#[must_use]
pub fn word(seed: u64, index: u64) -> u32 {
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
            let w = word(7, i);
            assert!(w <= 255 || f32::from_bits(w).abs() <= 4.0);
        }
    }
}
