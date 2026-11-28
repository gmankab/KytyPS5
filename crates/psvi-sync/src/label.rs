//! Label values: a 56-bit wrapping counter with the timeline id in the top byte [K4 §1].

/// Bits of the wrapping counter.
pub const LABEL_COUNTER_BITS: u32 = 56;
/// Mask of the counter part of a label value.
pub const LABEL_COUNTER_MASK: u64 = (1u64 << LABEL_COUNTER_BITS) - 1;
/// Sign bit of the 56-bit difference.
pub const LABEL_SIGN_BIT: u64 = 1u64 << (LABEL_COUNTER_BITS - 1);

/// The guest's wait predicate, exactly as the guest evaluates it: reached iff
/// `((label - target) & (1 << 55)) == 0`. With equal id bytes this is a wrap-aware signed
/// `label >= target` on the 56-bit counter, so any later value satisfies an earlier target.
#[inline]
#[must_use]
pub fn label_reached(label: u64, target: u64) -> bool {
    label.wrapping_sub(target) & LABEL_SIGN_BIT == 0
}

/// The timeline id (top byte; 0 for graphics).
#[inline]
#[must_use]
pub fn label_id(value: u64) -> u8 {
    (value >> LABEL_COUNTER_BITS) as u8
}

/// The 56-bit counter part.
#[inline]
#[must_use]
pub fn label_counter(value: u64) -> u64 {
    value & LABEL_COUNTER_MASK
}

/// Builds a label value from an id and a counter (the counter is masked to 56 bits).
#[inline]
#[must_use]
pub fn make_label(id: u8, counter: u64) -> u64 {
    (u64::from(id) << LABEL_COUNTER_BITS) | (counter & LABEL_COUNTER_MASK)
}

/// The next value the guest hands out: counter + 1 modulo 2^56, id unchanged.
#[inline]
#[must_use]
pub fn next_label(value: u64) -> u64 {
    (value & !LABEL_COUNTER_MASK) | (value.wrapping_add(1) & LABEL_COUNTER_MASK)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_order() {
        assert!(label_reached(5, 5));
        assert!(label_reached(6, 5));
        assert!(!label_reached(4, 5));
    }

    #[test]
    fn wraparound() {
        let max = make_label(0, LABEL_COUNTER_MASK);
        let zero = next_label(max);
        assert_eq!(zero, 0);
        assert!(label_reached(zero, max), "wrapped value is ahead");
        assert!(!label_reached(max, zero));
        let a = make_label(3, LABEL_COUNTER_MASK - 10);
        let b = make_label(3, 20);
        assert!(label_reached(b, a));
        assert!(!label_reached(a, b));
        assert_eq!(label_id(next_label(make_label(3, LABEL_COUNTER_MASK))), 3);
    }

    #[test]
    fn half_range_boundary() {
        // Exactly 2^55 ahead is "behind" (sign bit set); 2^55 - 1 ahead is ahead.
        let t = make_label(0, 100);
        assert!(label_reached(make_label(0, 100 + LABEL_SIGN_BIT - 1), t));
        assert!(!label_reached(make_label(0, 100 + LABEL_SIGN_BIT), t));
    }

    #[test]
    fn exhaustive_small_window_matches_reference() {
        // Reference: signed 56-bit difference >= 0.
        let reference = |l: u64, t: u64| {
            let d = l.wrapping_sub(t) & LABEL_COUNTER_MASK;
            d < LABEL_SIGN_BIT
        };
        let bases = [
            0u64,
            1,
            LABEL_SIGN_BIT - 2,
            LABEL_SIGN_BIT,
            LABEL_COUNTER_MASK - 3,
        ];
        for id in [0u8, 1, 0xff] {
            for &b in &bases {
                for i in 0..8u64 {
                    for j in 0..8u64 {
                        let l = make_label(id, b.wrapping_add(i));
                        let t = make_label(id, b.wrapping_add(j));
                        assert_eq!(label_reached(l, t), reference(l, t), "{l:#x} {t:#x}");
                    }
                }
            }
        }
    }
}
