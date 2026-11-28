//! A log2 histogram (bucket i holds values in [2^(i-1), 2^i), bucket 0 holds 0).

use serde::Serialize;

pub const BUCKETS: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Hist {
    pub counts: Vec<u64>,
    pub max: u64,
    pub sum: u64,
    pub n: u64,
}

impl Default for Hist {
    fn default() -> Self {
        Self {
            counts: vec![0; BUCKETS],
            max: 0,
            sum: 0,
            n: 0,
        }
    }
}

pub fn bucket(v: u64) -> usize {
    ((64 - v.leading_zeros()) as usize).min(BUCKETS - 1)
}

/// Upper bound (exclusive) of bucket `i`.
pub fn bucket_limit(i: usize) -> u64 {
    if i >= 63 { u64::MAX } else { 1u64 << i }
}

impl Hist {
    pub fn add(&mut self, v: u64) {
        self.counts[bucket(v)] += 1;
        self.max = self.max.max(v);
        self.sum = self.sum.saturating_add(v);
        self.n += 1;
    }

    pub fn since(&self, earlier: &Hist) -> Hist {
        Hist {
            counts: self
                .counts
                .iter()
                .zip(&earlier.counts)
                .map(|(a, b)| a.saturating_sub(*b))
                .collect(),
            max: self.max,
            sum: self.sum.saturating_sub(earlier.sum),
            n: self.n.saturating_sub(earlier.n),
        }
    }

    /// The upper bound of the bucket holding quantile `q` (0..=1), 0 when empty.
    pub fn quantile(&self, q: f64) -> u64 {
        if self.n == 0 {
            return 0;
        }
        let want = ((self.n as f64) * q).ceil().max(1.0) as u64;
        let mut acc = 0;
        for (i, c) in self.counts.iter().enumerate() {
            acc += c;
            if acc >= want {
                return bucket_limit(i);
            }
        }
        bucket_limit(BUCKETS - 1)
    }

    pub fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum as f64 / self.n as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_and_quantiles() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(1), 1);
        assert_eq!(bucket(2), 2);
        assert_eq!(bucket(3), 2);
        assert_eq!(bucket(u64::MAX), BUCKETS - 1);
        let mut h = Hist::default();
        for v in [1, 1, 1, 100] {
            h.add(v);
        }
        assert_eq!(h.quantile(0.5), 2);
        assert_eq!(h.quantile(1.0), 128);
        assert_eq!(h.max, 100);
        let d = h.since(&Hist::default());
        assert_eq!(d.n, 4);
    }
}
