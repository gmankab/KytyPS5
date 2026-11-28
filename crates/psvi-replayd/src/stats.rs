//! Summary statistics for repeated measurements and A/B comparisons.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub n: usize,
    pub min: f64,
    pub median: f64,
    pub mean: f64,
    pub stddev: f64,
    pub max: f64,
}

pub fn summary(xs: &[f64]) -> Summary {
    if xs.is_empty() {
        return Summary::default();
    }
    let n = xs.len();
    let mean = xs.iter().sum::<f64>() / n as f64;
    let var = if n > 1 {
        xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64
    } else {
        0.0
    };
    Summary {
        n,
        min: xs.iter().copied().fold(f64::INFINITY, f64::min),
        median: median(xs),
        mean,
        stddev: var.sqrt(),
        max: xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    }
}

pub fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        (v[m - 1] + v[m]) / 2.0
    }
}

/// B relative to A: ratio of medians with a bootstrap 95% confidence interval.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    pub a: Summary,
    pub b: Summary,
    /// median(B) / median(A)
    pub ratio: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    /// The interval excludes 1.0.
    pub significant: bool,
}

/// Deterministic xorshift64* (fixed seed: same data -> same interval).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

pub fn compare(a: &[f64], b: &[f64]) -> Comparison {
    let (sa, sb) = (summary(a), summary(b));
    let ratio = sb.median / sa.median;
    let mut ratios = Vec::with_capacity(2000);
    if !a.is_empty() && !b.is_empty() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut ra = vec![0.0; a.len()];
        let mut rb = vec![0.0; b.len()];
        for _ in 0..2000 {
            for x in ra.iter_mut() {
                *x = a[rng.below(a.len())];
            }
            for x in rb.iter_mut() {
                *x = b[rng.below(b.len())];
            }
            ratios.push(median(&rb) / median(&ra));
        }
        ratios.sort_by(f64::total_cmp);
    }
    let (lo, hi) = if ratios.is_empty() {
        (f64::NAN, f64::NAN)
    } else {
        (ratios[50], ratios[1949])
    };
    Comparison {
        a: sa,
        b: sb,
        ratio,
        ci95_low: lo,
        ci95_high: hi,
        significant: lo > 1.0 || hi < 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_and_compare() {
        let s = summary(&[3.0, 1.0, 2.0]);
        assert_eq!((s.min, s.median, s.max, s.mean), (1.0, 2.0, 3.0, 2.0));
        let a: Vec<f64> = (0..20).map(|i| 100.0 + (i % 5) as f64).collect();
        let b: Vec<f64> = a.iter().map(|x| x * 1.5).collect();
        let c = compare(&a, &b);
        assert!((c.ratio - 1.5).abs() < 1e-9 && c.significant, "{c:?}");
        let same = compare(&a, &a);
        assert!(!same.significant && (same.ratio - 1.0).abs() < 1e-9);
        assert_eq!(compare(&a, &b), compare(&a, &b));
    }
}
