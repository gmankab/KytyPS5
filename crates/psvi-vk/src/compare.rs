//! Image comparison for golden tests: identical, max and mean difference, PSNR, diff image.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::error::VkError;

/// Result of comparing two RGBA8 images.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompareResult {
    pub width: u32,
    pub height: u32,
    pub identical: bool,
    /// Largest absolute channel difference.
    pub max_diff: u8,
    /// Mean absolute channel difference.
    pub mean_diff: f64,
    /// PSNR in dB over all channels (`f64::INFINITY` when identical).
    pub psnr: f64,
    /// Pixels with any channel different.
    pub differing_pixels: u64,
}

fn check(a: &[u8], b: &[u8], w: u32, h: u32) -> Result<usize, VkError> {
    let n = (w as usize)
        .checked_mul(h as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or(VkError::SizeMismatch("overflow".into()))?;
    if a.len() != n || b.len() != n {
        return Err(VkError::SizeMismatch(format!(
            "{}x{} needs {n} bytes, got {} and {}",
            w,
            h,
            a.len(),
            b.len()
        )));
    }
    Ok(n)
}

/// Compares two tightly packed RGBA8 images of `w` x `h`.
pub fn compare_rgba8(a: &[u8], b: &[u8], w: u32, h: u32) -> Result<CompareResult, VkError> {
    let n = check(a, b, w, h)?;
    let mut max = 0u8;
    let mut sum = 0u64;
    let mut sq = 0u64;
    let mut px = 0u64;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let mut any = false;
        for c in 0..4 {
            let d = pa[c].abs_diff(pb[c]);
            if d != 0 {
                any = true;
                max = max.max(d);
                sum += u64::from(d);
                sq += u64::from(d) * u64::from(d);
            }
        }
        px += u64::from(any);
    }
    let mean = if n == 0 { 0.0 } else { sum as f64 / n as f64 };
    let mse = if n == 0 { 0.0 } else { sq as f64 / n as f64 };
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    };
    Ok(CompareResult {
        width: w,
        height: h,
        identical: px == 0,
        max_diff: max,
        mean_diff: mean,
        psnr,
        differing_pixels: px,
    })
}

/// A diff image: per-channel absolute difference times `scale` (saturating), alpha 255.
pub fn diff_image_rgba8(a: &[u8], b: &[u8], w: u32, h: u32, scale: u8) -> Result<Vec<u8>, VkError> {
    let n = check(a, b, w, h)?;
    let mut out = vec![0u8; n];
    for ((o, pa), pb) in out
        .chunks_exact_mut(4)
        .zip(a.chunks_exact(4))
        .zip(b.chunks_exact(4))
    {
        for c in 0..3 {
            o[c] = pa[c].abs_diff(pb[c]).saturating_mul(scale);
        }
        o[3] = 255;
    }
    Ok(out)
}

/// Encodes RGBA8 as binary PPM (alpha dropped), for looking at failures.
#[must_use]
pub fn encode_ppm(rgba: &[u8], w: u32, h: u32) -> Vec<u8> {
    let mut v = format!("P6\n{w} {h}\n255\n").into_bytes();
    for p in rgba.chunks_exact(4) {
        v.extend_from_slice(&p[..3]);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_and_diff() {
        let a = vec![10u8; 16];
        let r = compare_rgba8(&a, &a, 2, 2).unwrap();
        assert!(r.identical && r.psnr.is_infinite() && r.max_diff == 0);
        let mut b = a.clone();
        b[5] = 20;
        let r = compare_rgba8(&a, &b, 2, 2).unwrap();
        assert!(!r.identical);
        assert_eq!(r.max_diff, 10);
        assert_eq!(r.differing_pixels, 1);
        assert!((r.mean_diff - 10.0 / 16.0).abs() < 1e-12);
        // MSE = 100/16 -> PSNR = 10 log10(65025 * 16 / 100)
        assert!((r.psnr - 10.0 * (65025.0f64 * 16.0 / 100.0).log10()).abs() < 1e-9);
        let d = diff_image_rgba8(&a, &b, 2, 2, 4).unwrap();
        assert_eq!(&d[4..8], &[0, 40, 0, 255]);
        assert!(compare_rgba8(&a, &b[..12], 2, 2).is_err());
        assert_eq!(&encode_ppm(&a, 2, 2)[..11], b"P6\n2 2\n255\n");
    }
}
