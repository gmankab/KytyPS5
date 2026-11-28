//! CPU implementation of exactly what the reference presenter does to a display buffer on its way
//! to the window image. It is the test oracle of the GPU path and documents the behaviour.
//!
//! Reference (KytyPS5, `graphics/presentation/window/swapchain.cpp`, `RecordPresentCommands`):
//! 1. the destination is cleared to black when the frame does not cover it (`FitAspect` rect
//!    smaller than the window) or there is no frame;
//! 2. sources that do not need conversion (`VideoOutSourceNeedsDraw` false) are copied with
//!    `vkCmdBlitImage(..., VK_FILTER_LINEAR)` from the whole source to the rect;
//! 3. the others are drawn with `gpu_video_out_overlay.frag` (linear clamp-to-edge sampler,
//!    full-screen triangle `gpu_blit_fs_triangle.vert`, viewport = rect) with blending
//!    `ONE, ONE_MINUS_SRC_ALPHA`; the main bus forces alpha to 1.
//!
//! Sampling follows the Vulkan rules for blits and linear filtering (texel centres at +0.5,
//! clamp to edge). Arithmetic is f32 as in the shader; unorm results round to nearest.

use ash::vk;

use crate::PresentError;
use crate::fit::{Filter, Rect, target_rect};
use crate::format::{SOURCE_LINEAR, SOURCE_PQ, needs_draw};
use crate::params::PresentParams;

/// A tightly packed image in CPU memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuImage {
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Bytes per pixel of the formats the presenter handles.
pub fn bytes_per_pixel(format: vk::Format) -> Option<usize> {
    use vk::Format as F;
    match format {
        F::R8G8B8A8_UNORM
        | F::B8G8R8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2R10G10B10_UNORM_PACK32 => Some(4),
        F::R16G16B16A16_SFLOAT => Some(8),
        _ => None,
    }
}

/// IEEE half to f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = (h >> 10) & 0x1f;
    let mant = f32::from(h & 0x3ff);
    match exp {
        0 => sign * mant * 2f32.powi(-24),
        31 => {
            if mant == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        e => sign * (1.0 + mant / 1024.0) * 2f32.powi(i32::from(e) - 15),
    }
}

/// f32 to IEEE half, round to nearest even (for building test inputs).
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1 << shift) - 1);
        let mut r = m >> shift;
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        r += 1;
    }
    sign | r as u16
}

impl CpuImage {
    pub fn new(
        format: vk::Format,
        width: u32,
        height: u32,
        data: Vec<u8>,
    ) -> Result<Self, PresentError> {
        let bpp = bytes_per_pixel(format).ok_or(PresentError::UnsupportedFormat(format))?;
        if data.len() != width as usize * height as usize * bpp {
            return Err(PresentError::Misuse(
                "image data size does not match the extent",
            ));
        }
        Ok(Self {
            format,
            width,
            height,
            data,
        })
    }

    /// RGBA in 0..1 (unorm) or as stored (float), per pixel.
    pub fn decode(&self) -> Vec<[f32; 4]> {
        use vk::Format as F;
        let bpp = bytes_per_pixel(self.format).unwrap_or(4);
        self.data
            .chunks_exact(bpp)
            .map(|p| match self.format {
                F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => {
                    [p[0], p[1], p[2], p[3]].map(|c| f32::from(c) / 255.0)
                }
                F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => {
                    [p[2], p[1], p[0], p[3]].map(|c| f32::from(c) / 255.0)
                }
                F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 => {
                    let w = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let lo = (w & 0x3ff) as f32 / 1023.0;
                    let mid = ((w >> 10) & 0x3ff) as f32 / 1023.0;
                    let hi = ((w >> 20) & 0x3ff) as f32 / 1023.0;
                    let a = (w >> 30) as f32 / 3.0;
                    if self.format == F::A2B10G10R10_UNORM_PACK32 {
                        [lo, mid, hi, a]
                    } else {
                        [hi, mid, lo, a]
                    }
                }
                F::R16G16B16A16_SFLOAT => {
                    let h = |i: usize| f16_to_f32(u16::from_le_bytes([p[2 * i], p[2 * i + 1]]));
                    [h(0), h(1), h(2), h(3)]
                }
                _ => [0.0; 4],
            })
            .collect()
    }

    /// Encodes RGBA values into `format` (unorm: clamp, round to nearest).
    pub fn encode(
        format: vk::Format,
        width: u32,
        height: u32,
        px: &[[f32; 4]],
    ) -> Result<Self, PresentError> {
        use vk::Format as F;
        let bpp = bytes_per_pixel(format).ok_or(PresentError::UnsupportedFormat(format))?;
        let un = |v: f32, max: f32| -> u32 {
            let v = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
            (v * max).round() as u32
        };
        let mut data = Vec::with_capacity(px.len() * bpp);
        for p in px {
            match format {
                F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => {
                    data.extend(p.iter().map(|&c| un(c, 255.0) as u8));
                }
                F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => {
                    data.extend([p[2], p[1], p[0], p[3]].iter().map(|&c| un(c, 255.0) as u8));
                }
                F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 => {
                    let (lo, hi) = if format == F::A2B10G10R10_UNORM_PACK32 {
                        (p[0], p[2])
                    } else {
                        (p[2], p[0])
                    };
                    let w = un(lo, 1023.0)
                        | (un(p[1], 1023.0) << 10)
                        | (un(hi, 1023.0) << 20)
                        | (un(p[3], 3.0) << 30);
                    data.extend_from_slice(&w.to_le_bytes());
                }
                F::R16G16B16A16_SFLOAT => {
                    for &c in p {
                        data.extend_from_slice(&f32_to_f16(c).to_le_bytes());
                    }
                }
                _ => return Err(PresentError::UnsupportedFormat(format)),
            }
        }
        Ok(Self {
            format,
            width,
            height,
            data,
        })
    }
}

/// Samples `src` (decoded, `w`x`h`) at unnormalized coordinates (u, v) with clamp to edge.
fn sample(src: &[[f32; 4]], w: u32, h: u32, u: f32, v: f32, filter: Filter) -> [f32; 4] {
    let at = |x: i64, y: i64| -> [f32; 4] {
        let x = x.clamp(0, i64::from(w) - 1) as usize;
        let y = y.clamp(0, i64::from(h) - 1) as usize;
        src[y * w as usize + x]
    };
    match filter {
        Filter::Nearest => at(u.floor() as i64, v.floor() as i64),
        Filter::Linear => {
            let fu = u - 0.5;
            let fv = v - 0.5;
            let i0 = fu.floor();
            let j0 = fv.floor();
            let a = fu - i0;
            let b = fv - j0;
            let (i0, j0) = (i0 as i64, j0 as i64);
            let t00 = at(i0, j0);
            let t10 = at(i0 + 1, j0);
            let t01 = at(i0, j0 + 1);
            let t11 = at(i0 + 1, j0 + 1);
            std::array::from_fn(|c| {
                (1.0 - a) * (1.0 - b) * t00[c]
                    + a * (1.0 - b) * t10[c]
                    + (1.0 - a) * b * t01[c]
                    + a * b * t11[c]
            })
        }
    }
}

fn clamp01(v: [f32; 3]) -> [f32; 3] {
    v.map(|c| c.clamp(0.0, 1.0))
}

/// `LinearToSrgb` (gpu_video_out_hdr10_to_sdr.inc).
pub fn linear_to_srgb(v: [f32; 3]) -> [f32; 3] {
    clamp01(v).map(|c| {
        if c > 0.003_130_8 {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        } else {
            c * 12.92
        }
    })
}

/// `LinearToPq` (gpu_video_out_overlay.frag).
pub fn linear_to_pq(v: [f32; 3]) -> [f32; 3] {
    clamp01(v).map(|c| {
        let p = c.powf(2610.0 / 16384.0);
        ((3424.0 / 4096.0 + (2413.0 / 128.0) * p) / (1.0 + (2392.0 / 128.0) * p))
            .powf(2523.0 / 32.0)
    })
}

/// GLSL `mat3(c0.x, c0.y, c0.z, c1.x, ...)` times a vector (column-major).
fn mat3_mul(cols: [[f32; 3]; 3], scale: f32, v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| scale * (cols[0][r] * v[0] + cols[1][r] * v[1] + cols[2][r] * v[2]))
}

/// `SdrToHdr10` (gpu_video_out_overlay.frag). Constants verbatim from the shader.
#[allow(clippy::excessive_precision)]
pub fn sdr_to_hdr10(rgb: [f32; 3], source_linear: bool) -> [f32; 3] {
    let rgb = clamp01(rgb);
    let linear = if source_linear {
        rgb
    } else {
        rgb.map(|c| {
            if c > 0.04045 {
                ((c + 0.055) / 1.055).powf(2.4)
            } else {
                c / 12.92
            }
        })
    };
    let to_2020 = [
        [0.627_404, 0.069_097, 0.016_391],
        [0.329_283, 0.919_540, 0.088_013],
        [0.043_313, 0.011_362, 0.895_595],
    ];
    linear_to_pq(mat3_mul(to_2020, 250.0 / 10000.0, linear))
}

/// `Hdr10ToSdr` (gpu_video_out_hdr10_to_sdr.inc). Constants verbatim from the shader.
#[allow(clippy::excessive_precision)]
pub fn hdr10_to_sdr(rgb: [f32; 3], source_linear: bool) -> [f32; 3] {
    let mut nits = rgb.map(|c| c.clamp(0.0, 10000.0));
    if !source_linear {
        nits = clamp01(rgb).map(|c| {
            let p = c.powf(32.0 / 2523.0);
            10000.0
                * ((p - 3424.0 / 4096.0).max(0.0) / (2413.0 / 128.0 - (2392.0 / 128.0) * p))
                    .powf(16384.0 / 2610.0)
        });
    }
    let to_709 = [
        [1.660_491, -0.124_550, -0.018_151],
        [-0.587_641, 1.132_900, -0.100_579],
        [-0.072_850, -0.008_349, 1.118_730],
    ];
    let mut lin = mat3_mul(to_709, 1.0 / 250.0, nits).map(|c| c.max(0.0));
    let knee = 0.75f32;
    let span = 1.0 - knee;
    let white = (10000.0 / 250.0 - knee) / span;
    let luma = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
    if luma > knee {
        let x = (luma - knee) / span;
        let f = (knee + span * x * (1.0 + x / (white * white)) / (1.0 + x)) / luma;
        lin = lin.map(|c| c * f);
    }
    linear_to_srgb(lin)
}

/// `main` of gpu_video_out_overlay.frag for one sampled value.
pub fn overlay_shader(mut s: [f32; 4], flags: u32) -> [f32; 4] {
    const HDR_TARGET: u32 = 2;
    const PQ_SOURCE: u32 = 4;
    if flags & 16 != 0 {
        s[3] = 1.0;
    }
    let premultiplied = flags & 1 != 0;
    let source_linear = flags & 8 != 0;
    let conversion = flags & (HDR_TARGET | PQ_SOURCE);
    let convert = conversion == HDR_TARGET || conversion == PQ_SOURCE || source_linear;
    let mut rgb = [s[0], s[1], s[2]];
    if convert && premultiplied {
        rgb = if s[3] > 0.0 {
            rgb.map(|c| c / s[3])
        } else {
            [0.0; 3]
        };
    }
    if conversion == HDR_TARGET {
        rgb = sdr_to_hdr10(rgb, source_linear);
    } else if conversion == PQ_SOURCE {
        rgb = hdr10_to_sdr(rgb, source_linear);
    } else if source_linear {
        rgb = if conversion == 0 {
            linear_to_srgb(rgb)
        } else {
            linear_to_pq(rgb.map(|c| c * (1.0 / 10000.0)))
        };
    }
    if !premultiplied || convert {
        rgb = rgb.map(|c| c * s[3]);
    }
    [rgb[0], rgb[1], rgb[2], s[3]]
}

/// The shader flags of a present (swapchain.cpp `DrawLayer`).
pub fn shader_flags(p: &PresentParams) -> u32 {
    u32::from(p.premultiplied_alpha)
        | if p.hdr_target { 2 } else { 0 }
        | (p.source_flags & (SOURCE_PQ | SOURCE_LINEAR))
        | if p.opaque { 16 } else { 0 }
}

/// The whole present step on the CPU: `src` into a new `dst_format` image of `dst_w`x`dst_h`.
pub fn present_cpu(
    src: &CpuImage,
    dst_format: vk::Format,
    dst_w: u32,
    dst_h: u32,
    p: &PresentParams,
) -> Result<CpuImage, PresentError> {
    present_cpu_biased(src, dst_format, dst_w, dst_h, p, (0.0, 0.0))
}

/// [`present_cpu`] with the sampling coordinates shifted by `bias` = (u, v) texels. With nearest
/// filtering a coordinate that lies exactly on a texel boundary may select either texel (the
/// choice depends on the implementation's sub-texel precision); comparing against the images for
/// small biases of either sign on each axis covers every choice.
pub fn present_cpu_biased(
    src: &CpuImage,
    dst_format: vk::Format,
    dst_w: u32,
    dst_h: u32,
    p: &PresentParams,
    bias: (f32, f32),
) -> Result<CpuImage, PresentError> {
    let rect = target_rect(p.mode, src.width, src.height, dst_w, dst_h);
    let decoded = src.decode();
    let draw = needs_draw(p.source_flags, p.hdr_target);
    let flags = shader_flags(p);
    let mut out = vec![[0.0f32; 4]; dst_w as usize * dst_h as usize];
    let su = src.width as f32 / rect.width as f32;
    let sv = src.height as f32 / rect.height as f32;
    for y in 0..rect.height {
        for x in 0..rect.width {
            let dx = rect.x + x as i32;
            let dy = rect.y + y as i32;
            if dx < 0 || dy < 0 || dx as u32 >= dst_w || dy as u32 >= dst_h {
                continue;
            }
            // Blit: the spec's scale factor (vkCmdBlitImage, "u_scaled = u_offset * scale_u").
            // Draw: the interpolated uv of the full-screen triangle at the pixel centre, times
            // the texture size. Both are the same real number; f32 rounding differs, and the PQ
            // curve amplifies a residue of 1e-7 into several LSB, so each follows its path.
            let (u, v) = if draw {
                (
                    (x as f32 + 0.5) / rect.width as f32 * src.width as f32,
                    (y as f32 + 0.5) / rect.height as f32 * src.height as f32,
                )
            } else {
                ((x as f32 + 0.5) * su, (y as f32 + 0.5) * sv)
            };
            let s = sample(
                &decoded,
                src.width,
                src.height,
                u + bias.0,
                v + bias.1,
                p.filter,
            );
            let o = &mut out[dy as usize * dst_w as usize + dx as usize];
            *o = if draw {
                // Blend ONE, ONE_MINUS_SRC_ALPHA over the cleared (zero) destination.
                let c = overlay_shader(s, flags);
                std::array::from_fn(|i| c[i] + o[i] * (1.0 - c[3]))
            } else {
                s
            };
        }
    }
    CpuImage::encode(dst_format, dst_w, dst_h, &out)
}

/// Largest per-channel difference between two images of one format, in LSBs of that format
/// (for float formats: in half-float ULPs of the stored values).
pub fn max_lsb_diff(a: &CpuImage, b: &CpuImage) -> Result<(u32, usize), PresentError> {
    if a.format != b.format || a.width != b.width || a.height != b.height {
        return Err(PresentError::Misuse(
            "compared images differ in format or extent",
        ));
    }
    use vk::Format as F;
    let mut worst = 0u32;
    let mut count = 0usize;
    let mut note = |d: u32| {
        if d > 0 {
            count += 1;
        }
        worst = worst.max(d);
    };
    match a.format {
        F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 => {
            for (x, y) in a.data.chunks_exact(4).zip(b.data.chunks_exact(4)) {
                let wx = u32::from_le_bytes([x[0], x[1], x[2], x[3]]);
                let wy = u32::from_le_bytes([y[0], y[1], y[2], y[3]]);
                let d = [0, 10, 20]
                    .iter()
                    .map(|s| ((wx >> s) & 0x3ff).abs_diff((wy >> s) & 0x3ff))
                    .chain([(wx >> 30).abs_diff(wy >> 30)])
                    .max()
                    .unwrap_or(0);
                note(d);
            }
        }
        F::R16G16B16A16_SFLOAT => {
            for (x, y) in a.data.chunks_exact(8).zip(b.data.chunks_exact(8)) {
                let d = (0..4)
                    .map(|i| {
                        let hx = u16::from_le_bytes([x[2 * i], x[2 * i + 1]]);
                        let hy = u16::from_le_bytes([y[2 * i], y[2 * i + 1]]);
                        u32::from(hx).abs_diff(u32::from(hy))
                    })
                    .max()
                    .unwrap_or(0);
                note(d);
            }
        }
        _ => {
            for (x, y) in a.data.chunks_exact(4).zip(b.data.chunks_exact(4)) {
                note(
                    (0..4)
                        .map(|i| u32::from(x[i].abs_diff(y[i])))
                        .max()
                        .unwrap_or(0),
                );
            }
        }
    }
    Ok((worst, count))
}

/// The rect a present covers (for callers that composite around it).
pub fn covered_rect(src: &CpuImage, dst_w: u32, dst_h: u32, p: &PresentParams) -> Rect {
    target_rect(p.mode, src.width, src.height, dst_w, dst_h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::ScaleMode;

    #[test]
    fn half_round_trip() {
        for v in [0.0f32, 1.0, -2.5, 0.333, 1000.0, 6.1e-5, 1e-7, 65504.0] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 6e-8, "{v} -> {back}");
        }
    }

    #[test]
    fn identity_copy_is_exact() {
        let data: Vec<u8> = (0..4 * 4 * 4).map(|i| (i * 7) as u8).collect();
        let src = CpuImage::new(vk::Format::R8G8B8A8_UNORM, 4, 4, data.clone()).unwrap();
        let p = PresentParams {
            mode: ScaleMode::Stretch,
            ..PresentParams::default()
        };
        let out = present_cpu(&src, vk::Format::R8G8B8A8_UNORM, 4, 4, &p).unwrap();
        assert_eq!(out.data, data);
        let bgra = present_cpu(&src, vk::Format::B8G8R8A8_UNORM, 4, 4, &p).unwrap();
        assert_eq!(bgra.data[0], data[2]);
    }

    #[test]
    fn pq_round_trip_is_close() {
        // Below the roll-off knee, SDR -> HDR10 (250-nit white) -> SDR is the identity.
        let pq = sdr_to_hdr10([0.5, 0.3, 0.1], false);
        let back = hdr10_to_sdr(pq, false);
        for (c, w) in back.iter().zip([0.5, 0.3, 0.1]) {
            assert!((c - w).abs() < 2e-3, "{back:?}");
        }
        // White is rolled off by the extended Reinhard curve.
        assert!(hdr10_to_sdr(sdr_to_hdr10([1.0; 3], false), false)[0] < 1.0);
        assert!(linear_to_srgb([0.0, 0.5, 1.0])[1] > 0.7);
    }

    #[test]
    fn letterbox_is_black() {
        let src = CpuImage::new(vk::Format::R8G8B8A8_UNORM, 2, 1, vec![255; 8]).unwrap();
        let out = present_cpu(
            &src,
            vk::Format::R8G8B8A8_UNORM,
            2,
            2,
            &PresentParams::default(),
        )
        .unwrap();
        assert_eq!(&out.data[..8], &[255; 8]);
        assert_eq!(&out.data[8..], &[0; 8]);
    }
}
