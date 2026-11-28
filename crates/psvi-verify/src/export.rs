//! Viewable exports: tone-mapped RGB8 renderings of any supported format, diff images and
//! side-by-side PNGs (reference | ours | diff).
//!
//! Tone mapping: normalised data as is (sRGB data stays encoded); float data
//! `v * exposure / (1 + v * exposure)` then gamma 1/2.2; integer and stencil data stretched
//! between the image's min and max code; depth stretched between its 1st and 99th percentile;
//! compressed blocks grey. One channel shows as grey, two as red/green.

use crate::Error;
use crate::compare::{ImageRef, Tolerance};
use crate::texel::{Class, TexelFormat};
use std::path::Path;

/// An RGB8 picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb8 {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl Rgb8 {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0; width as usize * height as usize * 3],
        }
    }

    fn put(&mut self, x: u32, y: u32, c: [u8; 3]) {
        let o = (y as usize * self.width as usize + x as usize) * 3;
        if let Some(p) = self.data.get_mut(o..o + 3) {
            p.copy_from_slice(&c);
        }
    }

    /// Writes a PNG.
    pub fn write_png(&self, path: &Path) -> Result<(), Error> {
        let f = std::fs::File::create(path)
            .map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))?;
        let mut enc = png::Encoder::new(
            std::io::BufWriter::new(f),
            self.width.max(1),
            self.height.max(1),
        );
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc
            .write_header()
            .map_err(|e| Error::Invalid(format!("png: {e}")))?;
        let empty = vec![0u8; 3];
        w.write_image_data(if self.data.is_empty() {
            &empty
        } else {
            &self.data
        })
        .map_err(|e| Error::Invalid(format!("png: {e}")))
    }

    /// Pictures side by side with a 4-pixel separator.
    pub fn hconcat(parts: &[&Rgb8]) -> Rgb8 {
        let gap = 4;
        let w =
            parts.iter().map(|p| p.width).sum::<u32>() + gap * parts.len().saturating_sub(1) as u32;
        let h = parts.iter().map(|p| p.height).max().unwrap_or(0);
        let mut out = Rgb8::new(w, h);
        out.data.iter_mut().for_each(|b| *b = 40);
        let mut x0 = 0;
        for p in parts {
            for y in 0..p.height {
                let src = &p.data[(y * p.width * 3) as usize..((y + 1) * p.width * 3) as usize];
                let o = ((y * w + x0) * 3) as usize;
                out.data[o..o + src.len()].copy_from_slice(src);
            }
            x0 += p.width + gap;
        }
        out
    }
}

/// Tone-mapping parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneMap {
    pub exposure: f64,
    /// Keep every `step`-th pixel in x and y (downscale for 4K targets).
    pub step: u32,
}

impl Default for ToneMap {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            step: 1,
        }
    }
}

fn texel_dims(img: &ImageRef<'_>, f: &TexelFormat) -> (u32, u32) {
    (img.width.div_ceil(f.block), img.height.div_ceil(f.block))
}

/// Value range per channel over a plane (for integer / depth stretching).
fn ranges(img: &ImageRef<'_>, f: &TexelFormat, plane: u32, step: u32) -> [(f64, f64); 4] {
    let (bw, bh) = texel_dims(img, f);
    let mut r = [(f64::INFINITY, f64::NEG_INFINITY); 4];
    if f.class == Class::Depth {
        let mut v: Vec<f64> = Vec::new();
        for y in (0..bh).step_by(step as usize) {
            for x in (0..bw).step_by(step as usize) {
                let t = f.decode(img.texel(f, plane, x, y));
                if t.value[0].is_finite() {
                    v.push(t.value[0]);
                }
            }
        }
        if !v.is_empty() {
            v.sort_by(f64::total_cmp);
            let lo = v[v.len() / 100];
            let hi = v[(v.len() * 99 / 100).saturating_sub(1).max(v.len() / 100)];
            r[0] = if hi > lo {
                (lo, hi)
            } else {
                (v[0], v[v.len() - 1])
            };
        }
        return r;
    }
    for y in (0..bh).step_by(step as usize) {
        for x in (0..bw).step_by(step as usize) {
            let t = f.decode(img.texel(f, plane, x, y));
            for (i, rr) in r.iter_mut().enumerate().take(t.n) {
                if t.value[i].is_finite() {
                    rr.0 = rr.0.min(t.value[i]);
                    rr.1 = rr.1.max(t.value[i]);
                }
            }
        }
    }
    r
}

fn map_value(class: Class, v: f64, range: (f64, f64), exposure: f64) -> u8 {
    if v.is_nan() {
        return 255;
    }
    let u = match class {
        Class::Norm => v.clamp(0.0, 1.0),
        Class::Float => {
            let x = (v * exposure).max(0.0);
            if x.is_infinite() {
                1.0
            } else {
                (x / (1.0 + x)).powf(1.0 / 2.2)
            }
        }
        Class::Int | Class::Stencil | Class::Depth => {
            if range.1 > range.0 {
                ((v - range.0) / (range.1 - range.0)).clamp(0.0, 1.0)
            } else if v != 0.0 {
                1.0
            } else {
                0.0
            }
        }
        Class::Block => 0.5,
    };
    (u * 255.0 + 0.5) as u8
}

/// Renders one plane of `img` (layer * depth + slice) as RGB8.
pub fn to_rgb8(img: &ImageRef<'_>, plane: u32, tm: ToneMap) -> Result<Rgb8, Error> {
    let f = img.validate()?;
    let step = tm.step.max(1);
    let (bw, bh) = texel_dims(img, &f);
    let (ow, oh) = (bw.div_ceil(step), bh.div_ceil(step));
    let mut out = Rgb8::new(ow, oh);
    if plane >= img.planes() {
        return Err(Error::Invalid(format!("plane {plane} of {}", img.planes())));
    }
    let rg = ranges(img, &f, plane, step);
    for (oy, y) in (0..bh).step_by(step as usize).enumerate() {
        for (ox, x) in (0..bw).step_by(step as usize).enumerate() {
            let c = if f.class == Class::Block {
                [128, 128, 128]
            } else {
                let t = f.decode(img.texel(&f, plane, x, y));
                let m = |i: usize| map_value(f.class, t.value[i], rg[i], tm.exposure);
                match t.n {
                    0 => [0, 0, 0],
                    1 => {
                        let g = m(0);
                        [g, g, g]
                    }
                    2 => [m(0), m(1), 0],
                    _ => {
                        // Channel order is R, G, B by letter for every table entry.
                        [m(0), m(1), m(2)]
                    }
                }
            };
            out.put(ox as u32, oy as u32, c);
        }
    }
    Ok(out)
}

/// Diff picture: texels outside `tol` in red (brighter = larger relative difference), texels
/// that differ within tolerance in yellow, equal texels as the dimmed reference luminance.
pub fn diff_rgb8(
    golden: &ImageRef<'_>,
    ours: &ImageRef<'_>,
    plane: u32,
    tol: Tolerance,
    tm: ToneMap,
) -> Result<Rgb8, Error> {
    // Same validation as compare (format and extent).
    let r = crate::compare::compare(golden, ours, Tolerance::Exact)?;
    let f = golden.validate()?;
    let base = to_rgb8(golden, plane, tm)?;
    let step = tm.step.max(1);
    let (bw, bh) = texel_dims(golden, &f);
    let mut out = base.clone();
    for p in out.data.iter_mut() {
        *p /= 4;
    }
    if r.identical() {
        return Ok(out);
    }
    for (oy, y) in (0..bh).step_by(step as usize).enumerate() {
        for (ox, x) in (0..bw).step_by(step as usize).enumerate() {
            let a = golden.texel(&f, plane, x, y);
            let b = ours.texel(&f, plane, x, y);
            if a == b {
                continue;
            }
            let one = |tol: Tolerance| -> Result<bool, Error> {
                let ia = ImageRef::packed(golden.format, golden.aspect, f.block, f.block, a)?;
                let ib = ImageRef::packed(golden.format, golden.aspect, f.block, f.block, b)?;
                Ok(crate::compare::compare(&ia, &ib, tol)?.within_tolerance())
            };
            let c = if one(tol)? {
                [200, 200, 0]
            } else {
                let ta = f.decode(a);
                let tb = f.decode(b);
                let mut rel: f64 = 0.0;
                for i in 0..ta.n {
                    let d = (ta.value[i] - tb.value[i]).abs();
                    let s = ta.value[i].abs().max(tb.value[i].abs()).max(1e-6);
                    rel = rel.max(if d.is_finite() { d / s } else { 1.0 });
                }
                let k = (96.0 + 159.0 * rel.clamp(0.0, 1.0).sqrt()) as u8;
                [k, 0, 0]
            };
            out.put(ox as u32, oy as u32, c);
        }
    }
    Ok(out)
}

/// Writes `reference | ours | diff` of one plane as a PNG.
pub fn write_side_by_side(
    path: &Path,
    golden: &ImageRef<'_>,
    ours: &ImageRef<'_>,
    plane: u32,
    tol: Tolerance,
    tm: ToneMap,
) -> Result<(), Error> {
    let a = to_rgb8(golden, plane, tm)?;
    let b = to_rgb8(ours, plane, tm)?;
    let d = diff_rgb8(golden, ours, plane, tol, tm)?;
    Rgb8::hconcat(&[&a, &b, &d]).write_png(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_trace::Aspect;

    #[test]
    fn renders_and_diffs() {
        let a: Vec<u8> = (0..8 * 4)
            .flat_map(|i| [i as u8 * 8, 0, 255, 255])
            .collect();
        let mut b = a.clone();
        b[4 * 5] ^= 0x40;
        b[4 * 6] ^= 0x01;
        let ia = ImageRef::packed(37, Aspect::Color, 8, 4, &a).unwrap();
        let ib = ImageRef::packed(37, Aspect::Color, 8, 4, &b).unwrap();
        let p = to_rgb8(&ia, 0, ToneMap::default()).unwrap();
        assert_eq!((p.width, p.height), (8, 4));
        assert_eq!(&p.data[3..6], &[8, 0, 255]);
        let d = diff_rgb8(&ia, &ib, 0, Tolerance::Lsb1, ToneMap::default()).unwrap();
        assert!(d.data[5 * 3] > 90 && d.data[5 * 3 + 1] == 0);
        assert_eq!(&d.data[6 * 3..6 * 3 + 3], &[200, 200, 0]);
        let s = ToneMap {
            step: 2,
            ..Default::default()
        };
        assert_eq!(to_rgb8(&ia, 0, s).unwrap().width, 4);
        let dir = std::env::temp_dir().join(format!("psvi-verify-export-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write_side_by_side(
            &dir.join("x.png"),
            &ia,
            &ib,
            0,
            Tolerance::Exact,
            ToneMap::default(),
        )
        .unwrap();
        let png = std::fs::read(dir.join("x.png")).unwrap();
        assert_eq!(&png[1..4], b"PNG");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn float_depth_int_tonemaps() {
        let h: Vec<u8> = [0.0f32, 1.0, 1e9, f32::NAN]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let p = to_rgb8(
            &ImageRef::packed(100, Aspect::Color, 4, 1, &h).unwrap(),
            0,
            ToneMap::default(),
        )
        .unwrap();
        assert_eq!(p.data[0], 0);
        assert!(p.data[3] > 150 && p.data[3] < 255);
        assert_eq!(p.data[9], 255);
        let d: Vec<u8> = (0..100u16).flat_map(|v| (v * 600).to_le_bytes()).collect();
        let p = to_rgb8(
            &ImageRef::packed(124, Aspect::Depth, 100, 1, &d).unwrap(),
            0,
            ToneMap::default(),
        )
        .unwrap();
        assert_eq!(p.data[0], 0);
        assert_eq!(p.data[99 * 3], 255);
        let u: Vec<u8> = [5u32, 10].iter().flat_map(|v| v.to_le_bytes()).collect();
        let p = to_rgb8(
            &ImageRef::packed(98, Aspect::Color, 2, 1, &u).unwrap(),
            0,
            ToneMap::default(),
        )
        .unwrap();
        assert_eq!((p.data[0], p.data[3]), (0, 255));
    }
}
