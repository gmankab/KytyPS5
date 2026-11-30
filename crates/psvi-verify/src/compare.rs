//! Image comparison for every format of the golden set, with named tolerance presets.

use crate::Error;
use crate::texel::{Class, TexelFormat, texel_format};
use psvi_trace::{Aspect, TexelLayout};
use serde::{Deserialize, Serialize};

/// A borrowed image: host-format texels, tightly packed rows as in golden / GPU-state data.
#[derive(Clone, Copy, Debug)]
pub struct ImageRef<'a> {
    /// `VkFormat` of the data.
    pub format: u32,
    pub aspect: Aspect,
    pub width: u32,
    pub height: u32,
    /// Depth slices per layer.
    pub depth: u32,
    pub layers: u32,
    pub row_bytes: u32,
    pub data: &'a [u8],
}

impl<'a> ImageRef<'a> {
    /// An image with the layout of a golden target / GPU-state subresource.
    pub fn from_layout(format: u32, aspect: Aspect, l: &TexelLayout, data: &'a [u8]) -> Self {
        Self {
            format,
            aspect,
            width: l.width,
            height: l.height,
            depth: l.depth.max(1),
            layers: l.layers.max(1),
            row_bytes: l.row_bytes,
            data,
        }
    }

    /// A tightly packed single-layer image.
    pub fn packed(
        format: u32,
        aspect: Aspect,
        width: u32,
        height: u32,
        data: &'a [u8],
    ) -> Result<Self, Error> {
        let f = fmt_of(format, aspect)?;
        Ok(Self {
            format,
            aspect,
            width,
            height,
            depth: 1,
            layers: 1,
            row_bytes: width.div_ceil(f.block) * f.bytes,
            data,
        })
    }

    pub fn texel_format(&self) -> Result<TexelFormat, Error> {
        fmt_of(self.format, self.aspect)
    }

    /// Planes (layers x depth slices).
    pub fn planes(&self) -> u32 {
        self.layers.max(1) * self.depth.max(1)
    }

    fn rows(&self, f: &TexelFormat) -> u32 {
        self.height.div_ceil(f.block)
    }

    /// Checks that the data covers the layout.
    pub fn validate(&self) -> Result<TexelFormat, Error> {
        let f = self.texel_format()?;
        let min_row = u64::from(self.width.div_ceil(f.block)) * u64::from(f.bytes);
        if u64::from(self.row_bytes) < min_row {
            return Err(Error::Invalid(format!(
                "row_bytes {} < {} for width {}",
                self.row_bytes, min_row, self.width
            )));
        }
        let need = u64::from(self.row_bytes) * u64::from(self.rows(&f)) * u64::from(self.planes());
        if (self.data.len() as u64) < need {
            return Err(Error::Invalid(format!(
                "image data {} bytes, layout needs {need}",
                self.data.len()
            )));
        }
        Ok(f)
    }

    /// Bytes of texel (x, y) (block coordinates for block formats) of `plane`.
    pub fn texel(&self, f: &TexelFormat, plane: u32, x: u32, y: u32) -> &'a [u8] {
        let rows = u64::from(self.rows(f));
        let off = (u64::from(plane) * rows + u64::from(y)) * u64::from(self.row_bytes)
            + u64::from(x) * u64::from(f.bytes);
        let o = off as usize;
        self.data.get(o..o + f.bytes as usize).unwrap_or(&[])
    }
}

fn fmt_of(format: u32, aspect: Aspect) -> Result<TexelFormat, Error> {
    texel_format(format, aspect)
        .ok_or_else(|| Error::Invalid(format!("format {format} ({}) not supported", aspect.name())))
}

/// Tolerance presets. Each is named so reports and ratchet files can say which one decided.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "preset", rename_all = "snake_case")]
pub enum Tolerance {
    /// Byte-identical texels.
    Exact,
    /// Every channel within one representable step (integer code ±1; floats ±1 ulp of their
    /// own width, small floats included). Block formats: exact.
    Lsb1,
    /// Float epsilon: |a - b| <= abs + rel * max(|a|, |b|) on channel values (normalised
    /// values for unorm/snorm, codes for integer formats, which therefore need an abs >= 1 to
    /// allow any difference). NaN equals NaN; infinities must match.
    FloatEps { rel: f64, abs: f64 },
}

impl Tolerance {
    /// Default float epsilon (half-float-ish: 2^-10 relative, 2^-14 absolute).
    pub const FLOAT_DEFAULT: Self = Self::FloatEps {
        rel: 1.0 / 1024.0,
        abs: 1.0 / 16384.0,
    };

    pub fn name(&self) -> String {
        match self {
            Self::Exact => "exact".into(),
            Self::Lsb1 => "lsb1".into(),
            Self::FloatEps { rel, abs } => format!("float-eps(rel {rel:e}, abs {abs:e})"),
        }
    }

    /// Parses `exact`, `lsb1`, `float` (default epsilon) or `float:<rel>:<abs>`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "exact" => Some(Self::Exact),
            "lsb1" | "1lsb" | "lsb" => Some(Self::Lsb1),
            "float" | "float-eps" => Some(Self::FLOAT_DEFAULT),
            _ => {
                let rest = s.strip_prefix("float:")?;
                let (r, a) = rest.split_once(':')?;
                Some(Self::FloatEps {
                    rel: r.parse().ok()?,
                    abs: a.parse().ok()?,
                })
            }
        }
    }

    /// The preset a format class gets by default in pass reports: exact for integer, stencil
    /// and block data, 1 LSB for normalised and depth-unorm data, float epsilon for float data.
    pub fn default_for(class: Class) -> Self {
        match class {
            Class::Int | Class::Stencil | Class::Block => Self::Exact,
            Class::Norm => Self::Lsb1,
            Class::Float | Class::Depth => Self::FLOAT_DEFAULT,
        }
    }
}

/// Per-channel statistics.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChannelStats {
    pub letter: char,
    /// Largest |a - b| in channel values (NaN-vs-number counts as infinity).
    pub max_diff: f64,
    pub mean_diff: f64,
    /// Largest distance in representable steps (codes).
    pub max_steps: u128,
}

/// Axis-aligned box of differing texels (inclusive), with the plane range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BBox {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    pub plane0: u32,
    pub plane1: u32,
}

/// Result of comparing two images.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompareResult {
    pub format: u32,
    pub format_name: String,
    pub width: u32,
    pub height: u32,
    pub planes: u32,
    pub tolerance: Tolerance,
    pub texels: u64,
    /// Texels whose bytes differ at all.
    pub texels_not_identical: u64,
    /// Texels outside the tolerance.
    pub texels_failing: u64,
    pub bbox: Option<BBox>,
    /// First failing texel (plane, x, y) in scan order.
    pub first: Option<(u32, u32, u32)>,
    pub channels: Vec<ChannelStats>,
    /// PSNR in dB over all channels (infinite when identical). Peak: 1 for normalised and
    /// depth-unorm data, the code range for integer data, the largest finite |reference value|
    /// for float data.
    pub psnr: f64,
}

impl CompareResult {
    pub fn within_tolerance(&self) -> bool {
        self.texels_failing == 0
    }
    pub fn identical(&self) -> bool {
        self.texels_not_identical == 0
    }

    /// One-line human summary.
    pub fn summary(&self) -> String {
        if self.identical() {
            return format!(
                "identical ({} {}x{}x{})",
                self.format_name, self.width, self.height, self.planes
            );
        }
        let ch: Vec<String> = self
            .channels
            .iter()
            .map(|c| {
                format!(
                    "{} max {:.4} mean {:.2e} ({} steps)",
                    c.letter, c.max_diff, c.mean_diff, c.max_steps
                )
            })
            .collect();
        let bb = self.bbox.map_or(String::new(), |b| {
            format!(
                ", box x {}..{} y {}..{}{}",
                b.x0,
                b.x1,
                b.y0,
                b.y1,
                if self.planes > 1 {
                    format!(" planes {}..{}", b.plane0, b.plane1)
                } else {
                    String::new()
                }
            )
        });
        format!(
            "{} {}/{} texels outside {} ({} not identical){bb}, PSNR {:.2} dB; {}",
            if self.within_tolerance() {
                "within tolerance:"
            } else {
                "DIFFERS:"
            },
            self.texels_failing,
            self.texels,
            self.tolerance.name(),
            self.texels_not_identical,
            self.psnr,
            ch.join("; ")
        )
    }
}

fn within(tol: &Tolerance, i: usize, a: &crate::texel::Texel, b: &crate::texel::Texel) -> bool {
    let steps = (a.code[i] - b.code[i]).unsigned_abs();
    match tol {
        Tolerance::Exact => steps == 0 && a.nan[i] == b.nan[i],
        Tolerance::Lsb1 => {
            if a.nan[i] || b.nan[i] {
                return a.nan[i] && b.nan[i];
            }
            steps <= 1
        }
        Tolerance::FloatEps { rel, abs } => {
            let (x, y) = (a.value[i], b.value[i]);
            if x.is_nan() || y.is_nan() {
                return x.is_nan() && y.is_nan();
            }
            if x.is_infinite() || y.is_infinite() {
                return x == y;
            }
            (x - y).abs() <= abs + rel * x.abs().max(y.abs())
        }
    }
}

/// Compares `ours` against the reference `golden` under `tol`. Both must have the same
/// format, aspect and extent.
pub fn compare(
    golden: &ImageRef<'_>,
    ours: &ImageRef<'_>,
    tol: Tolerance,
) -> Result<CompareResult, Error> {
    let f = golden.validate()?;
    let g = ours.validate()?;
    if f != g {
        return Err(Error::Invalid(format!(
            "format differs: reference {} ({}), ours {} ({})",
            f.name, f.vk, g.name, g.vk
        )));
    }
    if (golden.width, golden.height, golden.planes()) != (ours.width, ours.height, ours.planes()) {
        return Err(Error::Invalid(format!(
            "extent differs: reference {}x{}x{}, ours {}x{}x{}",
            golden.width,
            golden.height,
            golden.planes(),
            ours.width,
            ours.height,
            ours.planes()
        )));
    }
    let bw = golden.width.div_ceil(f.block);
    let bh = golden.height.div_ceil(f.block);
    let n = f.channels.len().min(4);
    let mut sum = [0f64; 4];
    let mut maxd = [0f64; 4];
    let mut maxs = [0u128; 4];
    let mut sq = 0f64;
    let mut peak = 0f64;
    let mut not_identical = 0u64;
    let mut failing = 0u64;
    let mut bbox: Option<BBox> = None;
    let mut first = None;
    let row_cmp_len = (bw * f.bytes) as usize;
    for plane in 0..golden.planes() {
        for y in 0..bh {
            // Rows are compared whole first (fast path for identical rows).
            let rows = u64::from(bh);
            let oa =
                ((u64::from(plane) * rows + u64::from(y)) * u64::from(golden.row_bytes)) as usize;
            let ob =
                ((u64::from(plane) * rows + u64::from(y)) * u64::from(ours.row_bytes)) as usize;
            let row_a = &golden.data[oa..oa + row_cmp_len];
            let row_b = &ours.data[ob..ob + row_cmp_len];
            if f.class == Class::Float || f.class == Class::Depth {
                // Peak needs every reference value even on identical rows.
                for x in 0..bw {
                    let ta = f.decode(&row_a[(x * f.bytes) as usize..]);
                    for &v in ta.value.iter().take(n) {
                        if v.is_finite() {
                            peak = peak.max(v.abs());
                        }
                    }
                }
            }
            if row_a == row_b {
                continue;
            }
            for x in 0..bw {
                let xa = &row_a[(x * f.bytes) as usize..((x + 1) * f.bytes) as usize];
                let xb = &row_b[(x * f.bytes) as usize..((x + 1) * f.bytes) as usize];
                if xa == xb {
                    continue;
                }
                not_identical += 1;
                let fail = if f.class == Class::Block {
                    true
                } else {
                    let ta = f.decode(xa);
                    let tb = f.decode(xb);
                    let mut fail = false;
                    for i in 0..n {
                        let d = if ta.nan[i] != tb.nan[i] {
                            f64::INFINITY
                        } else if ta.nan[i] || ta.value[i] == tb.value[i] {
                            0.0
                        } else {
                            (ta.value[i] - tb.value[i]).abs()
                        };
                        let d = if d.is_nan() { f64::INFINITY } else { d };
                        sum[i] += if d.is_finite() { d } else { 0.0 };
                        maxd[i] = maxd[i].max(d);
                        maxs[i] = maxs[i].max((ta.code[i] - tb.code[i]).unsigned_abs());
                        if d.is_finite() {
                            let scale = match f.class {
                                Class::Int | Class::Stencil => {
                                    let bits = f.channels[i].bits.min(63);
                                    ((1u64 << bits) - 1) as f64
                                }
                                _ => 1.0,
                            };
                            sq += (d / scale) * (d / scale);
                        } else {
                            sq += 1.0;
                        }
                        if !within(&tol, i, &ta, &tb) {
                            fail = true;
                        }
                    }
                    fail
                };
                if fail {
                    failing += 1;
                    if first.is_none() {
                        first = Some((plane, x, y));
                    }
                    let (px, py) = (x * f.block, y * f.block);
                    bbox = Some(match bbox {
                        None => BBox {
                            x0: px,
                            y0: py,
                            x1: px,
                            y1: py,
                            plane0: plane,
                            plane1: plane,
                        },
                        Some(b) => BBox {
                            x0: b.x0.min(px),
                            y0: b.y0.min(py),
                            x1: b.x1.max(px),
                            y1: b.y1.max(py),
                            plane0: b.plane0.min(plane),
                            plane1: b.plane1.max(plane),
                        },
                    });
                }
            }
        }
    }
    let texels = u64::from(bw) * u64::from(bh) * u64::from(golden.planes());
    let samples = (texels * n.max(1) as u64) as f64;
    let peak = match f.class {
        Class::Float | Class::Depth
            if f.channels.first().is_some_and(|c| {
                c.num == crate::texel::Num::Sfloat
                    || c.num == crate::texel::Num::Ufloat
                    || c.num == crate::texel::Num::SharedExp
            }) =>
        {
            peak.max(1e-6)
        }
        _ => 1.0,
    };
    let mse = sq / samples.max(1.0);
    let psnr = if not_identical == 0 || mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (peak * peak / mse).log10()
    };
    let channels = f
        .channels
        .iter()
        .take(4)
        .enumerate()
        .map(|(i, c)| ChannelStats {
            letter: c.letter,
            max_diff: maxd[i],
            mean_diff: sum[i] / (texels.max(1) as f64),
            max_steps: maxs[i],
        })
        .collect();
    Ok(CompareResult {
        format: f.vk,
        format_name: f.name.into(),
        width: golden.width,
        height: golden.height,
        planes: golden.planes(),
        tolerance: tol,
        texels,
        texels_not_identical: not_identical,
        texels_failing: failing,
        bbox,
        first,
        channels,
        psnr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(format: u32, w: u32, h: u32, data: &[u8]) -> ImageRef<'_> {
        ImageRef::packed(format, Aspect::Color, w, h, data).unwrap()
    }

    #[test]
    fn identical_and_lsb() {
        let a: Vec<u8> = (0..4 * 4 * 4).map(|i| i as u8).collect();
        let mut b = a.clone();
        let r = compare(&img(37, 4, 4, &a), &img(37, 4, 4, &b), Tolerance::Exact).unwrap();
        assert!(r.identical() && r.within_tolerance());
        assert!(r.psnr.is_infinite());
        b[4 * (2 * 4 + 3) + 1] += 1; // texel (3,2) G +1
        let r = compare(&img(37, 4, 4, &a), &img(37, 4, 4, &b), Tolerance::Exact).unwrap();
        assert_eq!((r.texels_failing, r.first), (1, Some((0, 3, 2))));
        assert_eq!(
            r.bbox.unwrap(),
            BBox {
                x0: 3,
                y0: 2,
                x1: 3,
                y1: 2,
                plane0: 0,
                plane1: 0
            }
        );
        assert_eq!(r.channels[1].max_steps, 1);
        assert!(r.psnr > 40.0 && r.psnr.is_finite());
        let r = compare(&img(37, 4, 4, &a), &img(37, 4, 4, &b), Tolerance::Lsb1).unwrap();
        assert!(r.within_tolerance() && !r.identical());
        b[0] = b[0].wrapping_add(2);
        let r = compare(&img(37, 4, 4, &a), &img(37, 4, 4, &b), Tolerance::Lsb1).unwrap();
        assert_eq!(r.texels_failing, 1);
        assert_eq!(r.bbox.unwrap().x1, 0);
    }

    #[test]
    fn float_epsilon_and_nan() {
        let enc = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let a = enc(&[1.0, 100.0, f32::NAN, f32::INFINITY]);
        let b = enc(&[1.0005, 100.05, f32::NAN, f32::INFINITY]);
        let r = compare(
            &img(100, 4, 1, &a),
            &img(100, 4, 1, &b),
            Tolerance::FLOAT_DEFAULT,
        )
        .unwrap();
        assert!(r.within_tolerance(), "{}", r.summary());
        let r = compare(
            &img(100, 4, 1, &a),
            &img(100, 4, 1, &b),
            Tolerance::FloatEps {
                rel: 1e-5,
                abs: 0.0,
            },
        )
        .unwrap();
        assert_eq!(r.texels_failing, 2);
        let c = enc(&[1.0, 100.0, 0.0, f32::INFINITY]);
        let r = compare(
            &img(100, 4, 1, &a),
            &img(100, 4, 1, &c),
            Tolerance::FLOAT_DEFAULT,
        )
        .unwrap();
        assert_eq!(r.texels_failing, 1);
        assert!(r.channels[0].max_diff.is_infinite());
        // One ulp of a float is 1 LSB.
        let d = enc(&[
            f32::from_bits(1.0f32.to_bits() + 1),
            100.0,
            f32::NAN,
            f32::INFINITY,
        ]);
        assert!(
            compare(&img(100, 4, 1, &a), &img(100, 4, 1, &d), Tolerance::Lsb1)
                .unwrap()
                .within_tolerance()
        );
    }

    #[test]
    fn small_floats_10_10_10_2_depth_and_blocks() {
        // 11-11-10: one mantissa step on R.
        let a = ((15u32 << 6) | ((15 << 6) << 11)).to_le_bytes();
        let b = ((15u32 << 6 | 1) | ((15 << 6) << 11)).to_le_bytes();
        let r = compare(&img(122, 1, 1, &a), &img(122, 1, 1, &b), Tolerance::Lsb1).unwrap();
        assert!(r.within_tolerance() && !r.identical());
        assert_eq!(r.channels[0].max_steps, 1);
        // 10-10-10-2 alpha +2 steps.
        let a = (3u32 << 30).to_le_bytes();
        let b = (1u32 << 30).to_le_bytes();
        let r = compare(&img(64, 1, 1, &a), &img(64, 1, 1, &b), Tolerance::Lsb1).unwrap();
        assert_eq!(r.texels_failing, 1);
        assert_eq!(r.channels[3].letter, 'A');
        // Depth D16 with 2 layers; difference in layer 1.
        let a: Vec<u8> = vec![0; 2 * 2 * 2 * 2];
        let mut b = a.clone();
        b[8 + 6] = 5;
        let l = TexelLayout {
            layers: 2,
            width: 2,
            height: 2,
            depth: 1,
            texel_bytes: 2,
            block_w: 1,
            block_h: 1,
            row_bytes: 4,
            ..Default::default()
        };
        let ga = ImageRef::from_layout(124, Aspect::Depth, &l, &a);
        let gb = ImageRef::from_layout(124, Aspect::Depth, &l, &b);
        let r = compare(&ga, &gb, Tolerance::Exact).unwrap();
        assert_eq!(r.first, Some((1, 1, 1)));
        // BC1 8x4 = two blocks; any byte difference fails every preset.
        let a = vec![0u8; 16];
        let mut b = a.clone();
        b[9] = 1;
        let r = compare(&img(133, 8, 4, &a), &img(133, 8, 4, &b), Tolerance::Lsb1).unwrap();
        assert_eq!((r.texels, r.texels_failing, r.bbox.unwrap().x0), (2, 1, 4));
    }

    #[test]
    fn layout_errors_never_panic() {
        let a = vec![0u8; 15];
        assert!(compare(&img(37, 2, 2, &a), &img(37, 2, 2, &a), Tolerance::Exact).is_err());
        let b = vec![0u8; 16];
        assert!(compare(&img(37, 2, 2, &b), &img(37, 4, 1, &b), Tolerance::Exact).is_err());
        assert!(compare(&img(37, 2, 2, &b), &img(98, 2, 2, &b), Tolerance::Exact).is_err());
        assert!(ImageRef::packed(9999, Aspect::Color, 1, 1, &b).is_err());
        assert_eq!(
            Tolerance::parse("float:0.01:0.5"),
            Some(Tolerance::FloatEps {
                rel: 0.01,
                abs: 0.5
            })
        );
    }
}
