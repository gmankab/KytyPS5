//! Texel formats as stored in golden and GPU-state data: host `VkFormat` numbers (the backing
//! image's format) plus the aspect, decoded per channel into an integer code (for exact and
//! LSB comparisons) and a numeric value (for differences, PSNR and tone mapping).

use psvi_trace::Aspect;

/// Numeric interpretation of a channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Num {
    Unorm,
    Snorm,
    Uint,
    Sint,
    /// Signed IEEE float (16 or 32 bits).
    Sfloat,
    /// sRGB-encoded unorm (values stay encoded; compared like unorm).
    Srgb,
    /// Unsigned small float (11 / 10 bits: 5-bit exponent, 6 / 5-bit mantissa).
    Ufloat,
    /// Shared-exponent RGB9E5 mantissa (value needs the texel's exponent).
    SharedExp,
}

/// One channel: bit offset in the little-endian texel and width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Channel {
    pub letter: char,
    pub shift: u8,
    pub bits: u8,
    pub num: Num,
}

/// Class of a format for tolerances and tone mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Normalised integer channels (unorm / snorm / sRGB), values in [0, 1] or [-1, 1].
    Norm,
    /// Integer channels compared as codes.
    Int,
    /// Float channels.
    Float,
    /// Depth values (unorm or float).
    Depth,
    /// Stencil codes.
    Stencil,
    /// Compressed blocks: compared byte-exact, no per-channel values.
    Block,
}

/// A decodable texel format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelFormat {
    pub vk: u32,
    pub name: &'static str,
    pub aspect: Aspect,
    /// Bytes per texel, or per block.
    pub bytes: u32,
    /// Block edge (1 for plain formats, 4 for BC).
    pub block: u32,
    pub class: Class,
    pub channels: &'static [Channel],
}

const fn ch(letter: char, shift: u8, bits: u8, num: Num) -> Channel {
    Channel {
        letter,
        shift,
        bits,
        num,
    }
}

macro_rules! fmt {
    ($vk:expr, $name:expr, $aspect:expr, $bytes:expr, $class:expr, [$($c:expr),*]) => {
        TexelFormat { vk: $vk, name: $name, aspect: $aspect, bytes: $bytes, block: 1, class: $class, channels: const { &[$($c),*] } }
    };
}

use Aspect::{Color as C, Depth as D, Stencil as S};
use Num::*;

const STENCIL8: TexelFormat = fmt!(127, "S8Uint", S, 1, Class::Stencil, [ch('S', 0, 8, Uint)]);

/// The decoder for `vk` data of `aspect`, or `None` if the format is not supported.
pub fn texel_format(vk: u32, aspect: Aspect) -> Option<TexelFormat> {
    macro_rules! rgba8 {
        ($vk:expr, $name:expr, $n:expr) => {
            fmt!(
                $vk,
                $name,
                C,
                4,
                Class::Norm,
                [
                    ch('R', 0, 8, $n),
                    ch('G', 8, 8, $n),
                    ch('B', 16, 8, $n),
                    ch('A', 24, 8, $n)
                ]
            )
        };
    }
    let f = match (aspect, vk) {
        (S, 127..=130) => STENCIL8,
        (D, 124) | (D, 128) => fmt!(vk, "D16Unorm", D, 2, Class::Depth, [ch('D', 0, 16, Unorm)]),
        (D, 125) | (D, 129) => fmt!(
            vk,
            "X8D24Unorm",
            D,
            4,
            Class::Depth,
            [ch('D', 0, 24, Unorm)]
        ),
        (D, 126) | (D, 130) => fmt!(
            vk,
            "D32Sfloat",
            D,
            4,
            Class::Depth,
            [ch('D', 0, 32, Sfloat)]
        ),
        (C, 2) => fmt!(
            2,
            "R4G4B4A4UnormPack16",
            C,
            2,
            Class::Norm,
            [
                ch('R', 12, 4, Unorm),
                ch('G', 8, 4, Unorm),
                ch('B', 4, 4, Unorm),
                ch('A', 0, 4, Unorm)
            ]
        ),
        (C, 4) => fmt!(
            4,
            "R5G6B5UnormPack16",
            C,
            2,
            Class::Norm,
            [
                ch('R', 11, 5, Unorm),
                ch('G', 5, 6, Unorm),
                ch('B', 0, 5, Unorm)
            ]
        ),
        (C, 8) => fmt!(
            8,
            "A1R5G5B5UnormPack16",
            C,
            2,
            Class::Norm,
            [
                ch('R', 10, 5, Unorm),
                ch('G', 5, 5, Unorm),
                ch('B', 0, 5, Unorm),
                ch('A', 15, 1, Unorm)
            ]
        ),
        (C, 9) => fmt!(9, "R8Unorm", C, 1, Class::Norm, [ch('R', 0, 8, Unorm)]),
        (C, 10) => fmt!(10, "R8Snorm", C, 1, Class::Norm, [ch('R', 0, 8, Snorm)]),
        (C, 13) => fmt!(13, "R8Uint", C, 1, Class::Int, [ch('R', 0, 8, Uint)]),
        (C, 14) => fmt!(14, "R8Sint", C, 1, Class::Int, [ch('R', 0, 8, Sint)]),
        (C, 16) => fmt!(
            16,
            "R8G8Unorm",
            C,
            2,
            Class::Norm,
            [ch('R', 0, 8, Unorm), ch('G', 8, 8, Unorm)]
        ),
        (C, 17) => fmt!(
            17,
            "R8G8Snorm",
            C,
            2,
            Class::Norm,
            [ch('R', 0, 8, Snorm), ch('G', 8, 8, Snorm)]
        ),
        (C, 20) => fmt!(
            20,
            "R8G8Uint",
            C,
            2,
            Class::Int,
            [ch('R', 0, 8, Uint), ch('G', 8, 8, Uint)]
        ),
        (C, 37) => rgba8!(37, "R8G8B8A8Unorm", Unorm),
        (C, 38) => rgba8!(38, "R8G8B8A8Snorm", Snorm),
        (C, 41) => fmt!(
            41,
            "R8G8B8A8Uint",
            C,
            4,
            Class::Int,
            [
                ch('R', 0, 8, Uint),
                ch('G', 8, 8, Uint),
                ch('B', 16, 8, Uint),
                ch('A', 24, 8, Uint)
            ]
        ),
        (C, 43) => rgba8!(43, "R8G8B8A8Srgb", Srgb),
        (C, 44) => fmt!(
            44,
            "B8G8R8A8Unorm",
            C,
            4,
            Class::Norm,
            [
                ch('R', 16, 8, Unorm),
                ch('G', 8, 8, Unorm),
                ch('B', 0, 8, Unorm),
                ch('A', 24, 8, Unorm)
            ]
        ),
        (C, 50) => fmt!(
            50,
            "B8G8R8A8Srgb",
            C,
            4,
            Class::Norm,
            [
                ch('R', 16, 8, Srgb),
                ch('G', 8, 8, Srgb),
                ch('B', 0, 8, Srgb),
                ch('A', 24, 8, Srgb)
            ]
        ),
        (C, 58) => fmt!(
            58,
            "A2R10G10B10UnormPack32",
            C,
            4,
            Class::Norm,
            [
                ch('R', 20, 10, Unorm),
                ch('G', 10, 10, Unorm),
                ch('B', 0, 10, Unorm),
                ch('A', 30, 2, Unorm)
            ]
        ),
        (C, 64) => fmt!(
            64,
            "A2B10G10R10UnormPack32",
            C,
            4,
            Class::Norm,
            [
                ch('R', 0, 10, Unorm),
                ch('G', 10, 10, Unorm),
                ch('B', 20, 10, Unorm),
                ch('A', 30, 2, Unorm)
            ]
        ),
        (C, 68) => fmt!(
            68,
            "A2B10G10R10UintPack32",
            C,
            4,
            Class::Int,
            [
                ch('R', 0, 10, Uint),
                ch('G', 10, 10, Uint),
                ch('B', 20, 10, Uint),
                ch('A', 30, 2, Uint)
            ]
        ),
        (C, 70) => fmt!(70, "R16Unorm", C, 2, Class::Norm, [ch('R', 0, 16, Unorm)]),
        (C, 71) => fmt!(71, "R16Snorm", C, 2, Class::Norm, [ch('R', 0, 16, Snorm)]),
        (C, 74) => fmt!(74, "R16Uint", C, 2, Class::Int, [ch('R', 0, 16, Uint)]),
        (C, 75) => fmt!(75, "R16Sint", C, 2, Class::Int, [ch('R', 0, 16, Sint)]),
        (C, 76) => fmt!(
            76,
            "R16Sfloat",
            C,
            2,
            Class::Float,
            [ch('R', 0, 16, Sfloat)]
        ),
        (C, 77) => fmt!(
            77,
            "R16G16Unorm",
            C,
            4,
            Class::Norm,
            [ch('R', 0, 16, Unorm), ch('G', 16, 16, Unorm)]
        ),
        (C, 78) => fmt!(
            78,
            "R16G16Snorm",
            C,
            4,
            Class::Norm,
            [ch('R', 0, 16, Snorm), ch('G', 16, 16, Snorm)]
        ),
        (C, 81) => fmt!(
            81,
            "R16G16Uint",
            C,
            4,
            Class::Int,
            [ch('R', 0, 16, Uint), ch('G', 16, 16, Uint)]
        ),
        (C, 83) => fmt!(
            83,
            "R16G16Sfloat",
            C,
            4,
            Class::Float,
            [ch('R', 0, 16, Sfloat), ch('G', 16, 16, Sfloat)]
        ),
        (C, 91) => fmt!(
            91,
            "R16G16B16A16Unorm",
            C,
            8,
            Class::Norm,
            [
                ch('R', 0, 16, Unorm),
                ch('G', 16, 16, Unorm),
                ch('B', 32, 16, Unorm),
                ch('A', 48, 16, Unorm)
            ]
        ),
        (C, 95) => fmt!(
            95,
            "R16G16B16A16Uint",
            C,
            8,
            Class::Int,
            [
                ch('R', 0, 16, Uint),
                ch('G', 16, 16, Uint),
                ch('B', 32, 16, Uint),
                ch('A', 48, 16, Uint)
            ]
        ),
        (C, 97) => fmt!(
            97,
            "R16G16B16A16Sfloat",
            C,
            8,
            Class::Float,
            [
                ch('R', 0, 16, Sfloat),
                ch('G', 16, 16, Sfloat),
                ch('B', 32, 16, Sfloat),
                ch('A', 48, 16, Sfloat)
            ]
        ),
        (C, 98) => fmt!(98, "R32Uint", C, 4, Class::Int, [ch('R', 0, 32, Uint)]),
        (C, 99) => fmt!(99, "R32Sint", C, 4, Class::Int, [ch('R', 0, 32, Sint)]),
        (C, 100) => fmt!(
            100,
            "R32Sfloat",
            C,
            4,
            Class::Float,
            [ch('R', 0, 32, Sfloat)]
        ),
        (C, 101) => fmt!(
            101,
            "R32G32Uint",
            C,
            8,
            Class::Int,
            [ch('R', 0, 32, Uint), ch('G', 32, 32, Uint)]
        ),
        (C, 103) => fmt!(
            103,
            "R32G32Sfloat",
            C,
            8,
            Class::Float,
            [ch('R', 0, 32, Sfloat), ch('G', 32, 32, Sfloat)]
        ),
        (C, 107) => fmt!(
            107,
            "R32G32B32A32Uint",
            C,
            16,
            Class::Int,
            [
                ch('R', 0, 32, Uint),
                ch('G', 32, 32, Uint),
                ch('B', 64, 32, Uint),
                ch('A', 96, 32, Uint)
            ]
        ),
        (C, 109) => fmt!(
            109,
            "R32G32B32A32Sfloat",
            C,
            16,
            Class::Float,
            [
                ch('R', 0, 32, Sfloat),
                ch('G', 32, 32, Sfloat),
                ch('B', 64, 32, Sfloat),
                ch('A', 96, 32, Sfloat)
            ]
        ),
        (C, 122) => fmt!(
            122,
            "B10G11R11UfloatPack32",
            C,
            4,
            Class::Float,
            [
                ch('R', 0, 11, Ufloat),
                ch('G', 11, 11, Ufloat),
                ch('B', 22, 10, Ufloat)
            ]
        ),
        (C, 123) => fmt!(
            123,
            "E5B9G9R9UfloatPack32",
            C,
            4,
            Class::Float,
            [
                ch('R', 0, 9, SharedExp),
                ch('G', 9, 9, SharedExp),
                ch('B', 18, 9, SharedExp)
            ]
        ),
        (C, 131..=134) => TexelFormat {
            vk,
            name: "Bc1Block",
            aspect: C,
            bytes: 8,
            block: 4,
            class: Class::Block,
            channels: &[],
        },
        (C, 135..=146) => TexelFormat {
            vk,
            name: "BcBlock",
            aspect: C,
            bytes: 16,
            block: 4,
            class: Class::Block,
            channels: &[],
        },
        _ => return None,
    };
    Some(f)
}

/// IEEE half -> f64.
pub fn half_to_f64(h: u16) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 0x1f);
    let m = f64::from(h & 0x3ff);
    match e {
        0 => s * m * 2f64.powi(-24),
        31 => {
            if m == 0.0 {
                s * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => s * (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

/// Unsigned small float (5-bit exponent, `mbits` mantissa) -> f64.
pub fn ufloat_to_f64(v: u32, mbits: u32) -> f64 {
    let e = ((v >> mbits) & 0x1f) as i32;
    let m = f64::from(v & ((1 << mbits) - 1));
    let scale = f64::from(1u32 << mbits);
    match e {
        0 => m / scale * 2f64.powi(-14),
        31 => {
            if m == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => (1.0 + m / scale) * 2f64.powi(e - 15),
    }
}

/// A decoded texel: per channel the integer code (ordered for floats, so that code distance =
/// distance in representable steps) and the numeric value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Texel {
    pub n: usize,
    /// Ordered code per channel (unsigned codes as is; signed ints and floats mapped
    /// monotonically onto unsigned).
    pub code: [i128; 4],
    pub value: [f64; 4],
    /// Channel value is NaN.
    pub nan: [bool; 4],
}

fn ordered_float(bits: u64, width: u8) -> i128 {
    let sign = 1u64 << (width - 1);
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let b = bits & mask;
    // Sign-magnitude -> monotonic: negatives below positives; -0 and +0 one step apart is
    // avoided by mapping both to 0.
    let mag = i128::from(b & !sign);
    if b & sign != 0 { -mag } else { mag }
}

impl TexelFormat {
    /// Decodes the texel in `b` (at least `self.bytes` long; shorter input decodes as zero).
    pub fn decode(&self, b: &[u8]) -> Texel {
        let mut raw = [0u8; 16];
        let n = b.len().min(16).min(self.bytes as usize);
        raw[..n].copy_from_slice(&b[..n]);
        let v = u128::from_le_bytes(raw);
        let mut t = Texel {
            n: self.channels.len().min(4),
            ..Default::default()
        };
        let shared_e = ((v >> 27) & 0x1f) as i32;
        for (i, c) in self.channels.iter().take(4).enumerate() {
            let mask = if c.bits >= 64 {
                u64::MAX
            } else {
                (1u64 << c.bits) - 1
            };
            let code = ((v >> c.shift) as u64) & mask;
            let maxf = mask as f64;
            let (ord, val) = match c.num {
                Unorm | Srgb => (i128::from(code), code as f64 / maxf),
                Uint => (i128::from(code), code as f64),
                Snorm | Sint => {
                    let sh = 64 - u32::from(c.bits);
                    let s = ((code << sh) as i64) >> sh;
                    let val = if c.num == Snorm {
                        (s as f64 / (maxf / 2.0).floor()).max(-1.0)
                    } else {
                        s as f64
                    };
                    (i128::from(s), val)
                }
                Sfloat => {
                    let val = if c.bits == 16 {
                        half_to_f64(code as u16)
                    } else {
                        f64::from(f32::from_bits(code as u32))
                    };
                    (ordered_float(code, c.bits), val)
                }
                Ufloat => (
                    i128::from(code),
                    ufloat_to_f64(code as u32, u32::from(c.bits) - 5),
                ),
                SharedExp => {
                    let val = code as f64 * 2f64.powi(shared_e - 15 - 9);
                    // Code: mantissa scaled to the largest exponent's steps (shared_e <= 31).
                    (i128::from(code) << shared_e, val)
                }
            };
            t.code[i] = ord;
            t.value[i] = val;
            t.nan[i] = val.is_nan();
        }
        t
    }

    pub fn letters(&self) -> String {
        self.channels.iter().map(|c| c.letter).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_common_formats() {
        let f = texel_format(37, C).unwrap();
        let t = f.decode(&[0, 255, 128, 1]);
        assert_eq!(t.n, 4);
        assert_eq!(&t.code, &[0, 255, 128, 1]);
        assert!((t.value[1] - 1.0).abs() < 1e-12);
        let f = texel_format(64, C).unwrap();
        let w: u32 = 1023 | (512 << 10) | (3 << 30);
        let t = f.decode(&w.to_le_bytes());
        assert_eq!(&t.code, &[1023, 512, 0, 3]);
        let f = texel_format(122, C).unwrap();
        // R = 1.0 (e=15, m=0), G = 2.0, B = 0.5 (10-bit: e=14).
        let w: u32 = (15 << 6) | ((16 << 6) << 11) | ((14 << 5) << 22);
        let t = f.decode(&w.to_le_bytes());
        assert_eq!(&t.value[..3], &[1.0, 2.0, 0.5]);
        let f = texel_format(97, C).unwrap();
        let mut b = Vec::new();
        for h in [0x3c00u16, 0xc000, 0x7e00, 0] {
            b.extend_from_slice(&h.to_le_bytes());
        }
        let t = f.decode(&b);
        assert_eq!(t.value[0], 1.0);
        assert_eq!(t.value[1], -2.0);
        assert!(t.nan[2]);
        let f = texel_format(130, D).unwrap();
        assert_eq!(f.decode(&0.25f32.to_le_bytes()).value[0], 0.25);
        let f = texel_format(130, S).unwrap();
        assert_eq!(f.bytes, 1);
        let f = texel_format(125, D).unwrap();
        assert_eq!(f.decode(&0xff00_0001u32.to_le_bytes()).code[0], 1);
        let f = texel_format(123, C).unwrap();
        // Exponent 15+9 => scale 1: mantissas are the values.
        let w: u32 = 3 | (5 << 9) | (7 << 18) | (24 << 27);
        assert_eq!(&f.decode(&w.to_le_bytes()).value[..3], &[3.0, 5.0, 7.0]);
        assert!(texel_format(133, C).unwrap().class == Class::Block);
        assert!(texel_format(5000, C).is_none());
    }

    #[test]
    fn float_codes_are_ordered() {
        let f = texel_format(100, C).unwrap();
        let c = |x: f32| f.decode(&x.to_le_bytes()).code[0];
        assert!(c(-1.0) < c(-0.5));
        assert!(c(-0.5) < c(0.0));
        assert!(c(0.0) < c(1e-30));
        assert_eq!(c(1.0) + 1, c(f32::from_bits(1.0f32.to_bits() + 1)));
        assert_eq!(c(-0.0), c(0.0));
    }
}
