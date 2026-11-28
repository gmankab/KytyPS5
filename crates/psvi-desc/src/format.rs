//! Guest data formats (`BUF_FMT`/`IMG_FMT` of V# and T#, 7 and 9 bits) and their properties.
//!
//! Values and the texture-support table follow KytyPS5's `gpu_defs.h` / `gpu_format.cpp`
//! (GPL-2.0, see NOTICE). The raw value is kept as a newtype: guest descriptors may carry any
//! value, and decoding never rejects a format by itself.

use serde::{Deserialize, Serialize};

/// A guest buffer/image data format (raw value).
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default, Serialize, Deserialize,
)]
pub struct BufferFormat(pub u16);

/// Channel number type of a format.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum NumType {
    UNorm,
    SNorm,
    UScaled,
    SScaled,
    UInt,
    SInt,
    Float,
    Srgb,
}

/// How a sampled image of this format reads in a shader (KytyPS5 `TextureNumericClass`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum NumericClass {
    Unsupported,
    Float,
    Uint,
    Sint,
}

/// Static properties of a known format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FormatInfo {
    pub name: &'static str,
    /// Bytes per element (texel, or 4x4 block for block-compressed formats).
    pub element_bytes: u32,
    /// Texel footprint of one element (4x4 for block-compressed formats).
    pub texel_dim: u32,
    pub num_type: NumType,
    pub components: u8,
    /// Listed in the reference emulator's texture format table (`kFormatInfo`).
    pub texture: bool,
    pub block_compressed: bool,
    pub fmask: bool,
}

macro_rules! formats {
    ($( $name:ident = $val:expr ),* $(,)?) => {
        impl BufferFormat {
            $( pub const $name: Self = Self($val); )*
        }
    };
}

formats! {
    INVALID = 0,
    R8_UNORM = 1, R8_SNORM = 2, R8_USCALED = 3, R8_SSCALED = 4, R8_UINT = 5, R8_SINT = 6,
    R16_UNORM = 7, R16_SNORM = 8, R16_USCALED = 9, R16_SSCALED = 10, R16_UINT = 11, R16_SINT = 12,
    R16_FLOAT = 13,
    R8G8_UNORM = 14, R8G8_SNORM = 15, R8G8_USCALED = 16, R8G8_SSCALED = 17, R8G8_UINT = 18,
    R8G8_SINT = 19,
    R32_UINT = 20, R32_SINT = 21, R32_FLOAT = 22,
    R16G16_UNORM = 23, R16G16_SNORM = 24, R16G16_USCALED = 25, R16G16_SSCALED = 26,
    R16G16_UINT = 27, R16G16_SINT = 28, R16G16_FLOAT = 29,
    F11_11_10_UNORM = 30, F11_11_10_SNORM = 31, F11_11_10_USCALED = 32, F11_11_10_SSCALED = 33,
    F11_11_10_UINT = 34, F11_11_10_SINT = 35, F11_11_10_FLOAT = 36,
    F10_11_11_UNORM = 37, F10_11_11_SNORM = 38, F10_11_11_USCALED = 39, F10_11_11_SSCALED = 40,
    F10_11_11_UINT = 41, F10_11_11_SINT = 42, F10_11_11_FLOAT = 43,
    F2_10_10_10_UNORM = 44, F2_10_10_10_SNORM = 45, F2_10_10_10_USCALED = 46,
    F2_10_10_10_SSCALED = 47, F2_10_10_10_UINT = 48, F2_10_10_10_SINT = 49,
    F10_10_10_2_UNORM = 50, F10_10_10_2_SNORM = 51, F10_10_10_2_USCALED = 52,
    F10_10_10_2_SSCALED = 53, F10_10_10_2_UINT = 54, F10_10_10_2_SINT = 55,
    R8G8B8A8_UNORM = 56, R8G8B8A8_SNORM = 57, R8G8B8A8_USCALED = 58, R8G8B8A8_SSCALED = 59,
    R8G8B8A8_UINT = 60, R8G8B8A8_SINT = 61,
    R32G32_UINT = 62, R32G32_SINT = 63, R32G32_FLOAT = 64,
    R16G16B16A16_UNORM = 65, R16G16B16A16_SNORM = 66, R16G16B16A16_USCALED = 67,
    R16G16B16A16_SSCALED = 68, R16G16B16A16_UINT = 69, R16G16B16A16_SINT = 70,
    R16G16B16A16_FLOAT = 71,
    R32G32B32_UINT = 72, R32G32B32_SINT = 73, R32G32B32_FLOAT = 74,
    R32G32B32A32_UINT = 75, R32G32B32A32_SINT = 76, R32G32B32A32_FLOAT = 77,
    R8_SRGB = 128, R8G8_SRGB = 129, R8G8B8A8_SRGB = 130,
    F10_10_10_2_FLOAT = 131, E5B9G9R9_FLOAT = 132,
    F5_6_5_UNORM = 133, F5_5_5_1_UNORM = 134, F1_5_5_5_UNORM = 135, F4_4_4_4_UNORM = 136,
    FMASK8_S2_F1 = 156, FMASK8_S4_F1 = 157, FMASK8_S8_F1 = 158, FMASK8_S2_F2 = 159,
    FMASK8_S4_F2 = 160, FMASK8_S4_F4 = 161, FMASK16_S16_F1 = 162, FMASK16_S8_F2 = 163,
    FMASK32_S16_F2 = 164, FMASK32_S8_F4 = 165, FMASK32_S8_F8 = 166, FMASK64_S16_F4 = 167,
    FMASK64_S16_F8 = 168,
    BC1_UNORM = 169, BC1_SRGB = 170, BC2_UNORM = 171, BC2_SRGB = 172, BC3_UNORM = 173,
    BC3_SRGB = 174, BC4_UNORM = 175, BC4_SNORM = 176, BC5_UNORM = 177, BC5_SNORM = 178,
    BC6_UFLOAT = 179, BC6_SFLOAT = 180, BC7_UNORM = 181, BC7_SRGB = 182,
}

const T6: [NumType; 6] = [
    NumType::UNorm,
    NumType::SNorm,
    NumType::UScaled,
    NumType::SScaled,
    NumType::UInt,
    NumType::SInt,
];
const T7: [NumType; 7] = [
    NumType::UNorm,
    NumType::SNorm,
    NumType::UScaled,
    NumType::SScaled,
    NumType::UInt,
    NumType::SInt,
    NumType::Float,
];
const T3: [NumType; 3] = [NumType::UInt, NumType::SInt, NumType::Float];

/// Group of consecutive raw values sharing a channel layout.
struct Group {
    first: u16,
    name: &'static str,
    bytes: u32,
    components: u8,
    types: &'static [NumType],
}

const GROUPS: &[Group] = &[
    Group {
        first: 1,
        name: "8",
        bytes: 1,
        components: 1,
        types: &T6,
    },
    Group {
        first: 7,
        name: "16",
        bytes: 2,
        components: 1,
        types: &T7,
    },
    Group {
        first: 14,
        name: "8_8",
        bytes: 2,
        components: 2,
        types: &T6,
    },
    Group {
        first: 20,
        name: "32",
        bytes: 4,
        components: 1,
        types: &T3,
    },
    Group {
        first: 23,
        name: "16_16",
        bytes: 4,
        components: 2,
        types: &T7,
    },
    Group {
        first: 30,
        name: "11_11_10",
        bytes: 4,
        components: 3,
        types: &T7,
    },
    Group {
        first: 37,
        name: "10_11_11",
        bytes: 4,
        components: 3,
        types: &T7,
    },
    Group {
        first: 44,
        name: "2_10_10_10",
        bytes: 4,
        components: 4,
        types: &T6,
    },
    Group {
        first: 50,
        name: "10_10_10_2",
        bytes: 4,
        components: 4,
        types: &T6,
    },
    Group {
        first: 56,
        name: "8_8_8_8",
        bytes: 4,
        components: 4,
        types: &T6,
    },
    Group {
        first: 62,
        name: "32_32",
        bytes: 8,
        components: 2,
        types: &T3,
    },
    Group {
        first: 65,
        name: "16_16_16_16",
        bytes: 8,
        components: 4,
        types: &T7,
    },
    Group {
        first: 72,
        name: "32_32_32",
        bytes: 12,
        components: 3,
        types: &T3,
    },
    Group {
        first: 75,
        name: "32_32_32_32",
        bytes: 16,
        components: 4,
        types: &T3,
    },
];

/// Formats in the reference emulator's texture table that are NOT sampleable (`sampled_texture` false).
const NOT_SAMPLED: &[BufferFormat] = &[BufferFormat::F1_5_5_5_UNORM];

/// Raw values in KytyPS5's `kFormatInfo` (texture-capable formats).
fn in_texture_table(f: BufferFormat) -> bool {
    use BufferFormat as F;
    matches!(
        f,
        F::R8_UNORM
            | F::R8_USCALED
            | F::R8_SNORM
            | F::R8_UINT
            | F::R8_SINT
            | F::R16_UNORM
            | F::R16_SNORM
            | F::R16_UINT
            | F::R16_SINT
            | F::R16_FLOAT
            | F::R8G8_UNORM
            | F::R8G8_USCALED
            | F::R8G8_SNORM
            | F::R8G8_UINT
            | F::R8G8_SINT
            | F::R32_UINT
            | F::R32_SINT
            | F::R32_FLOAT
            | F::R16G16_UNORM
            | F::R16G16_SNORM
            | F::R16G16_UINT
            | F::R16G16_SINT
            | F::R16G16_FLOAT
            | F::F11_11_10_UNORM
            | F::F11_11_10_UINT
            | F::F11_11_10_FLOAT
            | F::F10_11_11_FLOAT
            | F::F2_10_10_10_UNORM
            | F::F10_10_10_2_UNORM
            | F::F10_10_10_2_UINT
            | F::R8G8B8A8_UNORM
            | F::R8G8B8A8_SNORM
            | F::R8G8B8A8_UINT
            | F::R8G8B8A8_SINT
            | F::R32G32_UINT
            | F::R32G32_SINT
            | F::R32G32_FLOAT
            | F::R16G16B16A16_UNORM
            | F::R16G16B16A16_SNORM
            | F::R16G16B16A16_UINT
            | F::R16G16B16A16_SINT
            | F::R16G16B16A16_FLOAT
            | F::R32G32B32_UINT
            | F::R32G32B32_SINT
            | F::R32G32B32_FLOAT
            | F::R32G32B32A32_UINT
            | F::R32G32B32A32_SINT
            | F::R32G32B32A32_FLOAT
            | F::R8_SRGB
            | F::R8G8_SRGB
            | F::R8G8B8A8_SRGB
            | F::E5B9G9R9_FLOAT
            | F::F5_6_5_UNORM
            | F::F5_5_5_1_UNORM
            | F::F1_5_5_5_UNORM
            | F::F4_4_4_4_UNORM
    ) || f.is_fmask()
        || f.is_block_compressed()
}

impl BufferFormat {
    /// True for the FMASK formats.
    pub fn is_fmask(self) -> bool {
        (156..=168).contains(&self.0)
    }

    /// True for BC1-BC7.
    pub fn is_block_compressed(self) -> bool {
        (169..=182).contains(&self.0)
    }

    /// sRGB-encoded formats (KytyPS5 `IsSrgbFormat`).
    pub fn is_srgb(self) -> bool {
        matches!(self.0, 128..=130 | 170 | 172 | 174 | 182)
    }

    /// Properties of the format, `None` for raw values with no known meaning.
    pub fn info(self) -> Option<FormatInfo> {
        let v = self.0;
        for g in GROUPS {
            let n = g.types.len() as u16;
            if v >= g.first && v < g.first + n {
                let t = g.types[(v - g.first) as usize];
                return Some(FormatInfo {
                    name: group_name(g.name, t),
                    element_bytes: g.bytes,
                    texel_dim: 1,
                    num_type: t,
                    components: g.components,
                    texture: in_texture_table(self) && !NOT_SAMPLED.contains(&self),
                    block_compressed: false,
                    fmask: false,
                });
            }
        }
        let (name, bytes, comps, t): (&'static str, u32, u8, NumType) = match v {
            128 => ("8_SRGB", 1, 1, NumType::Srgb),
            129 => ("8_8_SRGB", 2, 2, NumType::Srgb),
            130 => ("8_8_8_8_SRGB", 4, 4, NumType::Srgb),
            131 => ("10_10_10_2_FLOAT", 4, 4, NumType::Float),
            132 => ("9_9_9_5_FLOAT", 4, 3, NumType::Float),
            133 => ("5_6_5_UNORM", 2, 3, NumType::UNorm),
            134 => ("5_5_5_1_UNORM", 2, 4, NumType::UNorm),
            135 => ("1_5_5_5_UNORM", 2, 4, NumType::UNorm),
            136 => ("4_4_4_4_UNORM", 2, 4, NumType::UNorm),
            156 => ("FMASK8_S2_F1", 1, 1, NumType::UInt),
            157 => ("FMASK8_S4_F1", 1, 1, NumType::UInt),
            158 => ("FMASK8_S8_F1", 1, 1, NumType::UInt),
            159 => ("FMASK8_S2_F2", 1, 1, NumType::UInt),
            160 => ("FMASK8_S4_F2", 1, 1, NumType::UInt),
            161 => ("FMASK8_S4_F4", 1, 1, NumType::UInt),
            162 => ("FMASK16_S16_F1", 2, 1, NumType::UInt),
            163 => ("FMASK16_S8_F2", 2, 1, NumType::UInt),
            164 => ("FMASK32_S16_F2", 4, 1, NumType::UInt),
            165 => ("FMASK32_S8_F4", 4, 1, NumType::UInt),
            166 => ("FMASK32_S8_F8", 4, 1, NumType::UInt),
            167 => ("FMASK64_S16_F4", 8, 1, NumType::UInt),
            168 => ("FMASK64_S16_F8", 8, 1, NumType::UInt),
            169 => ("BC1_UNORM", 8, 4, NumType::UNorm),
            170 => ("BC1_SRGB", 8, 4, NumType::Srgb),
            171 => ("BC2_UNORM", 16, 4, NumType::UNorm),
            172 => ("BC2_SRGB", 16, 4, NumType::Srgb),
            173 => ("BC3_UNORM", 16, 4, NumType::UNorm),
            174 => ("BC3_SRGB", 16, 4, NumType::Srgb),
            175 => ("BC4_UNORM", 8, 1, NumType::UNorm),
            176 => ("BC4_SNORM", 8, 1, NumType::SNorm),
            177 => ("BC5_UNORM", 16, 2, NumType::UNorm),
            178 => ("BC5_SNORM", 16, 2, NumType::SNorm),
            179 => ("BC6_UFLOAT", 16, 3, NumType::Float),
            180 => ("BC6_SFLOAT", 16, 3, NumType::Float),
            181 => ("BC7_UNORM", 16, 4, NumType::UNorm),
            182 => ("BC7_SRGB", 16, 4, NumType::Srgb),
            _ => return None,
        };
        let bc = self.is_block_compressed();
        Some(FormatInfo {
            name,
            element_bytes: bytes,
            texel_dim: if bc { 4 } else { 1 },
            num_type: t,
            components: if bc && comps == 1 { 1 } else { comps },
            texture: in_texture_table(self) && !NOT_SAMPLED.contains(&self),
            block_compressed: bc,
            fmask: self.is_fmask(),
        })
    }

    /// Human-readable name (`fmt#N` for unknown values).
    pub fn name(self) -> String {
        match self.info() {
            Some(i) => i.name.to_string(),
            None => format!("fmt#{}", self.0),
        }
    }

    /// Bytes per element, 0 if unknown.
    pub fn element_bytes(self) -> u32 {
        self.info().map_or(0, |i| i.element_bytes)
    }

    /// Sampled numeric class (KytyPS5 `SampledTextureNumericClass`).
    pub fn numeric_class(self) -> NumericClass {
        match self.info() {
            Some(i) if i.texture => match i.num_type {
                NumType::UInt => NumericClass::Uint,
                NumType::SInt => NumericClass::Sint,
                _ if i.fmask => NumericClass::Float,
                _ => NumericClass::Float,
            },
            _ => NumericClass::Unsupported,
        }
    }

    /// The format the image is stored in on the host when the shader converts on read
    /// (KytyPS5 `RemapTextureFormat`); the identity for every other format.
    pub fn texture_storage_format(self) -> Self {
        match self {
            Self::R8_USCALED => Self::R8_UNORM,
            Self::R8G8_USCALED => Self::R8G8_UNORM,
            Self::F11_11_10_UNORM | Self::F11_11_10_UINT => Self::R32_UINT,
            f => f,
        }
    }
}

fn group_name(layout: &'static str, t: NumType) -> &'static str {
    // A small interned table keeps `FormatInfo` `Copy` without allocation.
    macro_rules! table {
        ($($l:literal),*) => {
            match (layout, t) {
                $(
                    ($l, NumType::UNorm) => concat!($l, "_UNORM"),
                    ($l, NumType::SNorm) => concat!($l, "_SNORM"),
                    ($l, NumType::UScaled) => concat!($l, "_USCALED"),
                    ($l, NumType::SScaled) => concat!($l, "_SSCALED"),
                    ($l, NumType::UInt) => concat!($l, "_UINT"),
                    ($l, NumType::SInt) => concat!($l, "_SINT"),
                    ($l, NumType::Float) => concat!($l, "_FLOAT"),
                    ($l, NumType::Srgb) => concat!($l, "_SRGB"),
                )*
                _ => "?",
            }
        };
    }
    table!(
        "8",
        "16",
        "8_8",
        "32",
        "16_16",
        "11_11_10",
        "10_11_11",
        "2_10_10_10",
        "10_10_10_2",
        "8_8_8_8",
        "32_32",
        "16_16_16_16",
        "32_32_32",
        "32_32_32_32"
    )
}

/// Colour-target channel layout (`CB_COLOR_INFO.FORMAT`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct ChannelLayout(pub u8);

/// Colour-target number type (`CB_COLOR_INFO.NUMBER_TYPE`): 0 UNorm, 1 SNorm, 4 UInt, 5 SInt,
/// 6 sRGB, 7 Float.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct ChannelType(pub u8);

/// Colour-target component swap (`CB_COLOR_INFO.COMP_SWAP`): 0 standard, 1 alt, 2 reversed,
/// 3 alt-reversed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct ChannelOrder(pub u8);

/// The data format a colour target of `layout`/`ty` stores (KytyPS5
/// `ResolveRenderTargetFormat`), with its component count and whether `order` is legal.
pub fn render_target_format(
    layout: ChannelLayout,
    ty: ChannelType,
    order: ChannelOrder,
) -> Option<(BufferFormat, u8)> {
    const UNORM: u8 = 1 << 0;
    const INT: u8 = (1 << 4) | (1 << 5);
    const NORM_INT: u8 = UNORM | (1 << 1) | INT;
    // layout, first linear format, linear type mask, components, extra format, extra type,
    // all orders allowed.
    let rows: &[(u8, u16, u8, u8, u16, u8, bool)] = &[
        (1, 1, NORM_INT, 1, 128, 6, true),
        (2, 7, NORM_INT, 1, 13, 7, true),
        (3, 14, NORM_INT, 2, 129, 6, true),
        (4, 20, INT, 1, 22, 7, true),
        (5, 23, NORM_INT, 2, 29, 7, true),
        (6, 30, NORM_INT, 3, 36, 7, true),
        (7, 37, NORM_INT, 3, 43, 7, true),
        (8, 44, NORM_INT, 4, 0, 0, true),
        (9, 50, NORM_INT, 4, 0, 0, true),
        (10, 56, NORM_INT, 4, 130, 6, true),
        (11, 62, INT, 2, 64, 7, true),
        (12, 65, NORM_INT, 4, 71, 7, true),
        (14, 75, INT, 4, 77, 7, true),
        (16, 133, UNORM, 3, 0, 0, true),
        (17, 134, UNORM, 4, 0, 0, true),
        (18, 135, UNORM, 4, 0, 0, true),
        (19, 136, UNORM, 4, 0, 0, true),
        (31, 0, 0, 4, 131, 7, false),
    ];
    let row = rows.iter().find(|r| r.0 == layout.0)?;
    let t = ty.0;
    if t >= 8 {
        return None;
    }
    let fmt = if row.4 != 0 && t == row.5 {
        row.4
    } else if row.2 & (1 << t) != 0 {
        let first_type = row.2.trailing_zeros() as u8;
        row.1 + u16::from(t - first_type)
    } else {
        return None;
    };
    if fmt == 0 {
        return None;
    }
    let order_ok = if row.6 { order.0 < 4 } else { order.0 == 0 };
    order_ok.then_some((BufferFormat(fmt), row.3))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_sizes() {
        assert_eq!(BufferFormat::R8G8B8A8_UNORM.name(), "8_8_8_8_UNORM");
        assert_eq!(BufferFormat::R16G16B16A16_FLOAT.element_bytes(), 8);
        assert_eq!(BufferFormat::BC1_UNORM.element_bytes(), 8);
        assert_eq!(BufferFormat::BC7_SRGB.info().unwrap().texel_dim, 4);
        assert_eq!(BufferFormat(78).info(), None);
        assert_eq!(BufferFormat(78).name(), "fmt#78");
        assert_eq!(BufferFormat::R32G32B32_FLOAT.element_bytes(), 12);
        assert!(BufferFormat::BC3_SRGB.is_srgb());
        assert!(!BufferFormat::F1_5_5_5_UNORM.info().unwrap().texture);
        assert_eq!(BufferFormat::R8_UINT.numeric_class(), NumericClass::Uint);
        assert_eq!(
            BufferFormat::R16G16B16A16_SINT.numeric_class(),
            NumericClass::Sint
        );
        assert_eq!(
            BufferFormat::R16_USCALED.numeric_class(),
            NumericClass::Unsupported
        );
    }

    #[test]
    fn render_target_formats() {
        // 8_8_8_8 UNorm, sRGB, UInt.
        assert_eq!(
            render_target_format(ChannelLayout(10), ChannelType(0), ChannelOrder(1)),
            Some((BufferFormat::R8G8B8A8_UNORM, 4))
        );
        assert_eq!(
            render_target_format(ChannelLayout(10), ChannelType(6), ChannelOrder(0)),
            Some((BufferFormat::R8G8B8A8_SRGB, 4))
        );
        assert_eq!(
            render_target_format(ChannelLayout(10), ChannelType(4), ChannelOrder(0)),
            Some((BufferFormat::R8G8B8A8_UINT, 4))
        );
        // 16_16_16_16 float; 32 has no UNorm.
        assert_eq!(
            render_target_format(ChannelLayout(12), ChannelType(7), ChannelOrder(0)),
            Some((BufferFormat::R16G16B16A16_FLOAT, 4))
        );
        assert_eq!(
            render_target_format(ChannelLayout(4), ChannelType(0), ChannelOrder(0)),
            None
        );
        assert_eq!(
            render_target_format(ChannelLayout(4), ChannelType(5), ChannelOrder(0)),
            Some((BufferFormat::R32_SINT, 1))
        );
        // 10_10_10_2 float: standard order only.
        assert_eq!(
            render_target_format(ChannelLayout(31), ChannelType(7), ChannelOrder(0)),
            Some((BufferFormat::F10_10_10_2_FLOAT, 4))
        );
        assert_eq!(
            render_target_format(ChannelLayout(31), ChannelType(7), ChannelOrder(1)),
            None
        );
    }
}
