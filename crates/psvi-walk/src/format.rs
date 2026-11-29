//! Guest format facts the materialization rules use. Port of the reference's
//! guest_gpu/gpu_format.cpp (kFormatInfo, IsFmaskTextureFormat, IsSrgbFormat,
//! SampledTextureNumericClass, RemapTextureFormat), shader.h:58 IsValidImageSwizzle and
//! recompiler/BufferFormat.h GetFormatInfo (component counts).

/// `Prospero::BufferFormat` values used by the rules.
#[allow(non_camel_case_types)]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferFormat {
    K8UNorm = 1,
    K8UScaled = 3,
    K8UInt = 5,
    K16UNorm = 7,
    K16UInt = 11,
    K16SInt = 12,
    K16Float = 13,
    K8_8UNorm = 14,
    K8_8UScaled = 16,
    K32UInt = 20,
    K32SInt = 21,
    K32Float = 22,
    K16_16Float = 29,
    K11_11_10UNorm = 30,
    K11_11_10UInt = 34,
    K32_32UInt = 62,
    K32_32SInt = 63,
    K32_32Float = 64,
    K16_16_16_16Float = 71,
    K8Srgb = 128,
    K8_8Srgb = 129,
    K8_8_8_8Srgb = 130,
    Bc1Srgb = 170,
    Bc2Srgb = 172,
    Bc3Srgb = 174,
    Bc7Srgb = 182,
}

/// `Prospero::ImageType`
pub mod image_type {
    pub const COLOR_1D: u32 = 8;
    pub const COLOR_2D: u32 = 9;
    pub const COLOR_3D: u32 = 10;
    pub const CUBE: u32 = 11;
    pub const COLOR_1D_ARRAY: u32 = 12;
    pub const COLOR_2D_ARRAY: u32 = 13;
    pub const COLOR_2D_MSAA: u32 = 14;
    pub const COLOR_2D_MSAA_ARRAY: u32 = 15;
}

/// `Prospero::TileMode::kDepth`
pub const TILE_DEPTH: u32 = 0x18;

use BufferFormat as F;

pub fn valid_image_swizzle(swizzle: u32) -> bool {
    if swizzle & !0xfff != 0 {
        return false;
    }
    (0..4).all(|c| {
        let s = (swizzle >> (3 * c)) & 7;
        !(s > 1 && s < 4)
    })
}

pub fn is_fmask(f: u32) -> bool {
    (156..=168).contains(&f)
}

pub fn is_srgb(f: u32) -> bool {
    (F::K8Srgb as u32..=F::K8_8_8_8Srgb as u32).contains(&f)
        || f == F::Bc1Srgb as u32
        || f == F::Bc2Srgb as u32
        || f == F::Bc3Srgb as u32
        || f == F::Bc7Srgb as u32
}

pub fn remap_texture(f: u32) -> u32 {
    match f {
        x if x == F::K8UScaled as u32 => F::K8UNorm as u32,
        x if x == F::K8_8UScaled as u32 => F::K8_8UNorm as u32,
        x if x == F::K11_11_10UNorm as u32 || x == F::K11_11_10UInt as u32 => F::K32UInt as u32,
        x => x,
    }
}

/// kFormatInfo: (sampled_texture, uint_texture, sint_texture), `None` when not listed.
fn texture_info(f: u32) -> Option<(bool, bool, bool)> {
    const U: Option<(bool, bool, bool)> = Some((true, true, false));
    const S: Option<(bool, bool, bool)> = Some((true, false, true));
    const T: Option<(bool, bool, bool)> = Some((true, false, false));
    match f {
        5 | 11 | 18 | 20 | 27 | 34 | 54 | 60 | 62 | 69 | 72 | 75 => U,
        6 | 12 | 19 | 21 | 28 | 61 | 63 | 70 | 73 | 76 => S,
        1 | 3 | 2 | 7 | 8 | 13 | 14 | 16 | 15 | 22 | 23 | 24 | 29 | 30 | 36 | 43 | 44 | 50 | 56
        | 57 | 64 | 65 | 66 | 71 | 74 | 77 => T,
        128..=130 | 132..=134 | 136 => T,
        135 => Some((false, false, false)),
        156..=182 => T,
        _ => None,
    }
}

/// SampledTextureNumericClass: 0 unsupported, 1 float, 2 uint, 3 sint.
pub fn sampled_numeric_class(f: u32) -> u32 {
    match texture_info(f) {
        Some((true, _, true)) => 3,
        Some((true, true, _)) => 2,
        Some((true, _, _)) => 1,
        _ => 0,
    }
}

fn component_count(f: u32) -> u32 {
    match f {
        1..=13 | 20..=22 => 1,
        14..=19 | 23..=29 | 62..=64 => 2,
        30..=43 | 72..=74 => 3,
        44..=61 | 65..=71 | 75..=77 => 4,
        _ => 0,
    }
}

const fn dst_sel(x: u32, y: u32, z: u32, w: u32) -> u32 {
    x | (y << 3) | (z << 6) | (w << 9)
}

/// FormatFillSwizzle (ResourceMaterialization.cpp:157-164).
pub fn fill_swizzle(f: u32) -> u32 {
    match component_count(f) {
        1 => dst_sel(4, 0, 0, 1),
        2 => dst_sel(4, 5, 0, 1),
        3 => dst_sel(4, 5, 6, 1),
        _ => 0xfac,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes() {
        assert_eq!(sampled_numeric_class(F::K32UInt as u32), 2);
        assert_eq!(sampled_numeric_class(F::K16SInt as u32), 3);
        assert_eq!(sampled_numeric_class(F::K16Float as u32), 1);
        assert_eq!(sampled_numeric_class(135), 0);
        assert_eq!(sampled_numeric_class(4), 0);
        assert!(valid_image_swizzle(0xfac));
        assert!(!valid_image_swizzle(2));
        assert_eq!(fill_swizzle(F::K32Float as u32), dst_sel(4, 0, 0, 1));
    }
}
