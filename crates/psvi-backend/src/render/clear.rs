//! (Shared copy of the offline harness's `clear.rs`.) Colour metadata clears as the reference materialises them when a colour target with DCC is
//! bound (textureCache.cpp `MaterializeColorClear`, `DecodeColorClear`; imageInfo.h
//! `DecodePackedColorClear`): when the whole metadata run of the viewed slice holds one key and
//! that key names a clear, the slice is cleared to it and the keys are expanded (0xff).

use ash::vk;
use psvi_record::input::ClearValue;

/// The clear a uniform DCC key `code` names for a render target of `format` (`clear_words`:
/// CB_COLOR_CLEAR_WORD0/1). `None`: no clear (also for the constant-colour keys 0x40/0x80/0xc0,
/// whose channel order needs DCC_CONTROL's alpha position; not seen on the reference sets).
pub fn dcc_clear(format: vk::Format, code: u8, clear_words: u64) -> Option<ClearValue> {
    match code {
        // PS5 DCC fast clears to the register value use 0x10 as well as GFX10's 0x20.
        0x10 | 0x20 => packed(format, clear_words),
        0x00 if zero_clearable(format) => Some(if is_int(format) {
            ClearValue::ColorU32([0; 4])
        } else {
            ClearValue::ColorF32([0.0; 4])
        }),
        _ => None,
    }
}

fn is_int(f: vk::Format) -> bool {
    matches!(
        f,
        vk::Format::R8_UINT
            | vk::Format::R8G8_UINT
            | vk::Format::R16_UINT
            | vk::Format::R32_UINT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32_SINT
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R8G8B8A8_UINT
    )
}

/// Formats `DecodeColorClear` accepts for the zero key.
fn zero_clearable(f: vk::Format) -> bool {
    matches!(
        f,
        vk::Format::R8_UNORM
            | vk::Format::R8G8_UNORM
            | vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A2B10G10R10_UNORM_PACK32
            | vk::Format::A2R10G10B10_UNORM_PACK32
            | vk::Format::R5G6B5_UNORM_PACK16
            | vk::Format::A1R5G5B5_UNORM_PACK16
            | vk::Format::R4G4B4A4_UNORM_PACK16
            | vk::Format::R16_UNORM
            | vk::Format::R16G16_UNORM
            | vk::Format::R16G16B16A16_UNORM
            | vk::Format::R16_SFLOAT
            | vk::Format::R16G16_SFLOAT
            | vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R32_SFLOAT
            | vk::Format::R32G32_SFLOAT
            | vk::Format::R32G32B32A32_SFLOAT
            | vk::Format::B10G11R11_UFLOAT_PACK32
    )
}

fn f16(v: u32) -> f32 {
    let sign = (v & 0x8000) << 16;
    let exp = (v >> 10) & 0x1f;
    let man = v & 0x3ff;
    if exp == 0 {
        let x = man as f32 * f32::from_bits(0x3380_0000); // 2^-24
        return if sign != 0 { -x } else { x };
    }
    f32::from_bits(sign | ((if exp == 31 { 255 } else { exp + 112 }) << 23) | (man << 13))
}

fn unorm8(v: u32) -> f32 {
    (v & 0xff) as f32 / 255.0
}

fn srgb8(v: u32) -> f32 {
    let e = unorm8(v);
    if e <= 0.04045 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

fn unorm16(v: u64) -> f32 {
    (v & 0xffff) as f32 / 65535.0
}

/// `DecodePackedColorClear`.
pub fn packed(format: vk::Format, words: u64) -> Option<ClearValue> {
    let p = words as u32;
    let mut c = [0f32; 4];
    let mut u = [0u32; 4];
    let mut int = false;
    match format {
        vk::Format::B10G11R11_UFLOAT_PACK32 => {
            c[0] = f16((p & 0x7ff) << 4);
            c[1] = f16(((p >> 11) & 0x7ff) << 4);
            c[2] = f16((p >> 22) << 5);
        }
        vk::Format::R16G16B16A16_SFLOAT => {
            c[0] = f16(p & 0xffff);
            c[1] = f16(p >> 16);
            c[2] = f16(((words >> 32) & 0xffff) as u32);
            c[3] = f16(((words >> 48) & 0xffff) as u32);
        }
        vk::Format::R16G16_SFLOAT => {
            c[0] = f16(p & 0xffff);
            c[1] = f16(p >> 16);
        }
        vk::Format::R16_SFLOAT => c[0] = f16(p & 0xffff),
        vk::Format::R16G16B16A16_UNORM => {
            c = [
                unorm16(words),
                unorm16(words >> 16),
                unorm16(words >> 32),
                unorm16(words >> 48),
            ]
        }
        vk::Format::R16G16_UNORM => {
            c[0] = unorm16(words);
            c[1] = unorm16(words >> 16);
        }
        vk::Format::R16_UNORM => c[0] = unorm16(words),
        vk::Format::R32G32_SFLOAT => {
            c[0] = f32::from_bits(p);
            c[1] = f32::from_bits((words >> 32) as u32);
        }
        vk::Format::R32_SFLOAT => c[0] = f32::from_bits(p),
        vk::Format::R32_UINT | vk::Format::R32_SINT => {
            int = true;
            u[0] = p;
        }
        vk::Format::R32G32_UINT | vk::Format::R32G32_SINT => {
            int = true;
            u[0] = p;
            u[1] = (words >> 32) as u32;
        }
        vk::Format::R8_UINT => {
            int = true;
            u[0] = p & 0xff;
        }
        vk::Format::R8_UNORM => c[0] = unorm8(p),
        vk::Format::R8G8_UNORM => {
            c[0] = unorm8(p);
            c[1] = unorm8(p >> 8);
        }
        vk::Format::R16_UINT => {
            int = true;
            u[0] = p & 0xffff;
        }
        vk::Format::R8G8B8A8_SRGB => c = [srgb8(p), srgb8(p >> 8), srgb8(p >> 16), unorm8(p >> 24)],
        vk::Format::B8G8R8A8_SRGB => c = [srgb8(p >> 16), srgb8(p >> 8), srgb8(p), unorm8(p >> 24)],
        vk::Format::R8G8B8A8_UNORM => {
            c = [unorm8(p), unorm8(p >> 8), unorm8(p >> 16), unorm8(p >> 24)]
        }
        vk::Format::B8G8R8A8_UNORM => {
            c = [unorm8(p >> 16), unorm8(p >> 8), unorm8(p), unorm8(p >> 24)]
        }
        vk::Format::A2B10G10R10_UNORM_PACK32 => {
            c = [
                (p & 0x3ff) as f32 / 1023.0,
                ((p >> 10) & 0x3ff) as f32 / 1023.0,
                ((p >> 20) & 0x3ff) as f32 / 1023.0,
                ((p >> 30) & 3) as f32 / 3.0,
            ]
        }
        _ => return None,
    }
    Some(if int {
        ClearValue::ColorU32(u)
    } else {
        ClearValue::ColorF32(c)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_key_clears_to_zero() {
        assert!(matches!(
            dcc_clear(vk::Format::R8G8B8A8_UNORM, 0, 0),
            Some(ClearValue::ColorF32([0.0, 0.0, 0.0, 0.0]))
        ));
        assert!(dcc_clear(vk::Format::R8G8B8A8_UNORM, 0xff, 0).is_none());
    }

    #[test]
    fn register_key_decodes_the_clear_word() {
        let Some(ClearValue::ColorF32(c)) = dcc_clear(vk::Format::R16G16_SFLOAT, 0x10, 0x3c00_3800)
        else {
            panic!("decodes")
        };
        assert_eq!(c, [0.5, 1.0, 0.0, 0.0]);
        let Some(ClearValue::ColorF32(c)) = packed(vk::Format::R8G8B8A8_UNORM, 0xff00_00ff) else {
            panic!("decodes")
        };
        assert_eq!(c, [1.0, 0.0, 0.0, 1.0]);
    }
}
