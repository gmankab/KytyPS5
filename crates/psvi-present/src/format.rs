//! Display buffer formats as the title registers them (`sceVideoOutRegisterBuffers2` with a
//! `VideoOutBufferAttribute2`), mapped the way the reference does it:
//! `VIDEO_OUT_FORMAT_POLICIES`, `VideoOutSourceFlags`, `VideoOutSourceNeedsDraw`
//! (KytyPS5 `graphics/host_gpu/renderer/image/imageInfo.h:363-440`) and the attribute layout and
//! checks of `videoOut.cpp:111-124` / `BufferAttributeGroup::ImageInfo` (videoOut.cpp:573-623).

use ash::vk;

use crate::PresentError;

/// Shader source flag: the source is PQ (BT.2100) encoded.
pub const SOURCE_PQ: u32 = 4;
/// Shader source flag: the source holds linear values (FP16).
pub const SOURCE_LINEAR: u32 = 8;

/// `VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_ALPHA_PREMULTIPLIED` (videoOut.cpp:81).
pub const OPTION_ALPHA_PREMULTIPLIED: u64 = 32;

/// How a registered display buffer is held on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayFormat {
    /// The guest's `pixel_format` word.
    pub pixel_format: u64,
    /// Host image format of the display buffer.
    pub vk_format: vk::Format,
    /// Bytes per pixel.
    pub bytes_per_pixel: u32,
    /// The 16-bit float formats stored as BGRA (`bgra16` in the reference policy).
    pub bgra16: bool,
    /// [`SOURCE_PQ`] | [`SOURCE_LINEAR`].
    pub source_flags: u32,
}

/// `IsHdrVideoOutPixelFormat` (imageInfo.h:373-381).
pub fn is_hdr_pixel_format(format: u64) -> bool {
    matches!(
        format,
        0x8100_0704_2200_0000
            | 0x8100_0704_0000_0000
            | 0xc001_0707_2200_0000
            | 0xc001_0707_0000_0000
    )
}

/// `VideoOutSourceFlags` (imageInfo.h:384-397).
pub fn source_flags(format: u64) -> u32 {
    let pq = if is_hdr_pixel_format(format) {
        SOURCE_PQ
    } else {
        0
    };
    match format {
        0x8100_0006_2200_0000
        | 0x8100_0006_0000_0000
        | 0xc001_0006_2200_0000
        | 0xc001_0006_0000_0000
        | 0xc001_0707_2200_0000
        | 0xc001_0707_0000_0000 => pq | SOURCE_LINEAR,
        _ => pq,
    }
}

/// `VideoOutSourceNeedsDraw` (imageInfo.h:399-402): linear sources, and PQ sources on an SDR
/// target, go through the conversion draw; everything else is a blit.
pub fn needs_draw(source_flags: u32, hdr_target: bool) -> bool {
    source_flags & SOURCE_LINEAR != 0 || (source_flags & SOURCE_PQ != 0 && !hdr_target)
}

/// `VIDEO_OUT_FORMAT_POLICIES` (imageInfo.h:404-428) + `DecodeVideoOutPixelFormat`.
pub fn decode_pixel_format(pixel_format: u64) -> Option<DisplayFormat> {
    use vk::Format as F;
    let (vk_format, bpp, bgra16) = match pixel_format {
        0x8000_0000_2200_0000 => (F::R8G8B8A8_SRGB, 4, false),
        0x8000_0000_0000_0000 => (F::B8G8R8A8_SRGB, 4, false),
        0x8100_0000_2200_0000 | 0x8100_0006_2200_0000 | 0x8100_0704_2200_0000 => {
            (F::A2B10G10R10_UNORM_PACK32, 4, false)
        }
        0x8100_0000_0000_0000 | 0x8100_0006_0000_0000 | 0x8100_0704_0000_0000 => {
            (F::A2R10G10B10_UNORM_PACK32, 4, false)
        }
        0xc001_0006_2200_0000 | 0xc001_0707_2200_0000 => (F::R16G16B16A16_SFLOAT, 8, false),
        0xc001_0006_0000_0000 | 0xc001_0707_0000_0000 => (F::R16G16B16A16_SFLOAT, 8, true),
        _ => return None,
    };
    Some(DisplayFormat {
        pixel_format,
        vk_format,
        bytes_per_pixel: bpp,
        bgra16,
        source_flags: source_flags(pixel_format),
    })
}

/// The format the presenter copies an sRGB display buffer into before scaling: the reference
/// reinterprets `*_SRGB` as `*_UNORM` (swapchain.cpp `PrepareFrame`), so the scaling filter runs
/// on the encoded values, not on linear light.
pub fn frame_format(display: vk::Format) -> vk::Format {
    match display {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        f => f,
    }
}

/// `VideoOutBufferAttribute2` (videoOut.cpp:111-124), 80 bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferAttribute {
    pub reserved0: u32,
    pub tiling_mode: u32,
    pub aspect_ratio: u32,
    pub width: u32,
    pub height: u32,
    pub pitch_in_pixel: u32,
    pub option: u64,
    pub pixel_format: u64,
    pub dcc_cb_register_clear_color: u64,
    pub dcc_control: u32,
    pub pad0: u32,
    pub reserved1: [u64; 3],
}

impl BufferAttribute {
    pub const SIZE: usize = 80;

    /// Decodes the guest structure (bounds-checked).
    pub fn parse(bytes: &[u8]) -> Result<Self, PresentError> {
        let b = bytes
            .get(..Self::SIZE)
            .ok_or(PresentError::Guest("buffer attribute truncated"))?;
        let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let u64_at = |o: usize| {
            let mut a = [0u8; 8];
            a.copy_from_slice(&b[o..o + 8]);
            u64::from_le_bytes(a)
        };
        Ok(Self {
            reserved0: u32_at(0),
            tiling_mode: u32_at(4),
            aspect_ratio: u32_at(8),
            width: u32_at(12),
            height: u32_at(16),
            pitch_in_pixel: u32_at(20),
            option: u64_at(24),
            pixel_format: u64_at(32),
            dcc_cb_register_clear_color: u64_at(40),
            dcc_control: u32_at(48),
            pad0: u32_at(52),
            reserved1: [u64_at(56), u64_at(64), u64_at(72)],
        })
    }

    /// The checks of `BufferAttributeGroup::ImageInfo` (videoOut.cpp:577-587) that do not need
    /// guest memory, then the format decode.
    pub fn display_format(&self) -> Result<DisplayFormat, PresentError> {
        // VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_STRICT_COLORIMETRY (videoOut.cpp:80).
        const STRICT_COLORIMETRY: u64 = 8;
        let bad = self.reserved0 != 0
            || self.aspect_ratio != 0
            || self.width == 0
            || self.height == 0
            || self.width > 16384
            || self.height > 16384
            || self.pitch_in_pixel != 0
            || self.option & !(STRICT_COLORIMETRY | OPTION_ALPHA_PREMULTIPLIED) != 0
            || self.tiling_mode != 0
            || self.pad0 != 0
            || self.reserved1 != [0; 3];
        if bad {
            return Err(PresentError::Guest(
                "unsupported or invalid video-out buffer attributes",
            ));
        }
        decode_pixel_format(self.pixel_format)
            .ok_or(PresentError::UnsupportedPixelFormat(self.pixel_format))
    }

    pub fn premultiplied_alpha(&self) -> bool {
        self.option & OPTION_ALPHA_PREMULTIPLIED != 0
    }
}

/// The `RegisterBuffers2` capture blob: `buffer_num` entries of four guest pointers (32 bytes),
/// then the attribute (frameCapture.cpp:2304-2309). Returns the data addresses and the attribute.
pub fn parse_register_buffers_blob(
    blob: &[u8],
    buffer_num: usize,
) -> Result<(Vec<u64>, BufferAttribute), PresentError> {
    let at = buffer_num
        .checked_mul(32)
        .filter(|&a| a <= blob.len())
        .ok_or(PresentError::Guest("register-buffers blob truncated"))?;
    let addrs = blob[..at]
        .chunks_exact(32)
        .map(|c| {
            let mut a = [0u8; 8];
            a.copy_from_slice(&c[..8]);
            u64::from_le_bytes(a)
        })
        .collect();
    Ok((addrs, BufferAttribute::parse(&blob[at..])?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policies() {
        let s = decode_pixel_format(0x8000_0000_0000_0000).unwrap();
        assert_eq!(s.vk_format, vk::Format::B8G8R8A8_SRGB);
        assert_eq!(s.source_flags, 0);
        assert!(!needs_draw(s.source_flags, false));
        let pq = decode_pixel_format(0x8100_0704_2200_0000).unwrap();
        assert_eq!(pq.vk_format, vk::Format::A2B10G10R10_UNORM_PACK32);
        assert_eq!(pq.source_flags, SOURCE_PQ);
        assert!(needs_draw(pq.source_flags, false));
        assert!(!needs_draw(pq.source_flags, true));
        let lin = decode_pixel_format(0xc001_0006_0000_0000).unwrap();
        assert_eq!(lin.source_flags, SOURCE_LINEAR);
        assert!(lin.bgra16);
        let lin_pq = decode_pixel_format(0xc001_0707_0000_0000).unwrap();
        assert_eq!(lin_pq.source_flags, SOURCE_PQ | SOURCE_LINEAR);
        assert!(decode_pixel_format(0x1234).is_none());
        assert_eq!(
            frame_format(vk::Format::B8G8R8A8_SRGB),
            vk::Format::B8G8R8A8_UNORM
        );
    }

    #[test]
    fn attribute_round_trip() {
        let mut blob = vec![0u8; 2 * 32 + BufferAttribute::SIZE];
        blob[..8].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        blob[32..40].copy_from_slice(&0x1_0200_0000u64.to_le_bytes());
        let a = 64;
        blob[a + 12..a + 16].copy_from_slice(&3840u32.to_le_bytes());
        blob[a + 16..a + 20].copy_from_slice(&2160u32.to_le_bytes());
        blob[a + 32..a + 40].copy_from_slice(&0x8000_0000_2200_0000u64.to_le_bytes());
        let (addrs, attr) = parse_register_buffers_blob(&blob, 2).unwrap();
        assert_eq!(addrs, vec![0x1_0000_0000, 0x1_0200_0000]);
        assert_eq!((attr.width, attr.height), (3840, 2160));
        assert_eq!(
            attr.display_format().unwrap().vk_format,
            vk::Format::R8G8B8A8_SRGB
        );
        assert!(parse_register_buffers_blob(&blob, 3).is_err());
        assert!(parse_register_buffers_blob(&blob[..70], 2).is_err());
        let mut bad = attr;
        bad.tiling_mode = 1;
        assert!(bad.display_format().is_err());
    }
}
