//! Mapping of guest formats to Vulkan formats, including the cases the host cannot store
//! natively (port of KytyPS5 `VulkanFormat`, `ResolveHostFormat`, `TextureGetSurfaceFormatInfo`
//! and `TextureGetRenderTargetFormat`; GPL-2.0, see NOTICE).

use crate::format::{BufferFormat, ChannelLayout, ChannelOrder, ChannelType, render_target_format};
use crate::swizzle::ComponentMapping;
use ash::vk::Format as F;
use serde::{Deserialize, Serialize};

/// What has to happen between guest bytes and the host image.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum Conversion {
    /// Bytes copy as they are.
    None,
    /// Bytes copy as they are; the host format orders components differently, fixed by the view
    /// swizzle (`host_to_storage`).
    Swizzle,
    /// Bit fields must be rearranged per texel during detiling (KytyPS5 `ColorTransform`).
    ColorTransform(ColorTransform),
    /// Stored as another format (`storage`); the translated shader converts on read
    /// (KytyPS5 `conversion_format`).
    ShaderDecode { storage: BufferFormat },
    /// Stored UNorm; sampled through an sRGB view if the device has it for this format
    /// (8 and 8_8 sRGB views are optional in Vulkan), otherwise the shader decodes.
    OptionalSrgbView,
    /// No host representation.
    Unsupported,
}

/// Per-texel bit rearrangements done by the detiler (KytyPS5 `ColorTransform`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum ColorTransform {
    /// 16_16_16_16 stored with B and R swapped (render-target alt order, 8-byte elements).
    SwapBgra16,
    /// 10_11_11 float to the host's B10G11R11 packing.
    Reverse10_11_11,
    /// 2_10_10_10 to the host's A2R10G10B10 packing.
    Rotate2_10_10_10,
}

/// A host format choice for a guest format.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct HostFormat {
    pub format: F,
    /// Logical component held by each physical host component.
    pub host_to_storage: ComponentMapping,
    pub conversion: Conversion,
}

/// Direct guest -> Vulkan table (KytyPS5 `kFormatMappings`).
pub fn vulkan_format(f: BufferFormat) -> F {
    match f.0 {
        1 => F::R8_UNORM,
        2 => F::R8_SNORM,
        3 => F::R8_USCALED,
        4 => F::R8_SSCALED,
        5 => F::R8_UINT,
        6 => F::R8_SINT,
        7 => F::R16_UNORM,
        8 => F::R16_SNORM,
        9 => F::R16_USCALED,
        10 => F::R16_SSCALED,
        11 => F::R16_UINT,
        12 => F::R16_SINT,
        13 => F::R16_SFLOAT,
        14 => F::R8G8_UNORM,
        15 => F::R8G8_SNORM,
        16 => F::R8G8_USCALED,
        17 => F::R8G8_SSCALED,
        18 => F::R8G8_UINT,
        19 => F::R8G8_SINT,
        20 => F::R32_UINT,
        21 => F::R32_SINT,
        22 => F::R32_SFLOAT,
        23 => F::R16G16_UNORM,
        24 => F::R16G16_SNORM,
        25 => F::R16G16_USCALED,
        26 => F::R16G16_SSCALED,
        27 => F::R16G16_UINT,
        28 => F::R16G16_SINT,
        29 => F::R16G16_SFLOAT,
        36 => F::B10G11R11_UFLOAT_PACK32,
        50 => F::A2B10G10R10_UNORM_PACK32,
        51 => F::A2B10G10R10_SNORM_PACK32,
        52 => F::A2B10G10R10_USCALED_PACK32,
        54 => F::A2B10G10R10_UINT_PACK32,
        56 => F::R8G8B8A8_UNORM,
        57 => F::R8G8B8A8_SNORM,
        58 => F::R8G8B8A8_USCALED,
        59 => F::R8G8B8A8_SSCALED,
        60 => F::R8G8B8A8_UINT,
        61 => F::R8G8B8A8_SINT,
        62 => F::R32G32_UINT,
        63 => F::R32G32_SINT,
        64 => F::R32G32_SFLOAT,
        65 => F::R16G16B16A16_UNORM,
        66 => F::R16G16B16A16_SNORM,
        67 => F::R16G16B16A16_USCALED,
        68 => F::R16G16B16A16_SSCALED,
        69 => F::R16G16B16A16_UINT,
        70 => F::R16G16B16A16_SINT,
        71 => F::R16G16B16A16_SFLOAT,
        72 => F::R32G32B32_UINT,
        73 => F::R32G32B32_SINT,
        74 => F::R32G32B32_SFLOAT,
        75 => F::R32G32B32A32_UINT,
        76 => F::R32G32B32A32_SINT,
        77 => F::R32G32B32A32_SFLOAT,
        128 => F::R8_UNORM,
        129 => F::R8G8_UNORM,
        130 => F::R8G8B8A8_SRGB,
        132 => F::E5B9G9R9_UFLOAT_PACK32,
        133 => F::B5G6R5_UNORM_PACK16,
        134 => F::A1R5G5B5_UNORM_PACK16,
        135 => F::R5G5B5A1_UNORM_PACK16,
        136 => F::R4G4B4A4_UNORM_PACK16,
        169 => F::BC1_RGBA_UNORM_BLOCK,
        170 => F::BC1_RGBA_SRGB_BLOCK,
        171 => F::BC2_UNORM_BLOCK,
        172 => F::BC2_SRGB_BLOCK,
        173 => F::BC3_UNORM_BLOCK,
        174 => F::BC3_SRGB_BLOCK,
        175 => F::BC4_UNORM_BLOCK,
        176 => F::BC4_SNORM_BLOCK,
        177 => F::BC5_UNORM_BLOCK,
        178 => F::BC5_SNORM_BLOCK,
        179 => F::BC6H_UFLOAT_BLOCK,
        180 => F::BC6H_SFLOAT_BLOCK,
        181 => F::BC7_UNORM_BLOCK,
        182 => F::BC7_SRGB_BLOCK,
        _ => F::UNDEFINED,
    }
}

/// KytyPS5 `ResolveHostFormat(format, order)`.
fn resolve_host(f: BufferFormat, order: ChannelOrder) -> (F, ComponentMapping) {
    match f {
        BufferFormat::F10_11_11_FLOAT => {
            return (F::B10G11R11_UFLOAT_PACK32, ComponentMapping::BGRA);
        }
        BufferFormat::F2_10_10_10_UNORM => {
            return (F::A2R10G10B10_UNORM_PACK32, ComponentMapping::ABGR);
        }
        _ => {}
    }
    if order.0 == 1 {
        match f {
            BufferFormat::R8G8B8A8_UNORM => return (F::B8G8R8A8_UNORM, ComponentMapping::BGRA),
            BufferFormat::R8G8B8A8_SNORM => return (F::B8G8R8A8_SNORM, ComponentMapping::BGRA),
            BufferFormat::R8G8B8A8_SRGB => return (F::B8G8R8A8_SRGB, ComponentMapping::BGRA),
            BufferFormat::F10_10_10_2_UNORM => {
                return (F::A2R10G10B10_UNORM_PACK32, ComponentMapping::BGRA);
            }
            _ => {}
        }
    }
    let vk = vulkan_format(f);
    let m = match f {
        BufferFormat::F5_5_5_1_UNORM => ComponentMapping::BGRA,
        BufferFormat::F1_5_5_5_UNORM | BufferFormat::F4_4_4_4_UNORM => ComponentMapping::ABGR,
        _ => ComponentMapping::RGBA,
    };
    (vk, m)
}

/// Host format of a sampled/storage texture of guest format `f` (KytyPS5
/// `TextureGetSurfaceFormatInfo` plus the detiler's colour transforms).
pub fn texture_host_format(f: BufferFormat) -> HostFormat {
    let storage = f.texture_storage_format();
    let (vk, m) = resolve_host(storage, ChannelOrder(0));
    if vk == F::UNDEFINED {
        return HostFormat {
            format: vk,
            host_to_storage: m,
            conversion: Conversion::Unsupported,
        };
    }
    let conversion = if storage != f {
        Conversion::ShaderDecode { storage }
    } else {
        match f {
            BufferFormat::F10_11_11_FLOAT => {
                Conversion::ColorTransform(ColorTransform::Reverse10_11_11)
            }
            BufferFormat::F2_10_10_10_UNORM => {
                Conversion::ColorTransform(ColorTransform::Rotate2_10_10_10)
            }
            BufferFormat::R8_SRGB | BufferFormat::R8G8_SRGB => Conversion::OptionalSrgbView,
            _ if !m.is_identity() => Conversion::Swizzle,
            _ => Conversion::None,
        }
    };
    HostFormat {
        format: vk,
        host_to_storage: m,
        conversion,
    }
}

/// Host format of a colour target (KytyPS5 `TextureGetRenderTargetFormat`), with the mapping
/// from host components to the shader's logical outputs. `r4g4b4a4_rt`: device renders
/// 4_4_4_4 (else 5_5_5_1 is used, as the reference does).
pub fn render_target_host_format(
    layout: ChannelLayout,
    ty: ChannelType,
    order: ChannelOrder,
    r4g4b4a4_rt: bool,
) -> Option<(HostFormat, BufferFormat)> {
    let layout = if layout.0 == 19 && !r4g4b4a4_rt {
        ChannelLayout(17)
    } else {
        layout
    };
    let (guest, components) = render_target_format(layout, ty, order)?;
    let backing = if guest == BufferFormat::F11_11_10_UNORM {
        guest.texture_storage_format()
    } else {
        guest
    };
    let (vk, m) = resolve_host(backing, order);
    if vk == F::UNDEFINED {
        return None;
    }
    const ORDER: [[ComponentMapping; 4]; 4] = [
        [ComponentMapping::RGBA; 4],
        [
            ComponentMapping::GR,
            ComponentMapping::RABG,
            ComponentMapping::RGAB,
            ComponentMapping::BGRA,
        ],
        [
            ComponentMapping::BGRA,
            ComponentMapping::GR,
            ComponentMapping::BGRA,
            ComponentMapping::ABGR,
        ],
        [
            ComponentMapping::AGBA,
            ComponentMapping::ARBG,
            ComponentMapping::AGBR,
            ComponentMapping::ARGB,
        ],
    ];
    let om = ORDER[usize::from(order.0 & 3)][usize::from(components.clamp(1, 4) - 1)];
    let conversion = if backing != guest {
        Conversion::ShaderDecode { storage: backing }
    } else {
        Conversion::None
    };
    Some((
        HostFormat {
            format: vk,
            host_to_storage: m.then(om),
            conversion,
        },
        guest,
    ))
}

/// Host formats of a Z16 target with S8 stencil, in the order the reference tries them
/// (KytyPS5 `DEPTH_FORMAT_POLICIES`, imageInfo.h). Z16 without stencil and Z32F have one
/// candidate each (D16, D32 / D32S8), no fallback.
pub const Z16_S8_FORMATS: [F; 3] = [
    F::D16_UNORM_S8_UINT,
    F::D24_UNORM_S8_UINT,
    F::D32_SFLOAT_S8_UINT,
];

/// The image usage the reference asks the device about for a depth target format
/// (`DepthTargetImageUsage`, imageInfo.h).
pub const DEPTH_TARGET_USAGE: ash::vk::ImageUsageFlags = ash::vk::ImageUsageFlags::from_raw(
    ash::vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT.as_raw()
        | ash::vk::ImageUsageFlags::SAMPLED.as_raw()
        | ash::vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | ash::vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

/// The reference's host format for Z16 with S8 (`ResolveHostDepthAttachmentFormat`,
/// depthRenderTarget.cpp): the first of [`Z16_S8_FORMATS`] the device supports as a 2D
/// optimal-tiling image with [`DEPTH_TARGET_USAGE`] (`supported`); `UNDEFINED` when none is.
/// RADV takes D16_UNORM_S8_UINT, NVIDIA (no D16S8) D24_UNORM_S8_UINT.
pub fn z16_s8_host_format(supported: impl Fn(F) -> bool) -> F {
    Z16_S8_FORMATS
        .into_iter()
        .find(|&f| supported(f))
        .unwrap_or(F::UNDEFINED)
}

/// Depth formats (`DB_Z_INFO.FORMAT`: 1 Z16, 3 Z32F; `DB_STENCIL_INFO.FORMAT`: 1 S8).
/// `z16_s8`: the host's format for Z16 with S8 ([`z16_s8_host_format`]; D16_UNORM_S8_UINT on
/// RADV).
pub fn depth_host_format(z_format: u8, stencil: bool, z16_s8: F) -> F {
    match (z_format, stencil) {
        (1, false) => F::D16_UNORM,
        (1, true) => z16_s8,
        (3, false) => F::D32_SFLOAT,
        (3, true) => F::D32_SFLOAT_S8_UINT,
        (0, true) => F::S8_UINT,
        _ => F::UNDEFINED,
    }
}

/// One line per known guest format whose texture needs something beyond a byte copy, or has no
/// host format at all (the list asked for by the brief).
pub fn conversion_table() -> Vec<(BufferFormat, HostFormat)> {
    (0u16..=200)
        .map(BufferFormat)
        .filter(|f| f.info().is_some())
        .map(|f| (f, texture_host_format(f)))
        .filter(|(_, h)| h.conversion != Conversion::None)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_cases() {
        let h = texture_host_format(BufferFormat::F11_11_10_UINT);
        assert_eq!(h.format, F::R32_UINT);
        assert!(matches!(h.conversion, Conversion::ShaderDecode { .. }));
        assert_eq!(
            texture_host_format(BufferFormat::BC7_SRGB).format,
            F::BC7_SRGB_BLOCK
        );
        assert_eq!(
            texture_host_format(BufferFormat::BC7_SRGB).conversion,
            Conversion::None
        );
        assert_eq!(
            texture_host_format(BufferFormat::FMASK8_S2_F1).conversion,
            Conversion::Unsupported
        );
        assert_eq!(
            texture_host_format(BufferFormat::F10_10_10_2_FLOAT).conversion,
            Conversion::Unsupported
        );
        let (rt, g) =
            render_target_host_format(ChannelLayout(10), ChannelType(0), ChannelOrder(1), true)
                .unwrap();
        assert_eq!(rt.format, F::B8G8R8A8_UNORM);
        assert_eq!(g, BufferFormat::R8G8B8A8_UNORM);
        assert!(!conversion_table().is_empty());
    }

    #[test]
    fn z16_s8_fallback() {
        // RADV: D16S8. NVIDIA: no D16S8, D24S8. Neither: D32S8. Nothing: undefined.
        assert_eq!(z16_s8_host_format(|_| true), F::D16_UNORM_S8_UINT);
        assert_eq!(
            z16_s8_host_format(|f| f != F::D16_UNORM_S8_UINT),
            F::D24_UNORM_S8_UINT
        );
        assert_eq!(
            z16_s8_host_format(|f| f == F::D32_SFLOAT_S8_UINT),
            F::D32_SFLOAT_S8_UINT
        );
        assert_eq!(z16_s8_host_format(|_| false), F::UNDEFINED);
        let d24 = F::D24_UNORM_S8_UINT;
        assert_eq!(depth_host_format(1, true, d24), d24);
        assert_eq!(depth_host_format(1, false, d24), F::D16_UNORM);
        assert_eq!(depth_host_format(3, true, d24), F::D32_SFLOAT_S8_UINT);
        assert_eq!(depth_host_format(0, true, d24), F::S8_UINT);
    }
}
