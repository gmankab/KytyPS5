//! Format facts: texel block size per aspect (for copy range checks) and the device's format
//! support (so callers can pick storage/attachment/blit paths and fall back).

use ash::vk;
use serde::{Deserialize, Serialize};

use crate::context::DeviceShared;

/// Texel block of a format: `width x height` texels in `bytes` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockInfo {
    pub width: u32,
    pub height: u32,
    pub bytes: u32,
}

const fn px(bytes: u32) -> Option<BlockInfo> {
    Some(BlockInfo {
        width: 1,
        height: 1,
        bytes,
    })
}

const fn blk(width: u32, height: u32, bytes: u32) -> Option<BlockInfo> {
    Some(BlockInfo {
        width,
        height,
        bytes,
    })
}

/// Block size of `format` for the given aspect as buffer<->image copies lay it out (depth and
/// stencil are copied per aspect). `None` for formats the table does not know (multi-planar,
/// vendor formats) and for aspects the format lacks.
#[must_use]
pub fn block_info(format: vk::Format, aspect: vk::ImageAspectFlags) -> Option<BlockInfo> {
    let r = format.as_raw();
    let depth = aspect == vk::ImageAspectFlags::DEPTH;
    let stencil = aspect == vk::ImageAspectFlags::STENCIL;
    // Depth/stencil formats (124..=130).
    match format {
        vk::Format::D16_UNORM => return if depth { px(2) } else { None },
        vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D32_SFLOAT => {
            return if depth { px(4) } else { None };
        }
        vk::Format::S8_UINT => return if stencil { px(1) } else { None },
        vk::Format::D16_UNORM_S8_UINT => {
            return if depth {
                px(2)
            } else if stencil {
                px(1)
            } else {
                None
            };
        }
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
            return if depth {
                px(4)
            } else if stencil {
                px(1)
            } else {
                None
            };
        }
        vk::Format::A4R4G4B4_UNORM_PACK16 | vk::Format::A4B4G4R4_UNORM_PACK16 => {
            return if aspect == vk::ImageAspectFlags::COLOR {
                px(2)
            } else {
                None
            };
        }
        _ => {}
    }
    if aspect != vk::ImageAspectFlags::COLOR {
        return None;
    }
    match r {
        1 => px(1),
        2..=8 => px(2),
        9..=15 => px(1),
        16..=22 => px(2),
        23..=36 => px(3),
        37..=69 => px(4),
        70..=76 => px(2),
        77..=83 => px(4),
        84..=90 => px(6),
        91..=97 => px(8),
        98..=100 => px(4),
        101..=103 => px(8),
        104..=106 => px(12),
        107..=109 => px(16),
        110..=112 => px(8),
        113..=115 => px(16),
        116..=118 => px(24),
        119..=121 => px(32),
        122 | 123 => px(4),
        // BC1 (131..=134), BC4 (139, 140): 8 bytes per 4x4; BC2/3/5/6H/7: 16.
        131..=134 | 139 | 140 => blk(4, 4, 8),
        135..=138 | 141..=146 => blk(4, 4, 16),
        // ETC2 RGB8 / RGB8A1 (147..=150), EAC R11 (153, 154): 8; ETC2 RGBA8, EAC RG11: 16.
        147..=150 | 153 | 154 => blk(4, 4, 8),
        151 | 152 | 155 | 156 => blk(4, 4, 16),
        157..=184 => {
            const ASTC: [(u32, u32); 14] = [
                (4, 4),
                (5, 4),
                (5, 5),
                (6, 5),
                (6, 6),
                (8, 5),
                (8, 6),
                (8, 8),
                (10, 5),
                (10, 6),
                (10, 8),
                (10, 10),
                (12, 10),
                (12, 12),
            ];
            let (w, h) = ASTC[((r - 157) / 2) as usize];
            blk(w, h, 16)
        }
        _ => None,
    }
}

/// The aspects a format has.
#[must_use]
pub fn aspects_of(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D16_UNORM | vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D32_SFLOAT => {
            vk::ImageAspectFlags::DEPTH
        }
        vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// Whether the format is block-compressed.
#[must_use]
pub fn is_compressed(format: vk::Format) -> bool {
    block_info(format, vk::ImageAspectFlags::COLOR).is_some_and(|b| b.width > 1)
}

/// What the device supports for a format (`vkGetPhysicalDeviceFormatProperties2` with
/// `VkFormatProperties3`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FormatSupport {
    pub linear: vk::FormatFeatureFlags2,
    pub optimal: vk::FormatFeatureFlags2,
    pub buffer: vk::FormatFeatureFlags2,
}

impl FormatSupport {
    fn has(&self, f: vk::FormatFeatureFlags2) -> bool {
        self.optimal.contains(f)
    }
    /// Sampled with optimal tiling.
    #[must_use]
    pub fn sampled(&self) -> bool {
        self.has(vk::FormatFeatureFlags2::SAMPLED_IMAGE)
    }
    /// Linear filtering when sampled.
    #[must_use]
    pub fn filter_linear(&self) -> bool {
        self.has(vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR)
    }
    /// Storage image.
    #[must_use]
    pub fn storage(&self) -> bool {
        self.has(vk::FormatFeatureFlags2::STORAGE_IMAGE)
    }
    /// Storage image written without a format qualifier.
    #[must_use]
    pub fn storage_write_without_format(&self) -> bool {
        self.has(vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT)
    }
    #[must_use]
    pub fn color_attachment(&self) -> bool {
        self.has(vk::FormatFeatureFlags2::COLOR_ATTACHMENT)
    }
    #[must_use]
    pub fn color_attachment_blend(&self) -> bool {
        self.has(vk::FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND)
    }
    #[must_use]
    pub fn depth_stencil_attachment(&self) -> bool {
        self.has(vk::FormatFeatureFlags2::DEPTH_STENCIL_ATTACHMENT)
    }
    #[must_use]
    pub fn blit_src(&self) -> bool {
        self.has(vk::FormatFeatureFlags2::BLIT_SRC)
    }
    #[must_use]
    pub fn blit_dst(&self) -> bool {
        self.has(vk::FormatFeatureFlags2::BLIT_DST)
    }
    #[must_use]
    pub fn transfer(&self) -> bool {
        self.has(vk::FormatFeatureFlags2::TRANSFER_SRC | vk::FormatFeatureFlags2::TRANSFER_DST)
    }
    /// Usable as a vertex attribute.
    #[must_use]
    pub fn vertex_buffer(&self) -> bool {
        self.buffer.contains(vk::FormatFeatureFlags2::VERTEX_BUFFER)
    }
    /// Nothing supported at all (unknown to the driver).
    #[must_use]
    pub fn unsupported(&self) -> bool {
        self.linear.is_empty() && self.optimal.is_empty() && self.buffer.is_empty()
    }
}

/// Limits for one image configuration (`vkGetPhysicalDeviceImageFormatProperties2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageFormatLimits {
    pub max_extent: [u32; 3],
    pub max_mip_levels: u32,
    pub max_array_layers: u32,
    /// `VkSampleCountFlags` bits.
    pub sample_counts: u32,
    pub max_resource_size: u64,
}

pub(crate) fn format_support(s: &DeviceShared, format: vk::Format) -> FormatSupport {
    let mut p3 = vk::FormatProperties3::default();
    let mut p2 = vk::FormatProperties2::default().push_next(&mut p3);
    // SAFETY: physical device of this instance; chained struct is a local.
    unsafe {
        s.instance
            .get_physical_device_format_properties2(s.physical, format, &mut p2)
    };
    FormatSupport {
        linear: p3.linear_tiling_features,
        optimal: p3.optimal_tiling_features,
        buffer: p3.buffer_features,
    }
}

pub(crate) fn image_format_limits(
    s: &DeviceShared,
    format: vk::Format,
    ty: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
) -> Option<ImageFormatLimits> {
    let info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(format)
        .ty(ty)
        .tiling(tiling)
        .usage(usage)
        .flags(flags);
    let mut out = vk::ImageFormatProperties2::default();
    // SAFETY: physical device of this instance; structs are locals.
    let r = unsafe {
        s.instance
            .get_physical_device_image_format_properties2(s.physical, &info, &mut out)
    };
    r.ok()?;
    let p = out.image_format_properties;
    Some(ImageFormatLimits {
        max_extent: [p.max_extent.width, p.max_extent.height, p.max_extent.depth],
        max_mip_levels: p.max_mip_levels,
        max_array_layers: p.max_array_layers,
        sample_counts: p.sample_counts.as_raw(),
        max_resource_size: p.max_resource_size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_sizes() {
        let c = vk::ImageAspectFlags::COLOR;
        assert_eq!(block_info(vk::Format::R8G8B8A8_UNORM, c).unwrap().bytes, 4);
        assert_eq!(block_info(vk::Format::B8G8R8A8_SRGB, c).unwrap().bytes, 4);
        assert_eq!(
            block_info(vk::Format::A2B10G10R10_UNORM_PACK32, c)
                .unwrap()
                .bytes,
            4
        );
        assert_eq!(
            block_info(vk::Format::R16G16B16A16_SFLOAT, c)
                .unwrap()
                .bytes,
            8
        );
        assert_eq!(
            block_info(vk::Format::R32G32B32_SFLOAT, c).unwrap().bytes,
            12
        );
        assert_eq!(block_info(vk::Format::R8_UNORM, c).unwrap().bytes, 1);
        assert_eq!(
            block_info(vk::Format::B10G11R11_UFLOAT_PACK32, c)
                .unwrap()
                .bytes,
            4
        );
        assert_eq!(
            block_info(vk::Format::BC1_RGBA_SRGB_BLOCK, c),
            Some(BlockInfo {
                width: 4,
                height: 4,
                bytes: 8
            })
        );
        assert_eq!(
            block_info(vk::Format::BC7_UNORM_BLOCK, c).unwrap().bytes,
            16
        );
        assert_eq!(block_info(vk::Format::BC4_SNORM_BLOCK, c).unwrap().bytes, 8);
        assert_eq!(
            block_info(vk::Format::BC6H_UFLOAT_BLOCK, c).unwrap().bytes,
            16
        );
        assert_eq!(
            block_info(vk::Format::ASTC_12X12_SRGB_BLOCK, c),
            Some(BlockInfo {
                width: 12,
                height: 12,
                bytes: 16
            })
        );
        assert_eq!(
            block_info(vk::Format::ASTC_8X5_UNORM_BLOCK, c),
            Some(BlockInfo {
                width: 8,
                height: 5,
                bytes: 16
            })
        );
        let d = vk::ImageAspectFlags::DEPTH;
        let s = vk::ImageAspectFlags::STENCIL;
        assert_eq!(
            block_info(vk::Format::D32_SFLOAT_S8_UINT, d).unwrap().bytes,
            4
        );
        assert_eq!(
            block_info(vk::Format::D32_SFLOAT_S8_UINT, s).unwrap().bytes,
            1
        );
        assert_eq!(block_info(vk::Format::D32_SFLOAT_S8_UINT, c), None);
        assert_eq!(block_info(vk::Format::R8G8B8A8_UNORM, d), None);
        assert_eq!(block_info(vk::Format::G8_B8R8_2PLANE_420_UNORM, c), None);
        assert!(is_compressed(vk::Format::BC3_UNORM_BLOCK));
        assert!(!is_compressed(vk::Format::R8G8B8A8_UNORM));
        assert_eq!(
            aspects_of(vk::Format::D24_UNORM_S8_UINT),
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        );
    }
}
