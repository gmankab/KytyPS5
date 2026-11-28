//! Texture descriptor (T#, 8 dwords; 4 for "r128" resources), and the physical image and view
//! it selects. Field layout as KytyPS5 `ShaderTextureResource`; the image/view derivation
//! follows `RenderExecutor::PrepareTexture` (descriptors.cpp) without the shader-side resource
//! info, which callers pass as [`TextureUsage`].

use crate::Error;
use crate::format::BufferFormat;
use crate::swizzle::{Swizzle, ViewSwizzle, view_swizzle};
use crate::vkmap::{Conversion, texture_host_format};
use serde::{Deserialize, Serialize};

/// Swizzle (tiling) mode, 5 bits (`SW_MODE`).
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default, Serialize, Deserialize,
)]
pub struct TileMode(pub u8);

impl TileMode {
    pub const LINEAR: Self = Self(0x00);
    pub const STANDARD_256B: Self = Self(0x01);
    pub const STANDARD_4KB: Self = Self(0x05);
    pub const STANDARD_64KB: Self = Self(0x09);
    pub const PRT: Self = Self(0x11);
    pub const DEPTH: Self = Self(0x18);
    pub const RENDER_TARGET: Self = Self(0x1b);

    pub fn name(self) -> String {
        match self {
            Self::LINEAR => "linear".into(),
            Self::STANDARD_256B => "standard256B".into(),
            Self::STANDARD_4KB => "standard4KB".into(),
            Self::STANDARD_64KB => "standard64KB".into(),
            Self::PRT => "prt64KB".into(),
            Self::DEPTH => "depth64KB".into(),
            Self::RENDER_TARGET => "renderTarget64KB".into(),
            Self(v) => format!("sw#{v:#x}"),
        }
    }

    /// Modes the reference emulator implements.
    pub fn is_known(self) -> bool {
        matches!(self.0, 0x00 | 0x01 | 0x05 | 0x09 | 0x11 | 0x18 | 0x1b)
    }
}

/// T# resource type (4 bits).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Serialize, Deserialize)]
pub struct ImageType(pub u8);

impl ImageType {
    pub const COLOR_1D: Self = Self(8);
    pub const COLOR_2D: Self = Self(9);
    pub const COLOR_3D: Self = Self(10);
    pub const CUBE: Self = Self(11);
    pub const COLOR_1D_ARRAY: Self = Self(12);
    pub const COLOR_2D_ARRAY: Self = Self(13);
    pub const COLOR_2D_MSAA: Self = Self(14);
    pub const COLOR_2D_MSAA_ARRAY: Self = Self(15);

    pub fn name(self) -> String {
        match self.0 {
            8 => "1D".into(),
            9 => "2D".into(),
            10 => "3D".into(),
            11 => "cube".into(),
            12 => "1D-array".into(),
            13 => "2D-array".into(),
            14 => "2D-msaa".into(),
            15 => "2D-msaa-array".into(),
            v => format!("type#{v}"),
        }
    }

    pub fn is_msaa(self) -> bool {
        matches!(self.0, 14 | 15)
    }
}

/// A decoded T#.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct TextureDescriptor {
    pub words: [u32; 8],
    /// Only the first four dwords are meaningful (128-bit resource).
    pub r128: bool,
    /// Base address (40 bits << 8).
    pub base: u64,
    /// Minimum LOD clamp, unsigned 4.8 fixed point.
    pub min_lod: u16,
    pub format: BufferFormat,
    pub width: u32,
    pub height: u32,
    pub dst_sel: Swizzle,
    pub base_level: u8,
    pub last_level: u8,
    pub tile_mode: TileMode,
    pub bc_swizzle: u8,
    pub image_type: ImageType,
    /// Raw DEPTH field: depth - 1 for 3D, last array slice for arrays and cubes.
    pub depth: u16,
    pub base_array: u16,
    pub array_pitch: u8,
    pub max_mip: u8,
    pub perf_mod: u8,
    pub mip_stats_enable: bool,
    pub mip_stats_id: u8,
    pub msaa_depth: bool,
    pub meta_pipe_aligned: bool,
    pub write_compress: bool,
    pub meta_compress: bool,
    pub dcc_alpha_pos: bool,
    pub dcc_color_transform: bool,
    /// Metadata (DCC/HTILE) address, already shifted to bytes.
    pub meta_addr: u64,
}

impl TextureDescriptor {
    /// Decodes a T#; `dword_count` 4 marks a 128-bit resource (upper dwords ignored).
    pub fn decode(w: &[u32; 8], dword_count: u32) -> Self {
        let r128 = dword_count == 4;
        let mut words = *w;
        if r128 {
            words[4..].fill(0);
        }
        let w = &words;
        Self {
            words: *w,
            r128,
            base: ((u64::from(w[0]) | (u64::from(w[1]) << 32)) & 0xFF_FFFF_FFFF) << 8,
            min_lod: ((w[1] >> 8) & 0xFFF) as u16,
            format: BufferFormat(((w[1] >> 20) & 0x1FF) as u16),
            width: (((w[1] >> 30) & 3) | ((w[2] & 0xFFF) << 2)) + 1,
            height: ((w[2] >> 14) & 0x3FFF) + 1,
            dst_sel: Swizzle::from_raw(w[3] & 0xFFF),
            base_level: ((w[3] >> 12) & 0xF) as u8,
            last_level: ((w[3] >> 16) & 0xF) as u8,
            tile_mode: TileMode(((w[3] >> 20) & 0x1F) as u8),
            bc_swizzle: ((w[3] >> 25) & 7) as u8,
            image_type: ImageType(((w[3] >> 28) & 0xF) as u8),
            depth: (w[4] & 0x1FFF) as u16,
            base_array: ((w[4] >> 16) & 0x1FFF) as u16,
            array_pitch: (w[5] & 0xF) as u8,
            max_mip: ((w[5] >> 4) & 0xF) as u8,
            perf_mod: ((w[5] >> 20) & 7) as u8,
            mip_stats_enable: (w[5] >> 25) & 1 == 1,
            mip_stats_id: (w[6] & 0xFF) as u8,
            msaa_depth: (w[6] >> 10) & 1 == 1,
            meta_pipe_aligned: (w[6] >> 19) & 1 == 1,
            write_compress: (w[6] >> 20) & 1 == 1,
            meta_compress: (w[6] >> 21) & 1 == 1,
            dcc_alpha_pos: (w[6] >> 22) & 1 == 1,
            dcc_color_transform: (w[6] >> 23) & 1 == 1,
            meta_addr: ((u64::from((w[6] >> 24) & 0xFF)) | (u64::from(w[7]) << 8)) << 8,
        }
    }

    pub fn is_null(&self) -> bool {
        self.base == 0
    }

    /// Reserved T# bits are zero and the upper words carry only the known fields (KytyPS5
    /// `IsCanonicalTextureEncoding`).
    pub fn is_canonical(&self) -> bool {
        let w = &self.words;
        let f3 = self.dst_sel.raw()
            | (u32::from(self.base_level) << 12)
            | (u32::from(self.last_level) << 16)
            | (u32::from(self.tile_mode.0) << 20)
            | (u32::from(self.image_type.0) << 28);
        if w[1] & (1 << 29) != 0 || w[2] & 0xF000_3000 != 0 || w[3] != f3 {
            return false;
        }
        if self.r128 {
            return true;
        }
        let f4 = u32::from(self.depth) | (u32::from(self.base_array) << 16);
        let f5 = (u32::from(self.perf_mod) << 20)
            | (u32::from(self.mip_stats_enable) << 25)
            | (u32::from(self.max_mip) << 4);
        w[4] == f4 && w[5] == f5
    }
}

/// Shader-side facts about how a texture is used (from the translator's resource info).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct TextureUsage {
    /// Bound as a storage image.
    pub storage: bool,
    /// The shader selects mips dynamically (IMAGE_*_MIP).
    pub dynamic_mip: bool,
    /// Sampler skips degamma: sRGB images are read through a UNorm view.
    pub skip_degamma: bool,
}

/// Physical surface class of an image.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum ImageDim {
    /// 1D and 2D images (1D are 2D one texel high), arrays, cubes, MSAA.
    D2,
    D3,
}

/// Metadata attached to a texture.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum Metadata {
    None,
    /// Colour compression (DCC) at an address.
    Dcc {
        addr: u64,
    },
    /// Depth HTILE at an address.
    Htile {
        addr: u64,
    },
}

/// Identity of a physical guest surface: everything that changes its memory layout or host
/// format. Views of the same surface share one `ImageKey`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct ImageKey {
    pub address: u64,
    pub format: BufferFormat,
    pub tile_mode: TileMode,
    pub dim: ImageDim,
    pub width: u32,
    pub height: u32,
    /// Depth of 3D images, 1 otherwise.
    pub depth: u32,
    pub levels: u32,
    pub layers: u32,
    pub samples: u32,
    pub metadata: Metadata,
}

/// Vulkan image view type (raw values of `VkImageViewType`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum ViewType {
    D2,
    D3,
    Cube,
    D2Array,
    CubeArray,
}

impl ViewType {
    pub fn to_vk(self) -> ash::vk::ImageViewType {
        use ash::vk::ImageViewType as V;
        match self {
            Self::D2 => V::TYPE_2D,
            Self::D3 => V::TYPE_3D,
            Self::Cube => V::CUBE,
            Self::D2Array => V::TYPE_2D_ARRAY,
            Self::CubeArray => V::CUBE_ARRAY,
        }
    }
}

/// View parameters of one T# on its image.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct ViewDesc {
    pub view_type: ViewType,
    /// Raw `VkFormat` of the view.
    pub format: i32,
    pub base_level: u32,
    pub level_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    /// LOD clamp relative to `base_level`, unsigned 4.8.
    pub min_lod: u32,
    pub swizzle: ViewSwizzle,
}

/// Facts recorded while deriving image and view (for statistics and safe-lane reasons).
pub mod quirk {
    /// LAST_LEVEL exceeds MAX_MIP: the view was clamped to the stored chain.
    pub const VIEW_BEYOND_MAX_MIP: u32 = 1 << 0;
    /// More levels than the extent allows; clamped to the host maximum.
    pub const LEVELS_CLAMPED: u32 = 1 << 1;
    /// Non-canonical encoding (reserved bits set).
    pub const NON_CANONICAL: u32 = 1 << 2;
    /// Cube with fewer than six slices declared (stored with six).
    pub const CUBE_PADDED: u32 = 1 << 3;
    /// MIN_LOD above LAST_LEVEL (the reference exits; here clamped).
    pub const MIN_LOD_CLAMPED: u32 = 1 << 4;
}

/// The physical image and the view a T# selects.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct TextureBinding {
    pub image: ImageKey,
    pub view: ViewDesc,
    pub quirks: u32,
}

impl TextureDescriptor {
    /// Derives image key and view. Errors are "cannot be represented" cases (safe-lane
    /// reasons), never panics.
    pub fn binding(&self, usage: TextureUsage) -> Result<TextureBinding, Error> {
        if self.is_null() {
            return Err(Error::Null);
        }
        let mut quirks = 0;
        if !self.is_canonical() {
            quirks |= quirk::NON_CANONICAL;
        }
        if !self.tile_mode.is_known() {
            return Err(Error::Unsupported(format!(
                "tile mode {}",
                self.tile_mode.name()
            )));
        }
        let it = self.image_type;
        if !(8..=15).contains(&it.0) {
            return Err(Error::Unsupported(format!("image type {}", it.name())));
        }
        let info = self
            .format
            .info()
            .ok_or_else(|| Error::Unsupported(format!("format {}", self.format.name())))?;
        if info.element_bytes == 0 {
            return Err(Error::Unsupported(format!("format {}", self.format.name())));
        }
        let msaa = it.is_msaa();
        let max_mip = if self.r128 {
            self.last_level
        } else {
            self.max_mip
        };
        let physical_levels = if msaa { 1 } else { u32::from(max_mip) + 1 };
        let base = u32::from(self.base_level);
        let last = u32::from(self.last_level);
        if !msaa && base > last {
            return Err(Error::Unsupported(format!(
                "base level {base} > last level {last}"
            )));
        }
        if msaa && (base != 0 || last == 0 || last > 3) {
            return Err(Error::Unsupported("MSAA level encoding".into()));
        }
        let samples = if msaa { 1u32 << last } else { 1 };
        let mut view_levels = if msaa || (usage.storage && !usage.dynamic_mip) {
            1
        } else {
            last - base + 1
        };
        let mut levels = physical_levels;
        if !msaa && base + view_levels > physical_levels {
            if base >= physical_levels {
                return Err(Error::Unsupported(format!(
                    "view base level {base} beyond MAX_MIP {max_mip}"
                )));
            }
            quirks |= quirk::VIEW_BEYOND_MAX_MIP;
            view_levels = physical_levels - base;
        }
        let volume = it == ImageType::COLOR_3D;
        let depth_field = u32::from(self.depth) + 1;
        let layered = matches!(it.0, 12 | 13 | 15) || it == ImageType::CUBE;
        let mut layers = if layered { depth_field } else { 1 };
        if it == ImageType::CUBE && layers < 6 {
            layers = 6;
            quirks |= quirk::CUBE_PADDED;
        }
        let depth = if volume { depth_field } else { 1 };
        let host_levels = 32 - self.width.max(self.height).max(depth).leading_zeros();
        if levels > host_levels {
            quirks |= quirk::LEVELS_CLAMPED;
            levels = host_levels;
        }
        let mut view_base = base.min(levels - 1);
        view_levels = view_levels.min(levels - view_base).max(1);
        if view_base + view_levels > levels {
            view_base = levels - view_levels;
        }
        let base_layer = u32::from(self.base_array);
        if base_layer >= layers {
            return Err(Error::Unsupported(format!(
                "base layer {base_layer} >= {layers} layers"
            )));
        }
        let metadata = if !self.r128 && self.meta_compress {
            if self.tile_mode == TileMode::DEPTH {
                Metadata::Htile {
                    addr: self.meta_addr,
                }
            } else {
                Metadata::Dcc {
                    addr: self.meta_addr,
                }
            }
        } else {
            Metadata::None
        };
        let host = texture_host_format(self.format);
        if host.conversion == Conversion::Unsupported {
            return Err(Error::Unsupported(format!(
                "no host format for {}",
                self.format.name()
            )));
        }
        let mut view_format = host.format;
        if usage.skip_degamma {
            view_format = srgb_to_unorm(view_format);
        }
        let swizzle = if usage.storage || matches!(host.conversion, Conversion::ShaderDecode { .. })
        {
            ViewSwizzle([0; 4])
        } else {
            view_swizzle(self.dst_sel, host.host_to_storage)
                .ok_or_else(|| Error::Unsupported("reserved component select".into()))?
        };
        let (view_type, vb_layer, layer_count) = if volume {
            (ViewType::D3, 0, 1)
        } else if it == ImageType::CUBE {
            let n = layers - base_layer;
            if base_layer % 6 == 0 && n == 6 {
                (ViewType::Cube, base_layer, 6)
            } else if base_layer % 6 == 0 && n % 6 == 0 {
                (ViewType::CubeArray, base_layer, n)
            } else {
                (ViewType::D2Array, base_layer, n)
            }
        } else if layered {
            (ViewType::D2Array, base_layer, layers - base_layer)
        } else {
            (ViewType::D2, base_layer, 1)
        };
        let mut min_lod = u32::from(self.min_lod);
        if min_lod > last * 256 {
            quirks |= quirk::MIN_LOD_CLAMPED;
            min_lod = last * 256;
        }
        let min_lod = min_lod.saturating_sub(base * 256);
        Ok(TextureBinding {
            image: ImageKey {
                address: self.base,
                format: self.format,
                tile_mode: self.tile_mode,
                dim: if volume { ImageDim::D3 } else { ImageDim::D2 },
                width: self.width,
                height: self.height,
                depth,
                levels,
                layers,
                samples,
                metadata,
            },
            view: ViewDesc {
                view_type,
                format: view_format.as_raw(),
                base_level: view_base,
                level_count: view_levels,
                base_layer: vb_layer,
                layer_count,
                min_lod,
                swizzle,
            },
            quirks,
        })
    }
}

fn srgb_to_unorm(f: ash::vk::Format) -> ash::vk::Format {
    use ash::vk::Format as F;
    match f {
        F::R8G8B8A8_SRGB => F::R8G8B8A8_UNORM,
        F::B8G8R8A8_SRGB => F::B8G8R8A8_UNORM,
        F::BC1_RGBA_SRGB_BLOCK => F::BC1_RGBA_UNORM_BLOCK,
        F::BC2_SRGB_BLOCK => F::BC2_UNORM_BLOCK,
        F::BC3_SRGB_BLOCK => F::BC3_UNORM_BLOCK,
        F::BC7_SRGB_BLOCK => F::BC7_UNORM_BLOCK,
        f => f,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds T# words from fields.
    pub(crate) fn make(
        addr: u64,
        fmt: u16,
        w: u32,
        h: u32,
        tile: u8,
        ty: u8,
        levels: u8,
    ) -> [u32; 8] {
        let b = addr >> 8;
        let (w1, h1) = (w - 1, h - 1);
        [
            b as u32,
            ((b >> 32) as u32 & 0xFF) | (u32::from(fmt) << 20) | ((w1 & 3) << 30),
            (w1 >> 2) | (h1 << 14),
            0xFAC | (u32::from(levels - 1) << 16) | (u32::from(tile) << 20) | (u32::from(ty) << 28),
            0,
            u32::from(levels - 1) << 4,
            0,
            0,
        ]
    }

    #[test]
    fn decode_basic() {
        let w = make(0x12_3456_7800, 56, 1920, 1080, 9, 9, 11);
        let d = TextureDescriptor::decode(&w, 8);
        assert_eq!(d.base, 0x12_3456_7800);
        assert_eq!((d.width, d.height), (1920, 1080));
        assert_eq!(d.format, BufferFormat::R8G8B8A8_UNORM);
        assert_eq!(d.tile_mode, TileMode::STANDARD_64KB);
        assert!(d.is_canonical());
        let b = d.binding(TextureUsage::default()).unwrap();
        assert_eq!(b.image.levels, 11);
        assert_eq!(b.view.level_count, 11);
        assert_eq!(b.view.view_type, ViewType::D2);
        assert_eq!(b.quirks, 0);
    }

    #[test]
    fn cube_and_null() {
        let mut w = make(0x1000_0000, 169, 256, 256, 5, 11, 1);
        w[4] = 5; // six faces
        let b = TextureDescriptor::decode(&w, 8)
            .binding(TextureUsage::default())
            .unwrap();
        assert_eq!(b.image.layers, 6);
        assert_eq!(b.view.view_type, ViewType::Cube);
        let n = TextureDescriptor::decode(&[0; 8], 8);
        assert_eq!(n.binding(TextureUsage::default()), Err(Error::Null));
    }
}
