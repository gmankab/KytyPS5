//! Colour and depth target state from the context registers (offsets relative to the context
//! space base 0xA000; field layouts as KytyPS5 `pm4.h` / `pm4Handlers.cpp`, GPL-2.0, see NOTICE).

use crate::format::{BufferFormat, ChannelLayout, ChannelOrder, ChannelType};
use crate::texture::TileMode;
use crate::vkmap::{HostFormat, depth_host_format, render_target_host_format};
use serde::{Deserialize, Serialize};

/// Context-register offsets used here.
pub mod reg {
    pub const CB_COLOR0_BASE: usize = 0x318;
    pub const CB_COLOR0_VIEW: usize = 0x31B;
    pub const CB_COLOR0_INFO: usize = 0x31C;
    pub const CB_COLOR0_ATTRIB: usize = 0x31D;
    pub const CB_COLOR0_DCC_CONTROL: usize = 0x31E;
    pub const CB_COLOR0_CMASK: usize = 0x31F;
    pub const CB_COLOR0_FMASK: usize = 0x321;
    pub const CB_COLOR0_DCC_BASE: usize = 0x325;
    /// Per-slot stride of the registers above.
    pub const CB_SLOT_STRIDE: usize = 15;
    pub const CB_COLOR0_BASE_EXT: usize = 0x390;
    pub const CB_COLOR0_DCC_BASE_EXT: usize = 0x3A8;
    pub const CB_COLOR0_ATTRIB2: usize = 0x3B0;
    pub const CB_COLOR0_ATTRIB3: usize = 0x3B8;
    pub const DB_DEPTH_VIEW: usize = 0x2;
    pub const DB_HTILE_DATA_BASE: usize = 0x5;
    pub const DB_DEPTH_SIZE_XY: usize = 0x7;
    pub const DB_Z_INFO: usize = 0x10;
    pub const DB_STENCIL_INFO: usize = 0x11;
    pub const DB_Z_READ_BASE: usize = 0x12;
    pub const DB_STENCIL_READ_BASE: usize = 0x13;
    pub const DB_Z_WRITE_BASE: usize = 0x14;
    pub const DB_STENCIL_WRITE_BASE: usize = 0x15;
    pub const DB_Z_READ_BASE_HI: usize = 0x1A;
    pub const DB_STENCIL_READ_BASE_HI: usize = 0x1B;
    pub const DB_Z_WRITE_BASE_HI: usize = 0x1C;
    pub const DB_STENCIL_WRITE_BASE_HI: usize = 0x1D;
    pub const DB_HTILE_DATA_BASE_HI: usize = 0x1E;
}

fn r(cx: &[u32], off: usize) -> u32 {
    cx.get(off).copied().unwrap_or(0)
}

fn addr(lo: u32, hi: u32) -> u64 {
    (u64::from(lo) << 8) | (u64::from(hi & 0xFF) << 40)
}

/// One colour target slot as programmed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct ColorTarget {
    pub slot: u8,
    pub base: u64,
    pub slice_start: u32,
    pub slice_max: u32,
    pub mip_level: u32,
    pub layout: ChannelLayout,
    pub ty: ChannelType,
    pub order: ChannelOrder,
    pub fast_clear: bool,
    pub fmask_compression: bool,
    pub dcc_enable: bool,
    pub blend_clamp: bool,
    pub blend_bypass: bool,
    pub round_mode: bool,
    pub num_samples_log2: u8,
    pub num_fragments_log2: u8,
    pub force_dst_alpha_1: bool,
    pub width: u32,
    pub height: u32,
    pub max_mip: u32,
    /// MIP0_DEPTH + 1 (3D depth / array size hint).
    pub depth: u32,
    pub tile_mode: TileMode,
    /// 0 1D, 1 2D, 2 3D.
    pub dimension: u8,
    pub cmask: u64,
    pub fmask: u64,
    pub dcc: u64,
    pub dcc_control: u32,
}

impl ColorTarget {
    /// Decodes slot `slot` (0..8) from the context register file `cx` (missing registers read 0).
    pub fn decode(cx: &[u32], slot: usize) -> Option<Self> {
        if slot >= 8 {
            return None;
        }
        let s = slot * reg::CB_SLOT_STRIDE;
        let view = r(cx, reg::CB_COLOR0_VIEW + s);
        let info = r(cx, reg::CB_COLOR0_INFO + s);
        let attrib = r(cx, reg::CB_COLOR0_ATTRIB + s);
        let a2 = r(cx, reg::CB_COLOR0_ATTRIB2 + slot);
        let a3 = r(cx, reg::CB_COLOR0_ATTRIB3 + slot);
        Some(Self {
            slot: slot as u8,
            base: addr(
                r(cx, reg::CB_COLOR0_BASE + s),
                r(cx, reg::CB_COLOR0_BASE_EXT + slot),
            ),
            slice_start: view & 0x1FFF,
            slice_max: (view >> 13) & 0x1FFF,
            mip_level: (view >> 26) & 0xF,
            layout: ChannelLayout(((info >> 2) & 0x1F) as u8),
            ty: ChannelType(((info >> 8) & 7) as u8),
            order: ChannelOrder(((info >> 11) & 3) as u8),
            fast_clear: (info >> 13) & 1 == 1,
            fmask_compression: (info >> 14) & 1 == 1,
            blend_clamp: (info >> 15) & 1 == 1,
            blend_bypass: (info >> 16) & 1 == 1,
            round_mode: (info >> 18) & 1 == 1,
            dcc_enable: (info >> 28) & 1 == 1,
            num_samples_log2: ((attrib >> 12) & 7) as u8,
            num_fragments_log2: ((attrib >> 15) & 3) as u8,
            force_dst_alpha_1: (attrib >> 17) & 1 == 1,
            height: (a2 & 0x3FFF) + 1,
            width: ((a2 >> 14) & 0x3FFF) + 1,
            max_mip: (a2 >> 28) & 0xF,
            depth: (a3 & 0x1FFF) + 1,
            tile_mode: TileMode(((a3 >> 14) & 0x1F) as u8),
            dimension: ((a3 >> 24) & 3) as u8,
            cmask: addr(r(cx, reg::CB_COLOR0_CMASK + s), r(cx, 0x398 + slot)),
            fmask: addr(r(cx, reg::CB_COLOR0_FMASK + s), r(cx, 0x3A0 + slot)),
            dcc: addr(
                r(cx, reg::CB_COLOR0_DCC_BASE + s),
                r(cx, reg::CB_COLOR0_DCC_BASE_EXT + slot),
            ),
            dcc_control: r(cx, reg::CB_COLOR0_DCC_CONTROL + s),
        })
    }

    /// The colour target is unbound (format invalid or base 0).
    pub fn is_disabled(&self) -> bool {
        self.layout.0 == 0 || self.base == 0
    }

    /// Guest data format and host format.
    pub fn format(&self, r4g4b4a4_rt: bool) -> Option<(HostFormat, BufferFormat)> {
        render_target_host_format(self.layout, self.ty, self.order, r4g4b4a4_rt)
    }

    /// Cache key: what identifies the target surface (not blend/clear state).
    pub fn key(&self) -> TargetKey {
        TargetKey {
            address: self.base,
            layout: self.layout.0,
            ty: self.ty.0,
            order: self.order.0,
            width: self.width,
            height: self.height,
            depth: self.depth,
            levels: self.max_mip + 1,
            samples_log2: self.num_samples_log2,
            tile_mode: self.tile_mode,
            dimension: self.dimension,
        }
    }
}

/// Surface identity of a colour target.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct TargetKey {
    pub address: u64,
    pub layout: u8,
    pub ty: u8,
    pub order: u8,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub levels: u32,
    pub samples_log2: u8,
    pub tile_mode: TileMode,
    pub dimension: u8,
}

/// The depth/stencil target as programmed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct DepthTarget {
    /// 0 invalid, 1 Z16, 3 Z32F.
    pub z_format: u8,
    pub num_samples_log2: u8,
    pub z_tex_compat: bool,
    pub partially_resident: bool,
    pub max_mip: u8,
    pub htile_enable: bool,
    /// 0 invalid, 1 S8.
    pub stencil_format: u8,
    pub stencil_tex_compat: bool,
    pub z_read: u64,
    pub z_write: u64,
    pub stencil_read: u64,
    pub stencil_write: u64,
    pub htile: u64,
    pub slice_start: u32,
    pub slice_max: u32,
    pub mip_level: u8,
    pub z_read_only: bool,
    pub stencil_read_only: bool,
    pub width: u32,
    pub height: u32,
}

impl DepthTarget {
    pub fn decode(cx: &[u32]) -> Self {
        let zi = r(cx, reg::DB_Z_INFO);
        let si = r(cx, reg::DB_STENCIL_INFO);
        let v = r(cx, reg::DB_DEPTH_VIEW);
        let sz = r(cx, reg::DB_DEPTH_SIZE_XY);
        Self {
            z_format: (zi & 3) as u8,
            num_samples_log2: ((zi >> 2) & 3) as u8,
            z_tex_compat: zi & 0x0290_0800 == 0x0290_0800,
            partially_resident: zi & 0x1000 != 0,
            max_mip: ((zi >> 16) & 0xF) as u8,
            htile_enable: zi & 0x2000_0000 != 0,
            stencil_format: (si & 1) as u8,
            stencil_tex_compat: si & 0x0010_0800 == 0x0010_0800,
            z_read: addr(r(cx, reg::DB_Z_READ_BASE), r(cx, reg::DB_Z_READ_BASE_HI)),
            z_write: addr(r(cx, reg::DB_Z_WRITE_BASE), r(cx, reg::DB_Z_WRITE_BASE_HI)),
            stencil_read: addr(
                r(cx, reg::DB_STENCIL_READ_BASE),
                r(cx, reg::DB_STENCIL_READ_BASE_HI),
            ),
            stencil_write: addr(
                r(cx, reg::DB_STENCIL_WRITE_BASE),
                r(cx, reg::DB_STENCIL_WRITE_BASE_HI),
            ),
            htile: addr(
                r(cx, reg::DB_HTILE_DATA_BASE),
                r(cx, reg::DB_HTILE_DATA_BASE_HI),
            ),
            slice_start: (v & 0x7FF) | (((v >> 11) & 3) << 11),
            slice_max: ((v >> 13) & 0x7FF) | (((v >> 30) & 3) << 11),
            z_read_only: (v >> 24) & 1 == 1,
            stencil_read_only: (v >> 25) & 1 == 1,
            mip_level: ((v >> 26) & 0xF) as u8,
            width: (sz & 0x3FFF) + 1,
            height: ((sz >> 16) & 0x3FFF) + 1,
        }
    }

    pub fn is_disabled(&self) -> bool {
        self.z_format == 0 && self.stencil_format == 0
    }

    /// `z16_s8`: the host's format for Z16 with S8 (`vkmap::z16_s8_host_format`).
    pub fn host_format(&self, z16_s8: ash::vk::Format) -> ash::vk::Format {
        depth_host_format(self.z_format, self.stencil_format == 1, z16_s8)
    }

    /// Cache key of the depth surface.
    pub fn key(&self) -> DepthKey {
        DepthKey {
            z: self.z_read,
            stencil: if self.stencil_format != 0 {
                self.stencil_read
            } else {
                0
            },
            z_format: self.z_format,
            stencil_format: self.stencil_format,
            width: self.width,
            height: self.height,
            levels: u32::from(self.max_mip) + 1,
            samples_log2: self.num_samples_log2,
            htile: if self.htile_enable { self.htile } else { 0 },
        }
    }
}

/// Surface identity of a depth target.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct DepthKey {
    pub z: u64,
    pub stencil: u64,
    pub z_format: u8,
    pub stencil_format: u8,
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    pub samples_log2: u8,
    pub htile: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_slot1() {
        let mut cx = vec![0u32; 1024];
        let s = reg::CB_SLOT_STRIDE;
        cx[reg::CB_COLOR0_BASE + s] = 0x0123_4567;
        cx[reg::CB_COLOR0_BASE_EXT + 1] = 0x12;
        cx[reg::CB_COLOR0_INFO + s] = (10 << 2) | (1 << 11);
        cx[reg::CB_COLOR0_ATTRIB2 + 1] = (1079) | (1919 << 14);
        cx[reg::CB_COLOR0_ATTRIB3 + 1] = (0x1b << 14) | (1 << 24);
        let c = ColorTarget::decode(&cx, 1).unwrap();
        assert_eq!(c.base, 0x1201_2345_6700);
        assert_eq!((c.width, c.height), (1920, 1080));
        assert_eq!(c.tile_mode, TileMode::RENDER_TARGET);
        assert_eq!(c.format(true).unwrap().1, BufferFormat::R8G8B8A8_UNORM);
        assert!(ColorTarget::decode(&cx, 8).is_none());
        assert!(ColorTarget::decode(&[], 0).unwrap().is_disabled());
    }

    #[test]
    fn depth() {
        let mut cx = vec![0u32; 1024];
        cx[reg::DB_Z_INFO] = 3 | 0x2000_0000;
        cx[reg::DB_STENCIL_INFO] = 1;
        cx[reg::DB_Z_READ_BASE] = 0x10_0000;
        cx[reg::DB_DEPTH_SIZE_XY] = 1919 | (1079 << 16);
        let d = DepthTarget::decode(&cx);
        assert_eq!(d.z_read, 0x1000_0000);
        // Z32F with stencil does not depend on the host's Z16-with-stencil format.
        for z16_s8 in crate::vkmap::Z16_S8_FORMATS {
            assert_eq!(d.host_format(z16_s8), ash::vk::Format::D32_SFLOAT_S8_UINT);
        }
        assert_eq!((d.width, d.height), (1920, 1080));
        assert!(d.htile_enable);
    }
}
