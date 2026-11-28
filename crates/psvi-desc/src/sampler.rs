//! Sampler descriptor (S#, 4 dwords) and the Vulkan sampler state it maps to (port of KytyPS5
//! `ShaderSamplerResource` and `SamplerCache::GetSampler`; GPL-2.0, see NOTICE).

use serde::{Deserialize, Serialize};

/// A decoded S#.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct SamplerDescriptor {
    pub words: [u32; 4],
    pub clamp: [u8; 3],
    pub max_aniso_ratio: u8,
    pub depth_compare_func: u8,
    pub force_unnormalized: bool,
    pub aniso_threshold: u8,
    pub force_degamma: bool,
    pub aniso_bias: u8,
    pub trunc_coord: bool,
    pub disable_cube_wrap: bool,
    pub filter_mode: u8,
    pub skip_degamma: bool,
    /// Unsigned 4.8.
    pub min_lod: u16,
    pub max_lod: u16,
    pub perf_mip: u8,
    pub perf_z: u8,
    /// Signed 6.8 (14 bits).
    pub lod_bias: u16,
    pub lod_bias_sec: u8,
    pub mag_filter: u8,
    pub min_filter: u8,
    pub z_filter: u8,
    pub mip_filter: u8,
    pub point_preclamp: bool,
    pub aniso_override: bool,
    pub blend_zero_prt: bool,
    pub border_color_ptr: u16,
    pub border_color_type: u8,
}

impl SamplerDescriptor {
    pub fn decode(w: &[u32; 4]) -> Self {
        Self {
            words: *w,
            clamp: [
                (w[0] & 7) as u8,
                ((w[0] >> 3) & 7) as u8,
                ((w[0] >> 6) & 7) as u8,
            ],
            max_aniso_ratio: ((w[0] >> 9) & 7) as u8,
            depth_compare_func: ((w[0] >> 12) & 7) as u8,
            force_unnormalized: (w[0] >> 15) & 1 == 1,
            aniso_threshold: ((w[0] >> 16) & 7) as u8,
            force_degamma: (w[0] >> 20) & 1 == 1,
            aniso_bias: ((w[0] >> 21) & 0x3F) as u8,
            trunc_coord: (w[0] >> 27) & 1 == 1,
            disable_cube_wrap: (w[0] >> 28) & 1 == 1,
            filter_mode: ((w[0] >> 29) & 3) as u8,
            skip_degamma: (w[0] >> 31) & 1 == 1,
            min_lod: (w[1] & 0xFFF) as u16,
            max_lod: ((w[1] >> 12) & 0xFFF) as u16,
            perf_mip: ((w[1] >> 24) & 0xF) as u8,
            perf_z: ((w[1] >> 28) & 0xF) as u8,
            lod_bias: (w[2] & 0x3FFF) as u16,
            lod_bias_sec: ((w[2] >> 14) & 0x3F) as u8,
            mag_filter: ((w[2] >> 20) & 3) as u8,
            min_filter: ((w[2] >> 22) & 3) as u8,
            z_filter: ((w[2] >> 24) & 3) as u8,
            mip_filter: ((w[2] >> 26) & 3) as u8,
            point_preclamp: (w[2] >> 28) & 1 == 1,
            aniso_override: (w[2] >> 29) & 1 == 1,
            blend_zero_prt: (w[2] >> 30) & 1 == 1,
            border_color_ptr: (w[3] & 0xFFF) as u16,
            border_color_type: ((w[3] >> 30) & 3) as u8,
        }
    }

    /// The Vulkan sampler state. `usage` carries the shader-side facts the reference applies
    /// before its lookup (compare bits cleared when the shader does no compare, forced point
    /// filtering, integer border colours).
    pub fn params(&self, usage: SamplerUsage, max_lod_bias: f32) -> SamplerParams {
        let is_aniso = |f: u8| f >= 2;
        let mut mag = self.mag_filter;
        let mut min = self.min_filter;
        let mut mip = self.mip_filter;
        if usage.force_point {
            mag = 0;
            min = 0;
            if mip != 0 {
                mip = 1;
            }
        }
        let compare = if usage.depth_compare {
            self.depth_compare_func
        } else {
            0
        };
        let aniso = is_aniso(mag) || is_aniso(min);
        let ratio = match self.max_aniso_ratio {
            0 => 1.0,
            1 => 2.0,
            2 => 4.0,
            3 => 8.0,
            _ => 16.0,
        };
        let (mut min_lod, mut max_lod) = if mip != 0 {
            (
                f32::from(self.min_lod) / 256.0,
                f32::from(self.max_lod) / 256.0,
            )
        } else {
            (0.0, 0.0)
        };
        let addr = |c: u8| -> AddressMode {
            match c {
                0 => AddressMode::Repeat,
                1 => AddressMode::MirroredRepeat,
                2 => AddressMode::ClampToEdge,
                4 | 6 => AddressMode::ClampToBorder,
                _ => AddressMode::MirrorClampToEdge,
            }
        };
        let bias14 = i32::from(self.lod_bias);
        let bias = ((bias14 ^ 0x2000) - 0x2000) as f32 / 256.0;
        let border = match self.border_color_type {
            1 => BorderColor::OpaqueBlack,
            2 => BorderColor::OpaqueWhite,
            // 3 = from table: the reference approximates it as transparent black.
            _ => BorderColor::TransparentBlack,
        };
        let mut p = SamplerParams {
            mag_linear: mag & 1 == 1,
            min_linear: min & 1 == 1,
            mip_linear: mip == 2,
            address: [
                addr(self.clamp[0]),
                addr(self.clamp[1]),
                addr(self.clamp[2]),
            ],
            mip_lod_bias: bias.clamp(-max_lod_bias, max_lod_bias),
            anisotropy: if aniso { Some(ratio) } else { None },
            compare_op: if compare != 0 { Some(compare) } else { None },
            min_lod,
            max_lod,
            border,
            integer_border: usage.integer_border,
            unnormalized: self.force_unnormalized,
            reduction: None,
            border_from_table: self.border_color_type == 3,
        };
        if self.force_unnormalized {
            p.address = [AddressMode::ClampToEdge; 3];
            p.mip_linear = false;
            min_lod = 0.0;
            max_lod = 0.0;
            p.min_lod = min_lod;
            p.max_lod = max_lod;
            p.anisotropy = None;
            p.compare_op = None;
            p.mip_lod_bias = 0.0;
        }
        if p.compare_op.is_none() && self.filter_mode < 3 && self.filter_mode != 0 {
            p.reduction = Some(self.filter_mode);
        }
        p
    }
}

/// Shader-side sampler facts.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct SamplerUsage {
    pub depth_compare: bool,
    pub force_point: bool,
    pub integer_border: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum AddressMode {
    Repeat,
    MirroredRepeat,
    ClampToEdge,
    ClampToBorder,
    MirrorClampToEdge,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum BorderColor {
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
}

/// Plain Vulkan sampler state (floats compared bitwise in [`SamplerParams::key`]).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SamplerParams {
    pub mag_linear: bool,
    pub min_linear: bool,
    pub mip_linear: bool,
    pub address: [AddressMode; 3],
    pub mip_lod_bias: f32,
    /// Max anisotropy when enabled.
    pub anisotropy: Option<f32>,
    /// Raw `VkCompareOp` when compare is enabled.
    pub compare_op: Option<u8>,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border: BorderColor,
    pub integer_border: bool,
    pub unnormalized: bool,
    /// `VkSamplerReductionMode` (1 min, 2 max) when not weighted average.
    pub reduction: Option<u8>,
    /// Border colour from the guest table (approximated).
    pub border_from_table: bool,
}

impl SamplerParams {
    /// Builds the Vulkan create info (without the reduction-mode chain, which the caller adds
    /// when `reduction` is set and the device supports it).
    pub fn to_vk(&self) -> ash::vk::SamplerCreateInfo<'static> {
        use ash::vk;
        let f = |l: bool| {
            if l {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            }
        };
        let a = |m: AddressMode| match m {
            AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
            AddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
            AddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            AddressMode::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            AddressMode::MirrorClampToEdge => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        };
        let border = match (self.border, self.integer_border) {
            (BorderColor::TransparentBlack, false) => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            (BorderColor::TransparentBlack, true) => vk::BorderColor::INT_TRANSPARENT_BLACK,
            (BorderColor::OpaqueBlack, false) => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            (BorderColor::OpaqueBlack, true) => vk::BorderColor::INT_OPAQUE_BLACK,
            (BorderColor::OpaqueWhite, false) => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            (BorderColor::OpaqueWhite, true) => vk::BorderColor::INT_OPAQUE_WHITE,
        };
        vk::SamplerCreateInfo::default()
            .mag_filter(f(self.mag_linear))
            .min_filter(f(self.min_linear))
            .mipmap_mode(if self.mip_linear {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            })
            .address_mode_u(a(self.address[0]))
            .address_mode_v(a(self.address[1]))
            .address_mode_w(a(self.address[2]))
            .mip_lod_bias(self.mip_lod_bias)
            .anisotropy_enable(self.anisotropy.is_some())
            .max_anisotropy(self.anisotropy.unwrap_or(1.0))
            .compare_enable(self.compare_op.is_some())
            .compare_op(vk::CompareOp::from_raw(i32::from(
                self.compare_op.unwrap_or(0),
            )))
            .min_lod(self.min_lod)
            .max_lod(self.max_lod)
            .border_color(border)
            .unnormalized_coordinates(self.unnormalized)
    }

    /// A hashable key equal for equal state.
    pub fn key(&self) -> [u32; 8] {
        let flags = u32::from(self.mag_linear)
            | (u32::from(self.min_linear) << 1)
            | (u32::from(self.mip_linear) << 2)
            | ((self.address[0] as u32) << 3)
            | ((self.address[1] as u32) << 6)
            | ((self.address[2] as u32) << 9)
            | ((self.border as u32) << 12)
            | (u32::from(self.integer_border) << 14)
            | (u32::from(self.unnormalized) << 15)
            | (u32::from(self.compare_op.map_or(0, |c| c | 8)) << 16)
            | (u32::from(self.reduction.unwrap_or(0)) << 20);
        [
            flags,
            self.mip_lod_bias.to_bits(),
            self.anisotropy.map_or(0, f32::to_bits),
            self.min_lod.to_bits(),
            self.max_lod.to_bits(),
            u32::from(self.border_from_table),
            0,
            0,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trilinear_aniso() {
        // clamp wrap/mirror/clamp-edge, aniso 8x, mag/min aniso-linear, mip linear, LOD 0..13.
        let w0 = 0 | (1 << 3) | (2 << 6) | (3 << 9);
        let w1 = (13 * 256) << 12;
        let w2 = (3 << 20) | (3 << 22) | (2 << 26) | 0x3F00; // bias -1.0 (14-bit two's complement)
        let s = SamplerDescriptor::decode(&[w0, w1, w2, 0]);
        let p = s.params(SamplerUsage::default(), 16.0);
        assert!(p.mag_linear && p.min_linear && p.mip_linear);
        assert_eq!(p.anisotropy, Some(8.0));
        assert_eq!(p.address[1], AddressMode::MirroredRepeat);
        assert_eq!(p.max_lod, 13.0);
        assert_eq!(p.mip_lod_bias, -1.0);
        let pp = s.params(
            SamplerUsage {
                force_point: true,
                ..Default::default()
            },
            16.0,
        );
        assert!(!pp.mag_linear && !pp.mip_linear && pp.anisotropy.is_none());
    }
}
