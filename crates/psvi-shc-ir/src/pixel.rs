// GPL-2.0-only. The pixel stage's input info (SHCBIND): the reference's `ShaderPixelInputInfo`
// (graphics/shader/shader.h:195-236, 232 bytes as the recipes store it) and the interpolator
// mapping of shaderPixelParameter.cpp. Untrusted bytes: parsing never panics.

use serde::{Deserialize, Serialize};

/// The fields of `ShaderPixelInputInfo` the emitter needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelInputInfo {
    /// SPI_PS_INPUT_CNTL_n per input
    pub interpolator_settings: [u32; 32],
    pub input_num: u32,
    pub custom_interpolation_mask: u32,
    pub target_shader_mask: u32,
    /// CB_COLORx_CB_SHADER_CONTROL target output mode per MRT index (shader.h:205)
    pub target_output_mode: [u8; 8],
    /// Per-MRT color component swizzle (ColorComponentMapping, gpu_defs.h:108-140; shader.h:207)
    pub target_export_mapping: [u8; 8],
    /// CB round mode per converted export: zero adds half an LSB, one truncates (shader.h:213)
    pub target_round_mode: u8,
    pub target_packed_unorm_mask: u8,
    pub target_uint_mask: u8,
    pub target_sint_mask: u8,
    pub ps_pos: [bool; 4],
    pub ps_front_face: bool,
    pub ps_no_perspective: bool,
    /// 0 first vertex, 1 last vertex, 2 rectangle
    pub parameter_mode: u8,
    pub ps_depth_export_enable: bool,
    pub ps_sample_mask_export_enable: bool,
    pub dual_source_blending: bool,
    pub alpha_blend_source: u8,
    pub ps_early_z: bool,
    /// EXTRA_LDS_SIZE: LDS reserved beyond the interpolants (shader.h:216); sized by LdsDwordCount
    /// (spirvEmitterMemoryHelpers.cpp:310-312).
    pub lds_size_dwords: u32,
}

/// Size of the reference's struct (kyty_shader_version_info.pixel_input_info_size).
pub const PIXEL_INPUT_INFO_SIZE: usize = 232;

const PS_INPUT_OFFSET_MASK: u32 = 0x1f;
const PS_INPUT_FLAT_SHADE: u32 = 0x400;

impl PixelInputInfo {
    /// Parses the reference's bytes (field offsets of the C++ struct with natural alignment;
    /// the trailing two pointers are not read).
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() != PIXEL_INPUT_INFO_SIZE {
            return None;
        }
        let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let f = |o: usize| b[o] != 0;
        let mut s = Self::default();
        for (i, v) in s.interpolator_settings.iter_mut().enumerate() {
            *v = u(4 * i);
        }
        s.input_num = u(128);
        if s.input_num > 32 {
            return None;
        }
        s.custom_interpolation_mask = u(144);
        s.target_shader_mask = u(168);
        s.target_output_mode = [b[160], b[161], b[162], b[163], b[164], b[165], b[166], b[167]];
        s.target_export_mapping = [
            b[172], b[173], b[174], b[175], b[176], b[177], b[178], b[179],
        ];
        s.target_round_mode = b[183];
        s.target_packed_unorm_mask = b[180];
        s.target_uint_mask = b[181];
        s.target_sint_mask = b[182];
        s.ps_pos = [f(192), f(193), f(194), f(195)];
        s.ps_front_face = f(196);
        s.ps_no_perspective = f(199);
        s.parameter_mode = b[200];
        s.ps_depth_export_enable = f(202);
        s.ps_sample_mask_export_enable = f(203);
        s.dual_source_blending = f(205);
        s.alpha_blend_source = b[207];
        s.ps_early_z = f(208);
        s.lds_size_dwords = u(188);
        Some(s)
    }

    /// ShaderPixelParameterIsCustom (shaderPixelParameter.cpp:73-75).
    pub fn is_custom(&self, input: u32) -> bool {
        input < 32 && self.custom_interpolation_mask & (1 << input) != 0
    }

    /// ShaderPixelParameterIsFlat (shaderPixelParameter.cpp:68-71).
    pub fn is_flat(&self, input: u32) -> bool {
        input < self.input_num && self.interpolator_settings[input as usize] & PS_INPUT_FLAT_SHADE != 0 && !self.is_custom(input)
    }

    /// ShaderPixelParameterMappedLocation (shaderPixelParameter.cpp:27-29).
    pub fn mapped_location(&self, input: u32) -> u32 {
        if input < self.input_num {
            self.interpolator_settings[input as usize] & PS_INPUT_OFFSET_MASK
        } else {
            input
        }
    }

    /// ShaderPixelParameterLocation (shaderPixelParameter.cpp:31-66); `active` = the parameter
    /// inputs the reference declares (all of 0..input_num, CollectPixelInputs).
    pub fn location(&self, input: u32) -> u32 {
        if self.parameter_mode != 2 {
            return self.mapped_location(input);
        }
        let active: Vec<u32> = (0..self.input_num).collect();
        let mut used = [false; 32];
        for &a in &active {
            used[self.mapped_location(a) as usize & 31] = true;
        }
        let mut group = [u32::MAX; 64];
        for &a in &active {
            let mapped = self.mapped_location(a);
            let g = ((mapped * 2 + u32::from(self.is_flat(a))) & 63) as usize;
            if group[g] == u32::MAX {
                let mut loc = mapped;
                if group[g ^ 1] != u32::MAX {
                    loc = (0..32).find(|&l| !used[l as usize]).unwrap_or(31);
                }
                used[loc as usize & 31] = true;
                group[g] = loc;
            }
            if a == input {
                return group[g];
            }
        }
        self.mapped_location(input)
    }

    /// Whether the reference reads this input per vertex (barycentric extension): inputs that
    /// share a mapped location with an input of the other interpolation mode
    /// (CollectPixelInputs, ShaderInfoCollection.cpp:90-104).
    pub fn per_vertex(&self, input: u32) -> bool {
        if input >= self.input_num {
            return false;
        }
        (0..self.input_num).any(|alias| {
            let same_mode = self.is_flat(input) == self.is_flat(alias);
            self.mapped_location(input) == self.mapped_location(alias) && (self.parameter_mode != 2 || same_mode) && !same_mode
        })
    }

    /// `ColorComponentMapping::Map` (gpu_defs.h:113-115): component -> logical source.
    pub fn map_component(packed: u8, component: u32) -> u32 {
        if component < 4 {
            u32::from((packed >> (component * 2)) & 3)
        } else {
            component
        }
    }

    /// `ColorComponentMapping::ApplyMask` (gpu_defs.h:117-123).
    pub fn apply_mask(packed: u8, logical_mask: u32) -> u32 {
        let mut mapped = 0;
        for physical in 0..4u32 {
            mapped |= ((logical_mask >> Self::map_component(packed, physical)) & 1) << physical;
        }
        mapped
    }

    /// `ColorComponentMapping::IsIdentity` (gpu_defs.h:134).
    pub fn mapping_is_identity(packed: u8) -> bool {
        packed == 0xe4
    }

    /// ShaderPixelExportTarget (shaderPixelParameter.cpp:14-25): render target of export `index`.
    pub fn export_target(&self, index: u32) -> Option<u32> {
        if self.dual_source_blending {
            return Some(0);
        }
        let mut k = index;
        for target in 0..8 {
            if (self.target_shader_mask >> (target * 4)) & 0xf == 0 {
                continue;
            }
            if k == 0 {
                return Some(target);
            }
            k -= 1;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info() -> Vec<u8> {
        let mut b = vec![0u8; PIXEL_INPUT_INFO_SIZE];
        b[0..4].copy_from_slice(&2u32.to_le_bytes()); // input 0 -> location 2
        b[4..8].copy_from_slice(&(0x400u32 | 1).to_le_bytes()); // input 1 flat at location 1
        b[128..132].copy_from_slice(&2u32.to_le_bytes());
        b[168..172].copy_from_slice(&0x0000_f0f0u32.to_le_bytes()); // targets 1 and 3
        b[188..192].copy_from_slice(&96u32.to_le_bytes()); // EXTRA_LDS_SIZE
        b[199] = 1;
        b[208] = 1;
        b
    }

    #[test]
    fn parses_and_maps() {
        let p = PixelInputInfo::parse(&info()).unwrap();
        assert_eq!(p.location(0), 2);
        assert_eq!(p.location(1), 1);
        assert!(p.is_flat(1) && !p.is_flat(0));
        assert!(p.ps_no_perspective && p.ps_early_z);
        assert_eq!(p.lds_size_dwords, 96);
        assert_eq!(p.export_target(0), Some(1));
        assert_eq!(p.export_target(1), Some(3));
        assert_eq!(p.export_target(2), None);
        assert!(!p.per_vertex(0));
        assert!(PixelInputInfo::parse(&[0u8; 10]).is_none());
    }

    #[test]
    fn mixed_modes_at_one_location_are_per_vertex() {
        let mut b = info();
        b[4..8].copy_from_slice(&(0x400u32 | 2).to_le_bytes()); // flat input 1 also at location 2
        let p = PixelInputInfo::parse(&b).unwrap();
        assert!(p.per_vertex(0) && p.per_vertex(1));
    }
}
