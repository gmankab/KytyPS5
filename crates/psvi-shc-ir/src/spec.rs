// GPL-2.0-only. The reference's serialized resource specialization (`ResourceSpecialization`,
// the translator's Io encoding: counts as u32, enums and u32 fields as 4 little-endian bytes,
// bools as 1 byte, no padding) and the part of `ApplyResourceSpecialization` that shapes the
// resource lists (ResourceMaterialization.cpp:2307-2427).

use serde::{Deserialize, Serialize};

/// Per-buffer facts of one specialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferSpec {
    pub packed_stride: u32,
    pub descriptor_format: u32,
    pub descriptor_swizzle: u32,
    pub zero_stride_oob: bool,
    pub scalar_empty: bool,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub heap_rows: bool,
}

/// Per-image facts of one specialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageSpec {
    /// `Prospero::TextureNumericClass`: 0 unsupported, 1 float, 2 uint, 3 sint
    pub numeric_class: u32,
    /// `Decoder::ImageDimension` numbering (ShaderDecoder.h:845-854)
    pub dimension: u32,
    pub mip_count: u32,
    pub conversion_format: u32,
    pub shader_swizzle: u32,
    pub srgb_decode: u32,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub cube: bool,
    pub skip_degamma: bool,
    pub fmask: bool,
    pub heap: bool,
    pub clamp_half_float: bool,
}

/// Per-sampler facts of one specialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SamplerSpec {
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
}

/// A decoded specialization (empty bytes = empty specialization).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Specialization {
    pub buffers: Vec<BufferSpec>,
    pub images: Vec<ImageSpec>,
    pub samplers: Vec<SamplerSpec>,
}

struct Rd<'a>(&'a [u8]);

impl Rd<'_> {
    fn u32(&mut self) -> Option<u32> {
        let (h, t) = self.0.split_at_checked(4)?;
        self.0 = t;
        Some(u32::from_le_bytes([h[0], h[1], h[2], h[3]]))
    }
    fn bool(&mut self) -> Option<bool> {
        let (h, t) = self.0.split_first()?;
        self.0 = t;
        match h {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn count(&mut self, min_elem: usize) -> Option<usize> {
        let n = self.u32()? as usize;
        (n.saturating_mul(min_elem) <= self.0.len()).then_some(n)
    }
}

impl Specialization {
    /// Decodes the reference's bytes; `None` for malformed input (untrusted, never panics).
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return Some(Self::default());
        }
        let mut r = Rd(bytes);
        let mut s = Self::default();
        for _ in 0..r.count(27)? {
            s.buffers.push(BufferSpec {
                packed_stride: r.u32()?,
                descriptor_format: r.u32()?,
                descriptor_swizzle: r.u32()?,
                zero_stride_oob: r.bool()?,
                scalar_empty: r.bool()?,
                indirect_root: r.u32()?,
                indirect_mapping_offset: r.u32()?,
                indirect_search_iterations: r.u32()?,
                heap_rows: r.bool()?,
            });
        }
        for _ in 0..r.count(41)? {
            s.images.push(ImageSpec {
                numeric_class: r.u32()?,
                dimension: r.u32()?,
                mip_count: r.u32()?,
                conversion_format: r.u32()?,
                shader_swizzle: r.u32()?,
                srgb_decode: r.u32()?,
                indirect_root: r.u32()?,
                indirect_mapping_offset: r.u32()?,
                indirect_search_iterations: r.u32()?,
                cube: r.bool()?,
                skip_degamma: r.bool()?,
                fmask: r.bool()?,
                heap: r.bool()?,
                clamp_half_float: r.bool()?,
            });
        }
        for _ in 0..r.count(12)? {
            s.samplers.push(SamplerSpec {
                indirect_root: r.u32()?,
                indirect_mapping_offset: r.u32()?,
                indirect_search_iterations: r.u32()?,
            });
        }
        r.0.is_empty().then_some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_empty_and_rejects_truncated() {
        assert_eq!(Specialization::decode(&[]), Some(Specialization::default()));
        assert_eq!(Specialization::decode(&[1, 0, 0, 0]), None);
        let mut b = vec![0u8; 4];
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend(std::iter::repeat_n(0u8, 41));
        b.extend_from_slice(&0u32.to_le_bytes());
        let s = Specialization::decode(&b).unwrap();
        assert_eq!(s.images.len(), 1);
        assert!(s.buffers.is_empty() && s.samplers.is_empty());
    }
}
