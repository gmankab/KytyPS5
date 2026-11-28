//! Decoder of the serialized `ResourceSpecialization` (the translator's `Io` encoding: counts as
//! u32, enums and u32 fields as 4 bytes, bools as 1 byte, no padding) and its conversion to the
//! oracle's all-u32 layout.

use crate::{Error, Result};
use serde::{Deserialize, Serialize};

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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageSpec {
    pub numeric_class: u32,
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SamplerSpec {
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
}

/// A decoded ResourceSpecialization.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Specialization {
    pub buffers: Vec<BufferSpec>,
    pub images: Vec<ImageSpec>,
    pub samplers: Vec<SamplerSpec>,
}

struct Rd<'a>(&'a [u8]);
impl Rd<'_> {
    fn u32(&mut self) -> Result<u32> {
        let (h, t) = self
            .0
            .split_at_checked(4)
            .ok_or_else(|| Error::Specialization("truncated".into()))?;
        self.0 = t;
        Ok(u32::from_le_bytes(h.try_into().unwrap()))
    }
    fn bool(&mut self) -> Result<bool> {
        let (h, t) = self
            .0
            .split_first()
            .ok_or_else(|| Error::Specialization("truncated".into()))?;
        self.0 = t;
        match h {
            0 => Ok(false),
            1 => Ok(true),
            o => Err(Error::Specialization(format!("bool byte {o}"))),
        }
    }
    fn count(&mut self, min_elem: usize) -> Result<usize> {
        let n = self.u32()? as usize;
        if n.saturating_mul(min_elem) > self.0.len() {
            return Err(Error::Specialization(format!("count {n} exceeds the blob")));
        }
        Ok(n)
    }
}

impl Specialization {
    /// Decodes the translator's bytes (an empty blob is the empty specialization).
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.is_empty() {
            return Ok(Self::default());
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
        if !r.0.is_empty() {
            return Err(Error::Specialization(format!(
                "{} trailing bytes",
                r.0.len()
            )));
        }
        Ok(s)
    }

    /// The translator's encoding (inverse of [`Specialization::decode`]).
    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::new();
        let u = |o: &mut Vec<u8>, v: u32| o.extend_from_slice(&v.to_le_bytes());
        u(&mut o, self.buffers.len() as u32);
        for b in &self.buffers {
            for v in [b.packed_stride, b.descriptor_format, b.descriptor_swizzle] {
                u(&mut o, v);
            }
            o.push(b.zero_stride_oob as u8);
            o.push(b.scalar_empty as u8);
            for v in [
                b.indirect_root,
                b.indirect_mapping_offset,
                b.indirect_search_iterations,
            ] {
                u(&mut o, v);
            }
            o.push(b.heap_rows as u8);
        }
        u(&mut o, self.images.len() as u32);
        for i in &self.images {
            for v in [
                i.numeric_class,
                i.dimension,
                i.mip_count,
                i.conversion_format,
                i.shader_swizzle,
                i.srgb_decode,
                i.indirect_root,
                i.indirect_mapping_offset,
                i.indirect_search_iterations,
            ] {
                u(&mut o, v);
            }
            for b in [i.cube, i.skip_degamma, i.fmask, i.heap, i.clamp_half_float] {
                o.push(b as u8);
            }
        }
        u(&mut o, self.samplers.len() as u32);
        for s in &self.samplers {
            for v in [
                s.indirect_root,
                s.indirect_mapping_offset,
                s.indirect_search_iterations,
            ] {
                u(&mut o, v);
            }
        }
        o
    }

    /// The oracle dump's SPECIALIZATION section bytes: `u32 nb, ni, ns`, then 9 / 14 / 3 u32 per
    /// buffer / image / sampler, bools as 0/1.
    pub fn to_oracle_bytes(&self) -> Vec<u8> {
        let mut w: Vec<u32> = vec![
            self.buffers.len() as u32,
            self.images.len() as u32,
            self.samplers.len() as u32,
        ];
        for b in &self.buffers {
            w.extend([
                b.packed_stride,
                b.descriptor_format,
                b.descriptor_swizzle,
                b.zero_stride_oob as u32,
                b.scalar_empty as u32,
                b.indirect_root,
                b.indirect_mapping_offset,
                b.indirect_search_iterations,
                b.heap_rows as u32,
            ]);
        }
        for i in &self.images {
            w.extend([
                i.numeric_class,
                i.dimension,
                i.mip_count,
                i.conversion_format,
                i.shader_swizzle,
                i.srgb_decode,
                i.indirect_root,
                i.indirect_mapping_offset,
                i.indirect_search_iterations,
                i.cube as u32,
                i.skip_degamma as u32,
                i.fmask as u32,
                i.heap as u32,
                i.clamp_half_float as u32,
            ]);
        }
        for s in &self.samplers {
            w.extend([
                s.indirect_root,
                s.indirect_mapping_offset,
                s.indirect_search_iterations,
            ]);
        }
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_oracle_layout() {
        let s = Specialization {
            buffers: vec![BufferSpec {
                packed_stride: 16,
                descriptor_format: 3,
                heap_rows: true,
                ..Default::default()
            }],
            images: vec![ImageSpec {
                numeric_class: 1,
                dimension: 2,
                mip_count: 5,
                cube: true,
                ..Default::default()
            }],
            samplers: vec![SamplerSpec {
                indirect_root: 7,
                ..Default::default()
            }],
        };
        let b = s.encode();
        assert_eq!(b.len(), 12 + 27 + 41 + 12);
        assert_eq!(Specialization::decode(&b).unwrap(), s);
        assert_eq!(s.to_oracle_bytes().len(), 4 * (3 + 9 + 14 + 3));
        assert_eq!(
            Specialization::decode(&[]).unwrap(),
            Specialization::default()
        );
    }

    #[test]
    fn rejects_garbage() {
        assert!(Specialization::decode(&[1, 0, 0, 0]).is_err());
        assert!(Specialization::decode(&[0xff, 0xff, 0xff, 0x7f, 0, 0]).is_err());
        let mut b = Specialization::default().encode();
        b.push(0);
        assert!(Specialization::decode(&b).is_err());
        // Arbitrary bytes never panic.
        for seed in 0u32..2000 {
            let v: Vec<u8> = (0..(seed % 97))
                .map(|i| (seed.wrapping_mul(2654435761).wrapping_add(i * 40503) >> 7) as u8)
                .collect();
            let _ = Specialization::decode(&v);
        }
    }
}
