//! Buffer descriptor (V#, 4 dwords). Field layout as in KytyPS5 `ShaderBufferResource`.

use crate::format::BufferFormat;
use crate::swizzle::Swizzle;
use serde::{Deserialize, Serialize};

/// A decoded V#.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct BufferDescriptor {
    pub words: [u32; 4],
    /// 48-bit base address.
    pub base: u64,
    /// Bytes per record (14 bits); 0 means "raw bytes": `num_records` counts bytes.
    pub stride: u32,
    pub swizzle_enable: bool,
    pub num_records: u32,
    pub dst_sel: Swizzle,
    pub format: BufferFormat,
    /// Index stride for swizzled buffers (8 << n elements).
    pub index_stride: u8,
    pub add_tid: bool,
    /// Out-of-bounds checking mode (2 bits).
    pub oob_mode: u8,
    /// Resource type, 0 for buffers.
    pub res_type: u8,
}

impl BufferDescriptor {
    /// Decodes the first four dwords; never fails (every bit pattern is a V#).
    pub fn decode(w: &[u32; 4]) -> Self {
        Self {
            words: *w,
            base: (u64::from(w[0]) | (u64::from(w[1]) << 32)) & 0xFFFF_FFFF_FFFF,
            stride: (w[1] >> 16) & 0x3FFF,
            swizzle_enable: (w[1] >> 31) & 1 == 1,
            num_records: w[2],
            dst_sel: Swizzle::from_raw(w[3] & 0xFFF),
            format: BufferFormat(((w[3] >> 12) & 0x7F) as u16),
            index_stride: ((w[3] >> 21) & 3) as u8,
            add_tid: (w[3] >> 23) & 1 == 1,
            oob_mode: ((w[3] >> 28) & 3) as u8,
            res_type: ((w[3] >> 30) & 3) as u8,
        }
    }

    /// Bytes the descriptor covers (`stride * num_records`, or `num_records` when the stride
    /// is 0), as 64-bit (the product of a 14-bit stride and a 32-bit count).
    pub fn size(&self) -> u64 {
        if self.stride == 0 {
            u64::from(self.num_records)
        } else {
            u64::from(self.stride) * u64::from(self.num_records)
        }
    }

    /// Guest range `[base, base + size)`, `None` for null descriptors (base 0 or size 0) or a
    /// range that does not fit in 48 bits.
    pub fn range(&self) -> Option<(u64, u64)> {
        let size = self.size();
        if self.base == 0 || size == 0 {
            return None;
        }
        let end = self.base.checked_add(size)?;
        (end <= 1 << 48).then_some((self.base, size))
    }

    /// The packed stride KytyPS5 specialises shaders on (stride, swizzle, index stride, add_tid).
    pub fn packed_stride(&self) -> u32 {
        self.stride
            | (u32::from(self.swizzle_enable) << 14)
            | (u32::from(self.index_stride) << 16)
            | (u32::from(self.add_tid) << 20)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields() {
        let w = [
            0x1234_5600,
            0x0010_0089,
            100,
            (0xFAC) | (22 << 12) | (3 << 28),
        ];
        let d = BufferDescriptor::decode(&w);
        assert_eq!(d.base, 0x89_1234_5600);
        assert_eq!(d.stride, 16);
        assert_eq!(d.size(), 1600);
        assert_eq!(d.format, BufferFormat::R32_FLOAT);
        assert_eq!(d.dst_sel, Swizzle::IDENTITY);
        assert_eq!(d.oob_mode, 3);
        assert_eq!(d.range(), Some((0x89_1234_5600, 1600)));
        let z = BufferDescriptor::decode(&[0, 0, 5, 0]);
        assert_eq!(z.range(), None);
    }
}
