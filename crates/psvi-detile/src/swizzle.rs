//! Byte offsets inside one tile block, per block family and element size (port of KytyPS5
//! `guest_gpu/tile.cpp`, GPL-2.0, see NOTICE). Every family is an XOR of terms that each depend
//! on one coordinate only, which the table-driven detiler relies on (checked by tests).

use serde::{Deserialize, Serialize};

/// Block families (KytyPS5 `TileBlockFamily`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum Family {
    Standard256B,
    Standard4KB,
    Standard4KB3D,
    Standard64KB,
    Standard64KB3D,
    Prt64KB,
    Prt64KB3D,
    RenderTarget64KB,
    Depth64KB,
}

impl Family {
    pub const ALL: [Self; 9] = [
        Self::Standard256B,
        Self::Standard4KB,
        Self::Standard4KB3D,
        Self::Standard64KB,
        Self::Standard64KB3D,
        Self::Prt64KB,
        Self::Prt64KB3D,
        Self::RenderTarget64KB,
        Self::Depth64KB,
    ];

    pub fn block_size(self) -> u32 {
        match self {
            Self::Standard256B => 256,
            Self::Standard4KB | Self::Standard4KB3D => 4096,
            _ => 65536,
        }
    }

    pub fn max_element_bytes(self) -> u32 {
        if self == Self::Depth64KB { 8 } else { 16 }
    }

    /// Thick (3D) families have a block depth above 1.
    pub fn is_thick(self) -> bool {
        matches!(
            self,
            Self::Standard4KB3D | Self::Standard64KB3D | Self::Prt64KB3D
        )
    }

    /// RT and depth blocks XOR the slice index into the offset.
    pub fn slice_xor(self) -> bool {
        matches!(self, Self::RenderTarget64KB | Self::Depth64KB)
    }

    /// log2 block dimensions (width, height, depth) for element size `log2(bpe)`.
    fn log2_dims(self, lb: usize) -> (u32, u32, u32) {
        const THIN_256B: [(u32, u32, u32); 5] =
            [(4, 4, 0), (4, 3, 0), (3, 3, 0), (3, 2, 0), (2, 2, 0)];
        const THIN_4KB: [(u32, u32, u32); 5] =
            [(6, 6, 0), (6, 5, 0), (5, 5, 0), (5, 4, 0), (4, 4, 0)];
        const THIN_64KB: [(u32, u32, u32); 5] =
            [(8, 8, 0), (8, 7, 0), (7, 7, 0), (7, 6, 0), (6, 6, 0)];
        const THICK_4KB: [(u32, u32, u32); 5] =
            [(4, 4, 4), (3, 4, 4), (3, 4, 3), (3, 3, 3), (2, 3, 3)];
        const THICK_64KB: [(u32, u32, u32); 5] =
            [(6, 5, 5), (5, 5, 5), (5, 5, 4), (5, 4, 4), (4, 4, 4)];
        match self {
            Self::Standard256B => THIN_256B[lb],
            Self::Standard4KB => THIN_4KB[lb],
            Self::Standard4KB3D => THICK_4KB[lb],
            Self::Standard64KB3D | Self::Prt64KB3D => THICK_64KB[lb],
            _ => THIN_64KB[lb],
        }
    }
}

/// A block family at one element size.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct Block {
    pub family: Family,
    pub bpe: u32,
    pub size: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

impl Block {
    /// KytyPS5 `TileGetBlockLayout`.
    pub fn new(family: Family, bpe: u32) -> Option<Self> {
        if !bpe.is_power_of_two() || bpe > family.max_element_bytes() {
            return None;
        }
        let (w, h, d) = family.log2_dims(bpe.trailing_zeros() as usize);
        Some(Self {
            family,
            bpe,
            size: family.block_size(),
            width: 1 << w,
            height: 1 << h,
            depth: 1 << d,
        })
    }

    /// Byte offset of element (x, y, z) inside its block. `x`, `y` are surface coordinates
    /// (plus mip-tail origin): for the standard and PRT families only the in-block bits
    /// contribute, but the render-target and depth families also XOR higher coordinate bits
    /// into the offset (the reference's block XOR, `TileGetBlockXor` / the shaders' use of the
    /// unreduced position). `z` is the full slice index for those two families (bits 0-3 are
    /// XORed in), the depth coordinate for thick ones.
    pub fn offset(&self, x: u32, y: u32, z: u32) -> u32 {
        let (x, y) = if self.family.slice_xor() {
            (x, y)
        } else {
            (x & (self.width - 1), y & (self.height - 1))
        };
        let bpe = self.bpe;
        let mut o = match self.family {
            Family::Standard256B => standard_4kb(x, y, bpe) & 0xFF,
            Family::Standard4KB => standard_4kb(x, y, bpe),
            Family::Standard4KB3D => standard_4kb_3d(x, y, z & (self.depth - 1), bpe),
            Family::Standard64KB3D | Family::Prt64KB3D => {
                let zz = z & (self.depth - 1);
                let mut o = standard_64kb_3d(x, y, zz, bpe);
                if self.family == Family::Prt64KB3D {
                    const S: [[u32; 4]; 5] = [
                        [4, 5, 4, 4],
                        [4, 4, 3, 4],
                        [4, 4, 3, 3],
                        [3, 4, 3, 3],
                        [3, 3, 2, 3],
                    ];
                    let s = S[bpe.trailing_zeros() as usize];
                    o ^= bit(y, s[0], 10) ^ bit(x, s[1], 10) ^ bit(x, s[2], 11) ^ bit(zz, s[3], 11);
                }
                o
            }
            Family::Standard64KB | Family::Prt64KB => {
                let mut o = standard_64kb(x, y, bpe);
                if self.family == Family::Prt64KB {
                    const S: [[u32; 4]; 5] = [
                        [7, 7, 6, 6],
                        [7, 6, 6, 5],
                        [6, 6, 5, 5],
                        [6, 5, 5, 4],
                        [5, 5, 4, 4],
                    ];
                    let s = S[bpe.trailing_zeros() as usize];
                    o ^= bit(x, s[0], 8) ^ bit(y, s[1], 9) ^ bit(x, s[2], 10) ^ bit(y, s[3], 11);
                }
                o
            }
            Family::RenderTarget64KB => render_target(x, y, bpe),
            Family::Depth64KB => depth_x(x, bpe) ^ depth_y(y, bpe),
        };
        if self.family.slice_xor() {
            o ^= slice_xor(z);
        }
        o
    }
}

/// XOR contribution of the slice index for RT/depth blocks.
pub fn slice_xor(z: u32) -> u32 {
    ((z & 8) << 5) ^ ((z & 4) << 7) ^ ((z & 2) << 9) ^ ((z & 1) << 11)
}

const fn bit(v: u32, src: u32, dst: u32) -> u32 {
    ((v >> src) & 1) << dst
}

pub(crate) const fn standard_4kb(x: u32, y: u32, bpe: u32) -> u32 {
    match bpe {
        1 => {
            ((y << 4) & 0x1f0)
                ^ ((y << 5) & 0x400)
                ^ (x & 0x00f)
                ^ ((x << 5) & 0x200)
                ^ ((x << 6) & 0x800)
        }
        2 => {
            ((y << 4) & 0x070)
                ^ ((y << 5) & 0x100)
                ^ ((y << 6) & 0x400)
                ^ ((x << 1) & 0x00e)
                ^ ((x << 4) & 0x080)
                ^ ((x << 5) & 0x200)
                ^ ((x << 6) & 0x800)
        }
        4 => {
            ((y << 4) & 0x070)
                ^ ((y << 5) & 0x100)
                ^ ((y << 6) & 0x400)
                ^ ((x << 2) & 0x00c)
                ^ ((x << 5) & 0x080)
                ^ ((x << 6) & 0x200)
                ^ ((x << 7) & 0x800)
        }
        8 => {
            ((y << 4) & 0x030)
                ^ ((y << 6) & 0x100)
                ^ ((y << 7) & 0x400)
                ^ ((x << 3) & 0x008)
                ^ ((x << 5) & 0x0c0)
                ^ ((x << 6) & 0x200)
                ^ ((x << 7) & 0x800)
        }
        _ => {
            ((y << 4) & 0x030)
                ^ ((y << 6) & 0x100)
                ^ ((y << 7) & 0x400)
                ^ ((x << 6) & 0x0c0)
                ^ ((x << 7) & 0x200)
                ^ ((x << 8) & 0x800)
        }
    }
}

fn standard_4kb_3d(x: u32, y: u32, z: u32, bpe: u32) -> u32 {
    let mut o = 0;
    match bpe {
        1 => {
            o ^= x & 0x3;
            o ^= (x << 4) & 0x40;
            o ^= (x << 6) & 0x200;
            o ^= (y << 3) & 0x8;
            o ^= (y << 4) & 0x20;
            o ^= (y << 6) & 0x100;
            o ^= (y << 8) & 0x800;
            o ^= (z << 2) & 0x4;
            o ^= (z << 3) & 0x10;
            o ^= (z << 5) & 0x80;
            o ^= (z << 7) & 0x400;
        }
        2 => {
            o ^= (x << 1) & 0x2;
            o ^= (x << 5) & 0x40;
            o ^= (x << 7) & 0x200;
            o ^= (y << 3) & 0x8;
            o ^= (y << 4) & 0x20;
            o ^= (y << 6) & 0x100;
            o ^= (y << 8) & 0x800;
            o ^= (z << 2) & 0x4;
            o ^= (z << 3) & 0x10;
            o ^= (z << 5) & 0x80;
            o ^= (z << 7) & 0x400;
        }
        4 => {
            o ^= (x << 2) & 0x4;
            o ^= (x << 5) & 0x40;
            o ^= (x << 7) & 0x200;
            o ^= (y << 3) & 0x8;
            o ^= (y << 4) & 0x20;
            o ^= (y << 6) & 0x100;
            o ^= (y << 8) & 0x800;
            o ^= (z << 4) & 0x10;
            o ^= (z << 6) & 0x80;
            o ^= (z << 8) & 0x400;
        }
        8 => {
            o ^= (x << 3) & 0x8;
            o ^= (x << 5) & 0x40;
            o ^= (x << 7) & 0x200;
            o ^= (y << 5) & 0x20;
            o ^= (y << 7) & 0x100;
            o ^= (y << 9) & 0x800;
            o ^= (z << 4) & 0x10;
            o ^= (z << 6) & 0x80;
            o ^= (z << 8) & 0x400;
        }
        _ => {
            o ^= (x << 6) & 0x40;
            o ^= (x << 8) & 0x200;
            o ^= (y << 5) & 0x20;
            o ^= (y << 7) & 0x100;
            o ^= (y << 9) & 0x800;
            o ^= (z << 4) & 0x10;
            o ^= (z << 6) & 0x80;
            o ^= (z << 8) & 0x400;
        }
    }
    o
}

fn standard_64kb_3d(x: u32, y: u32, z: u32, bpe: u32) -> u32 {
    const S: [[u32; 4]; 5] = [
        [4, 4, 4, 5],
        [3, 4, 4, 4],
        [3, 3, 4, 4],
        [3, 3, 3, 4],
        [2, 3, 3, 3],
    ];
    let s = S[bpe.trailing_zeros() as usize];
    standard_4kb_3d(x, y, z, bpe)
        ^ bit(x, s[0], 12)
        ^ bit(z, s[1], 13)
        ^ bit(y, s[2], 14)
        ^ bit(x, s[3], 15)
}

fn standard_64kb(x: u32, y: u32, bpe: u32) -> u32 {
    const S: [[u32; 4]; 5] = [
        [6, 6, 7, 7],
        [5, 6, 6, 7],
        [5, 5, 6, 6],
        [4, 5, 5, 6],
        [4, 4, 5, 5],
    ];
    let s = S[bpe.trailing_zeros() as usize];
    standard_4kb(x, 0, bpe)
        ^ bit(x, s[1], 13)
        ^ bit(x, s[3], 15)
        ^ standard_4kb(0, y, bpe)
        ^ bit(y, s[0], 12)
        ^ bit(y, s[2], 14)
}

fn render_target(x: u32, y: u32, bpe: u32) -> u32 {
    match bpe {
        1 => {
            ((y << 2) & 0x0008)
                ^ ((y << 4) & 0x0010)
                ^ ((y << 3) & 0x00a0)
                ^ ((y << 5) & 0x0f00)
                ^ ((y << 6) & 0x1000)
                ^ ((y << 7) & 0x4000)
                ^ (x & 0x0007)
                ^ ((x << 3) & 0x0040)
                ^ ((x << 5) & 0x0300)
                ^ ((x << 4) & 0x0400)
                ^ ((x << 6) & 0x0800)
                ^ ((x << 7) & 0x2000)
                ^ ((x << 8) & 0x8000)
        }
        2 => {
            ((y << 4) & 0x0070)
                ^ ((y << 5) & 0x0f00)
                ^ ((y << 8) & 0x5000)
                ^ ((x << 1) & 0x000e)
                ^ ((x << 4) & 0x0480)
                ^ ((x << 5) & 0x0300)
                ^ ((x << 6) & 0x0800)
                ^ ((x << 7) & 0x2000)
                ^ ((x << 8) & 0x8000)
        }
        4 => {
            ((y << 4) & 0x0070)
                ^ ((y << 5) & 0x0f00)
                ^ ((y << 9) & 0x1000)
                ^ ((y << 8) & 0x4000)
                ^ ((x << 2) & 0x000c)
                ^ ((x << 5) & 0x0380)
                ^ ((x << 4) & 0x0400)
                ^ ((x << 6) & 0x0800)
                ^ ((x << 9) & 0xa000)
        }
        8 => {
            ((y << 4) & 0x0010)
                ^ ((y << 6) & 0x0080)
                ^ ((y << 5) & 0x0f00)
                ^ ((y << 10) & 0x5000)
                ^ ((x << 3) & 0x0008)
                ^ ((x << 4) & 0x0460)
                ^ ((x << 5) & 0x0300)
                ^ ((x << 6) & 0x0800)
                ^ ((x << 10) & 0x2000)
                ^ ((x << 9) & 0x8000)
        }
        _ => {
            ((x << 4) & 0x0410)
                ^ ((x << 5) & 0x0340)
                ^ ((x << 6) & 0x0800)
                ^ ((x << 11) & 0xa000)
                ^ ((y << 5) & 0x0f20)
                ^ ((y << 6) & 0x0080)
                ^ ((y << 10) & 0x1000)
                ^ ((y << 11) & 0x4000)
        }
    }
}

pub(crate) const fn depth_x(x: u32, bpe: u32) -> u32 {
    match bpe {
        1 => {
            (x & 0x0001)
                ^ ((x << 1) & 0x0004)
                ^ ((x << 2) & 0x0010)
                ^ ((x << 3) & 0x0040)
                ^ ((x << 5) & 0x0300)
                ^ ((x << 4) & 0x0400)
                ^ ((x << 6) & 0x0800)
                ^ ((x << 7) & 0x2000)
                ^ ((x << 8) & 0x8000)
        }
        2 => {
            ((x << 1) & 0x0002)
                ^ ((x << 2) & 0x0008)
                ^ ((x << 3) & 0x0020)
                ^ ((x << 4) & 0x0480)
                ^ ((x << 5) & 0x0300)
                ^ ((x << 6) & 0x0800)
                ^ ((x << 7) & 0x2000)
                ^ ((x << 8) & 0x8000)
        }
        4 => {
            ((x << 2) & 0x0004)
                ^ ((x << 3) & 0x0010)
                ^ ((x << 4) & 0x0440)
                ^ ((x << 5) & 0x0300)
                ^ ((x << 6) & 0x0800)
                ^ ((x << 9) & 0xa000)
        }
        _ => {
            ((x << 3) & 0x0008)
                ^ ((x << 4) & 0x0420)
                ^ ((x << 5) & 0x0380)
                ^ ((x << 6) & 0x0800)
                ^ ((x << 10) & 0x2000)
                ^ ((x << 9) & 0x8000)
        }
    }
}

pub(crate) const fn depth_y(y: u32, bpe: u32) -> u32 {
    match bpe {
        1 => {
            ((y << 1) & 0x0002)
                ^ ((y << 2) & 0x0008)
                ^ ((y << 3) & 0x00a0)
                ^ ((y << 5) & 0x0f00)
                ^ ((y << 6) & 0x1000)
                ^ ((y << 7) & 0x4000)
        }
        2 => {
            ((y << 2) & 0x0004)
                ^ ((y << 3) & 0x0010)
                ^ ((y << 4) & 0x0040)
                ^ ((y << 5) & 0x0f00)
                ^ ((y << 8) & 0x5000)
        }
        4 => {
            ((y << 3) & 0x0008)
                ^ ((y << 4) & 0x0020)
                ^ ((y << 5) & 0x0f80)
                ^ ((y << 9) & 0x1000)
                ^ ((y << 8) & 0x4000)
        }
        _ => ((y << 4) & 0x0010) ^ ((y << 5) & 0x0f40) ^ ((y << 10) & 0x5000),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference's compile-time checks of the depth swizzle (tile.cpp static_asserts).
    #[test]
    fn reference_static_vectors() {
        assert_eq!(depth_x(2, 1), 0x0004);
        assert_eq!(depth_y(1, 1), 0x0002);
        assert_eq!(depth_x(3, 1) ^ depth_y(5, 1), 0x0027);
        assert_eq!(depth_x(2, 2), 0x0008);
        assert_eq!(depth_y(1, 2), 0x0004);
        assert_eq!(depth_x(3, 2) ^ depth_y(5, 2), 0x004e);
        assert_eq!(depth_x(2, 4), 0x0010);
        assert_eq!(depth_y(1, 4), 0x0008);
        assert_eq!(depth_x(3, 4) ^ depth_y(5, 4), 0x009c);
    }

    /// Render-target and depth blocks XOR coordinate bits above the block into the offset (the
    /// reference shaders use the unreduced position); found by the GPU parity test.
    #[test]
    fn rt_block_xor() {
        let b = Block::new(Family::RenderTarget64KB, 8).unwrap();
        assert_eq!((b.width, b.height), (128, 64));
        assert_eq!(b.offset(0, 64, 0), 0x800);
        let s = Block::new(Family::Standard64KB, 8).unwrap();
        assert_eq!(s.offset(0, s.height, 0), 0);
    }

    /// Every family/element size maps the block's elements one-to-one onto aligned offsets
    /// inside the block, and is XOR-separable per coordinate.
    #[test]
    fn bijective_and_separable() {
        for f in Family::ALL {
            for lb in 0..5 {
                let Some(b) = Block::new(f, 1 << lb) else {
                    continue;
                };
                let n = (b.width * b.height * b.depth) as usize;
                assert_eq!(n as u32 * b.bpe, b.size, "{f:?} {}", b.bpe);
                let mut seen = vec![false; n];
                for z in 0..b.depth {
                    for y in 0..b.height {
                        for x in 0..b.width {
                            let o = b.offset(x, y, z);
                            assert!(
                                o < b.size && o % b.bpe == 0,
                                "{f:?} bpe {} ({x},{y},{z}) -> {o:#x}",
                                b.bpe
                            );
                            let i = (o / b.bpe) as usize;
                            assert!(!seen[i], "{f:?} bpe {} collision at ({x},{y},{z})", b.bpe);
                            seen[i] = true;
                            let sep = b.offset(x, 0, 0)
                                ^ b.offset(0, y, 0)
                                ^ b.offset(0, 0, z)
                                ^ b.offset(0, 0, 0)
                                ^ b.offset(0, 0, 0);
                            assert_eq!(o, sep, "{f:?} not separable");
                        }
                    }
                }
            }
        }
    }
}
