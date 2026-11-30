//! Guest surface layouts: size, per-mip offsets and the element -> byte mapping (port of
//! KytyPS5 `TileGetTiledTextureLayout`, `TileGetTextureSize`, `ImageInfo::UpdateSize` and the
//! address computation of `gpu_tiler_common.inc`; GPL-2.0, see NOTICE).

use crate::Error;
use crate::swizzle::{Block, Family};
use serde::{Deserialize, Serialize};

/// Guest tiling (swizzle) mode.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum Mode {
    Linear,
    Standard256B,
    Standard4KB,
    Standard64KB,
    Prt,
    Depth,
    RenderTarget,
}

impl Mode {
    /// From the raw 5-bit `SW_MODE`.
    pub fn from_raw(v: u8) -> Option<Self> {
        Some(match v {
            0x00 => Self::Linear,
            0x01 => Self::Standard256B,
            0x05 => Self::Standard4KB,
            0x09 => Self::Standard64KB,
            0x11 => Self::Prt,
            0x18 => Self::Depth,
            0x1b => Self::RenderTarget,
            _ => return None,
        })
    }

    pub const ALL: [Self; 7] = [
        Self::Linear,
        Self::Standard256B,
        Self::Standard4KB,
        Self::Standard64KB,
        Self::Prt,
        Self::Depth,
        Self::RenderTarget,
    ];

    /// Block family (KytyPS5 `TileGetTextureBlockLayout`).
    pub fn family(self, volume: bool) -> Option<Family> {
        Some(match (self, volume) {
            (Self::Linear, _) => return None,
            (Self::Standard256B, false) => Family::Standard256B,
            (Self::Standard256B, true) => return None,
            (Self::Standard4KB, false) => Family::Standard4KB,
            (Self::Standard4KB, true) => Family::Standard4KB3D,
            (Self::Standard64KB, false) => Family::Standard64KB,
            (Self::Standard64KB, true) => Family::Standard64KB3D,
            (Self::Prt, false) => Family::Prt64KB,
            (Self::Prt, true) => Family::Prt64KB3D,
            (Self::Depth, _) => Family::Depth64KB,
            (Self::RenderTarget, _) => Family::RenderTarget64KB,
        })
    }
}

/// What a guest surface is.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct SurfaceDesc {
    /// Bytes per element (texel, or compressed block).
    pub element_bytes: u32,
    /// Texels per element side: 1, or 4 for block-compressed formats.
    pub texel_dim: u32,
    pub mode: Mode,
    /// 3D image (depth is a dimension, not layers).
    pub volume: bool,
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D image; 1 otherwise.
    pub depth: u32,
    pub levels: u32,
    /// Array layers (cube faces count as layers); 1 for 3D.
    pub layers: u32,
    pub samples: u32,
}

impl SurfaceDesc {
    pub fn new_2d(
        element_bytes: u32,
        texel_dim: u32,
        mode: Mode,
        width: u32,
        height: u32,
        levels: u32,
        layers: u32,
    ) -> Self {
        Self {
            element_bytes,
            texel_dim,
            mode,
            volume: false,
            width,
            height,
            depth: 1,
            levels,
            layers,
            samples: 1,
        }
    }

    /// Slices of the surface (layers, or depth for 3D).
    pub fn slices(&self) -> u32 {
        if self.volume { self.depth } else { self.layers }
    }

    /// Texel extent of a mip level (width, height, slices).
    pub fn mip_extent(&self, level: u32) -> (u32, u32, u32) {
        let s = level.min(31);
        (
            (self.width >> s).max(1),
            (self.height >> s).max(1),
            if self.volume {
                (self.depth >> s).max(1)
            } else {
                self.layers
            },
        )
    }

    /// Element extent of a mip level (compressed blocks for BC formats).
    pub fn mip_elements(&self, level: u32) -> (u32, u32, u32) {
        let (w, h, d) = self.mip_extent(level);
        (w.div_ceil(self.texel_dim), h.div_ceil(self.texel_dim), d)
    }
}

/// One mip level of the layout. Offsets are within one block slice (tiled) or one 2D slice
/// (linear); pitch/height are padded, in elements.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct MipLayout {
    pub offset: u64,
    pub size: u64,
    pub pitch: u32,
    pub height: u32,
    pub tail_x: u32,
    pub tail_y: u32,
}

/// The computed layout of a surface.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct SurfaceLayout {
    pub desc: SurfaceDesc,
    /// Block of tiled modes; `None` for linear.
    pub block: Option<Block>,
    pub mips: Vec<MipLayout>,
    /// First level in the shared mip tail block (= levels when there is none).
    pub first_tail_level: u32,
    /// Bytes between consecutive slices (tiled: block slices; linear: 2D slices).
    pub slice_stride: u64,
    /// Guest bytes of the whole surface.
    pub total_size: u64,
}

#[derive(Clone, Copy)]
struct Tail {
    locations: &'static [(u32, u32)],
    width_limit: u32,
    height_limit: u32,
}

const TAIL_THIN_4KB: [[(u32, u32); 8]; 5] = [
    [
        (32, 0),
        (16, 32),
        (0, 48),
        (0, 32),
        (16, 16),
        (16, 0),
        (0, 16),
        (0, 0),
    ],
    [
        (32, 0),
        (16, 16),
        (0, 24),
        (0, 16),
        (16, 8),
        (16, 0),
        (0, 8),
        (0, 0),
    ],
    [
        (16, 0),
        (8, 16),
        (0, 24),
        (0, 16),
        (8, 8),
        (8, 0),
        (0, 8),
        (0, 0),
    ],
    [
        (16, 0),
        (8, 8),
        (0, 12),
        (0, 8),
        (8, 4),
        (8, 0),
        (0, 4),
        (0, 0),
    ],
    [
        (8, 0),
        (4, 8),
        (0, 12),
        (0, 8),
        (4, 4),
        (4, 0),
        (0, 4),
        (0, 0),
    ],
];
const TAIL_THIN_64KB: [[(u32, u32); 12]; 5] = [
    [
        (128, 0),
        (0, 128),
        (64, 0),
        (0, 64),
        (32, 0),
        (16, 32),
        (0, 48),
        (0, 32),
        (16, 16),
        (16, 0),
        (0, 16),
        (0, 0),
    ],
    [
        (128, 0),
        (0, 64),
        (64, 0),
        (0, 32),
        (32, 0),
        (16, 16),
        (0, 24),
        (0, 16),
        (16, 8),
        (16, 0),
        (0, 8),
        (0, 0),
    ],
    [
        (64, 0),
        (0, 64),
        (32, 0),
        (0, 32),
        (16, 0),
        (8, 16),
        (0, 24),
        (0, 16),
        (8, 8),
        (8, 0),
        (0, 8),
        (0, 0),
    ],
    [
        (64, 0),
        (0, 32),
        (32, 0),
        (0, 16),
        (16, 0),
        (8, 8),
        (0, 12),
        (0, 8),
        (8, 4),
        (8, 0),
        (0, 4),
        (0, 0),
    ],
    [
        (32, 0),
        (0, 32),
        (16, 0),
        (0, 16),
        (8, 0),
        (4, 8),
        (0, 12),
        (0, 8),
        (4, 4),
        (4, 0),
        (0, 4),
        (0, 0),
    ],
];
const TAIL_THICK_64KB: [[(u32, u32); 10]; 5] = [
    [
        (32, 0),
        (0, 16),
        (16, 0),
        (8, 8),
        (0, 12),
        (0, 8),
        (8, 4),
        (8, 0),
        (0, 4),
        (0, 0),
    ],
    [
        (16, 0),
        (0, 16),
        (8, 0),
        (4, 8),
        (0, 12),
        (0, 8),
        (4, 4),
        (4, 0),
        (0, 4),
        (0, 0),
    ],
    [
        (16, 0),
        (0, 16),
        (8, 0),
        (4, 8),
        (0, 12),
        (0, 8),
        (4, 4),
        (4, 0),
        (0, 4),
        (0, 0),
    ],
    [
        (16, 0),
        (0, 8),
        (8, 0),
        (4, 4),
        (0, 6),
        (0, 4),
        (4, 2),
        (4, 0),
        (0, 2),
        (0, 0),
    ],
    [
        (8, 0),
        (0, 8),
        (4, 0),
        (2, 4),
        (0, 6),
        (0, 4),
        (2, 2),
        (2, 0),
        (0, 2),
        (0, 0),
    ],
];
const TAIL_THICK_4KB: [[(u32, u32); 5]; 5] = [
    [(0, 8), (8, 4), (8, 0), (0, 4), (0, 0)],
    [(0, 8), (4, 4), (4, 0), (0, 4), (0, 0)],
    [(0, 8), (4, 4), (4, 0), (0, 4), (0, 0)],
    [(0, 4), (4, 2), (4, 0), (0, 2), (0, 0)],
    [(0, 4), (2, 2), (2, 0), (0, 2), (0, 0)],
];

fn tail_layout(b: &Block) -> Option<Tail> {
    let i = b.bpe.trailing_zeros() as usize;
    Some(match b.family {
        Family::Standard4KB => Tail {
            locations: &TAIL_THIN_4KB[i],
            width_limit: b.width >> 1,
            height_limit: b.height,
        },
        Family::Standard4KB3D => Tail {
            locations: &TAIL_THICK_4KB[i],
            width_limit: b.width,
            height_limit: b.height >> 1,
        },
        Family::Standard64KB3D | Family::Prt64KB3D => Tail {
            locations: &TAIL_THICK_64KB[i],
            width_limit: b.width >> 1,
            height_limit: b.height,
        },
        Family::Depth64KB => {
            let mut t = Tail {
                locations: &TAIL_THIN_64KB[i],
                width_limit: b.width >> 1,
                height_limit: b.height,
            };
            if b.bpe < 4 {
                t.width_limit = 64;
                t.height_limit = 128;
            }
            t
        }
        Family::Standard64KB | Family::Prt64KB | Family::RenderTarget64KB => Tail {
            locations: &TAIL_THIN_64KB[i],
            width_limit: b.width >> 1,
            height_limit: b.height,
        },
        Family::Standard256B => return None,
    })
}

fn shift_ceil(v: u32, s: u32) -> u32 {
    ((u64::from(v) + (1u64 << s) - 1) >> s) as u32
}

fn first_tail_level(t: &Tail, w: u32, h: u32, levels: u32) -> u32 {
    if levels > 1 {
        for l in 0..levels {
            if shift_ceil(w, l) <= t.width_limit
                && shift_ceil(h, l) <= t.height_limit
                && levels - l <= t.locations.len() as u32
            {
                return l;
            }
        }
    }
    levels
}

fn align(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// Computes the layout of a surface. Errors for invalid or unsupported descriptions; never
/// panics, all arithmetic is checked.
pub fn surface_layout(d: &SurfaceDesc) -> Result<SurfaceLayout, Error> {
    let bad = |s: &str| Err(Error::Unsupported(s.to_string()));
    if d.width == 0
        || d.height == 0
        || d.depth == 0
        || d.levels == 0
        || d.levels > 16
        || d.layers == 0
        || d.samples == 0
    {
        return bad("zero or out-of-range extent");
    }
    if d.width > 16384 || d.height > 16384 || d.depth > 8192 || d.layers > 8192 {
        return bad("extent above the guest maximum");
    }
    if d.volume && d.layers != 1 {
        return bad("3D surface with layers");
    }
    if !d.volume && d.depth != 1 {
        return bad("2D surface with depth");
    }
    if !d.element_bytes.is_power_of_two()
        || d.element_bytes > 16
        || !(d.texel_dim == 1 || d.texel_dim == 4)
    {
        return bad("element size");
    }
    if !d.samples.is_power_of_two() || d.samples > 8 {
        return bad("sample count");
    }
    if d.samples > 1 {
        return msaa_layout(d);
    }
    let Some(family) = d.mode.family(d.volume) else {
        return if d.mode == Mode::Linear {
            linear_layout(d)
        } else {
            bad("mode has no 3D form")
        };
    };
    if family == Family::Depth64KB && d.texel_dim != 1 {
        return bad("depth tiling of a block-compressed format");
    }
    let Some(block) = Block::new(family, d.element_bytes) else {
        return bad("element size for block family");
    };
    let w0 = d.width.div_ceil(d.texel_dim);
    let h0 = d.height.div_ceil(d.texel_dim);
    let block_slices = if d.volume {
        d.depth.div_ceil(block.depth)
    } else {
        d.layers
    };
    let tail = tail_layout(&block);
    let ftl = tail
        .as_ref()
        .map_or(d.levels, |t| first_tail_level(t, w0, h0, d.levels));
    let mut mips = vec![MipLayout::default(); d.levels as usize];
    let bs = u64::from(block.size);
    let mut offset: u64 = if ftl < d.levels { bs } else { 0 };
    for l in (0..d.levels).rev() {
        if l >= ftl {
            let t = tail.as_ref().expect("tail exists when ftl < levels");
            let (x, y) = t.locations[(l - ftl) as usize];
            mips[l as usize] = MipLayout {
                offset: 0,
                size: bs,
                pitch: block.width,
                height: block.height,
                tail_x: x,
                tail_y: y,
            };
            continue;
        }
        let pitch = align(u64::from(shift_ceil(w0, l)), u64::from(block.width));
        let height = align(u64::from(shift_ceil(h0, l)), u64::from(block.height));
        let size = u64::from(block.depth) * pitch * height * u64::from(block.bpe);
        mips[l as usize] = MipLayout {
            offset,
            size,
            pitch: pitch as u32,
            height: height as u32,
            tail_x: 0,
            tail_y: 0,
        };
        offset += size;
    }
    let total = offset
        .checked_mul(u64::from(block_slices))
        .ok_or(Error::Overflow)?;
    Ok(SurfaceLayout {
        desc: *d,
        block: Some(block),
        mips,
        first_tail_level: ftl,
        slice_stride: offset,
        total_size: total,
    })
}

fn linear_layout(d: &SurfaceDesc) -> Result<SurfaceLayout, Error> {
    let bpe = u64::from(d.element_bytes);
    let w0 = d.width.div_ceil(d.texel_dim).max(1);
    let h0 = d.height.div_ceil(d.texel_dim).max(1);
    let line = 256 / bpe;
    let mut mips = vec![MipLayout::default(); d.levels as usize];
    let mut offset = 0u64;
    // Smaller mips come first; mip 0 is last in the slice.
    for l in (0..d.levels).rev() {
        let pitch = align(u64::from(shift_ceil(w0, l)), line);
        let rows = u64::from(shift_ceil(h0, l));
        let size = pitch * rows * bpe;
        mips[l as usize] = MipLayout {
            offset,
            size,
            pitch: pitch as u32,
            height: rows as u32,
            tail_x: 0,
            tail_y: 0,
        };
        offset += size;
    }
    let slice = align(offset, 256);
    let total = slice
        .checked_mul(u64::from(d.slices()))
        .ok_or(Error::Overflow)?;
    Ok(SurfaceLayout {
        desc: *d,
        block: None,
        mips,
        first_tail_level: d.levels,
        slice_stride: slice,
        total_size: total,
    })
}

fn msaa_layout(d: &SurfaceDesc) -> Result<SurfaceLayout, Error> {
    // KytyPS5 `TileGetRenderTargetSize` with `LOG2_BLOCK_MSAA`: size only, no detiling.
    if d.volume
        || d.levels != 1
        || !matches!(d.mode, Mode::Depth | Mode::RenderTarget)
        || d.texel_dim != 1
    {
        return Err(Error::Unsupported(
            "MSAA layout outside single-level RT/depth".into(),
        ));
    }
    const MSAA: [[(u32, u32); 5]; 4] = [
        [(8, 8), (8, 7), (7, 7), (7, 6), (6, 6)],
        [(7, 8), (7, 7), (6, 7), (6, 6), (5, 6)],
        [(7, 7), (7, 6), (6, 6), (6, 5), (5, 5)],
        [(6, 7), (6, 6), (5, 6), (5, 5), (4, 5)],
    ];
    let frag = d.samples.trailing_zeros() as usize;
    let (lw, lh) = MSAA[frag][d.element_bytes.trailing_zeros() as usize];
    let pitch = align(u64::from(d.width), 1 << lw);
    let h = align(u64::from(d.height), 1 << lh);
    let slice = pitch * h * u64::from(d.element_bytes) * u64::from(d.samples);
    let total = slice
        .checked_mul(u64::from(d.layers))
        .ok_or(Error::Overflow)?;
    Ok(SurfaceLayout {
        desc: *d,
        block: None,
        mips: vec![MipLayout {
            offset: 0,
            size: slice,
            pitch: pitch as u32,
            height: h as u32,
            tail_x: 0,
            tail_y: 0,
        }],
        first_tail_level: 1,
        slice_stride: slice,
        total_size: total,
    })
}

impl SurfaceLayout {
    /// True if [`Self::element_offset`] and the detilers support this layout (not MSAA).
    pub fn addressable(&self) -> bool {
        self.desc.samples == 1
    }

    /// Guest byte offset of element (x, y) of `slice` (layer, or z for 3D) at `level`.
    pub fn element_offset(&self, level: u32, x: u32, y: u32, slice: u32) -> Result<u64, Error> {
        let (w, h, s) = self.desc.mip_elements(level);
        if level >= self.desc.levels || x >= w || y >= h || slice >= s || !self.addressable() {
            return Err(Error::OutOfRange);
        }
        let m = &self.mips[level as usize];
        let bpe = u64::from(self.desc.element_bytes);
        let Some(b) = &self.block else {
            return Ok(u64::from(slice) * self.slice_stride
                + m.offset
                + (u64::from(y) * u64::from(m.pitch) + u64::from(x)) * bpe);
        };
        let bz = slice / b.depth;
        let cols = u64::from(m.pitch.div_ceil(b.width));
        let index = u64::from(y / b.height) * cols + u64::from(x / b.width);
        let inner = b.offset(x + m.tail_x, y + m.tail_y, slice);
        Ok(u64::from(bz) * self.slice_stride
            + m.offset
            + index * u64::from(b.size)
            + u64::from(inner))
    }

    /// True when the guest bytes are already the packed linear layout ([`Self::linear`]): a
    /// linear surface whose levels are unpadded (pitch = width) and packed at the linear
    /// offsets, with slices packed too, so detiling is the identity on its first
    /// `linear().size` bytes.
    pub fn linear_identity(&self) -> bool {
        if self.block.is_some() || !self.addressable() {
            return false;
        }
        let lin = self.linear();
        let bpe = u64::from(self.desc.element_bytes);
        lin.levels.iter().zip(&self.mips).all(|(lv, m)| {
            // Element (0, y, s) of the guest layout sits at s * slice_stride + m.offset +
            // y * pitch * bpe; of the linear one at lv.offset + s * slice_bytes + y * row_bytes.
            (u64::from(m.pitch) == u64::from(lv.width) || lv.height <= 1)
                && m.offset == lv.offset
                && (lv.slices <= 1 || self.slice_stride == lv.slice_bytes)
                && u64::from(m.pitch) * bpe >= lv.row_bytes
        }) && (lin.levels.len() <= 1 || lin.levels.iter().all(|lv| lv.slices <= 1))
            && lin.size <= self.total_size
    }

    /// The packed linear layout the detilers write: levels in order, each holding its slices,
    /// rows of exactly the active elements (Vulkan `bufferRowLength = 0`).
    pub fn linear(&self) -> LinearLayout {
        let mut levels = Vec::with_capacity(self.desc.levels as usize);
        let mut off = 0u64;
        for l in 0..self.desc.levels {
            let (w, h, s) = self.desc.mip_elements(l);
            let row = u64::from(w) * u64::from(self.desc.element_bytes);
            let slice = row * u64::from(h);
            levels.push(LinearLevel {
                offset: off,
                row_bytes: row,
                slice_bytes: slice,
                width: w,
                height: h,
                slices: s,
            });
            off += slice * u64::from(s);
        }
        LinearLayout { levels, size: off }
    }
}

/// One level of the packed linear layout.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct LinearLevel {
    pub offset: u64,
    pub row_bytes: u64,
    pub slice_bytes: u64,
    /// Elements.
    pub width: u32,
    pub height: u32,
    pub slices: u32,
}

/// Packed linear layout of a surface.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct LinearLayout {
    pub levels: Vec<LinearLevel>,
    pub size: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test vector ported from the reference emulator's ShaderRecompilerComputeTests (mip-tail
    /// layout of a 64-high BC3 Standard4KB texture): first tail level and total size.
    #[test]
    fn reference_bc3_tail_vectors() {
        for &(width, levels) in &[(32u32, 1u32), (32, 4), (64, 1), (64, 4)] {
            let l = surface_layout(&SurfaceDesc::new_2d(
                16,
                4,
                Mode::Standard4KB,
                width,
                64,
                levels,
                1,
            ))
            .unwrap();
            let want_ftl = if width == 32 && levels > 1 { 0 } else { 1 };
            let want_total = if width == 64 && levels > 1 {
                0x2000
            } else {
                0x1000
            };
            // With one level there is no tail: first_tail_level == levels == 1.
            assert_eq!(l.first_tail_level, want_ftl, "w {width} levels {levels}");
            assert_eq!(l.total_size, want_total, "w {width} levels {levels}");
        }
    }

    /// Linear 32-bit 4097x1 one level: the reference test's fixture says the mip spans more
    /// than one 16 KiB page and mip 0 starts at offset 0.
    #[test]
    fn reference_linear_vector() {
        let l = surface_layout(&SurfaceDesc::new_2d(4, 1, Mode::Linear, 4097, 1, 1, 1)).unwrap();
        assert_eq!(l.mips[0].offset, 0);
        assert!(l.mips[0].size > 16384);
        assert_eq!(l.mips[0].pitch, 4097u32.div_ceil(64) * 64);
        assert_eq!(l.total_size % 256, 0);
        // Volume of 1x1x2 32-bit: two 256-byte slices.
        let v = surface_layout(&SurfaceDesc {
            volume: true,
            depth: 2,
            ..SurfaceDesc::new_2d(4, 1, Mode::Linear, 1, 1, 1, 1)
        })
        .unwrap();
        assert_eq!(v.total_size, 512);
        assert_eq!(v.slice_stride, 256);
    }

    #[test]
    fn rejects_garbage() {
        assert!(surface_layout(&SurfaceDesc::new_2d(3, 1, Mode::Linear, 4, 4, 1, 1)).is_err());
        assert!(surface_layout(&SurfaceDesc::new_2d(4, 1, Mode::Linear, 0, 4, 1, 1)).is_err());
        assert!(surface_layout(&SurfaceDesc::new_2d(16, 1, Mode::Depth, 4, 4, 1, 1)).is_err());
        assert!(
            surface_layout(&SurfaceDesc {
                volume: true,
                depth: 4,
                ..SurfaceDesc::new_2d(4, 1, Mode::Standard256B, 4, 4, 1, 1)
            })
            .is_err()
        );
    }
}
