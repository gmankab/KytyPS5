//! Guest surface tiling: layouts (size, mip offsets, mip tails, slices) and the element -> byte
//! mapping of every tiling mode the reference emulator implements, plus a CPU detiler/tiler.
//!
//! - [`surface_layout`] computes a [`SurfaceLayout`] from a [`SurfaceDesc`].
//! - [`SurfaceLayout::element_offset`] is the closed-form address of one element.
//! - [`Detiler`] is the swappable interface (detile into the packed [`LinearLayout`] that a
//!   Vulkan buffer-to-image copy consumes, and the inverse); [`CpuDetiler`] is the reference
//!   implementation. A GPU compute implementation plugs in behind the same trait.
//!
//! Ported from KytyPS5's `guest_gpu/tile.cpp`, `image/imageInfo.cpp` and the
//! `gpu_tiler_*.comp` shaders (GPL-2.0, see NOTICE).

#![forbid(unsafe_code)]

mod cpu;
pub mod layout;
pub mod swizzle;

pub use cpu::CpuDetiler;
pub use layout::{
    LinearLayout, LinearLevel, MipLayout, Mode, SurfaceDesc, SurfaceLayout, surface_layout,
};
pub use swizzle::{Block, Family};

/// Errors of this crate.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("unsupported surface: {0}")]
    Unsupported(String),
    #[error("size overflow")]
    Overflow,
    #[error("coordinate out of range")]
    OutOfRange,
    #[error("buffer too small: need {need} bytes, have {have}")]
    ShortBuffer { need: u64, have: u64 },
    #[error("backend: {0}")]
    Backend(String),
}

/// Converts between the guest's tiled bytes and the packed linear layout.
pub trait Detiler {
    /// `tiled` holds at least `layout.total_size` bytes; `linear` at least `layout.linear().size`.
    fn detile(&self, layout: &SurfaceLayout, tiled: &[u8], linear: &mut [u8]) -> Result<(), Error>;
    /// The inverse; bytes of `tiled` outside the surface's elements are left unchanged.
    fn tile(&self, layout: &SurfaceLayout, linear: &[u8], tiled: &mut [u8]) -> Result<(), Error>;
}
