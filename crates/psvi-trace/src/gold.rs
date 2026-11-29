//! The filled `gpu-state` and `golden` sections (ARCHITECTURE §3.1): GPU-produced images at the
//! start boundary and per-pass reference images with their op ranges.
//!
//! Layout. The section containers (`gpu-state`, `golden`) hold one small record per image /
//! pass (kinds [`section_kind::GPU_IMAGE`], [`section_kind::GOLDEN_PASS`],
//! [`section_kind::GOLDEN_FINAL`]); the texel data lives in two separate data files,
//! [`GPU_STATE_DATA_FILE`] and [`GOLDEN_DATA_FILE`]: raw, uncompressed, every blob at a
//! page-aligned offset (memory-mappable; a texel never straddles a page boundary of the
//! blob's start), identical blobs stored once. Each subresource / target names its blob by
//! [`DataRef`] (offset, length, xxh3-64 of the bytes). Texels are kept exactly as the source
//! wrote them (host format = [`Backing::format`], a `VkFormat` number, tightly packed rows of
//! [`TexelLayout::row_bytes`], then rows per depth slice, depth slices, layers); conversion is
//! the consumer's job.
//!
//! Record payloads start with a `u32` payload version ([`GOLD_RECORD_VERSION`]); a reader
//! that meets a newer version fails with a clear error instead of misreading. Older traces
//! (no such records, no data files) read as before: the gold index is simply empty.

use crate::format::{PAGE_BYTES, hash, section_kind};
use crate::{Error, Result};

pub const GPU_STATE_DATA_FILE: &str = "gpu-state.dat";
pub const GOLDEN_DATA_FILE: &str = "golden.dat";
/// Version of the GPU_IMAGE / GOLDEN_PASS / GOLDEN_FINAL payloads.
pub const GOLD_RECORD_VERSION: u32 = 1;
/// `DataRef::offset` when no data is stored.
pub const NO_DATA: u64 = u64::MAX;

/// Image aspect of a subresource / target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Aspect {
    Color,
    Depth,
    Stencil,
}

impl Aspect {
    pub fn code(self) -> u32 {
        self as u32
    }
    pub fn from_code(c: u32) -> Option<Self> {
        Some(match c {
            0 => Self::Color,
            1 => Self::Depth,
            2 => Self::Stencil,
            _ => return None,
        })
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "color" => Self::Color,
            "depth" => Self::Depth,
            "stencil" => Self::Stencil,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Color => "color",
            Self::Depth => "depth",
            Self::Stencil => "stencil",
        }
    }
}

/// Whether data was stored, and if not, why (the source's status strings).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataStatus {
    Ok,
    Msaa,
    NoBacking,
    Cap,
    NotSelected,
    Lost,
    Other,
}

impl DataStatus {
    const ALL: [Self; 7] = [
        Self::Ok,
        Self::Msaa,
        Self::NoBacking,
        Self::Cap,
        Self::NotSelected,
        Self::Lost,
        Self::Other,
    ];
    pub fn code(self) -> u32 {
        self as u32
    }
    pub fn from_code(c: u32) -> Self {
        Self::ALL.get(c as usize).copied().unwrap_or(Self::Other)
    }
    pub fn parse(s: &str) -> Self {
        match s {
            "ok" => Self::Ok,
            "msaa" => Self::Msaa,
            "no_backing" => Self::NoBacking,
            "cap" => Self::Cap,
            "not_selected" => Self::NotSelected,
            "lost" => Self::Lost,
            _ => Self::Other,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Msaa => "msaa",
            Self::NoBacking => "no_backing",
            Self::Cap => "cap",
            Self::NotSelected => "not_selected",
            Self::Lost => "lost",
            Self::Other => "other",
        }
    }
}

/// Where a blob lives in its data file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DataRef {
    /// Byte offset in the data file (page-aligned), or [`NO_DATA`].
    pub offset: u64,
    pub bytes: u64,
    /// xxh3-64 of the bytes (the source index's `xxh3`).
    pub hash: u64,
}

impl DataRef {
    pub const NONE: Self = Self {
        offset: NO_DATA,
        bytes: 0,
        hash: 0,
    };
    pub fn is_some(&self) -> bool {
        self.offset != NO_DATA
    }
}

/// Memory layout of one subresource's texels (host format, tightly packed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TexelLayout {
    pub level: u32,
    pub base_layer: u32,
    pub layers: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Bytes per texel, or per block for block formats.
    pub texel_bytes: u32,
    pub block_w: u32,
    pub block_h: u32,
    pub row_bytes: u32,
}

impl TexelLayout {
    /// Bytes of one layer (`row_bytes * block rows * depth`).
    pub fn layer_bytes(&self) -> u64 {
        let rows = self.height.div_ceil(self.block_h.max(1));
        u64::from(self.row_bytes) * u64::from(rows) * u64::from(self.depth.max(1))
    }
    /// Bytes of all layers.
    pub fn total_bytes(&self) -> u64 {
        self.layer_bytes() * u64::from(self.layers.max(1))
    }
}

/// One stored subresource of a GPU-state image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSubresource {
    pub aspect: Aspect,
    pub layout: TexelLayout,
    pub status: DataStatus,
    pub data: DataRef,
}

/// The reference emulator's image cache key (what it matches texture and target lookups by).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageKey {
    pub address: u64,
    pub size: u64,
    pub stencil_address: u64,
    pub stencil_size: u64,
    pub meta_kind: u32,
    pub meta_address: u64,
    pub meta_size: u64,
    /// `VkFormat` the cache keyed the image with.
    pub pixel_format: u32,
    /// Guest buffer format number.
    pub guest_format: u32,
    /// Guest image type number.
    pub image_type: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub levels: u32,
    pub layers: u32,
    pub pitch: u32,
    pub bytes_per_block: u32,
    pub samples: u32,
    pub tile_mode: u32,
    pub bgra16: bool,
    pub tiled_slice_stride: u64,
    pub first_tail_level: u32,
}

/// The host image that held the contents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Backing {
    /// `VkFormat` of the texel data.
    pub format: u32,
    /// `VkImageType`.
    pub image_type: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub levels: u32,
    pub layers: u32,
    pub samples: u32,
}

/// Image flag bits ([`GpuImage::flags`]).
pub mod image_flags {
    pub const GPU_MODIFIED: u32 = 1;
    pub const BUFFER_MODIFIED: u32 = 2;
    pub const CPU_DIRTY: u32 = 4;
    pub const RENDER_TARGET: u32 = 8;
    pub const VIDEO_OUT: u32 = 16;
    pub const REGISTERED: u32 = 32;
    pub const DEPTH: u32 = 64;
    pub const SELECTED: u32 = 128;
}

/// A GPU-produced image at the start boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuImage {
    /// The source's cache slot id and serial (stable within one capture only).
    pub source_id: u32,
    pub serial: u32,
    /// [`image_flags`] bits.
    pub flags: u32,
    pub key: ImageKey,
    pub backing: Backing,
    pub subresources: Vec<GpuSubresource>,
}

impl GpuImage {
    /// Guest range `[address, address + size)`.
    pub fn guest_range(&self) -> (u64, u64) {
        (
            self.key.address,
            self.key.address.saturating_add(self.key.size),
        )
    }
    /// The stored subresource holding `level` and `layer` of `aspect`.
    pub fn subresource(&self, aspect: Aspect, level: u32, layer: u32) -> Option<&GpuSubresource> {
        self.subresources.iter().find(|s| {
            s.aspect == aspect
                && s.layout.level == level
                && layer >= s.layout.base_layer
                && layer < s.layout.base_layer.saturating_add(s.layout.layers.max(1))
        })
    }
}

/// Role of a golden target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Color,
    Depth,
    Stencil,
    Display,
}

impl Role {
    pub fn code(self) -> u32 {
        self as u32
    }
    pub fn from_code(c: u32) -> Option<Self> {
        Some(match c {
            0 => Self::Color,
            1 => Self::Depth,
            2 => Self::Stencil,
            3 => Self::Display,
            _ => return None,
        })
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "color" => Self::Color,
            "depth" => Self::Depth,
            "stencil" => Self::Stencil,
            "display" => Self::Display,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Color => "color",
            Self::Depth => "depth",
            Self::Stencil => "stencil",
            Self::Display => "display",
        }
    }
}

/// One target image of a golden pass, read at the pass end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenTarget {
    pub role: Role,
    pub aspect: Aspect,
    /// Colour attachment slot (0 for depth / stencil / display).
    pub slot: u32,
    pub guest_address: u64,
    pub stencil_address: u64,
    pub guest_format: u32,
    /// `VkFormat` of the attachment view.
    pub view_format: u32,
    /// `VkFormat` of the texel data (0 when unknown, e.g. status lost).
    pub format: u32,
    pub source_id: u32,
    pub serial: u32,
    pub guest_width: u32,
    pub guest_height: u32,
    pub layout: TexelLayout,
    pub status: DataStatus,
    pub data: DataRef,
    /// The source stored this image once for an earlier identical target.
    pub dedup: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    Pass,
    Flip,
}

/// Why a pass ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassEnd {
    Targets,
    Suspend,
    Flip,
    WindowEnd,
    Other,
}

impl PassEnd {
    pub fn parse(s: &str) -> Self {
        match s {
            "targets" => Self::Targets,
            "suspend" => Self::Suspend,
            "flip" => Self::Flip,
            "window_end" => Self::WindowEnd,
            _ => Self::Other,
        }
    }
    fn code(self) -> u32 {
        self as u32
    }
    fn from_code(c: u32) -> Self {
        match c {
            0 => Self::Targets,
            1 => Self::Suspend,
            2 => Self::Flip,
            3 => Self::WindowEnd,
            _ => Self::Other,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Targets => "targets",
            Self::Suspend => "suspend",
            Self::Flip => "flip",
            Self::WindowEnd => "window_end",
            Self::Other => "other",
        }
    }
}

/// A golden pass: a maximal op range with one target set, and its target images at the end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoldenPass {
    /// Pass number over the window (0-based).
    pub pass: u32,
    /// Frame (= oracle frame index) and pass number within it.
    pub frame: u32,
    pub frame_pass: u32,
    pub kind: PassKind,
    /// Oracle op ordinals, inclusive; `last_op < first_op` = no ops.
    pub first_op: i64,
    pub last_op: i64,
    /// Op whose target set opened the pass; -1 at the window start / after a suspend point.
    pub opening_op: i64,
    pub end: PassEnd,
    pub selected: bool,
    /// xxh3 of the target set (the source's signature).
    pub signature: u64,
    /// Flip entries: the flip number (else `u32::MAX`).
    pub flip: u32,
    pub targets: Vec<GoldenTarget>,
}

impl GoldenPass {
    /// The op ordinals of this pass (empty when it has none).
    pub fn ops(&self) -> std::ops::Range<u64> {
        if self.last_op < self.first_op || self.first_op < 0 {
            0..0
        } else {
            self.first_op as u64..self.last_op as u64 + 1
        }
    }
    pub fn op_count(&self) -> u64 {
        let r = self.ops();
        r.end - r.start
    }
}

/// One GPU-written buffer range of a golden pass (`golden/buffers/`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoldenBufferRange {
    pub address: u64,
    pub size: u64,
    pub writer_ops: Vec<u64>,
    pub status: DataStatus,
    pub data: DataRef,
    pub dedup: bool,
}

/// All GPU-written buffer ranges recorded at the end of a golden pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoldenPassBuffers {
    pub pass: u32,
    pub frame: u32,
    pub frame_pass: u32,
    pub first_op: i64,
    pub last_op: i64,
    pub end: PassEnd,
    pub selected: bool,
    pub ranges: Vec<GoldenBufferRange>,
}

// ---------------------------------------------------------------------------------------------
// Payload encoding: little-endian fields in declaration order behind a version word.

#[derive(Default)]
pub(crate) struct Enc(pub Vec<u8>);

impl Enc {
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn layout(&mut self, l: &TexelLayout) {
        for v in [
            l.level,
            l.base_layer,
            l.layers,
            l.width,
            l.height,
            l.depth,
            l.texel_bytes,
            l.block_w,
            l.block_h,
            l.row_bytes,
        ] {
            self.u32(v);
        }
    }
    fn data(&mut self, d: &DataRef) {
        self.u64(d.offset);
        self.u64(d.bytes);
        self.u64(d.hash);
    }
}

pub(crate) struct Dec<'a> {
    b: &'a [u8],
    at: usize,
    what: &'static str,
}

impl<'a> Dec<'a> {
    fn new(b: &'a [u8], what: &'static str) -> Self {
        Self { b, at: 0, what }
    }
    fn err(&self, s: &str) -> Error {
        Error::Format(format!("{} record: {s}", self.what))
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self
            .at
            .checked_add(n)
            .and_then(|e| self.b.get(self.at..e))
            .ok_or_else(|| self.err("truncated"))?;
        self.at += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(u64::from_le_bytes(a))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }
    fn version(&mut self) -> Result<()> {
        let v = self.u32()?;
        if v != GOLD_RECORD_VERSION {
            return Err(self.err(&format!(
                "payload version {v}, this reader knows {GOLD_RECORD_VERSION} (rebuild the tools or reconvert the trace)"
            )));
        }
        Ok(())
    }
    fn layout(&mut self) -> Result<TexelLayout> {
        Ok(TexelLayout {
            level: self.u32()?,
            base_layer: self.u32()?,
            layers: self.u32()?,
            width: self.u32()?,
            height: self.u32()?,
            depth: self.u32()?,
            texel_bytes: self.u32()?,
            block_w: self.u32()?,
            block_h: self.u32()?,
            row_bytes: self.u32()?,
        })
    }
    fn data(&mut self) -> Result<DataRef> {
        Ok(DataRef {
            offset: self.u64()?,
            bytes: self.u64()?,
            hash: self.u64()?,
        })
    }
    /// A count that must fit in what remains (each element at least `min_bytes`).
    fn count(&mut self, min_bytes: usize) -> Result<usize> {
        let n = self.u32()? as usize;
        if n.saturating_mul(min_bytes) > self.b.len().saturating_sub(self.at) {
            return Err(self.err("count exceeds payload"));
        }
        Ok(n)
    }
}

const SUB_BYTES: usize = 4 * 2 + 40 + 24;
const TARGET_BYTES: usize = 4 * 3 + 8 * 2 + 4 * 7 + 40 + 4 + 24 + 4;

pub fn encode_gpu_image(img: &GpuImage) -> Vec<u8> {
    let mut e = Enc::default();
    e.u32(GOLD_RECORD_VERSION);
    e.u32(img.source_id);
    e.u32(img.serial);
    e.u32(img.flags);
    let k = &img.key;
    e.u64(k.address);
    e.u64(k.size);
    e.u64(k.stencil_address);
    e.u64(k.stencil_size);
    e.u32(k.meta_kind);
    e.u64(k.meta_address);
    e.u64(k.meta_size);
    for v in [
        k.pixel_format,
        k.guest_format,
        k.image_type,
        k.width,
        k.height,
        k.depth,
        k.levels,
        k.layers,
        k.pitch,
        k.bytes_per_block,
        k.samples,
        k.tile_mode,
        u32::from(k.bgra16),
    ] {
        e.u32(v);
    }
    e.u64(k.tiled_slice_stride);
    e.u32(k.first_tail_level);
    let b = &img.backing;
    for v in [
        b.format,
        b.image_type,
        b.width,
        b.height,
        b.depth,
        b.levels,
        b.layers,
        b.samples,
    ] {
        e.u32(v);
    }
    e.u32(img.subresources.len() as u32);
    for s in &img.subresources {
        e.u32(s.aspect.code());
        e.u32(s.status.code());
        e.layout(&s.layout);
        e.data(&s.data);
    }
    e.0
}

pub fn decode_gpu_image(p: &[u8]) -> Result<GpuImage> {
    let mut d = Dec::new(p, "gpu-state image");
    d.version()?;
    let source_id = d.u32()?;
    let serial = d.u32()?;
    let flags = d.u32()?;
    let mut k = ImageKey {
        address: d.u64()?,
        size: d.u64()?,
        stencil_address: d.u64()?,
        stencil_size: d.u64()?,
        meta_kind: d.u32()?,
        meta_address: d.u64()?,
        meta_size: d.u64()?,
        ..Default::default()
    };
    k.pixel_format = d.u32()?;
    k.guest_format = d.u32()?;
    k.image_type = d.u32()?;
    k.width = d.u32()?;
    k.height = d.u32()?;
    k.depth = d.u32()?;
    k.levels = d.u32()?;
    k.layers = d.u32()?;
    k.pitch = d.u32()?;
    k.bytes_per_block = d.u32()?;
    k.samples = d.u32()?;
    k.tile_mode = d.u32()?;
    k.bgra16 = d.u32()? != 0;
    k.tiled_slice_stride = d.u64()?;
    k.first_tail_level = d.u32()?;
    let backing = Backing {
        format: d.u32()?,
        image_type: d.u32()?,
        width: d.u32()?,
        height: d.u32()?,
        depth: d.u32()?,
        levels: d.u32()?,
        layers: d.u32()?,
        samples: d.u32()?,
    };
    let n = d.count(SUB_BYTES)?;
    let mut subresources = Vec::with_capacity(n);
    for _ in 0..n {
        let aspect = Aspect::from_code(d.u32()?).ok_or_else(|| d.err("bad aspect"))?;
        let status = DataStatus::from_code(d.u32()?);
        subresources.push(GpuSubresource {
            aspect,
            status,
            layout: d.layout()?,
            data: d.data()?,
        });
    }
    Ok(GpuImage {
        source_id,
        serial,
        flags,
        key: k,
        backing,
        subresources,
    })
}

pub fn encode_golden_pass(p: &GoldenPass) -> Vec<u8> {
    let mut e = Enc::default();
    e.u32(GOLD_RECORD_VERSION);
    e.u32(p.pass);
    e.u32(p.frame);
    e.u32(p.frame_pass);
    e.u32(match p.kind {
        PassKind::Pass => 0,
        PassKind::Flip => 1,
    });
    e.i64(p.first_op);
    e.i64(p.last_op);
    e.i64(p.opening_op);
    e.u32(p.end.code());
    e.u32(u32::from(p.selected));
    e.u64(p.signature);
    e.u32(p.flip);
    e.u32(p.targets.len() as u32);
    for t in &p.targets {
        e.u32(t.role.code());
        e.u32(t.aspect.code());
        e.u32(t.slot);
        e.u64(t.guest_address);
        e.u64(t.stencil_address);
        for v in [
            t.guest_format,
            t.view_format,
            t.format,
            t.source_id,
            t.serial,
            t.guest_width,
            t.guest_height,
        ] {
            e.u32(v);
        }
        e.layout(&t.layout);
        e.u32(t.status.code());
        e.data(&t.data);
        e.u32(u32::from(t.dedup));
    }
    e.0
}

pub fn decode_golden_pass(b: &[u8]) -> Result<GoldenPass> {
    let mut d = Dec::new(b, "golden pass");
    d.version()?;
    let pass = d.u32()?;
    let frame = d.u32()?;
    let frame_pass = d.u32()?;
    let kind = match d.u32()? {
        0 => PassKind::Pass,
        1 => PassKind::Flip,
        _ => return Err(d.err("bad pass kind")),
    };
    let first_op = d.i64()?;
    let last_op = d.i64()?;
    let opening_op = d.i64()?;
    let end = PassEnd::from_code(d.u32()?);
    let selected = d.u32()? != 0;
    let signature = d.u64()?;
    let flip = d.u32()?;
    let n = d.count(TARGET_BYTES)?;
    let mut targets = Vec::with_capacity(n);
    for _ in 0..n {
        let role = Role::from_code(d.u32()?).ok_or_else(|| d.err("bad role"))?;
        let aspect = Aspect::from_code(d.u32()?).ok_or_else(|| d.err("bad aspect"))?;
        let slot = d.u32()?;
        let guest_address = d.u64()?;
        let stencil_address = d.u64()?;
        let guest_format = d.u32()?;
        let view_format = d.u32()?;
        let format = d.u32()?;
        let source_id = d.u32()?;
        let serial = d.u32()?;
        let guest_width = d.u32()?;
        let guest_height = d.u32()?;
        let layout = d.layout()?;
        let status = DataStatus::from_code(d.u32()?);
        let data = d.data()?;
        let dedup = d.u32()? != 0;
        targets.push(GoldenTarget {
            role,
            aspect,
            slot,
            guest_address,
            stencil_address,
            guest_format,
            view_format,
            format,
            source_id,
            serial,
            guest_width,
            guest_height,
            layout,
            status,
            data,
            dedup,
        });
    }
    Ok(GoldenPass {
        pass,
        frame,
        frame_pass,
        kind,
        first_op,
        last_op,
        opening_op,
        end,
        selected,
        signature,
        flip,
        targets,
    })
}

/// GOLDEN_FINAL payload: version, pass number, target index.
pub fn encode_golden_final(pass: u32, target: u32) -> Vec<u8> {
    let mut e = Enc::default();
    e.u32(GOLD_RECORD_VERSION);
    e.u32(pass);
    e.u32(target);
    e.0
}

/// GPU_BUFFER_RANGES payload: version, count, (address, bytes) pairs.
pub fn encode_buffer_ranges(ranges: &[(u64, u64)]) -> Vec<u8> {
    let mut e = Enc::default();
    e.u32(GOLD_RECORD_VERSION);
    e.u32(ranges.len() as u32);
    for &(a, n) in ranges {
        e.u64(a);
        e.u64(n);
    }
    e.0
}

fn decode_buffer_ranges(b: &[u8]) -> Result<Vec<(u64, u64)>> {
    let mut d = Dec::new(b, "gpu buffer ranges");
    d.version()?;
    let n = d.count(16)?;
    (0..n).map(|_| Ok((d.u64()?, d.u64()?))).collect()
}

fn decode_golden_final(b: &[u8]) -> Result<(u32, u32)> {
    let mut d = Dec::new(b, "golden final");
    d.version()?;
    Ok((d.u32()?, d.u32()?))
}

const BUFFER_RANGE_MIN_BYTES: usize = 8 * 2 + 4 * 3 + 24;

pub fn encode_golden_pass_buffers(p: &GoldenPassBuffers) -> Vec<u8> {
    let mut e = Enc::default();
    e.u32(GOLD_RECORD_VERSION);
    e.u32(p.pass);
    e.u32(p.frame);
    e.u32(p.frame_pass);
    e.i64(p.first_op);
    e.i64(p.last_op);
    e.u32(p.end.code());
    e.u32(u32::from(p.selected));
    e.u32(p.ranges.len() as u32);
    for r in &p.ranges {
        e.u64(r.address);
        e.u64(r.size);
        e.u32(r.status.code());
        e.data(&r.data);
        e.u32(u32::from(r.dedup));
        e.u32(r.writer_ops.len() as u32);
        for &op in &r.writer_ops {
            e.u64(op);
        }
    }
    e.0
}

pub fn decode_golden_pass_buffers(b: &[u8]) -> Result<GoldenPassBuffers> {
    let mut d = Dec::new(b, "golden pass buffers");
    d.version()?;
    let pass = d.u32()?;
    let frame = d.u32()?;
    let frame_pass = d.u32()?;
    let first_op = d.i64()?;
    let last_op = d.i64()?;
    let end = PassEnd::from_code(d.u32()?);
    let selected = d.u32()? != 0;
    let n = d.count(BUFFER_RANGE_MIN_BYTES)?;
    let mut ranges = Vec::with_capacity(n);
    for _ in 0..n {
        let address = d.u64()?;
        let size = d.u64()?;
        let status = DataStatus::from_code(d.u32()?);
        let data = d.data()?;
        let dedup = d.u32()? != 0;
        let ops_n = d.count(8)?;
        let mut writer_ops = Vec::with_capacity(ops_n);
        for _ in 0..ops_n {
            writer_ops.push(d.u64()?);
        }
        ranges.push(GoldenBufferRange {
            address,
            size,
            writer_ops,
            status,
            data,
            dedup,
        });
    }
    Ok(GoldenPassBuffers {
        pass,
        frame,
        frame_pass,
        first_op,
        last_op,
        end,
        selected,
        ranges,
    })
}

// ---------------------------------------------------------------------------------------------
// Lookup.

/// Descriptor fields a lookup may constrain (`None` = any). Fields are the cache key's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageQuery {
    pub guest_format: Option<u32>,
    pub pixel_format: Option<u32>,
    pub image_type: Option<u32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub depth: Option<u32>,
    pub levels: Option<u32>,
    pub layers: Option<u32>,
    pub pitch: Option<u32>,
    pub tile_mode: Option<u32>,
}

impl ImageQuery {
    /// Names of the given fields `key` does not match.
    pub fn mismatches(&self, key: &ImageKey) -> Vec<&'static str> {
        let mut v = Vec::new();
        let mut chk = |name, want: Option<u32>, have: u32| {
            if want.is_some_and(|w| w != have) {
                v.push(name);
            }
        };
        chk("guest_format", self.guest_format, key.guest_format);
        chk("pixel_format", self.pixel_format, key.pixel_format);
        chk("image_type", self.image_type, key.image_type);
        chk("width", self.width, key.width);
        chk("height", self.height, key.height);
        chk("depth", self.depth, key.depth);
        chk("levels", self.levels, key.levels);
        chk("layers", self.layers, key.layers);
        chk("pitch", self.pitch, key.pitch);
        chk("tile_mode", self.tile_mode, key.tile_mode);
        v
    }
}

/// A GPU-state image that covers a looked-up address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageMatch {
    /// Index into [`GoldIndex::gpu_images`].
    pub index: usize,
    /// Byte offset of the address inside the image's guest range.
    pub offset: u64,
    /// Query fields the image's key does not match (empty = exact match).
    pub mismatches: Vec<&'static str>,
}

/// The decoded gold records of a trace (empty for traces without them).
#[derive(Debug, Default)]
pub struct GoldIndex {
    gpu_images: Vec<GpuImage>,
    /// Image indices sorted by guest start address, and the running max of guest end.
    by_addr: Vec<usize>,
    max_end: Vec<u64>,
    passes: Vec<GoldenPass>,
    pass_buffers: Vec<GoldenPassBuffers>,
    final_target: Option<(usize, usize)>,
    /// GPU-written buffer ranges at the start boundary, sorted, as (start, end).
    buffer_ranges: Vec<(u64, u64)>,
}

impl GoldIndex {
    /// Decodes records from the two section containers' payloads and checks every data
    /// reference against the data file lengths.
    pub(crate) fn build<'a>(
        gpu_state: impl Iterator<Item = (u32, &'a [u8])>,
        golden: impl Iterator<Item = (u32, &'a [u8])>,
        gpu_data_len: u64,
        golden_data_len: u64,
    ) -> Result<Self> {
        let check = |d: &DataRef, len: u64, what: &str| -> Result<()> {
            if !d.is_some() {
                return Ok(());
            }
            let end = d.offset.checked_add(d.bytes);
            if d.offset % PAGE_BYTES != 0 || end.is_none_or(|e| e > len) {
                return Err(Error::Format(format!(
                    "{what}: data reference {:#x}+{:#x} outside its data file ({len} bytes)",
                    d.offset, d.bytes
                )));
            }
            Ok(())
        };
        let mut gi = Self::default();
        for (kind, p) in gpu_state {
            if kind == section_kind::GPU_IMAGE {
                let img = decode_gpu_image(p)?;
                for s in &img.subresources {
                    check(&s.data, gpu_data_len, "gpu-state")?;
                }
                gi.gpu_images.push(img);
            } else if kind == section_kind::GPU_BUFFER_RANGES {
                gi.buffer_ranges.extend(
                    decode_buffer_ranges(p)?
                        .into_iter()
                        .map(|(a, n)| (a, a.saturating_add(n))),
                );
            }
        }
        gi.buffer_ranges.sort_unstable();
        let mut final_pass = None;
        for (kind, p) in golden {
            match kind {
                section_kind::GOLDEN_PASS => {
                    let pass = decode_golden_pass(p)?;
                    for t in &pass.targets {
                        check(&t.data, golden_data_len, "golden")?;
                    }
                    gi.passes.push(pass);
                }
                section_kind::GOLDEN_FINAL => final_pass = Some(decode_golden_final(p)?),
                section_kind::GOLDEN_PASS_BUFFERS => {
                    let pb = decode_golden_pass_buffers(p)?;
                    for r in &pb.ranges {
                        check(&r.data, golden_data_len, "golden buffers")?;
                    }
                    gi.pass_buffers.push(pb);
                }
                _ => {}
            }
        }
        if let Some((pass, target)) = final_pass {
            let i = gi
                .passes
                .iter()
                .position(|p| p.pass == pass)
                .filter(|&i| (target as usize) < gi.passes[i].targets.len())
                .ok_or_else(|| Error::Format("golden final names no stored target".into()))?;
            gi.final_target = Some((i, target as usize));
        }
        let mut by_addr: Vec<usize> = (0..gi.gpu_images.len()).collect();
        by_addr.sort_by_key(|&i| (gi.gpu_images[i].key.address, i));
        let mut m = 0u64;
        gi.max_end = by_addr
            .iter()
            .map(|&i| {
                m = m.max(gi.gpu_images[i].guest_range().1);
                m
            })
            .collect();
        gi.by_addr = by_addr;
        Ok(gi)
    }

    pub fn is_empty(&self) -> bool {
        self.gpu_images.is_empty() && self.passes.is_empty() && self.pass_buffers.is_empty()
    }

    pub fn gpu_images(&self) -> &[GpuImage] {
        &self.gpu_images
    }

    pub fn passes(&self) -> &[GoldenPass] {
        &self.passes
    }

    /// Per-pass GPU-written buffer records (`golden/buffers/`).
    pub fn pass_buffers(&self) -> &[GoldenPassBuffers] {
        &self.pass_buffers
    }

    /// The GPU-written buffer record for golden pass `pass`, if recorded.
    pub fn pass_buffers_for(&self, pass: u32) -> Option<&GoldenPassBuffers> {
        self.pass_buffers.iter().find(|p| p.pass == pass)
    }

    /// Guest buffer ranges `(start, end)` the GPU had written at the start boundary.
    pub fn gpu_buffer_ranges(&self) -> &[(u64, u64)] {
        &self.buffer_ranges
    }

    /// Whether `[addr, addr + len)` overlaps a GPU-written buffer range.
    pub fn overlaps_gpu_buffer(&self, addr: u64, len: u64) -> bool {
        let end = addr.saturating_add(len.max(1));
        let i = self.buffer_ranges.partition_point(|r| r.0 < end);
        // Ranges are disjoint in practice; check the few that start before `end`.
        self.buffer_ranges[..i]
            .iter()
            .rev()
            .take(64)
            .any(|r| r.1 > addr)
    }

    /// The presented frame: (pass index, target index).
    pub fn final_target(&self) -> Option<(&GoldenPass, &GoldenTarget)> {
        let (p, t) = self.final_target?;
        let pass = self.passes.get(p)?;
        Some((pass, pass.targets.get(t)?))
    }

    /// The pass containing op `ordinal`.
    pub fn pass_of_op(&self, ordinal: u64) -> Option<&GoldenPass> {
        self.passes
            .iter()
            .find(|p| p.kind == PassKind::Pass && p.ops().contains(&ordinal))
    }

    /// GPU-state images whose guest range contains `addr`, best first: exact matches of the
    /// query's fields before partial ones, then images starting at `addr`, then smaller ranges.
    pub fn lookup(&self, addr: u64, q: &ImageQuery) -> Vec<ImageMatch> {
        // Last image starting at or below addr; walk down while some earlier range may still
        // reach addr (running max of ends).
        let n = self
            .by_addr
            .partition_point(|&i| self.gpu_images[i].key.address <= addr);
        let mut out = Vec::new();
        for j in (0..n).rev() {
            if self.max_end[j] <= addr {
                break;
            }
            let i = self.by_addr[j];
            let (s, e) = self.gpu_images[i].guest_range();
            if addr >= s && addr < e {
                out.push(ImageMatch {
                    index: i,
                    offset: addr - s,
                    mismatches: q.mismatches(&self.gpu_images[i].key),
                });
            }
        }
        out.sort_by_key(|m| {
            (
                m.mismatches.len(),
                m.offset,
                self.gpu_images[m.index].key.size,
                m.index,
            )
        });
        out
    }

    /// Every data reference with its file (0 = gpu-state, 1 = golden), for verification.
    pub fn data_refs(&self) -> Vec<(u8, DataRef)> {
        let mut v = Vec::new();
        for i in &self.gpu_images {
            v.extend(i.subresources.iter().map(|s| (0u8, s.data)));
        }
        for p in &self.passes {
            v.extend(p.targets.iter().map(|t| (1u8, t.data)));
        }
        for p in &self.pass_buffers {
            v.extend(p.ranges.iter().map(|r| (1u8, r.data)));
        }
        v.retain(|(_, d)| d.is_some());
        v
    }
}

/// First differing GPU-written buffer range in a pass comparison against `golden/buffers/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferDiff {
    pub address: u64,
    pub size: u64,
    pub writer_ops: Vec<u64>,
    pub first_offset: u64,
    pub got_byte: u8,
    pub want_byte: u8,
    pub diff_bytes: u64,
}

/// Summary of comparing one pass's GPU-written buffer outputs against `golden/buffers/`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BufferCompareReport {
    pub pass: u32,
    pub total_ranges: usize,
    pub compared: usize,
    pub matching: usize,
    pub missing_in_arena: usize,
    pub first_diff: Option<BufferDiff>,
    pub lines: Vec<String>,
}

/// Compares every `DataStatus::Ok` range in `golden` against the bytes returned by `read_range`.
/// `read_range(addr, len)` returns `Ok(None)` when the range is not resident in the arena.
pub fn compare_pass_buffers<'a, E>(
    pass: u32,
    golden: &GoldenPassBuffers,
    mut read_range: impl FnMut(u64, u64) -> std::result::Result<Option<Vec<u8>>, E>,
    mut golden_bytes: impl FnMut(&DataRef) -> Option<&'a [u8]>,
) -> std::result::Result<BufferCompareReport, E> {
    let mut rep = BufferCompareReport {
        pass,
        total_ranges: golden.ranges.len(),
        ..Default::default()
    };
    for r in &golden.ranges {
        if r.status != DataStatus::Ok || !r.data.is_some() {
            continue;
        }
        let Some(want) = golden_bytes(&r.data) else {
            continue;
        };
        let Some(got) = read_range(r.address, r.size)? else {
            rep.missing_in_arena += 1;
            continue;
        };
        rep.compared += 1;
        if got.as_slice() == want {
            rep.matching += 1;
            continue;
        }
        if rep.first_diff.is_none() {
            let mut first_offset = 0u64;
            let mut got_byte = 0u8;
            let mut want_byte = 0u8;
            let mut found = false;
            let mut diff_bytes = 0u64;
            let n = got.len().min(want.len());
            for i in 0..n {
                if got[i] != want[i] {
                    if !found {
                        first_offset = i as u64;
                        got_byte = got[i];
                        want_byte = want[i];
                        found = true;
                    }
                    diff_bytes += 1;
                }
            }
            diff_bytes += got.len().abs_diff(want.len()) as u64;
            rep.first_diff = Some(BufferDiff {
                address: r.address,
                size: r.size,
                writer_ops: r.writer_ops.clone(),
                first_offset,
                got_byte,
                want_byte,
                diff_bytes,
            });
        }
    }
    if rep.compared > 0 || rep.missing_in_arena > 0 {
        rep.lines.push(format!(
            "  buffers vs golden (pass {pass}): {}/{} matching ({} missing from arena, {} total recorded)",
            rep.matching, rep.compared, rep.missing_in_arena, rep.total_ranges
        ));
        if let Some(d) = &rep.first_diff {
            rep.lines.push(format!(
                "    first differing range: {:#x}+{} (writer_ops={:?}), first diff at +{:#x} (got {:#04x}, want {:#04x}), {} differing bytes",
                d.address, d.size, d.writer_ops, d.first_offset, d.got_byte, d.want_byte, d.diff_bytes
            ));
        }
    }
    Ok(rep)
}

/// Batched variant of [`compare_pass_buffers`]: collects all readable `DataStatus::Ok` ranges,
/// invokes `read_many` once with their `(address, size)` pairs, and compares the returned bytes
/// against `golden_bytes`.
pub fn compare_pass_buffers_batched<'a>(
    pass: u32,
    golden: &GoldenPassBuffers,
    read_many: impl FnOnce(&[(u64, u64)]) -> Vec<Option<Vec<u8>>>,
    mut golden_bytes: impl FnMut(&DataRef) -> Option<&'a [u8]>,
) -> BufferCompareReport {
    let mut query: Vec<(u64, u64)> = Vec::new();
    for r in &golden.ranges {
        if r.status == DataStatus::Ok && r.data.is_some() && golden_bytes(&r.data).is_some() {
            query.push((r.address, r.size));
        }
    }
    let got = if query.is_empty() {
        Vec::new()
    } else {
        read_many(&query)
    };
    let mut it = got.into_iter();
    let Ok(rep) = compare_pass_buffers(
        pass,
        golden,
        |_, _| Ok::<_, std::convert::Infallible>(it.next().flatten()),
        golden_bytes,
    );
    rep
}

/// Outcome of comparing a buffer range as a list of fixed-size records ([`compare_records`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordCompare {
    /// Byte-identical.
    Equal,
    /// The same multiset of records in a different order (an atomic append list filled by
    /// work items in another order): not a difference by itself.
    Reordered { records: u64 },
    /// Different records (or lengths, or a differing tail shorter than one record).
    /// `only_ours` / `only_reference`: records of one side without a partner on the other.
    Different {
        records: u64,
        only_ours: u64,
        only_reference: u64,
        tail_differs: bool,
    },
}

impl RecordCompare {
    /// One-line description for reports.
    pub fn describe(&self, record_bytes: usize) -> String {
        match self {
            Self::Equal => "equal".into(),
            Self::Reordered { records } => {
                format!("same records, different order ({records} records of {record_bytes} bytes)")
            }
            Self::Different { records, only_ours, only_reference, tail_differs } => format!(
                "different: {only_ours} of {records} records ({record_bytes} bytes) only in ours, {only_reference} only in the reference{}",
                if *tail_differs { ", tail bytes differ" } else { "" }
            ),
        }
    }
}

/// Compares `got` with `want` as multisets of `record_bytes`-byte records: for ranges that are
/// atomic append lists, whose record order depends on the order work items ran in. A tail
/// shorter than one record is compared byte by byte. `record_bytes == 0` or ranges of different
/// lengths compare as [`RecordCompare::Different`] unless byte-identical.
pub fn compare_records(got: &[u8], want: &[u8], record_bytes: usize) -> RecordCompare {
    if got == want {
        return RecordCompare::Equal;
    }
    if record_bytes == 0 || got.len() != want.len() {
        let records = want.len().checked_div(record_bytes).unwrap_or(0) as u64;
        return RecordCompare::Different {
            records,
            only_ours: records,
            only_reference: records,
            tail_differs: true,
        };
    }
    let body = got.len() - got.len() % record_bytes;
    let tail_differs = got[body..] != want[body..];
    let mut a: Vec<&[u8]> = got[..body].chunks_exact(record_bytes).collect();
    let mut b: Vec<&[u8]> = want[..body].chunks_exact(record_bytes).collect();
    a.sort_unstable();
    b.sort_unstable();
    let records = a.len() as u64;
    // Multiset difference of the two sorted lists.
    let (mut i, mut j, mut only_ours, mut only_reference) = (0usize, 0usize, 0u64, 0u64);
    while i < a.len() && j < b.len() {
        match a[i].cmp(b[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                only_ours += 1;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                only_reference += 1;
                j += 1;
            }
        }
    }
    only_ours += (a.len() - i) as u64;
    only_reference += (b.len() - j) as u64;
    if only_ours == 0 && only_reference == 0 && !tail_differs {
        RecordCompare::Reordered { records }
    } else {
        RecordCompare::Different {
            records,
            only_ours,
            only_reference,
            tail_differs,
        }
    }
}

/// A range compared structurally: records of `record_bytes` from guest `address` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordRange {
    pub address: u64,
    pub record_bytes: usize,
}

impl RecordRange {
    /// Parses `<address>:<record bytes>` (address hex with or without `0x`, record bytes
    /// decimal or `0x` hex, at least 1).
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        let (a, n) = s
            .split_once(':')
            .ok_or_else(|| format!("{s}: expected <address>:<record bytes>"))?;
        let address = u64::from_str_radix(a.trim_start_matches("0x"), 16)
            .map_err(|_| format!("{s}: address {a} is not hex"))?;
        let record_bytes = match n.strip_prefix("0x") {
            Some(h) => usize::from_str_radix(h, 16).ok(),
            None => n.parse().ok(),
        }
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("{s}: record bytes {n} is not a positive number"))?;
        Ok(Self { address, record_bytes })
    }

    /// The part of a recorded range `[range_address, range_address + len)` this entry covers:
    /// (byte offset into the range, record bytes), when the entry's address lies in the range.
    pub fn within(specs: &[Self], range_address: u64, len: usize) -> Option<(usize, usize)> {
        specs.iter().find_map(|s| {
            let off = s.address.checked_sub(range_address)?;
            (off < len as u64).then_some((off as usize, s.record_bytes))
        })
    }
}

/// Hash check of one blob.
pub(crate) fn check_blob(data: Option<&[u8]>, d: &DataRef, what: &str) -> Result<()> {
    match data {
        Some(b) if b.len() as u64 == d.bytes && hash(b) == d.hash => Ok(()),
        _ => Err(Error::Checksum(format!(
            "{what} blob at {:#x} ({} bytes)",
            d.offset, d.bytes
        ))),
    }
}
