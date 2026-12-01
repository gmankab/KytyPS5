//! Textures and samplers of a planning frame (CPU half): T# / S# decoded through psvi-desc,
//! contents from (in order) a render target of the renderer, a seed image the host supplies
//! (offline replay: the capture's GPU state at the window start; live: none), or guest memory
//! detiled on the CPU into the upload arena; null T#s get a zero 1x1 image.
//!
//! Moved from the offline harness (psvi-firstpix `tex`) without its golden-pass sources;
//! behaviour of the remaining sources unchanged.

use std::collections::HashMap;

use ash::vk;
use psvi_desc::format::BufferFormat;
use psvi_desc::sampler::{SamplerDescriptor, SamplerUsage};
use psvi_desc::texture::{TileMode, TextureDescriptor, TextureUsage, ViewDesc};
use psvi_desc::vkmap::{Conversion, texture_host_format};
use psvi_detile::Detiler;
use psvi_pipeline::bind_facts::{image_flags, sampler_flags};
use psvi_record::aspect;
use psvi_record::bind::{GuestRead, ImageReq, SamplerReq};
use psvi_record::upload::Arena;

/// Where an image's contents come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TexSource {
    /// Seed image from the host (offline: GPU state at the window start).
    Seed,
    Guest,
    /// Null T#: a zero 1x1 image (cleared, never uploaded).
    Null,
    /// A render target of the renderer (index into the target table): no image of its own.
    Target(u32),
    /// A copy of a render target taken before the op that samples it while rendering into it.
    TargetCopy(u32),
    /// The image-heap texture of a surface some op binds as a storage image (index into
    /// `HeapCpu::shared`): direct bindings and heap elements are one image, as the reference's
    /// texture cache holds one image per guest surface for both (imageHeap.cpp:877-883,
    /// 1158-1185 resolve elements through it), so GPU writes reach the heap's readers.
    Heap(u32),
}

/// A render target, for textures that sample it.
#[derive(Clone, Debug)]
pub struct TargetRef {
    pub address: u64,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub aspect: u8,
    /// Array layers of the target's image (textures of the array see every layer).
    pub layers: u32,
}

/// One texel upload region (arena offset, mip, layers, extent).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub arena_offset: u64,
    pub mip: u32,
    pub layer: u32,
    pub layers: u32,
    pub extent: [u32; 3],
}

/// One device image to create and fill.
#[derive(Clone, Debug)]
pub struct TexImage {
    pub address: u64,
    pub format: vk::Format,
    pub aspect: u8,
    pub volume: bool,
    pub extent: [u32; 3],
    pub levels: u32,
    pub layers: u32,
    pub cube: bool,
    pub regions: Vec<Region>,
    pub source: TexSource,
    /// Contents uploaded by the device half outside the upload arena (image-heap textures:
    /// residency bounded by the heap budget, not by the arena); `regions` then index into the
    /// image's own linear bytes.
    pub deferred: Option<Deferred>,
}

/// Where a deferred image's bytes come from.
#[derive(Clone, Debug)]
pub enum Deferred {
    /// Guest memory, read (levels from `floor` up must be resident) and detiled at device time.
    Guest {
        key: psvi_desc::texture::ImageKey,
        floor: u32,
    },
    /// Host-supplied bytes per region (seed images).
    Bytes(Vec<(Region, Vec<u8>)>),
    /// Detiled linear bytes (read and checked at lowering; `regions` index into them),
    /// dropped once uploaded.
    Linear(Vec<u8>),
}

/// The bytes of each region of a linear upload (`regions` index into `linear` by
/// `arena_offset`): a region runs to the next region's start (or the end of `linear`). The
/// returned regions start at offset 0 of their blob.
pub fn region_blobs(regions: &[Region], linear: &[u8]) -> Vec<(Region, Vec<u8>)> {
    let mut starts: Vec<u64> = regions.iter().map(|r| r.arena_offset).collect();
    starts.push(linear.len() as u64);
    starts.sort_unstable();
    starts.dedup();
    regions
        .iter()
        .map(|r| {
            let a = (r.arena_offset as usize).min(linear.len());
            let i = starts.partition_point(|&x| x <= r.arena_offset);
            let b = starts.get(i).map_or(linear.len(), |&e| (e as usize).min(linear.len())).max(a);
            (Region { arena_offset: 0, ..*r }, linear[a..b].to_vec())
        })
        .collect()
}

impl TexImage {
    /// Device bytes of the image's contents (heap budget accounting; the harness's rule).
    pub fn bytes(&self) -> u64 {
        if let Some(Deferred::Guest { key, .. }) = &self.deferred
            && let Ok(d) = psvi_cache::textures::surface_of(key)
            && let Ok(l) = psvi_detile::surface_layout(&d)
        {
            let total = l.linear().size;
            if self.levels >= key.levels {
                return total;
            }
            // Top levels dropped ([`Textures::drop_top_mips`]): the kept regions' bytes.
            return kept_region_bytes(&self.regions, total);
        }
        let tb = u64::from(texel_bytes(self.format).unwrap_or(4));
        let mut n = 0u64;
        for l in 0..self.levels {
            let w = u64::from((self.extent[0] >> l).max(1));
            let h = u64::from((self.extent[1] >> l).max(1));
            let d = u64::from((self.extent[2] >> l).max(1));
            n += w * h * d * tb;
        }
        n * u64::from(self.layers.max(1))
    }
}

/// Image `t` becomes its levels `d..`: extent and level count shrink, upload regions of the
/// dropped levels go and the rest are renumbered, levels below `d` need not be read.
fn apply_mip_drop(t: &mut TexImage, d: u32, floor: u32) {
    let shrink = |e: u32| (e >> d).max(1);
    t.extent = [
        shrink(t.extent[0]),
        shrink(t.extent[1]),
        if t.volume { shrink(t.extent[2]) } else { t.extent[2] },
    ];
    t.levels -= d;
    t.regions.retain(|r| r.mip >= d);
    for r in &mut t.regions {
        r.mip -= d;
    }
    if let Some(Deferred::Guest { floor: f, .. }) = &mut t.deferred {
        *f = floor.max(d);
    }
}

/// `ranges` (`[lo, hi)`, empty ones included) sorted by start, with ranges that touch or
/// overlap merged: as a hit test (`address < hi && lo < end`) the result hits exactly what one
/// of the inputs hits (an empty `[x, x)` inside or at the edge of another range adds nothing).
pub fn merge_ranges(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = ranges.iter().map(|&(a, b)| (a, b.max(a))).collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (a, b) in v {
        match out.last_mut() {
            Some((_, h)) if a <= *h => *h = (*h).max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Bytes of `regions` (offsets into a linear layout of `total` bytes): each region runs to the
/// next region's offset, the last to `total`.
fn kept_region_bytes(regions: &[Region], total: u64) -> u64 {
    let mut offs: Vec<u64> = regions.iter().map(|r| r.arena_offset).collect();
    offs.sort_unstable();
    offs.dedup();
    let end = |o: u64| offs.iter().copied().find(|&n| n > o).unwrap_or(total).min(total);
    let mut seen = std::collections::HashSet::new();
    regions
        .iter()
        .filter(|r| seen.insert(r.arena_offset))
        .map(|r| end(r.arena_offset).saturating_sub(r.arena_offset))
        .sum()
}

/// Most mip levels a heap element over the residency budget may lose (each level a quarter of a
/// 2D texture's bytes) before it reads null instead.
pub const HEAP_MAX_MIP_DROP: u32 = 4;

/// What a heap element resolved to in the heap texture table.
#[derive(Clone, Copy, Debug)]
pub struct HeapView {
    pub view: usize,
    /// Device bytes newly made resident for it (0: an image already present).
    pub new_bytes: u64,
}

/// One view on a [`TexImage`].
#[derive(Clone, Copy, Debug)]
pub struct TexView {
    pub image: usize,
    pub view_type: vk::ImageViewType,
    pub format: vk::Format,
    pub swizzle: vk::ComponentMapping,
    pub base_level: u32,
    pub level_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    pub storage: bool,
}

/// A seed image the host supplies for a GPU-written texture (host-format, untiled texels per
/// level).
#[derive(Clone, Debug)]
pub struct SeedImage {
    pub format: vk::Format,
    pub extent: [u32; 3],
    pub layers: u32,
    pub volume: bool,
    /// Per level: (base layer, layers, extent, bytes).
    pub levels: Vec<(u32, u32, [u32; 3], Vec<u8>)>,
}

/// Host-supplied initial contents (offline replay only; the live host supplies none).
pub trait Seeds {
    /// A GPU-written texture at `address` with this extent that the frame did not render.
    fn texture(&self, _address: u64, _width: u32, _height: u32) -> Option<SeedImage> {
        None
    }
    /// Whether [`Self::texture`] has an image for this surface (cheap check).
    fn has_texture(&self, address: u64, width: u32, height: u32) -> bool {
        self.texture(address, width, height).is_some()
    }
    /// Start contents of a render target's aspect (`aspect` one of the plan aspect bits).
    fn target_start(
        &self,
        _address: u64,
        _width: u32,
        _height: u32,
        _aspect: u8,
    ) -> Option<Vec<u8>> {
        None
    }
    /// Start contents of layer `layer` (> 0) of the array target at `base`.
    fn target_layer_start(
        &self,
        _base: u64,
        _layer: u32,
        _width: u32,
        _height: u32,
        _aspect: u8,
    ) -> Option<Vec<u8>> {
        None
    }
    /// Array layers of the surface at `address` as far as the seeds know it (the image the
    /// reference held at the start): a render target of an array is made with that many.
    fn target_layers(&self, _address: u64, _width: u32, _height: u32, _aspect: u8) -> Option<u32> {
        None
    }
}

/// No seeds (live).
pub struct NoSeeds;
impl Seeds for NoSeeds {}

/// A sampled surface whose contents a binding took from guest memory: no render target of the
/// renderer, no seed and no shared heap image holds it ([`TexSource::Guest`]). The live host
/// counts the ones whose bytes guest memory does not hold (GPU-written, or in a layout only
/// the GPU writes) per frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GuestSample {
    pub address: u64,
    /// Guest bytes of the surface (all levels and layers).
    pub bytes: u64,
    pub width: u32,
    pub height: u32,
    /// Raw guest tile mode (SW_MODE).
    pub tile: u8,
    /// Raw guest format.
    pub format: u16,
    /// Mip levels of the T#'s surface.
    pub levels: u32,
    /// A render target of the renderer at the address with the same extent existed at the
    /// binding (it was not taken: e.g. a T# of several levels; materialise step 0).
    pub target_same_extent: bool,
    /// Bound through the persistent texture cache (else the frame table).
    pub cached: bool,
    /// A frame-table image some op of this frame binds as a storage image: PSVI writes it, so
    /// its contents are PSVI's, not guest memory's.
    pub psvi_written: bool,
}

impl GuestSample {
    /// The surface a T# shows (`None`: null, undecodable, or no guest layout).
    pub fn of(tsharp: &[u32; 8], dword_count: u32) -> Option<Self> {
        let d = TextureDescriptor::decode(tsharp, dword_count);
        if d.is_null() {
            return None;
        }
        let k = d.binding(TextureUsage::default()).ok()?.image;
        let bytes = psvi_cache::textures::surface_of(&k)
            .ok()
            .and_then(|s| psvi_detile::surface_layout(&s).ok())
            .map_or(0, |l| l.total_size);
        Some(Self {
            address: k.address,
            bytes,
            width: k.width,
            height: k.height,
            tile: k.tile_mode.0,
            format: k.format.0,
            levels: k.levels,
            target_same_extent: false,
            cached: false,
            psvi_written: false,
        })
    }

    /// Sets [`Self::target_same_extent`] from the renderer's targets.
    #[must_use]
    pub fn with_targets(mut self, targets: &[TargetRef]) -> Self {
        self.target_same_extent = targets
            .iter()
            .any(|t| t.address == self.address && t.width == self.width && t.height == self.height);
        self
    }

    /// A tile mode only GPU writes produce: the 64 KiB render-target (`SW_64KB_R_X`, 0x1b) and
    /// depth (`SW_64KB_Z_X`, 0x18) swizzles (psvi-detile `Mode::from_raw`); the title's CPU
    /// writes and streamed textures use the standard / PRT / linear layouts.
    pub fn gpu_layout(&self) -> bool {
        matches!(self.tile, 0x18 | 0x1b)
    }
}

/// (address, compare, width, height, levels, layers, guest format, tile mode, lowest mip).
/// The last three change the guest layout and host format of the image: FindImage reuses one
/// only when tile mode and pixel format match (textureCache.cpp:193, :200-204) and its mip
/// layout agrees (:1337-1340). Render targets come from the target table, so a target image's
/// format/tile/mip fields are neutral.
type ImageIdentity = (u64, i32, u32, u32, u32, u32, BufferFormat, TileMode, u32);
type ViewIdentity = (usize, i32, u32, u32, u32, u32, [u8; 4], bool, i32);

/// The identity an image is stored under: its key with the lowest mip it actually holds. A
/// guest image read from guest memory holds the levels from its floor up; a seed, heap-shared
/// or target image holds them all (floor 0), whatever floor the binding that made it asked for.
fn stored_key(mut key: ImageIdentity, image: &TexImage) -> ImageIdentity {
    // An image holds at least the layers it was created with (a seed or a grown heap image
    // can hold more than the T# that made it asked for).
    key.5 = key.5.max(image.layers);
    // Seed and heap-shared images hold bytes in their own format: `OWN_FORMAT` and a neutral
    // tile mode (the lookup in `materialise` checks the texel size instead).
    if matches!(image.source, TexSource::Seed | TexSource::Heap(_)) {
        key.6 = OWN_FORMAT;
        key.7 = TileMode::LINEAR;
    }
    key.8 = match (&image.source, &image.deferred) {
        (_, Some(Deferred::Guest { floor, .. })) => *floor,
        (TexSource::Guest, _) => key.8,
        _ => 0,
    };
    key
}

/// The guest-format field of a seed or heap-shared image's identity: its bytes are in a format
/// of their own (no T# decodes to this value: the field has 9 bits). Distinct from the neutral
/// `INVALID` of target and null images, so the two never share a key.
const OWN_FORMAT: BufferFormat = BufferFormat(u16::MAX);

/// An image identity without its layer count (the [`Textures::layer_counts`] index).
type LayerlessIdentity = (u64, i32, u32, u32, u32, BufferFormat, TileMode);
fn layerless(k: &ImageIdentity) -> LayerlessIdentity {
    (k.0, k.1, k.2, k.3, k.4, k.6, k.7)
}

/// All textures/samplers of the frame (deduplicated). Samplers persist across frames.
#[derive(Default)]
pub struct Textures {
    pub images: Vec<TexImage>,
    pub views: Vec<TexView>,
    pub samplers: Vec<vk::SamplerCreateInfo<'static>>,
    /// Each sampler's S# FILTER_MODE reduction (1 min, 2 max; `None` weighted average),
    /// applied as `VkSamplerReductionModeCreateInfo` (reference samplerCache.cpp:151-157).
    pub sampler_reduction: Vec<Option<u8>>,
    image_by_key: HashMap<ImageIdentity, usize>,
    /// Layer counts texture images were stored under, by the rest of their identity: a T# of
    /// fewer layers reuses an image that holds more (the reference's SameBacking:
    /// `cached.layers >= requested.layers`, textureCache.cpp:183). Stale entries only miss.
    layer_counts: HashMap<LayerlessIdentity, Vec<u32>>,
    view_by_key: HashMap<ViewIdentity, usize>,
    sampler_by_words: HashMap<([u32; 4], u32), usize>,
    pub notes: Vec<String>,
    /// Targets some op binds as a storage image.
    pub target_storage: Vec<u32>,
    /// Insertions into the identity maps, in order (undo of refused heap elements).
    image_log: Vec<(ImageIdentity, usize)>,
    view_log: Vec<(ViewIdentity, usize)>,
    /// Guest textures keep their detiled bytes in the image (`Deferred::Linear`) instead of the
    /// upload arena (the persistent texture cache).
    pub linear: bool,
    /// Seed textures keep their bytes in the image (`Deferred::Bytes`) instead of the upload
    /// arena's frame region; the unit that creates the image uploads them through unit-local
    /// staging buffers (the renderer's frame table: a frame's seed textures filled the frame
    /// region, 1.1 GiB on gold-1b frame 0).
    pub stage_seeds: bool,
    /// CPU-written (guest) textures of the frame table keep their detiled bytes in the image
    /// as well (`Deferred::Bytes`, one blob per copy region) and go up through the same
    /// unit-local staging buffers, instead of the arena's frame region. On gold-1b frame 0 their
    /// texels filled the frame region (336 of 384 MiB at op 5549): the ops after that were
    /// refused "frame region full" (101 roots), and their consequences in frame 1 included a
    /// page-table writer whose refusal tainted all memory. Only with [`Self::stage_seeds`]
    /// and without [`Self::linear`] (the persistent cache keeps `Deferred::Linear`).
    pub stage_guest: bool,
    /// Images `[0, frozen)` exist on the device already; `frozen_storage[i]`: created with
    /// storage usage.
    pub frozen: usize,
    /// Heap images that a wider T# would have grown after their device creation (a new image
    /// was made instead).
    pub grow_blocked: u64,
    /// Heap elements made resident at lower detail ([`Self::drop_top_mips`]) and the levels
    /// they lost in all.
    pub mip_dropped: u64,
    pub mip_dropped_levels: u64,
    pub frozen_storage: Vec<bool>,
    /// (address, width, height) of every image key inserted (`has_surface`).
    surfaces: std::collections::HashSet<(u64, u32, u32)>,
    /// Heap table: images created with storage usage (shared with direct storage bindings).
    pub storage_form: std::collections::HashSet<usize>,
    /// Frame table: surfaces whose image is a shared heap texture, (address, width, height) ->
    /// (shared slot, the heap image's shape). Kept across frames (the owner refreshes it).
    pub heap_shared: HashMap<(u64, u32, u32), (u32, TexImage)>,
    /// Images [`Self::invalidate`] dropped from the identity maps: no lookup returns them again
    /// (indices are never reused; the slots stay as tombstones).
    retired: std::collections::HashSet<usize>,
    /// Guest texture bytes read at lowering (cumulative) by how they became linear: kept as
    /// read (the guest layout is the packed linear one), row-copied from a padded linear
    /// surface, detiled from a tiled one.
    pub identity_bytes: u64,
    pub linear_bytes: u64,
    pub detiled_bytes: u64,
    /// Of `retired`: images handed to the device half for destruction ([`Self::release`]); a
    /// table sync does not create them (any more).
    released: std::collections::HashSet<usize>,
}

/// A position of a [`Textures`] table ([`Textures::mark`]).
#[derive(Clone, Copy, Debug)]
pub struct TexMark {
    images: usize,
    logs: (usize, usize),
}

impl TexMark {
    /// Images the table held at the mark.
    pub fn images(&self) -> usize {
        self.images
    }
}

/// Images and views a [`Textures::invalidate`] retired (indices into the table).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Retired {
    pub images: Vec<usize>,
    pub views: Vec<usize>,
}

impl Retired {
    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.views.is_empty()
    }
    /// Moves `other`'s indices into `self`.
    pub fn append(&mut self, other: &mut Retired) {
        self.images.append(&mut other.images);
        self.views.append(&mut other.views);
    }
}

/// The depth format a depth-compare binding of a colour texture of `f` is held in: the
/// reference's `SampledDepthCompareFormat` (imageInfo.h:199-246: 16_UNORM -> D16, 32_FLOAT ->
/// D32F), so the comparison has a depth format on every vendor (R32_SFLOAT has no
/// SAMPLED_IMAGE_DEPTH_COMPARISON on NVIDIA).
fn depth_compare_format(f: vk::Format) -> Option<vk::Format> {
    match f {
        vk::Format::R32_SFLOAT => Some(vk::Format::D32_SFLOAT),
        vk::Format::R16_UNORM => Some(vk::Format::D16_UNORM),
        _ => None,
    }
}

/// Bytes of a depth format's depth plane as its colour equivalent holds it (`view_for`'s
/// storage form: D32 -> R32_SFLOAT, D24 -> R32_UINT, D16 -> R16_UNORM).
fn depth_plane_bytes(f: vk::Format) -> Option<u32> {
    match f {
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => Some(2),
        vk::Format::X8_D24_UNORM_PACK32
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT
        | vk::Format::D32_SFLOAT_S8_UINT => Some(4),
        _ => None,
    }
}

fn aspect_of(f: vk::Format) -> u8 {
    match f {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => {
            aspect::DEPTH
        }
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => aspect::DEPTH,
        vk::Format::S8_UINT => aspect::STENCIL,
        _ => aspect::COLOR,
    }
}

/// All aspects of a format (targets: depth and stencil share one image).
pub fn format_aspects(f: vk::Format) -> u8 {
    match f {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => {
            aspect::DEPTH
        }
        vk::Format::S8_UINT => aspect::STENCIL,
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => aspect::DEPTH | aspect::STENCIL,
        _ => aspect::COLOR,
    }
}

fn atomic_view_format(kind: u32) -> Option<vk::Format> {
    match kind {
        41..46 => Some(vk::Format::R32_UINT),
        46..51 => Some(vk::Format::R64_UINT),
        _ => None,
    }
}

/// Bytes per texel of the formats textures use (`None`: block compressed / unknown).
pub fn texel_bytes(f: vk::Format) -> Option<u32> {
    use vk::Format as F;
    Some(match f {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT | F::S8_UINT => 1,
        F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_UINT
        | F::R16_UNORM
        | F::R16_SFLOAT
        | F::R16_UINT
        | F::R16_SINT
        | F::D16_UNORM => 2,
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_UINT
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2R10G10B10_UNORM_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::R16G16_UNORM
        | F::R16G16_SFLOAT
        | F::R16G16_UINT
        | F::R32_SFLOAT
        | F::R32_UINT
        | F::R32_SINT
        | F::D32_SFLOAT
        | F::X8_D24_UNORM_PACK32 => 4,
        F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SFLOAT
        | F::R16G16B16A16_UINT
        | F::R32G32_SFLOAT
        | F::R32G32_UINT
        | F::R64_UINT => 8,
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT => 16,
        _ => return None,
    })
}

impl Textures {
    /// Forgets the frame's images and views (samplers are kept).
    pub fn reset_frame(&mut self) {
        self.images.clear();
        self.views.clear();
        self.image_by_key.clear();
        self.layer_counts.clear();
        self.view_by_key.clear();
        self.notes.clear();
        self.target_storage.clear();
        self.image_log.clear();
        self.view_log.clear();
        self.frozen = 0;
        self.frozen_storage.clear();
        self.surfaces.clear();
        self.retired.clear();
        self.released.clear();
    }

    /// Notes the layer count an image is stored under (see `layer_counts`).
    fn remember_layers(&mut self, key: &ImageIdentity) {
        let v = self.layer_counts.entry(layerless(key)).or_default();
        if !v.contains(&key.5) {
            v.push(key.5);
            v.sort_unstable();
        }
    }

    fn view_for(
        &mut self,
        image: usize,
        v: &ViewDesc,
        storage: bool,
        mip: Option<u32>,
        atomic: Option<vk::Format>,
    ) -> usize {
        // An image already created on the device (an earlier unit of the frame) that a storage
        // binding needs differently (storage usage, the colour twin of a depth format): a fresh
        // image of the same contents takes over its identity.
        let mut image = image;
        if storage
            && image < self.frozen
            && !matches!(
                self.images[image].source,
                TexSource::Target(_) | TexSource::TargetCopy(_) | TexSource::Heap(_)
            )
            && (!self.frozen_storage.get(image).copied().unwrap_or(false)
                || self.images[image].aspect != aspect::COLOR)
        {
            let copy = self.images[image].clone();
            self.images.push(copy);
            let n = self.images.len() - 1;
            for v in self.image_by_key.values_mut() {
                if *v == image {
                    *v = n;
                }
            }
            image = n;
        }
        // Depth formats have no storage usage: a depth texture bound as a storage image is held
        // in the equivalent colour format (same texel bytes; uploads are byte copies).
        if storage
            && self.images[image].aspect != aspect::COLOR
            && !matches!(
                self.images[image].source,
                TexSource::Target(_) | TexSource::TargetCopy(_) | TexSource::Heap(_)
            )
        {
            let img = &mut self.images[image];
            img.format = match img.format {
                vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => vk::Format::R32_SFLOAT,
                vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D24_UNORM_S8_UINT => {
                    vk::Format::R32_UINT
                }
                vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => vk::Format::R16_UNORM,
                f => f,
            };
            img.aspect = aspect_of(img.format);
        }
        let img = &self.images[image];
        let mut fmt = vk::Format::from_raw(v.format);
        if fmt == vk::Format::UNDEFINED
            || texel_bytes(fmt) != texel_bytes(img.format)
            || img.aspect != aspect::COLOR
        {
            fmt = img.format;
        }
        if let Some(a) = atomic
            && storage
            && texel_bytes(a) == texel_bytes(img.format)
        {
            fmt = a;
        }
        let (mut base, mut count) = (v.base_level, v.level_count);
        if let Some(m) = mip {
            base += m.min(count.saturating_sub(1));
            count = 1;
        }
        // Deferred heap images may change aspect later (depth views): views follow the image.
        base = base.min(img.levels.saturating_sub(1));
        count = count.clamp(1, img.levels.saturating_sub(base).max(1));
        let base_layer = v.base_layer.min(img.layers.saturating_sub(1));
        let layer_count = v
            .layer_count
            .min(img.layers.saturating_sub(base_layer))
            .max(1);
        let mut vt = v.view_type.to_vk();
        if matches!(vt, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY) {
            vt = vk::ImageViewType::TYPE_2D_ARRAY;
        }
        let swz = if storage { [0u8; 4] } else { v.swizzle.0 };
        let key = (
            image,
            fmt.as_raw(),
            base,
            count,
            base_layer,
            layer_count,
            swz,
            storage,
            vt.as_raw(),
        );
        if let Some(&i) = self.view_by_key.get(&key) {
            return i;
        }
        let i = self.views.len();
        self.views.push(TexView {
            image,
            view_type: vt,
            format: fmt,
            swizzle: psvi_desc::swizzle::ViewSwizzle(swz).to_vk(),
            base_level: base,
            level_count: count,
            base_layer,
            layer_count,
            storage,
        });
        self.view_by_key.insert(key, i);
        self.view_log.push((key, i));
        i
    }

    /// The guest address and extent a T# binding shows (`None`: null or undecodable).
    pub fn binding_surface(req: &ImageReq) -> Option<(u64, u32, u32)> {
        let d = TextureDescriptor::decode(&req.tsharp, req.dword_count);
        if d.is_null() {
            return None;
        }
        let b = d.binding(TextureUsage::default()).ok()?;
        Some((b.image.address, b.image.width, b.image.height))
    }

    /// The most array layers an image of this table holds for a guest surface (1 if none).
    pub fn layers_of(&self, address: u64, width: u32, height: u32) -> u32 {
        self.images
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                !self.retired.contains(i)
                    && !t.volume
                    && t.address == address
                    && t.extent[0] == width
                    && t.extent[1] == height
            })
            .map(|(_, t)| t.layers)
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// Whether this table holds an image for a guest surface (any T# range).
    pub fn has_surface(&self, address: u64, width: u32, height: u32) -> bool {
        self.surfaces.contains(&(address, width, height))
            || self.heap_shared.contains_key(&(address, width, height))
    }

    /// Forgets the images whose guest bytes overlap `[lo, hi)` (their memory changed): the next
    /// binding reads them again (into a new image of a new index). Returns the images retired
    /// by this call and their views, each image once over the table's life (an image retired
    /// earlier is not hit again). Ops prepared before the call may still bind them: the owner
    /// destroys their device objects only after those ops' unit ([`Self::release`]).
    pub fn invalidate(&mut self, lo: u64, hi: u64) -> Retired {
        self.invalidate_ranges(&[(lo, hi)])
    }

    /// [`Self::invalidate`] for several ranges at once (the CPU writes of one collect): the
    /// images that one of the ranges hits, retired in one pass over the table. The same images
    /// as one [`Self::invalidate`] per range: an image is hit when `address < hi` and
    /// `lo < address + max(bytes, 1)` for some range. Ranges are sorted and merged first
    /// (merging two ranges that touch or overlap hits exactly the images either one hits), so
    /// an image costs one binary search instead of one test per range (a world frame reports
    /// about 300 ranges over a table of about 1,700 images).
    pub fn invalidate_ranges(&mut self, ranges: &[(u64, u64)]) -> Retired {
        // Inverted ranges (`hi < lo`) keep their literal test (no caller makes them).
        let inverted: Vec<(u64, u64)> = ranges.iter().copied().filter(|r| r.0 > r.1).collect();
        let merged = if inverted.is_empty() {
            merge_ranges(ranges)
        } else {
            merge_ranges(&ranges.iter().copied().filter(|r| r.0 <= r.1).collect::<Vec<_>>())
        };
        if merged.is_empty() && inverted.is_empty() {
            return Retired::default();
        }
        let top = if inverted.is_empty() { merged.last().map_or(0, |r| r.1) } else { u64::MAX };
        let hit: std::collections::HashSet<usize> = self
            .images
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                if t.address >= top {
                    return false;
                }
                let end = || t.address + t.bytes().max(1);
                // The first range ending above the image's start; earlier ones end at or below
                // it, later ones start at or above this one's start.
                let k = merged.partition_point(|r| r.1 <= t.address);
                (merged.get(k).is_some_and(|r| r.0 < end())
                    || inverted.iter().any(|&(lo, hi)| t.address < hi && lo < end()))
                    && !self.retired.contains(i)
            })
            .map(|(i, _)| i)
            .collect();
        self.retire_set(hit)
    }

    /// Retires the given images as [`Self::invalidate`] does (budget eviction of the persistent
    /// texture cache): no lookup returns them again; images retired already are skipped.
    pub fn retire_images(&mut self, images: &[usize]) -> Retired {
        let hit: std::collections::HashSet<usize> = images
            .iter()
            .copied()
            .filter(|i| *i < self.images.len() && !self.retired.contains(i))
            .collect();
        self.retire_set(hit)
    }

    fn retire_set(&mut self, hit: std::collections::HashSet<usize>) -> Retired {
        if hit.is_empty() {
            return Retired::default();
        }
        self.image_by_key.retain(|_, i| !hit.contains(i));
        self.view_by_key.retain(|k, _| !hit.contains(&k.0));
        self.retired.extend(hit.iter().copied());
        let mut images: Vec<usize> = hit.into_iter().collect();
        images.sort_unstable();
        let views = self
            .views
            .iter()
            .enumerate()
            .filter(|(_, v)| images.binary_search(&v.image).is_ok())
            .map(|(i, _)| i)
            .collect();
        Retired { images, views }
    }

    /// Forgets image `i` (one image, not a byte range): no lookup returns it again, its device
    /// objects stay (no [`Self::release`]: bindless elements written earlier may still show
    /// it). Returns false when it was retired already.
    pub fn retire_image(&mut self, i: usize) -> bool {
        if i >= self.images.len() || !self.retired.insert(i) {
            return false;
        }
        self.image_by_key.retain(|_, x| *x != i);
        self.view_by_key.retain(|k, _| k.0 != i);
        true
    }

    /// Whether [`Self::invalidate`] retired image `i`.
    pub fn is_retired(&self, i: usize) -> bool {
        self.retired.contains(&i)
    }

    /// Whether image `i` was handed to the device half for destruction ([`Self::release`]).
    pub fn is_released(&self, i: usize) -> bool {
        self.released.contains(&i)
    }

    /// Images handed to the device half for destruction.
    pub fn released_count(&self) -> usize {
        self.released.len()
    }

    /// A retired image's device objects are destroyed now (no unit still to run binds it): its
    /// host bytes go, and a later table sync does not create it. Returns false for an image
    /// not retired or released already (nothing to do).
    pub fn release(&mut self, i: usize) -> bool {
        if !self.retired.contains(&i) || !self.released.insert(i) {
            return false;
        }
        if let Some(t) = self.images.get_mut(i) {
            t.regions = Vec::new();
            t.deferred = None;
        }
        true
    }

    /// Materialises one image binding; returns the view index. `targets`: the renderer's
    /// render targets; `rendering`: the targets the op itself renders into.
    pub fn image(
        &mut self,
        req: &ImageReq,
        arena: &mut Arena,
        mem: &dyn GuestRead,
        targets: &[TargetRef],
        rendering: &[u32],
        seeds: &dyn Seeds,
    ) -> Result<usize, String> {
        let d = TextureDescriptor::decode(&req.tsharp, req.dword_count);
        let usage = TextureUsage {
            storage: req.storage,
            dynamic_mip: req.resource.mip_mode != 0 && req.resource.mip_count > 1,
            skip_degamma: req.resource.flags & image_flags::SKIP_DEGAMMA != 0,
        };
        if d.is_null() {
            return Ok(self.null_view(req));
        }
        let mut b = d
            .binding(usage)
            .map_err(|e| format!("T# {:08x?}: {e:?}", req.tsharp))?;
        let k = req.resource.binding_kind;
        let dim = match k {
            1..22 => Some((k - 1) % 7),
            22..29 => Some(k - 22),
            _ => None,
        };
        match dim {
            Some(1 | 3 | 5) if b.view.view_type == psvi_desc::texture::ViewType::D2 => {
                b.view.view_type = psvi_desc::texture::ViewType::D2Array;
            }
            Some(0 | 2 | 4) if b.view.view_type == psvi_desc::texture::ViewType::D2Array => {
                b.view.view_type = psvi_desc::texture::ViewType::D2;
                b.view.layer_count = 1;
            }
            _ => {}
        }
        let dyn_mip = usage.dynamic_mip.then_some(req.mip);
        let compare = !req.storage && req.resource.flags & image_flags::DEPTH_COMPARE != 0;
        self.materialise(
            &b,
            usage,
            req.storage,
            dyn_mip,
            atomic_view_format(req.resource.binding_kind),
            arena,
            mem,
            targets,
            rendering,
            seeds,
            false,
            compare,
        )
    }

    /// An image-heap element: the T# seen through its root's dimension (`TextureViewInfo`,
    /// descriptors.cpp:378-433: 3D -> 3D view; 1D/2D/MSAA -> 2D view of layer BASE_ARRAY;
    /// arrays -> 2D-array view from BASE_ARRAY), sampled view format, no skip-degamma.
    /// Depth-compare elements need a depth image: a render target (or a seed depth image);
    /// CPU-written textures are held in the depth format of the same texel size. New contents are
    /// deferred. `budget_left`: bytes that may still be made resident (`Err` when the element
    /// needs more). The offline harness's rule, unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn heap_element(
        &mut self,
        key: &super::heap::HeapKey,
        arena: &mut Arena,
        mem: &dyn GuestRead,
        targets: &[TargetRef],
        seeds: &dyn Seeds,
        budget_left: u64,
        (min_drop, max_drop): (u32, u32),
    ) -> Result<HeapView, String> {
        let td = TextureDescriptor::decode(&key.dwords, if key.r128 { 4 } else { 8 });
        if td.is_null() {
            return Err("null descriptor".into());
        }
        let mut b = td
            .binding(TextureUsage::default())
            .map_err(|e| format!("{e:?}"))?;
        let layers = b.image.layers;
        let base = u32::from(td.base_array);
        match key.dimension {
            4 => {
                b.view.view_type = psvi_desc::texture::ViewType::D3;
                b.view.base_layer = 0;
                b.view.layer_count = 1;
            }
            2 | 5 | 7 => {
                b.view.view_type = psvi_desc::texture::ViewType::D2Array;
                b.view.base_layer = base;
                b.view.layer_count = layers.saturating_sub(base).max(1);
            }
            _ => {
                b.view.view_type = psvi_desc::texture::ViewType::D2;
                b.view.base_layer = base;
                b.view.layer_count = 1;
            }
        }
        let n0 = self.images.len();
        let logs = (self.image_log.len(), self.view_log.len());
        let v = self.materialise(
            &b,
            TextureUsage::default(),
            false,
            None,
            None,
            arena,
            mem,
            targets,
            &[],
            seeds,
            true,
            false,
        )?;
        let ii = self.views[v].image;
        let depth = self.images[ii].aspect != aspect::COLOR;
        if key.depth_view && !depth {
            let dfmt = match self.images[ii].format {
                vk::Format::R32_SFLOAT => Some(vk::Format::D32_SFLOAT),
                vk::Format::R16_UNORM => Some(vk::Format::D16_UNORM),
                _ => None,
            };
            match dfmt {
                Some(f) if ii >= n0 && self.images[ii].deferred.is_some() => {
                    self.images[ii].format = f;
                    self.images[ii].aspect = aspect::DEPTH;
                    for tv in self.views.iter_mut().filter(|w| w.image == ii) {
                        tv.format = f;
                        tv.swizzle = vk::ComponentMapping::default();
                    }
                }
                Some(f) if self.images[ii].deferred.is_some() => {
                    let mut img = self.images[ii].clone();
                    img.format = f;
                    img.aspect = aspect::DEPTH;
                    self.images.push(img);
                    let mut tv = self.views[v];
                    tv.image = self.images.len() - 1;
                    tv.format = f;
                    tv.swizzle = vk::ComponentMapping::default();
                    self.views.push(tv);
                    let nv = self.views.len() - 1;
                    let new_bytes = self.images[self.images.len() - 1].bytes();
                    if new_bytes > budget_left {
                        self.views.pop();
                        self.images.pop();
                        return Err("over the heap residency budget".into());
                    }
                    return Ok(HeapView {
                        view: nv,
                        new_bytes,
                    });
                }
                _ => {
                    let f0 = self.images[ii].format;
                    self.drop_new_images(n0, logs);
                    return Err(format!(
                        "depth-compare element of a colour image ({f0:?}, not a deferred texture)"
                    ));
                }
            }
        }
        let new_bytes: u64 = self.images[n0..].iter().map(TexImage::bytes).sum();
        if new_bytes > budget_left || (min_drop > 0 && self.images.len() == n0 + 1 && ii == n0) {
            // Lower detail instead of null: a texture read from guest memory, new for this
            // element, loses its top mip levels (at least `min_drop`, its share) until it fits
            // (the element's views shift down).
            if self.images.len() == n0 + 1
                && ii == n0
                && let Some(d) = self.drop_top_mips(ii, budget_left, min_drop.min(max_drop), max_drop)
            {
                self.mip_dropped += 1;
                self.mip_dropped_levels += u64::from(d);
                return Ok(HeapView { view: v, new_bytes: self.images[ii].bytes() });
            }
            if new_bytes > budget_left {
                self.drop_new_images(n0, logs);
                return Err("over the heap residency budget".into());
            }
        }
        Ok(HeapView { view: v, new_bytes })
    }

    /// Drops the fewest top mip levels (at least `min_drop`, at most `max_drop`, keeping one)
    /// of image `ii`, a deferred guest texture, that bring its bytes under `budget`: the image
    /// becomes the guest surface's levels `d..`, its upload regions skip the dropped levels
    /// (their linear offsets stay: the device half detiles the whole surface) and its views'
    /// levels shift down by `d`. Shaders see a texture `2^d` times smaller (normalized sampling
    /// unchanged; texel fetches and size queries see the smaller image). `None`: not such a
    /// texture, or still too big.
    pub fn drop_top_mips(&mut self, ii: usize, budget: u64, min_drop: u32, max_drop: u32) -> Option<u32> {
        let t = &self.images[ii];
        let Some(Deferred::Guest { floor, .. }) = &t.deferred else {
            return None;
        };
        if !matches!(t.source, TexSource::Guest) || t.levels < 2 {
            return None;
        }
        let floor = *floor;
        let d = (min_drop.max(1)..=max_drop.min(t.levels - 1)).find(|&d| {
            let mut c = t.clone();
            apply_mip_drop(&mut c, d, floor);
            c.bytes() <= budget
        })?;
        apply_mip_drop(&mut self.images[ii], d, floor);
        let levels = self.images[ii].levels;
        for v in self.views.iter_mut().filter(|v| v.image == ii) {
            let top = v.base_level + v.level_count;
            v.base_level = v.base_level.saturating_sub(d).min(levels - 1);
            v.level_count = top.saturating_sub(d).saturating_sub(v.base_level).clamp(1, levels - v.base_level);
        }
        Some(d)
    }

    /// Device bytes a heap element's texture would take at full detail, from its descriptor
    /// alone (no memory read; `None`: not a plain guest surface). For planning only.
    pub fn heap_element_bytes(key: &super::heap::HeapKey) -> Option<u64> {
        let td = TextureDescriptor::decode(&key.dwords, if key.r128 { 4 } else { 8 });
        if td.is_null() {
            return None;
        }
        let b = td.binding(TextureUsage::default()).ok()?;
        let desc = psvi_cache::textures::surface_of(&b.image).ok()?;
        Some(psvi_detile::surface_layout(&desc).ok()?.linear().size)
    }

    /// The table's size now, for [`Self::rollback_to`].
    pub fn mark(&self) -> TexMark {
        TexMark {
            images: self.images.len(),
            logs: (self.image_log.len(), self.view_log.len()),
        }
    }

    /// Removes the images (and their views) created since `m` (an op refused after it was
    /// staged: their texels were in the arena bytes the op gave back).
    pub fn rollback_to(&mut self, m: TexMark) {
        self.drop_new_images(m.images, m.logs);
    }

    /// Removes images (and their views) created since `n0` (a refused element); `logs`: the
    /// identity-map log lengths at `n0` (only entries inserted since then are undone).
    fn drop_new_images(&mut self, n0: usize, logs: (usize, usize)) {
        if self.images.len() <= n0 {
            return;
        }
        self.images.truncate(n0);
        self.retired.retain(|&i| i < n0);
        self.released.retain(|&i| i < n0);
        let first_bad = self
            .views
            .iter()
            .position(|v| v.image >= n0)
            .unwrap_or(self.views.len());
        self.views.truncate(first_bad);
        for (k, i) in self.image_log.drain(logs.0.min(self.image_log.len())..).collect::<Vec<_>>() {
            if i >= n0 && self.image_by_key.get(&k) == Some(&i) {
                self.image_by_key.remove(&k);
            } else if i < n0 {
                self.image_log.push((k, i));
            }
        }
        for (k, i) in self.view_log.drain(logs.1.min(self.view_log.len())..).collect::<Vec<_>>() {
            if i >= first_bad && self.view_by_key.get(&k) == Some(&i) {
                self.view_by_key.remove(&k);
            } else if i < first_bad {
                self.view_log.push((k, i));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn materialise(
        &mut self,
        b: &psvi_desc::texture::TextureBinding,
        usage: TextureUsage,
        storage: bool,
        dyn_mip: Option<u32>,
        atomic: Option<vk::Format>,
        arena: &mut Arena,
        mem: &dyn GuestRead,
        targets: &[TargetRef],
        rendering: &[u32],
        seeds: &dyn Seeds,
        defer: bool,
        compare: bool,
    ) -> Result<usize, String> {
        let k = b.image;
        // `compare`: a depth-compare binding; a texture of its own is a separate image in the
        // depth format (the reference's texture key carries the sampled pixel format, which
        // SampledDepthCompareFormat makes a depth format: descriptors.cpp:527).
        let floor = (b.view.base_level + b.view.min_lod / 256).min(k.levels.saturating_sub(1));
        let ikey = (
            k.address,
            if compare { 2 } else { 0 },
            k.width,
            k.height,
            k.levels,
            k.layers,
            k.format,
            k.tile_mode,
            floor,
        );
        let want = texel_bytes(vk::Format::from_raw(b.view.format));
        // The lowest mip only matters for a guest image whose levels below it were not read
        // (`read_resident`): an image of a LOWER floor holds every level this binding samples.
        // Seeds and heap images hold all levels and are stored under floor 0 (`stored_floor`),
        // so one surface is one image as in the reference (whose image identity has no
        // MIN_LOD: imageInfo.h `min_lod` is a view field, imageView.cpp:315).
        // An image holding more layers than the T# serves it too (cascade and cube slices
        // selected through BASE/LAST_ARRAY are views of one surface): six T#s of one 6-layer
        // shadow array were six seed images of 6 layers each (gold-1b frame 0: 156 extra seeds).
        let probe = |key: ImageIdentity, floor: u32| {
            let mut layer_options = vec![key.5];
            if let Some(more) = self.layer_counts.get(&layerless(&key)) {
                layer_options.extend(more.iter().copied().filter(|&l| l > key.5));
            }
            layer_options.iter().find_map(|&l| {
                (0..=floor).find_map(|f| {
                    let mut kf = key;
                    kf.5 = l;
                    kf.8 = f;
                    self.image_by_key
                        .get(&kf)
                        .copied()
                        .filter(|&i| self.images[i].layers >= k.layers)
                })
            })
        };
        // A seed or heap-shared image holds bytes of its own format, not the T#'s: it is
        // stored under a neutral guest format and tile mode (`stored_key`), so UNORM/SRGB or
        // R32_UINT/E5B9G9R9 T#s of one surface bind one image as in the reference (SameBacking
        // reuses an image of a compatible format, textureCache.cpp:199). The seed rule's texel
        // size check (step 1 below) still applies.
        let hit = probe(ikey, floor).or_else(|| {
            let mut neutral = ikey;
            neutral.6 = OWN_FORMAT;
            neutral.7 = TileMode::LINEAR;
            probe(neutral, 0).filter(|&i| {
                let img = &self.images[i];
                let have = if img.aspect == aspect::COLOR {
                    texel_bytes(img.format)
                } else if storage {
                    depth_plane_bytes(img.format)
                } else {
                    want
                };
                matches!(img.source, TexSource::Seed | TexSource::Heap(_))
                    && (want.is_none() || have == want)
            })
        });
        if let Some(i) = hit
            && !(storage
                && matches!(self.images[i].source, TexSource::Target(_))
                && self.images[i].aspect != aspect::COLOR)
            // A depth texture of its own bound as storage through a T# of another texel size is
            // recreated in the T#'s format (see the seed rule below); the new image replaces it.
            && !(storage
                && matches!(self.images[i].source, TexSource::Seed | TexSource::Guest)
                && self.images[i].aspect != aspect::COLOR
                && want.is_some()
                && depth_plane_bytes(self.images[i].format) != want)
        {
            return Ok(self.view_for(i, &b.view, storage, dyn_mip, atomic));
        }
        // Frame table: a surface held by a shared heap texture binds that image (its levels and
        // layers cover the T#'s), whatever the binding.
        if !defer
            && !compare
            && let Some((slot, shape)) = self.heap_shared.get(&(k.address, k.width, k.height))
            && shape.levels >= k.levels
            && shape.layers >= k.layers
        {
            let img = TexImage {
                regions: Vec::new(),
                source: TexSource::Heap(*slot),
                deferred: None,
                ..shape.clone()
            };
            let i = self.images.len();
            self.images.push(img);
            let ikey = stored_key(ikey, &self.images[i]);
            self.remember_layers(&ikey);
            self.image_by_key.insert(ikey, i);
            self.surfaces.insert((ikey.0, ikey.2, ikey.3));
            self.image_log.push((ikey, i));
            return Ok(self.view_for(i, &b.view, storage, dyn_mip, atomic));
        }
        // Heap textures: one image per guest surface whatever layer/level range a T# shows
        // (cascades select slices through LAST_ARRAY): an earlier deferred image of the same
        // surface grows to the larger range.
        if defer
            && let Some(i) = self.images.iter().enumerate().position(|(i, t)| {
                !self.retired.contains(&i)
                    && t.address == k.address
                    && t.extent[0] == k.width
                    && t.extent[1] == k.height
                    && t.aspect == aspect::COLOR
                    && matches!(t.deferred, Some(Deferred::Guest { .. }))
            })
        {
            if i < self.frozen
                && let Some(Deferred::Guest { key, .. }) = &self.images[i].deferred
                && (k.layers > key.layers || k.levels > key.levels)
            {
                self.grow_blocked += 1;
                if std::env::var_os("PSVI_RENDER_GROW_LOG").is_some() {
                    eprintln!(
                        "[grow-blocked] heap image {i} {:#x} {}x{} levels {} layers {} -> T# levels {} layers {}",
                        k.address, k.width, k.height, key.levels, key.layers, k.levels, k.layers
                    );
                }
            }
            if let Some(Deferred::Guest { key, floor }) = self.images[i].deferred.clone()
                && key.format == k.format
                && key.tile_mode == k.tile_mode
                && key.dim == k.dim
                && (k.layers > key.layers || k.levels > key.levels)
                // Only while the image is not on the device yet: a device image keeps its
                // levels/layers (a view of the grown range on it is outside the image: the live
                // entry, whose images outlive frames, stopped on such a view). A frozen image
                // that is too small is left alone; a new image is made below.
                && i >= self.frozen
            {
                let mut grown = key;
                grown.layers = key.layers.max(k.layers);
                grown.levels = key.levels.max(k.levels);
                if let Ok(t) = self.guest_texture(&grown, floor, arena, mem, true) {
                    let keep_fmt = self.images[i].format;
                    let keep_aspect = self.images[i].aspect;
                    self.images[i] = TexImage {
                        format: keep_fmt,
                        aspect: keep_aspect,
                        ..t
                    };
                }
            }
            if let Some(Deferred::Guest { key, .. }) = &self.images[i].deferred
                && key.format == k.format
                && key.layers >= k.layers
                && key.levels >= k.levels
            {
                let ikey = stored_key(ikey, &self.images[i]);
                self.remember_layers(&ikey);
            self.image_by_key.insert(ikey, i);
        self.surfaces.insert((ikey.0, ikey.2, ikey.3));
        self.image_log.push((ikey, i));
                return Ok(self.view_for(i, &b.view, storage, dyn_mip, atomic));
            }
        }
        // 0. A render target at the address.
        if let Some((ti, t)) = targets
            .iter()
            .enumerate()
            .find(|(_, t)| t.address == k.address && t.width == k.width && t.height == k.height)
            && target_holds(b, usage.dynamic_mip)
            && !(storage && t.aspect != aspect::COLOR)
        {
            let same_op = rendering.contains(&(ti as u32));
            if storage && same_op {
                return Err(format!(
                    "texture {:#x}: storage image that is also a render target of the same op",
                    k.address
                ));
            }
            let source = if same_op {
                TexSource::TargetCopy(ti as u32)
            } else {
                TexSource::Target(ti as u32)
            };
            if storage && !self.target_storage.contains(&(ti as u32)) {
                self.target_storage.push(ti as u32);
            }
            let ikey2 = (
                k.address,
                i32::from(same_op),
                k.width,
                k.height,
                1,
                t.layers.max(1),
                BufferFormat::INVALID,
                TileMode::LINEAR,
                0,
            );
            if let Some(&i) = self.image_by_key.get(&ikey2) {
                return Ok(self.view_for(i, &b.view, storage, dyn_mip, atomic));
            }
            if k.levels > 1 {
                self.notes.push(format!(
                    "texture {:#x}: render target holds level 0 only ({} levels in the T#)",
                    k.address, k.levels
                ));
            }
            let i = self.images.len();
            self.images.push(TexImage {
                address: k.address,
                format: t.format,
                aspect: t.aspect,
                volume: false,
                extent: [k.width, k.height, 1],
                levels: 1,
                layers: t.layers.max(1),
                cube: false,
                regions: Vec::new(),
                source,
                deferred: None,
            });
            self.image_by_key.insert(ikey2, i);
        self.surfaces.insert((ikey2.0, ikey2.2, ikey2.3));
        self.image_log.push((ikey2, i));
            return Ok(self.view_for(i, &b.view, storage, dyn_mip, atomic));
        }
        // 1. A seed image (GPU-written texture not rendered by this run). A colour seed whose
        // texel size differs from the T#'s is another surface over the same memory, not this
        // texture: the reference reuses a cached image only with the same bytes per element
        // (textureCache.cpp:172-206 SameBacking); the texture is read from guest memory then.
        // A depth seed bound as storage is held in a colour format of its depth plane's bytes
        // (`view_for`); the reference recreates a depth image bound as storage in the T#'s
        // format (textureCache.cpp:915 `Storage: recreate |= IsDepth()`, :939 `info =
        // requested`), so a T# of another texel size (a 16_UNORM T# over a Z16 surface held as
        // D24S8) is not that seed either.
        let seed = seeds.texture(k.address, k.width, k.height).filter(|s| {
            let have = if aspect_of(s.format) == aspect::COLOR {
                texel_bytes(s.format)
            } else if storage {
                depth_plane_bytes(s.format)
            } else {
                want
            };
            let ok = want.is_none() || have == want;
            if std::env::var_os("PSVI_RENDER_DESC_LOG").is_some() {
                eprintln!(
                    "[seed] texture {:#x} {}x{}: seed {:?} for T# view {:?} (format key {:?}): {}",
                    k.address,
                    k.width,
                    k.height,
                    s.format,
                    vk::Format::from_raw(b.view.format),
                    k.format,
                    if ok { "taken" } else { "refused (texel size)" }
                );
            }
            if !ok {
                self.notes.push(format!(
                    "texture {:#x} {}x{}: seed {:?} has another texel size than the T# view {:?}: read from guest memory",
                    k.address,
                    k.width,
                    k.height,
                    s.format,
                    vk::Format::from_raw(b.view.format)
                ));
            }
            ok
        });
        let ti = if let Some(s) = seed {
            let keep = defer || self.stage_seeds;
            let mut regions = Vec::new();
            let mut blobs = Vec::new();
            for (l, (base_layer, layers, extent, bytes)) in s.levels.into_iter().enumerate() {
                let r = Region {
                    arena_offset: if keep { 0 } else { arena.put(&bytes).0 },
                    mip: l as u32,
                    layer: base_layer,
                    layers: layers.max(1),
                    extent,
                };
                regions.push(r);
                if keep {
                    blobs.push((r, bytes));
                }
            }
            TexImage {
                address: k.address,
                format: s.format,
                aspect: aspect_of(s.format),
                volume: s.volume,
                extent: s.extent,
                levels: regions.len().max(1) as u32,
                layers: s.layers.max(1),
                cube: s.layers >= 6 && s.layers % 6 == 0 && s.extent[0] == s.extent[1],
                regions,
                source: TexSource::Seed,
                deferred: keep.then_some(Deferred::Bytes(blobs)),
            }
        } else {
            // 2. CPU-written: detile guest memory.
            self.guest_texture(
                &k,
                b.view.base_level + b.view.min_lod / 256,
                arena,
                mem,
                defer,
            )?
        };
        let mut ti = ti;
        if compare && ti.aspect == aspect::COLOR {
            match depth_compare_format(ti.format) {
                Some(f) => {
                    ti.format = f;
                    ti.aspect = aspect::DEPTH;
                }
                None => self.notes.push(format!(
                    "texture {:#x}: depth-compare binding of a {:?} texture (no depth format of that size)",
                    k.address, ti.format
                )),
            }
        }
        let i = self.images.len();
        self.images.push(ti);
        let ikey = stored_key(ikey, &self.images[i]);
        self.remember_layers(&ikey);
            self.image_by_key.insert(ikey, i);
        self.surfaces.insert((ikey.0, ikey.2, ikey.3));
        self.image_log.push((ikey, i));
        Ok(self.view_for(i, &b.view, storage, dyn_mip, atomic))
    }

    /// A null T#: a 1x1 zero image of the binding's class and dimension.
    fn null_view(&mut self, req: &ImageReq) -> usize {
        let k = req.resource.binding_kind;
        let compare = (22..29).contains(&k);
        let format = if compare {
            vk::Format::D32_SFLOAT
        } else if let Some(f) = atomic_view_format(k) {
            // An atomic binding's view is R32_UINT / R64_UINT whatever the T# says (reference
            // descriptors.cpp:373-381 StorageViewFormat), a null one too.
            f
        } else {
            let class = if k < 22 {
                k.saturating_sub(1) / 7
            } else if k >= 35 {
                1
            } else {
                0
            };
            match class {
                1 => vk::Format::R8G8B8A8_UINT,
                2 => vk::Format::R8G8B8A8_SINT,
                _ => vk::Format::R8G8B8A8_UNORM,
            }
        };
        let dim = if compare {
            k - 22
        } else if k < 22 {
            k.saturating_sub(1) % 7
        } else {
            let d = if k >= 46 {
                k - 46
            } else if k >= 41 {
                k - 41
            } else {
                (k - 29) % 6
            };
            match d {
                4 => 6,
                5 => 4,
                d => d,
            }
        };
        let (view_type, layers, volume) = match dim {
            1 | 3 | 5 => (vk::ImageViewType::TYPE_2D_ARRAY, 1, false),
            6 => (vk::ImageViewType::TYPE_3D, 1, true),
            _ => (vk::ImageViewType::TYPE_2D, 1, false),
        };
        // Storage nulls get an image of their own (created with storage usage; a sampled null
        // image may exist on the device already).
        let key = (
            0u64,
            format.as_raw(),
            1,
            1,
            dim,
            u32::from(req.storage),
            BufferFormat::INVALID,
            TileMode::LINEAR,
            0,
        );
        let image = match self.image_by_key.get(&key) {
            Some(&i) => i,
            None => {
                let i = self.images.len();
                self.images.push(TexImage {
                    address: 0,
                    format,
                    aspect: aspect_of(format),
                    volume,
                    extent: [1, 1, 1],
                    levels: 1,
                    layers,
                    cube: false,
                    regions: Vec::new(),
                    source: TexSource::Null,
                    deferred: None,
                });
                self.image_by_key.insert(key, i);
        self.surfaces.insert((key.0, key.2, key.3));
        self.image_log.push((key, i));
                i
            }
        };
        let i = self.views.len();
        self.views.push(TexView {
            image,
            view_type,
            format,
            swizzle: vk::ComponentMapping::default(),
            base_level: 0,
            level_count: 1,
            base_layer: 0,
            layer_count: 1,
            storage: req.storage,
        });
        i
    }

    fn guest_texture(
        &mut self,
        k: &psvi_desc::texture::ImageKey,
        base_level: u32,
        arena: &mut Arena,
        mem: &dyn GuestRead,
        defer: bool,
    ) -> Result<TexImage, String> {
        let host = texture_host_format(k.format);
        if host.conversion == Conversion::Unsupported
            || matches!(host.conversion, Conversion::ShaderDecode { .. })
        {
            return Err(format!(
                "texture {:#x}: format {} not uploadable ({:?})",
                k.address,
                k.format.name(),
                host.conversion
            ));
        }
        let desc = psvi_cache::textures::surface_of(k)
            .map_err(|e| format!("texture {:#x}: {e}", k.address))?;
        let layout = psvi_detile::surface_layout(&desc)
            .map_err(|e| format!("texture {:#x} layout: {e}", k.address))?;
        if !layout.addressable() {
            return Err(format!(
                "texture {:#x}: MSAA texture not detiled",
                k.address
            ));
        }
        if layout.total_size > 256 << 20 {
            return Err(format!(
                "texture {:#x}: {} bytes over the cap",
                k.address, layout.total_size
            ));
        }
        if let Conversion::ColorTransform(_) = host.conversion {
            return Err(format!(
                "texture {:#x}: colour transform {:?} not wired",
                k.address, host.conversion
            ));
        }
        let floor = base_level.min(k.levels.saturating_sub(1));
        if defer {
            let regions = psvi_cache::textures::copy_regions(&layout, vk::ImageAspectFlags::COLOR)
                .iter()
                .map(|r| Region {
                    arena_offset: r.buffer_offset,
                    mip: r.image_subresource.mip_level,
                    layer: 0,
                    layers: r.image_subresource.layer_count,
                    extent: [
                        r.image_extent.width,
                        r.image_extent.height,
                        r.image_extent.depth,
                    ],
                })
                .collect();
            return Ok(TexImage {
                address: k.address,
                format: host.format,
                aspect: aspect::COLOR,
                volume: desc.volume,
                extent: [k.width, k.height, k.depth.max(1)],
                levels: k.levels,
                layers: k.layers,
                cube: !desc.volume && k.layers >= 6 && k.layers % 6 == 0 && k.width == k.height,
                regions,
                source: TexSource::Guest,
                deferred: Some(Deferred::Guest { key: *k, floor }),
            });
        }
        let (guest, missing) =
            psvi_cache::textures::read_resident(&layout, k.address, floor, |a, out| {
                mem.read(a, out)
            })
            .map_err(|e| format!("texture {:#x}+{:#x}: {e}", k.address, layout.total_size))?;
        if missing > 0 {
            self.notes.push(format!(
                "texture {:#x}: {missing} pages of levels below the sampled floor {floor} not in memory (zero)",
                k.address
            ));
        }
        let lin = layout.linear();
        let mut linear = Vec::new();
        // Frame-table guest textures staged per unit (`stage_guest`): detiled into `linear`,
        // handed over as one blob per region below.
        let staged = !self.linear && self.stage_seeds && self.stage_guest;
        let in_vec = self.linear || staged;
        let base = if in_vec && layout.linear_identity() {
            // The guest bytes are the packed linear layout already: kept as they are (no
            // second buffer, no detile).
            self.identity_bytes += lin.size;
            linear = guest;
            linear.truncate(lin.size as usize);
            0
        } else {
            let (base, dst) = if in_vec {
                linear.resize(lin.size as usize, 0u8);
                (0, &mut linear[..])
            } else {
                arena.put_zeroed(lin.size as usize)
            };
            if layout.block.is_some() {
                self.detiled_bytes += lin.size;
            } else {
                self.linear_bytes += lin.size;
            }
            psvi_detile::CpuDetiler::default()
                .detile(&layout, &guest, dst)
                .map_err(|e| format!("texture {:#x} detile: {e}", k.address))?;
            base
        };
        let regions = psvi_cache::textures::copy_regions(&layout, vk::ImageAspectFlags::COLOR)
            .iter()
            .map(|r| Region {
                arena_offset: base + r.buffer_offset,
                mip: r.image_subresource.mip_level,
                layer: 0,
                layers: r.image_subresource.layer_count,
                extent: [
                    r.image_extent.width,
                    r.image_extent.height,
                    r.image_extent.depth,
                ],
            })
            .collect::<Vec<Region>>();
        let deferred = if staged {
            Some(Deferred::Bytes(region_blobs(&regions, &linear)))
        } else {
            self.linear.then_some(Deferred::Linear(linear))
        };
        Ok(TexImage {
            address: k.address,
            format: host.format,
            aspect: aspect::COLOR,
            volume: desc.volume,
            extent: [k.width, k.height, k.depth.max(1)],
            levels: k.levels,
            layers: k.layers,
            cube: !desc.volume && k.layers >= 6 && k.layers % 6 == 0 && k.width == k.height,
            regions,
            source: TexSource::Guest,
            deferred,
        })
    }

    /// Materialises one sampler; returns its index.
    pub fn sampler(&mut self, req: &SamplerReq, max_lod_bias: f32) -> usize {
        let key = (req.ssharp, req.flags);
        if let Some(&i) = self.sampler_by_words.get(&key) {
            return i;
        }
        let d = SamplerDescriptor::decode(&req.ssharp);
        let usage = SamplerUsage {
            depth_compare: req.flags & sampler_flags::DEPTH_COMPARE != 0,
            force_point: req.flags & sampler_flags::FORCE_POINT_FILTERING != 0,
            integer_border: req.flags & sampler_flags::INTEGER_BORDER != 0,
        };
        let p = d.params(usage, max_lod_bias);
        let i = self.samplers.len();
        self.samplers.push(p.to_vk());
        self.sampler_reduction.push(p.reduction);
        self.sampler_by_words.insert(key, i);
        i
    }
}

/// Whether a render target (level 0 only) holds what binding `b` samples: a one-level T#, or
/// a view of level 0 alone with no dynamic mip (the target rule of [`Textures::heap_element`]
/// and the direct bindings).
pub(crate) fn target_holds(b: &psvi_desc::texture::TextureBinding, dynamic_mip: bool) -> bool {
    b.image.levels == 1 || (b.view.level_count == 1 && b.view.base_level == 0 && !dynamic_mip)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Guest memory of zeros.
    pub(crate) struct Zeros;
    impl GuestRead for Zeros {
        fn read(&self, _addr: u64, out: &mut [u8]) -> bool {
            out.fill(0);
            true
        }
    }

    /// A linear R8G8B8A8 2D T# of one level (psvi-cache's test layout).
    pub(crate) fn req(address: u64, w: u32, h: u32) -> ImageReq {
        let b = address >> 8;
        let (w1, h1) = (w - 1, h - 1);
        ImageReq {
            desc: 0,
            tsharp: [
                b as u32,
                ((b >> 32) as u32 & 0xFF) | (56 << 20) | ((w1 & 3) << 30),
                (w1 >> 2) | (h1 << 14),
                0xFAC | (9 << 28),
                0,
                0,
                0,
                0,
            ],
            dword_count: 8,
            storage: false,
            mip: 0,
            resource: Default::default(),
        }
    }

    fn cache() -> (Textures, Arena) {
        let t = Textures {
            linear: true,
            ..Textures::default()
        };
        (t, Arena::new(256))
    }

    fn bind(t: &mut Textures, a: &mut Arena, r: &ImageReq) -> usize {
        t.image(r, a, &Zeros, &[], &[], &NoSeeds).expect("texture")
    }

    /// Invalidation returns the images over the range and their views, once; lookups never
    /// return a retired image; a new binding makes a new image of a new index.
    #[test]
    fn invalidate_retires_once_and_rebinds_new_index() {
        let (mut t, mut a) = cache();
        let (ra, rb) = (req(0x10_0000, 40, 10), req(0x20_0000, 40, 10));
        let va = bind(&mut t, &mut a, &ra);
        let vb = bind(&mut t, &mut a, &rb);
        assert_eq!(bind(&mut t, &mut a, &ra), va, "hit");
        let ia = t.views[va].image;
        // Outside both images: nothing.
        assert!(t.invalidate(0x30_0000, 0x30_1000).is_empty());
        let r = t.invalidate(0x10_0010, 0x10_0020);
        assert_eq!(r.images, vec![ia]);
        assert_eq!(r.views, vec![va]);
        assert!(t.is_retired(ia) && !t.is_released(ia));
        // Retired once: the same range again hits nothing.
        assert!(t.invalidate(0x10_0000, 0x10_1000).is_empty());
        // Re-created at a new index; the other image is untouched.
        let va2 = bind(&mut t, &mut a, &ra);
        let ia2 = t.views[va2].image;
        assert_ne!(ia2, ia);
        assert_ne!(va2, va);
        assert!(!t.is_retired(ia2));
        assert_eq!(bind(&mut t, &mut a, &ra), va2);
        assert_eq!(bind(&mut t, &mut a, &rb), vb);
        // Invalidated and re-created again (same frame): only the second image retires now.
        let r2 = t.invalidate(0x10_0000, 0x10_0004);
        assert_eq!(r2.images, vec![ia2]);
        assert_eq!(r2.views, vec![va2]);
        assert_eq!(t.images.len(), 3, "tombstones keep their slots");
    }

    /// A table of `n` images at pseudo-random addresses (some overlapping), and the same table
    /// built again (both bind the same requests in the same order).
    fn many(n: usize, seed: u64) -> ((Textures, Arena), Vec<ImageReq>) {
        let mut s = seed;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let reqs: Vec<ImageReq> = (0..n)
            .map(|_| {
                let a = 0x10_0000 + (next() % 0x4000) * 0x400;
                req(a, 8 + (next() % 64) as u32 * 4, 4 + (next() % 32) as u32)
            })
            .collect();
        let (mut t, mut a) = cache();
        for r in &reqs {
            bind(&mut t, &mut a, r);
        }
        ((t, a), reqs)
    }

    /// One `invalidate_ranges` over a collect's ranges retires exactly the images (and views)
    /// that one `invalidate` per range retires, in tables with images retired earlier, ranges
    /// that touch, overlap, are empty or lie outside every image.
    #[test]
    fn invalidate_ranges_matches_one_call_per_range() {
        for seed in 1..40u64 {
            let ((mut t1, _), _) = many(200, seed);
            let ((mut t2, _), _) = many(200, seed);
            assert_eq!(t1.images.len(), t2.images.len());
            let mut s = seed * 7919;
            let mut next = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            };
            for round in 0..6 {
                let ranges: Vec<(u64, u64)> = (0..(1 + next() % 40))
                    .map(|_| {
                        let lo = 0x10_0000 + next() % 0x110_0000;
                        match next() % 9 {
                            0 => (lo, lo),
                            1 | 2 => (lo, lo + 4096),
                            3 | 4 => (lo, lo + next() % 0x2_0000),
                            5 => (lo, lo - next() % 0x400),
                            _ => (lo, lo + next() % 0x400),
                        }
                    })
                    .collect();
                let mut one = Retired::default();
                for &(lo, hi) in &ranges {
                    let mut r = t1.invalidate(lo, hi);
                    one.append(&mut r);
                }
                let all = t2.invalidate_ranges(&ranges);
                let (mut i1, mut v1) = (one.images.clone(), one.views.clone());
                i1.sort_unstable();
                v1.sort_unstable();
                assert_eq!((i1, v1), (all.images, all.views), "seed {seed} round {round}");
            }
        }
    }

    /// Cost of a world collect (about 1,700 cache images, 320 ranges): one pass per range (the
    /// old way) against one pass for all. `cargo test -p psvi-backend --release -- --ignored
    /// --nocapture invalidate_ranges_cost`.
    #[test]
    #[ignore = "timing"]
    fn invalidate_ranges_cost() {
        let ((mut t1, _), _) = many(1700, 3);
        let ((mut t2, _), _) = many(1700, 3);
        // Most of the cache's images are retired tombstones in a live run (alive ~80 of ~1,700).
        let retire: Vec<usize> = (0..t1.images.len()).filter(|i| i % 20 != 0).collect();
        t1.retire_images(&retire);
        t2.retire_images(&retire);
        let ranges: Vec<(u64, u64)> = (0..320u64)
            .map(|i| {
                let lo = 0x4000_0000 + i * 0x2_0000;
                (lo, lo + 0x1_0000)
            })
            .collect();
        // The scan `invalidate` did before (the retired set asked first, for every image).
        let t0 = std::time::Instant::now();
        let mut old_hits = 0usize;
        for &(lo, hi) in &ranges {
            old_hits += t1
                .images
                .iter()
                .enumerate()
                .filter(|(i, t)| {
                    !t1.retired.contains(i) && t.address < hi && lo < t.address + t.bytes().max(1)
                })
                .count();
        }
        let old = t0.elapsed();
        let t0 = std::time::Instant::now();
        for &(lo, hi) in &ranges {
            t1.invalidate(lo, hi);
        }
        let per_range = t0.elapsed();
        eprintln!("invalidate: old scan {:.2} ms ({old_hits} hits)", old.as_secs_f64() * 1e3);
        let t0 = std::time::Instant::now();
        t2.invalidate_ranges(&ranges);
        let batched = t0.elapsed();
        eprintln!(
            "invalidate: {} images x {} ranges: per range {:.2} ms, batched {:.3} ms",
            t1.images.len(),
            ranges.len(),
            per_range.as_secs_f64() * 1e3,
            batched.as_secs_f64() * 1e3
        );
    }

    #[test]
    fn merge_ranges_sorts_and_joins() {
        assert_eq!(
            merge_ranges(&[(10, 20), (0, 5), (5, 5), (20, 30), (40, 40), (18, 19)]),
            vec![(0, 5), (10, 30), (40, 40)]
        );
    }

    /// Budget eviction retires named images like an invalidation: once, with their views,
    /// skipping images retired already; the next binding makes a new image.
    #[test]
    fn retire_images_evicts_once() {
        let (mut t, mut a) = cache();
        let (ra, rb) = (req(0x10_0000, 40, 10), req(0x20_0000, 40, 10));
        let va = bind(&mut t, &mut a, &ra);
        let vb = bind(&mut t, &mut a, &rb);
        let ia = t.views[va].image;
        let r = t.retire_images(&[ia, 99]);
        assert_eq!((r.images, r.views), (vec![ia], vec![va]));
        assert!(t.retire_images(&[ia]).is_empty(), "retired once");
        assert!(t.invalidate(0x10_0000, 0x10_1000).is_empty(), "not reported again");
        assert_ne!(bind(&mut t, &mut a, &ra), va);
        assert_eq!(bind(&mut t, &mut a, &rb), vb);
    }

    /// Guest bytes: a function of the address.
    struct Pattern;
    impl GuestRead for Pattern {
        fn read(&self, addr: u64, out: &mut [u8]) -> bool {
            for (i, o) in out.iter_mut().enumerate() {
                let a = addr + i as u64;
                *o = (a ^ (a >> 8) ^ (a >> 16)) as u8;
            }
            true
        }
    }

    /// The cache's linear bytes equal the element-wise read of the guest layout, whether the
    /// guest bytes are kept as read (unpadded rows) or row-copied (padded pitch).
    #[test]
    fn cache_linear_bytes_match_the_guest_layout() {
        let (mut t, mut a) = cache();
        for (n, (w, h)) in [(64u32, 16u32), (40, 10), (1, 1), (256, 3)].into_iter().enumerate() {
            let r = req(0x10_0000 * (n as u64 + 1), w, h);
            let v = t.image(&r, &mut a, &Pattern, &[], &[], &NoSeeds).expect("texture");
            let img = &t.images[t.views[v].image];
            let Some(Deferred::Linear(got)) = &img.deferred else {
                panic!("{w}x{h}: no linear bytes");
            };
            let b = TextureDescriptor::decode(&r.tsharp, 8).binding(TextureUsage::default()).unwrap();
            let layout = psvi_detile::surface_layout(&psvi_cache::textures::surface_of(&b.image).unwrap()).unwrap();
            let mut want = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    let o = layout.element_offset(0, x, y, 0).unwrap();
                    let mut px = [0u8; 4];
                    Pattern.read(b.image.address + o, &mut px);
                    want.extend_from_slice(&px);
                }
            }
            assert!(got == &want, "{w}x{h} (identity {})", layout.linear_identity());
        }
        assert!(t.identity_bytes > 0, "an unpadded surface was kept as read");
        assert!(t.linear_bytes > 0, "a padded surface was row-copied");
        assert_eq!(t.detiled_bytes, 0);
    }

    /// Frame-table guest textures with `stage_guest`: the detiled bytes stay with the image
    /// (one blob per region, the cache's linear bytes in order) and the arena's frame region
    /// does not grow; without it they are put in the arena as before.
    #[test]
    fn staged_frame_textures_keep_their_bytes_out_of_the_arena() {
        for (n, (w, h)) in [(64u32, 16u32), (40, 10), (256, 3)].into_iter().enumerate() {
            let r = req(0x10_0000 * (n as u64 + 1), w, h);
            let (mut c, mut ca) = cache();
            let v = c.image(&r, &mut ca, &Pattern, &[], &[], &NoSeeds).expect("cache texture");
            let Some(Deferred::Linear(want)) = c.images[c.views[v].image].deferred.clone() else {
                panic!("{w}x{h}: no linear bytes");
            };
            let mut t = Textures { stage_seeds: true, stage_guest: true, ..Textures::default() };
            let mut a = Arena::new(256);
            let v = t.image(&r, &mut a, &Pattern, &[], &[], &NoSeeds).expect("frame texture");
            assert_eq!(a.bytes.len(), 0, "{w}x{h}: nothing in the frame region");
            let img = &t.images[t.views[v].image];
            let Some(Deferred::Bytes(blobs)) = &img.deferred else {
                panic!("{w}x{h}: not staged");
            };
            assert_eq!(blobs.len(), img.regions.len());
            let got: Vec<u8> = blobs.iter().flat_map(|(_, b)| b.iter().copied()).collect();
            assert!(got == want, "{w}x{h}");
            assert!(blobs.iter().all(|(r, _)| r.arena_offset == 0));
            // Off: the arena holds the texels (the old rule).
            let mut t = Textures { stage_seeds: true, ..Textures::default() };
            let mut a = Arena::new(256);
            let v = t.image(&r, &mut a, &Pattern, &[], &[], &NoSeeds).expect("frame texture");
            assert!(t.images[t.views[v].image].deferred.is_none());
            assert!(a.bytes.len() >= want.len());
        }
    }

    /// Region blobs: each region runs to the next region's start; out-of-order regions and a
    /// short buffer are cut safely.
    #[test]
    fn region_blobs_split_at_region_starts() {
        let reg = |o: u64, mip: u32| Region { arena_offset: o, mip, layer: 0, layers: 1, extent: [1, 1, 1] };
        let lin: Vec<u8> = (0..100u8).collect();
        let b = region_blobs(&[reg(64, 1), reg(0, 0), reg(96, 2)], &lin);
        assert_eq!(b.iter().map(|(r, v)| (r.mip, v.len(), v.first().copied())).collect::<Vec<_>>(),
            vec![(1, 32, Some(64)), (0, 64, Some(0)), (2, 4, Some(96))]);
        let b = region_blobs(&[reg(0, 0), reg(200, 1)], &lin);
        assert_eq!((b[0].1.len(), b[1].1.len()), (100, 0));
    }

    /// Release frees a retired image's host bytes once and only for retired images.
    #[test]
    fn release_only_retired_images_once() {
        let (mut t, mut a) = cache();
        let r = req(0x10_0000, 40, 10);
        let v = bind(&mut t, &mut a, &r);
        let i = t.views[v].image;
        assert!(matches!(t.images[i].deferred, Some(Deferred::Linear(_))));
        assert!(!t.release(i), "not retired");
        t.invalidate(0x10_0000, 0x10_0001);
        assert!(t.release(i));
        assert!(!t.release(i), "released already");
        assert!(t.is_released(i));
        assert!(t.images[i].deferred.is_none() && t.images[i].regions.is_empty());
        assert_eq!(t.released_count(), 1);
    }

    /// A 2D-array T# (`layers` slices from 0) over the linear RGBA8 surface of [`req`].
    fn array_req(address: u64, w: u32, h: u32, layers: u32) -> ImageReq {
        let mut r = req(address, w, h);
        r.tsharp[3] = (r.tsharp[3] & !(0xF << 28)) | (13 << 28);
        r.tsharp[4] = layers - 1;
        r
    }

    /// A 6-layer RGBA8 seed for every surface.
    struct ArraySeed;
    impl Seeds for ArraySeed {
        fn texture(&self, _address: u64, width: u32, height: u32) -> Option<SeedImage> {
            let bytes = vec![0u8; (width * height * 4 * 6) as usize];
            Some(SeedImage {
                format: vk::Format::R8G8B8A8_UNORM,
                extent: [width, height, 1],
                layers: 6,
                volume: false,
                levels: vec![(0, 6, [width, height, 1], bytes)],
            })
        }
    }

    /// T#s of one 6-layer surface that select fewer slices (LAST_ARRAY) bind the image that
    /// holds all six (reference SameBacking: `cached.layers >= requested.layers`); a T# of more
    /// layers than the image holds gets an image of its own. gold-1b frame 0 made one 6-layer
    /// seed image per T# of a shadow array (156 extra seeds).
    #[test]
    fn fewer_layers_reuse_the_image_that_holds_more() {
        let (mut t, mut a) = cache();
        let six = array_req(0x30_0000, 64, 64, 6);
        let v6 = t.image(&six, &mut a, &Zeros, &[], &[], &ArraySeed).expect("texture");
        let i6 = t.views[v6].image;
        for n in 1..6 {
            let v = t
                .image(&array_req(0x30_0000, 64, 64, n), &mut a, &Zeros, &[], &[], &ArraySeed)
                .expect("texture");
            assert_eq!(t.views[v].image, i6, "{n} layers made another seed image");
        }
        // A seed that holds more than the first T# asked for: stored under the layers it holds.
        let v1 = t
            .image(&array_req(0x40_0000, 64, 64, 1), &mut a, &Zeros, &[], &[], &ArraySeed)
            .expect("texture");
        let v4 = t
            .image(&array_req(0x40_0000, 64, 64, 4), &mut a, &Zeros, &[], &[], &ArraySeed)
            .expect("texture");
        assert_eq!(t.views[v1].image, t.views[v4].image);
        // Guest images: a 2-layer image does not serve a 3-layer T#; the 3-layer one serves 1.
        let g2 = bind(&mut t, &mut a, &array_req(0x50_0000, 64, 64, 2));
        let g3 = bind(&mut t, &mut a, &array_req(0x50_0000, 64, 64, 3));
        assert_ne!(t.views[g2].image, t.views[g3].image);
        let g1 = bind(&mut t, &mut a, &array_req(0x50_0000, 64, 64, 1));
        assert!([t.views[g2].image, t.views[g3].image].contains(&t.views[g1].image));
    }

    /// T#s of one seeded surface in two formats of one texel size (RGBA8 UNORM and UINT) bind
    /// the one seed image (its bytes are in the seed's format); guest images stay apart.
    #[test]
    fn seed_images_ignore_the_guest_format() {
        let (mut t, mut a) = cache();
        let r0 = req(0x60_0000, 64, 64);
        let mut r1 = r0;
        r1.tsharp[1] = (r1.tsharp[1] & !(0x1FF << 20)) | (60 << 20);
        let v0 = t.image(&r0, &mut a, &Zeros, &[], &[], &ArraySeed).expect("texture");
        let v1 = t.image(&r1, &mut a, &Zeros, &[], &[], &ArraySeed).expect("texture");
        assert_eq!(t.views[v0].image, t.views[v1].image, "one seed, two images");
        assert!(matches!(t.images[t.views[v0].image].source, TexSource::Seed));
        let g0 = bind(&mut t, &mut a, &req(0x70_0000, 64, 64));
        let mut g1 = req(0x70_0000, 64, 64);
        g1.tsharp[1] = (g1.tsharp[1] & !(0x1FF << 20)) | (60 << 20);
        let g1 = bind(&mut t, &mut a, &g1);
        assert_ne!(t.views[g0].image, t.views[g1].image);
    }

    /// A 64x64 two-level linear RGBA8 T#; `min_lod` (4.8) selects the lowest sampled mip.
    fn mip_req(address: u64, min_lod: u32) -> ImageReq {
        let mut r = req(address, 64, 64);
        r.tsharp[1] |= min_lod << 8;
        r.tsharp[3] |= 1 << 16; // LAST_LEVEL = 1
        r.tsharp[5] = 1 << 4;  // MAX_MIP = 1
        r
    }

    /// Two views of one address with a different guest format, tile mode or lowest mip are
    /// different surfaces: FindImage reuses an image only when its pixel format and tile mode
    /// match (textureCache.cpp:193, :200-204) and its mip layout agrees (:1337-1340).
    #[test]
    fn image_identity_includes_format_tile_mode_and_lowest_mip() {
        let (mut t, mut a) = cache();
        let r0 = req(0x10_0000, 40, 10);

        // R8G8B8A8_UNORM (56) and R8G8B8A8_UINT (60): same texel size, one address.
        let mut r1 = r0;
        r1.tsharp[1] = (r1.tsharp[1] & !(0x1FF << 20)) | (60 << 20);
        let v0 = bind(&mut t, &mut a, &r0);
        let v1 = bind(&mut t, &mut a, &r1);
        assert_ne!(
            t.views[v0].image, t.views[v1].image,
            "two formats at one address share an image"
        );
        assert_eq!(bind(&mut t, &mut a, &r0), v0, "repeat format hits");
        assert_eq!(bind(&mut t, &mut a, &r1), v1, "repeat format hits");

        // Linear and 256B-tiled views of one address.
        let mut r2 = r0;
        r2.tsharp[3] = (r2.tsharp[3] & !(0x1F << 20)) | (1 << 20);
        let v2 = bind(&mut t, &mut a, &r2);
        assert_ne!(
            t.views[v0].image, t.views[v2].image,
            "two tile modes at one address share an image"
        );

        // The same T# with MIN_LOD selecting mip 1, then mip 0: the floor-1 image did not read
        // level 0, so the floor-0 binding gets an image of its own.
        let m0 = mip_req(0x20_0000, 0);
        let m1 = mip_req(0x20_0000, 256);
        let vm1 = bind(&mut t, &mut a, &m1);
        let vm0 = bind(&mut t, &mut a, &m0);
        assert_ne!(
            t.views[vm0].image, t.views[vm1].image,
            "a floor-0 binding reused an image that holds levels from 1 up only"
        );
    }

    /// An image read from mip 0 holds every level: a binding whose MIN_LOD starts at mip 1 is
    /// the same surface and reuses it (the reference's image identity has no MIN_LOD; a
    /// duplicate per MIN_LOD doubled the seeded textures of gold-1b frame 0).
    #[test]
    fn a_higher_lowest_mip_reuses_the_image_that_holds_all_levels() {
        let (mut t, mut a) = cache();
        let m0 = mip_req(0x20_0000, 0);
        let m1 = mip_req(0x20_0000, 256);
        let vm0 = bind(&mut t, &mut a, &m0);
        let vm1 = bind(&mut t, &mut a, &m1);
        assert_eq!(t.views[vm0].image, t.views[vm1].image, "one surface, one image");
        assert_eq!(t.images.len(), 1);
    }
}
