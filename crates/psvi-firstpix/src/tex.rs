//! Textures and samplers of the pass's ops (the one adapter to psvi-desc / psvi-detile for
//! T#/S# materialisation).
//!
//! Per sampled/storage image binding: the T# is decoded (`psvi_desc` image key + view), then the
//! contents come from, in order:
//! 1. GPU-written inputs: the latest earlier golden pass image of a target at the T#'s address
//!    with the same extent (state at the start of this pass), else the GPU-state image at the
//!    window start (host-format untiled texels, loaded as is);
//! 2. CPU-written textures: guest memory as of the op, detiled on the CPU (`psvi-detile`, the
//!    surface description of `psvi_cache::textures::surface_of`) and converted to the host format.
//!
//! Texel data goes into the upload arena; the device step creates images, views and samplers and
//! the plan copies from the arena.

use std::collections::HashMap;

use ash::vk;
use psvi_desc::sampler::{SamplerDescriptor, SamplerUsage};
use psvi_desc::texture::{TextureDescriptor, TextureUsage, ViewDesc};
use psvi_desc::vkmap::{Conversion, texture_host_format};
use psvi_detile::Detiler;
use psvi_trace::Trace;
use psvi_trace::gold::{Aspect, DataStatus, ImageQuery, PassKind};

use crate::Error;
use crate::bind::{Arena, GuestRead, ImageReq, SamplerReq};

/// Where an image's contents came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TexSource {
    GoldenPass(u32),
    GpuState,
    Guest,
    /// Null T#: a zero 1x1 image (cleared, never uploaded).
    Null,
    /// The run's own render target (index into the target list): no image of its own.
    Target(u32),
    /// A copy of the run's render target taken before the chain pass that also renders into it
    /// (index into the target list, chain pass index).
    TargetCopy(u32, usize),
}

/// A render target of the run, for textures that sample it.
#[derive(Clone, Debug)]
pub struct TargetRef {
    pub address: u64,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub aspect: u8,
    /// Chain passes that render into it.
    pub users: Vec<usize>,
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
    /// Contents uploaded at device time in chunks (image-heap textures: not through the
    /// upload arena, so residency is bounded by the heap budget, not by RAM). `regions` then
    /// hold offsets into the image's own linear bytes.
    pub deferred: Option<Deferred>,
}

/// Where a deferred image's bytes come from.
#[derive(Clone, Debug)]
pub enum Deferred {
    /// Guest memory, detiled at device time (levels from `floor` up must be resident).
    Guest {
        key: psvi_desc::texture::ImageKey,
        floor: u32,
    },
    /// Trace blobs: (golden pass data?, blob, region).
    Trace(Vec<(bool, psvi_trace::gold::DataRef, Region)>),
}

impl TexImage {
    /// Device bytes of the image's contents (budget accounting).
    pub fn bytes(&self) -> u64 {
        // Guest textures: the detiled linear size (block-compressed formats included).
        if let Some(Deferred::Guest { key, .. }) = &self.deferred
            && let Ok(d) = psvi_cache::textures::surface_of(key)
            && let Ok(l) = psvi_detile::surface_layout(&d)
        {
            return l.linear().size;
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

/// What a heap element resolved to in the texture set.
#[derive(Clone, Copy, Debug)]
pub struct HeapView {
    pub view: usize,
    /// Device bytes newly made resident for it (0: a run target or an image already present).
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

/// Image identity: (guest address, copy tag, width, height, levels, layers).
type ImageIdentity = (u64, i32, u32, u32, u32, u32);
/// View identity: (image, format, base level, levels, base layer, layers, swizzle, storage).
type ViewIdentity = (usize, i32, u32, u32, u32, u32, [u8; 4], bool, i32);

/// All textures/samplers of the frame (deduplicated).
#[derive(Default)]
pub struct Textures {
    pub images: Vec<TexImage>,
    pub views: Vec<TexView>,
    pub samplers: Vec<vk::SamplerCreateInfo<'static>>,
    image_by_key: HashMap<ImageIdentity, usize>,
    view_by_key: HashMap<ViewIdentity, usize>,
    sampler_by_words: HashMap<([u32; 4], u32), usize>,
    pub notes: Vec<String>,
    /// Targets some op binds as a storage image (need the storage usage).
    pub target_storage: Vec<u32>,
}

fn aspect_of(f: vk::Format) -> u8 {
    use psvi_plan::model::aspect;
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

/// The view format of an atomic storage binding kind (41..46 R32 UInt, 46..51 R64 UInt).
fn atomic_view_format(kind: u32) -> Option<vk::Format> {
    match kind {
        41..46 => Some(vk::Format::R32_UINT),
        46..51 => Some(vk::Format::R64_UINT),
        _ => None,
    }
}

fn texel_bytes(f: vk::Format) -> Option<u32> {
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
    fn view_for(
        &mut self,
        image: usize,
        v: &ViewDesc,
        storage: bool,
        mip: Option<u32>,
        atomic: Option<vk::Format>,
    ) -> usize {
        // Depth formats have no storage usage: a depth texture bound as a storage image is held
        // in the equivalent colour format (same texel bytes; uploads are byte copies).
        if storage
            && self.images[image].aspect != psvi_plan::model::aspect::COLOR
            && !matches!(
                self.images[image].source,
                TexSource::Target(_) | TexSource::TargetCopy(..)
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
        // A golden/GPU-state backing may differ from the T#'s host format: views keep the
        // backing's format unless both have the same texel size.
        if fmt == vk::Format::UNDEFINED
            || texel_bytes(fmt) != texel_bytes(img.format)
            || img.aspect != psvi_plan::model::aspect::COLOR
        {
            fmt = img.format;
        }
        // Atomic storage bindings take an R32/R64 UInt view of any format with that texel size
        // (descriptors.cpp StorageViewFormat).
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
        base = base.min(img.levels - 1);
        count = count.clamp(1, img.levels - base);
        // A view's first layer past the image (an array root on a single-layer image, e.g. a
        // run target): the last layer (the reference clamps views to the backing).
        let base_layer = v.base_layer.min(img.layers.saturating_sub(1));
        let layer_count = v
            .layer_count
            .min(img.layers.saturating_sub(base_layer))
            .max(1);
        let mut vt = v.view_type.to_vk();
        // The translator has no cube binding kinds (sampled dims: 1D, 2D, MS, 3D and arrays):
        // cube T#s are read as 2D arrays of faces.
        if matches!(vt, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY) {
            vt = vk::ImageViewType::TYPE_2D_ARRAY;
        }
        if vt == vk::ImageViewType::TYPE_2D_ARRAY && img.layers == 1 {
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
        i
    }

    /// Materialises one image binding; returns the view index.
    /// `targets`: the run's render targets; `ci`: the op's chain pass; `frame_mode`: every
    /// GPU-written input must come from the run (no golden pass images).
    #[allow(clippy::too_many_arguments)]
    pub fn image(
        &mut self,
        req: &ImageReq,
        trace: &Trace,
        pass: u32,
        arena: &mut Arena,
        mem: &dyn GuestRead,
        targets: &[TargetRef],
        ci: usize,
        frame_mode: bool,
    ) -> Result<usize, Error> {
        let d = TextureDescriptor::decode(&req.tsharp, req.dword_count);
        let usage = TextureUsage {
            storage: req.storage,
            dynamic_mip: req.resource.mip_mode != 0 && req.resource.mip_count > 1,
            skip_degamma: req.resource.flags & psvi_shader::IMAGE_SKIP_DEGAMMA != 0,
        };
        if d.is_null() {
            return Ok(self.null_view(req));
        }
        // Diagnostic: `PSVI_FP_NULL_TEX=addr,...` (hex) binds those textures as null (zero).
        if let Ok(list) = std::env::var("PSVI_FP_NULL_TEX") {
            let base = ((u64::from(req.tsharp[0]) | (u64::from(req.tsharp[1] & 0xff) << 32)) << 8)
                & 0xffff_ffff_ffff;
            if list.split(',').any(|s| {
                u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok() == Some(base)
            }) {
                return Ok(self.null_view(req));
            }
        }
        let mut b = d
            .binding(usage)
            .map_err(|e| Error::Input(format!("T# {:08x?}: {e:?}", req.tsharp)))?;
        // The view type follows the binding's declared dimension (OpTypeImage Dim/Arrayed):
        // sampled kinds 1..22 and depth-compare kinds 22..29 number dimensions 0 1D, 1 1D
        // array, 2 2D, 3 2D array, 4 MS, 5 MS array, 6 3D.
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
        let dyn_mip = if usage.dynamic_mip {
            Some(req.mip)
        } else {
            None
        };
        self.materialise(
            &b,
            usage,
            req.storage,
            dyn_mip,
            atomic_view_format(req.resource.binding_kind),
            trace,
            pass,
            arena,
            mem,
            targets,
            Some(ci),
            frame_mode,
            false,
        )
        .map(|(v, _)| v)
    }

    /// An image-heap element: the T# seen through its root's dimension (`TextureViewInfo`,
    /// descriptors.cpp:378-433: 3D -> 3D view; 1D/2D/MSAA -> 2D view of layer BASE_ARRAY;
    /// arrays -> 2D-array view from BASE_ARRAY), sampled view format, no skip-degamma.
    /// Depth-compare elements need a depth image: a run's depth target (or a GPU-state depth
    /// image); CPU-written textures have no depth view here. New contents are deferred.
    /// `budget_left`: bytes that may still be made resident (`Err` when the element needs more).
    #[allow(clippy::too_many_arguments)]
    pub fn heap_element(
        &mut self,
        key: &psvi_imageheap::ElementKey,
        trace: &Trace,
        pass: u32,
        arena: &mut Arena,
        mem: &dyn GuestRead,
        targets: &[TargetRef],
        frame_mode: bool,
        budget_left: u64,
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
        let r = self
            .materialise(
                &b,
                TextureUsage::default(),
                false,
                None,
                None,
                trace,
                pass,
                arena,
                mem,
                targets,
                None,
                frame_mode,
                true,
            )
            .map_err(|e| e.to_string());
        let (v, _) = r?;
        let ii = self.views[v].image;
        let depth = self.images[ii].aspect != psvi_plan::model::aspect::COLOR;
        if key.depth_view && !depth {
            // Depth-compare root on a CPU-written texture (e.g. a shadow map of an earlier frame
            // left in guest memory): hold the image in the depth format of the same texel size
            // (buffer-to-image copies of the depth aspect are byte copies).
            let dfmt = match self.images[ii].format {
                vk::Format::R32_SFLOAT => Some(vk::Format::D32_SFLOAT),
                vk::Format::R16_UNORM => Some(vk::Format::D16_UNORM),
                _ => None,
            };
            match dfmt {
                Some(f) if ii >= n0 && self.images[ii].deferred.is_some() => {
                    self.images[ii].format = f;
                    self.images[ii].aspect = psvi_plan::model::aspect::DEPTH;
                    // Every view of the fresh image becomes a depth view.
                    for tv in self.views.iter_mut().filter(|w| w.image == ii) {
                        tv.format = f;
                        tv.swizzle = vk::ComponentMapping::default();
                    }
                }
                Some(f) if self.images[ii].deferred.is_some() => {
                    // The texture is also sampled through a plain root (colour image): the
                    // depth-compare view gets an image of its own in the depth format.
                    let mut img = self.images[ii].clone();
                    img.format = f;
                    img.aspect = psvi_plan::model::aspect::DEPTH;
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
                    self.drop_new_images(n0);
                    return Err(format!(
                        "depth-compare element of a colour image ({f0:?}, not a deferred texture)"
                    ));
                }
            }
        }
        let new_bytes: u64 = self.images[n0..].iter().map(TexImage::bytes).sum();
        if new_bytes > budget_left {
            self.drop_new_images(n0);
            return Err("over the heap residency budget".into());
        }
        Ok(HeapView { view: v, new_bytes })
    }

    /// Removes images (and their views) created since `n0` (an element that is refused).
    fn drop_new_images(&mut self, n0: usize) {
        if self.images.len() <= n0 {
            return;
        }
        self.images.truncate(n0);
        self.image_by_key.retain(|_, i| *i < n0);
        let keep: Vec<bool> = self.views.iter().map(|v| v.image < n0).collect();
        if keep.iter().all(|k| *k) {
            return;
        }
        // Views are appended after their image: the refused ones are a suffix.
        let first_bad = keep.iter().position(|k| !k).unwrap_or(self.views.len());
        self.views.truncate(first_bad);
        self.view_by_key.retain(|_, i| *i < first_bad);
    }

    /// Materialises one binding: the run's target, a golden pass / GPU-state image, or guest
    /// memory; `ci`: the op's chain pass (`None`: an image-heap element, shared by all passes);
    /// `defer`: new contents are uploaded at device time (see [`Deferred`]).
    #[allow(clippy::too_many_arguments)]
    fn materialise(
        &mut self,
        b: &psvi_desc::texture::TextureBinding,
        usage: TextureUsage,
        storage: bool,
        dyn_mip: Option<u32>,
        atomic: Option<vk::Format>,
        trace: &Trace,
        pass: u32,
        arena: &mut Arena,
        mem: &dyn GuestRead,
        targets: &[TargetRef],
        ci: Option<usize>,
        frame_mode: bool,
        defer: bool,
    ) -> Result<(usize, bool), Error> {
        let k = b.image;
        // One image per guest surface: storage writes and later samples of it share it.
        let ikey = (k.address, 0, k.width, k.height, k.levels, k.layers);
        if let Some(&i) = self.image_by_key.get(&ikey)
            && !(storage
                && matches!(self.images[i].source, TexSource::Target(_))
                && self.images[i].aspect != psvi_plan::model::aspect::COLOR)
        {
            return Ok((self.view_for(i, &b.view, storage, dyn_mip, atomic), false));
        }
        // Heap textures: one image per guest surface whatever layer/level range a T# shows
        // (cascades select slices through LAST_ARRAY): an earlier deferred image of the same
        // surface grows to the larger range.
        if defer
            && let Some(i) = self.images.iter().position(|t| {
                t.address == k.address
                    && t.extent[0] == k.width
                    && t.extent[1] == k.height
                    && t.aspect == psvi_plan::model::aspect::COLOR
                    && matches!(t.deferred, Some(Deferred::Guest { .. }))
            })
        {
            if let Some(Deferred::Guest { key, floor }) = self.images[i].deferred.clone()
                && key.format == k.format
                && key.tile_mode == k.tile_mode
                && key.dim == k.dim
                && (k.layers > key.layers || k.levels > key.levels)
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
                self.image_by_key.insert(ikey, i);
                return Ok((self.view_for(i, &b.view, storage, dyn_mip, atomic), false));
            }
        }
        // 0. The run's own render target at the address (rendered earlier in the run, or in
        // frame mode at any point of it: storage writes and samples share the target image).
        let gold = trace.gold();
        let mut found: Option<TexImage> = None;
        if let Some((ti, t)) = targets.iter().enumerate().find(|(_, t)| {
            t.address == k.address
                && t.width == k.width
                && t.height == k.height
                && match ci {
                    Some(ci) => frame_mode || t.users.iter().any(|&u| u <= ci),
                    // Heap elements: the run's target only in frame mode (single-pass mode takes
                    // the golden state before the pass).
                    None => frame_mode,
                }
        }) && (k.levels == 1
            || (b.view.level_count == 1 && b.view.base_level == 0 && !usage.dynamic_mip))
            && !(storage && t.aspect != psvi_plan::model::aspect::COLOR)
        {
            let same_pass = ci.is_some_and(|ci| t.users.contains(&ci));
            if storage && same_pass {
                return Err(Error::Input(format!(
                    "texture {:#x}: storage image that is also a render target of the same pass",
                    k.address
                )));
            }
            let source = if same_pass {
                TexSource::TargetCopy(ti as u32, ci.unwrap_or(0))
            } else {
                TexSource::Target(ti as u32)
            };
            if storage && !self.target_storage.contains(&(ti as u32)) {
                self.target_storage.push(ti as u32);
            }
            let ikey2 = (
                k.address,
                if same_pass {
                    1 + ci.unwrap_or(0) as i32
                } else {
                    0
                },
                k.width,
                k.height,
                1,
                1,
            );
            if let Some(&i) = self.image_by_key.get(&ikey2) {
                return Ok((self.view_for(i, &b.view, storage, dyn_mip, atomic), false));
            }
            if k.levels > 1 {
                self.notes.push(format!(
                    "texture {:#x}: run target holds level 0 only ({} levels in the T#)",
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
                layers: 1,
                cube: false,
                regions: Vec::new(),
                source,
                deferred: None,
            });
            self.image_by_key.insert(ikey2, i);
            return Ok((self.view_for(i, &b.view, storage, dyn_mip, atomic), false));
        }
        // 1. GPU-written: an earlier golden pass image at the address (an assist: not in frame mode).
        for p in gold
            .passes()
            .iter()
            .rev()
            .filter(|p| p.pass < pass && p.kind == PassKind::Pass && !frame_mode)
        {
            let Some(t) = p.targets.iter().find(|t| {
                t.guest_address == k.address
                    && t.layout.width == k.width
                    && t.layout.height == k.height
                    && t.status == DataStatus::Ok
                    && t.data.is_some()
                    && t.aspect != Aspect::Stencil
            }) else {
                continue;
            };
            let Some(bytes) = trace.golden_bytes(&t.data) else {
                continue;
            };
            let off = if defer { 0 } else { arena.put(bytes).0 };
            let f = vk::Format::from_raw(t.format as i32);
            if k.levels > 1 {
                self.notes.push(format!(
                    "texture {:#x}: golden pass {} holds level 0 only ({} levels in the T#)",
                    k.address, p.pass, k.levels
                ));
            }
            found = Some(TexImage {
                address: k.address,
                format: f,
                aspect: aspect_of(f),
                volume: false,
                extent: [k.width, k.height, 1],
                levels: 1,
                layers: 1,
                cube: false,
                regions: vec![Region {
                    arena_offset: off,
                    mip: 0,
                    layer: 0,
                    layers: 1,
                    extent: [k.width, k.height, 1],
                }],
                source: TexSource::GoldenPass(p.pass),
                deferred: defer.then(|| {
                    Deferred::Trace(vec![(
                        true,
                        t.data,
                        Region {
                            arena_offset: 0,
                            mip: 0,
                            layer: 0,
                            layers: 1,
                            extent: [k.width, k.height, 1],
                        },
                    )])
                }),
            });
            break;
        }
        // 2. GPU-state at the window start.
        if found.is_none() {
            let q = ImageQuery {
                width: Some(k.width),
                height: Some(k.height),
                ..Default::default()
            };
            for m in gold.lookup(k.address, &q) {
                if !m.mismatches.is_empty() {
                    continue;
                }
                let img = &gold.gpu_images()[m.index];
                let f = vk::Format::from_raw(img.backing.format as i32);
                let asp = if aspect_of(f) == psvi_plan::model::aspect::COLOR {
                    Aspect::Color
                } else {
                    Aspect::Depth
                };
                let mut regions = Vec::new();
                let mut blobs = Vec::new();
                let levels = img.backing.levels.max(1);
                for l in 0..levels {
                    let Some(s) = img.subresource(asp, l, 0) else {
                        break;
                    };
                    if s.status != DataStatus::Ok {
                        break;
                    }
                    let Some(bytes) = trace.gpu_state_bytes(&s.data) else {
                        break;
                    };
                    let off = if defer { 0 } else { arena.put(bytes).0 };
                    let r = Region {
                        arena_offset: off,
                        mip: l,
                        layer: s.layout.base_layer,
                        layers: s.layout.layers.max(1),
                        extent: [s.layout.width, s.layout.height, s.layout.depth.max(1)],
                    };
                    regions.push(r);
                    blobs.push((false, s.data, r));
                }
                if regions.is_empty() {
                    continue;
                }
                found = Some(TexImage {
                    address: k.address,
                    format: f,
                    aspect: aspect_of(f),
                    volume: img.backing.image_type == 2,
                    extent: [
                        img.backing.width,
                        img.backing.height,
                        img.backing.depth.max(1),
                    ],
                    levels: regions.len() as u32,
                    layers: img.backing.layers.max(1),
                    cube: img.backing.layers >= 6
                        && img.backing.layers % 6 == 0
                        && img.backing.width == img.backing.height,
                    regions,
                    source: TexSource::GpuState,
                    deferred: defer.then_some(Deferred::Trace(blobs)),
                });
                break;
            }
        }
        // 3. CPU-written: detile guest memory.
        let ti = match found {
            Some(t) => t,
            None => match self.guest_texture(
                &k,
                b.view.base_level + b.view.min_lod / 256,
                arena,
                mem,
                defer,
            ) {
                Ok(t) => t,
                Err(e) => {
                    let near: Vec<String> = gold
                        .lookup(k.address, &ImageQuery::default())
                        .iter()
                        .map(|m| {
                            let b = &gold.gpu_images()[m.index].backing;
                            format!(
                                "gpu-state {}x{}x{} levels {} vk{} mismatches {:?}",
                                b.width, b.height, b.depth, b.levels, b.format, m.mismatches
                            )
                        })
                        .collect();
                    return Err(Error::Input(format!(
                        "{e} (T# {}x{}x{} levels {} {}; gpu-state candidates: {near:?})",
                        k.width,
                        k.height,
                        k.depth,
                        k.levels,
                        k.format.name()
                    )));
                }
            },
        };
        let i = self.images.len();
        self.images.push(ti);
        self.image_by_key.insert(ikey, i);
        Ok((self.view_for(i, &b.view, storage, dyn_mip, atomic), true))
    }

    /// A null T#: a 1x1 zero image of the binding's class and dimension (the reference binds
    /// no image; reads return zero).
    fn null_view(&mut self, req: &ImageReq) -> usize {
        let k = req.resource.binding_kind;
        let compare = (22..29).contains(&k);
        let format = if compare {
            vk::Format::D32_SFLOAT
        } else {
            // Sampled kinds 1..22 are float/uint/sint x 7 dimensions; storage kinds 29..41 float,
            // 41..51 uint (psvi-pipeline `kind_name`).
            let class = if k < 22 {
                (k - 1) / 7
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
        // Dimension in the sampled numbering (0 1D, 1 1D array, 2 2D, 3 2D array, 4 2D MS,
        // 5 2D MS array, 6 3D). Storage kinds: float 29.., uint 35.., atomic 41.., atomic64 46..
        // with 0 1D, 1 1D array, 2 2D, 3 2D array, 4 3D, 5 2D MS (ShaderIR.h
        // DescriptorBindingForImage).
        let dim = if compare {
            k - 22
        } else if k < 22 {
            (k - 1) % 7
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
        let key = (0u64, format.as_raw(), 1, 1, dim, 0);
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
    ) -> Result<TexImage, Error> {
        let host = texture_host_format(k.format);
        if host.conversion == Conversion::Unsupported
            || matches!(host.conversion, Conversion::ShaderDecode { .. })
        {
            return Err(Error::Input(format!(
                "texture {:#x}: format {} not uploadable ({:?})",
                k.address,
                k.format.name(),
                host.conversion
            )));
        }
        let desc = psvi_cache::textures::surface_of(k)
            .map_err(|e| Error::Input(format!("texture {:#x}: {e}", k.address)))?;
        let layout = psvi_detile::surface_layout(&desc)
            .map_err(|e| Error::Input(format!("texture {:#x} layout: {e}", k.address)))?;
        if !layout.addressable() {
            return Err(Error::Input(format!(
                "texture {:#x}: MSAA texture not detiled",
                k.address
            )));
        }
        if layout.total_size > 256 << 20 {
            return Err(Error::Input(format!(
                "texture {:#x}: {} bytes over the cap",
                k.address, layout.total_size
            )));
        }
        if let Conversion::ColorTransform(_) = host.conversion {
            return Err(Error::Input(format!(
                "texture {:#x}: colour transform {:?} not wired",
                k.address, host.conversion
            )));
        }
        let floor = base_level.min(k.levels.saturating_sub(1));
        if defer {
            // Read and detiled at device time ([`Deferred::Guest`]).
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
                aspect: psvi_plan::model::aspect::COLOR,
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
        // Only levels from BASE_LEVEL + floor(MIN_LOD) up must be resident: the streamer keeps
        // the others unmapped (psvi-cache `read_resident`, per slice).
        let (guest, missing) =
            psvi_cache::textures::read_resident(&layout, k.address, floor, |a, out| {
                mem.read(a, out)
            })
            .map_err(|e| {
                Error::Input(format!(
                    "texture {:#x}+{:#x}: {e}",
                    k.address, layout.total_size
                ))
            })?;
        if missing > 0 {
            self.notes.push(format!("texture {:#x}: {missing} pages of levels below the sampled floor {floor} not in the capture (zero)", k.address));
        }
        let lin = layout.linear();
        let mut linear = vec![0u8; lin.size as usize];
        psvi_detile::CpuDetiler::default()
            .detile(&layout, &guest, &mut linear)
            .map_err(|e| Error::Input(format!("texture {:#x} detile: {e}", k.address)))?;
        let (base, _) = arena.put(&linear);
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
            .collect();
        Ok(TexImage {
            address: k.address,
            format: host.format,
            aspect: psvi_plan::model::aspect::COLOR,
            volume: desc.volume,
            extent: [k.width, k.height, k.depth.max(1)],
            levels: k.levels,
            layers: k.layers,
            cube: !desc.volume && k.layers >= 6 && k.layers % 6 == 0 && k.width == k.height,
            regions,
            source: TexSource::Guest,
            deferred: None,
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
            depth_compare: req.flags & psvi_shader::SAMPLER_DEPTH_COMPARE != 0,
            force_point: req.flags & psvi_shader::SAMPLER_FORCE_POINT_FILTERING != 0,
            integer_border: req.flags & psvi_shader::SAMPLER_INTEGER_BORDER != 0,
        };
        let p = d.params(usage, max_lod_bias);
        if p.reduction.is_some() {
            self.notes.push("sampler reduction mode not applied".into());
        }
        let i = self.samplers.len();
        self.samplers.push(p.to_vk());
        self.sampler_by_words.insert(key, i);
        i
    }
}
