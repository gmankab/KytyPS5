//! Texture cache: images keyed by the decoded [`ImageKey`], views by (image, [`ViewDesc`]),
//! colour/depth targets by their register state. Images are created from guest memory through
//! a [`Detiler`] (CPU reference by default) and uploaded by commands the caller records with
//! [`TextureCache::record_uploads`].
//!
//! Aliasing (kept minimal on purpose): the reference cache resolves overlaps, sub-resources
//! (`ImageInfo::SubresourceOf`), BC aliases and metadata clears inside `FindImage`. Here:
//! 1. one image per `ImageKey`; two keys with the same address are two images;
//! 2. a texture whose address, size, element size and tiling equal a colour or depth target's
//!    is a view of that target (GPU-written data stays on the GPU, class C);
//! 3. everything else (partial overlaps, mip/slice sub-views at other addresses, format
//!    reinterpretation beyond sRGB/UNorm) is counted as `alias_*` and not resolved yet.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use psvi_desc::texture::ImageDim;
use psvi_desc::vkmap::{ColorTransform, Conversion, texture_host_format};
use psvi_desc::{
    DepthKey, ImageKey, TargetKey, TextureBinding, TextureDescriptor, TextureUsage, ViewDesc,
    ViewType,
};
use psvi_detile::{CpuDetiler, Detiler, Mode, SurfaceDesc, SurfaceLayout, surface_layout};
use psvi_host::GuestMemory;
use psvi_vk::{Buffer, BufferDesc, Context, MemoryClass, Recorder};

use crate::Error;
use crate::coherence::Coherence;
use crate::gpu::{Gpu, ImageObj, ImageSpec, ViewObj};
use crate::map::{Entry, RcuMap};
use crate::stats::{Counters, LocalCounters, Snapshot};

/// A cached image.
pub struct CachedImage {
    pub obj: ImageObj,
    pub aspect: vk::ImageAspectFlags,
    /// Guest range the image was read from (empty for targets).
    pub range: Range<u64>,
    /// Frame whose guest bytes the image holds.
    pub epoch: u64,
    /// Last frame the coherence check ran for this image.
    checked: AtomicU64,
    /// Element size and extent, for target aliasing.
    pub element_bytes: u32,
    pub width: u32,
    pub height: u32,
}

/// A cached view and the image it shows (touched together on hits).
pub struct ViewEntry {
    pub view: ViewObj,
    pub image_key: ImageKey,
    pub image: Arc<Entry<CachedImage>>,
}

/// A recorded-later upload.
struct PendingUpload {
    staging: Buffer,
    image: vk::Image,
    keep: Arc<Entry<CachedImage>>,
    regions: Vec<vk::BufferImageCopy>,
}

/// Target index entry for texture-to-target aliasing.
#[derive(Clone)]
struct TargetRef {
    image: Arc<Entry<CachedImage>>,
    element_bytes: u32,
    width: u32,
    height: u32,
}

/// Counts of the cases the minimal aliasing rules do not resolve.
#[derive(Debug, Default)]
pub struct AliasCounters {
    pub texture_is_target: AtomicU64,
    pub same_address_other_key: AtomicU64,
}

/// The texture cache.
pub struct TextureCache<'c> {
    gpu: Gpu,
    ctx: &'c Context,
    images: RcuMap<ImageKey, CachedImage>,
    views: RcuMap<(ImageKey, ViewDesc), ViewEntry>,
    targets: RcuMap<TargetKey, CachedImage>,
    depths: RcuMap<DepthKey, CachedImage>,
    by_addr: RcuMap<u64, TargetRef>,
    /// Raw T# words + usage -> view (decode-free repeat hits).
    raw: RcuMap<([u32; 8], u32, TextureUsage), Arc<Entry<ViewEntry>>>,
    pending: Mutex<Vec<PendingUpload>>,
    in_flight: Mutex<Vec<(Buffer, Arc<Entry<CachedImage>>)>>,
    detiler: Box<dyn Detiler + Send + Sync + 'c>,
    coherence: Arc<dyn Coherence>,
    counters: Counters,
    pub aliases: AliasCounters,
    /// Device bytes the images may hold before least-recently-used ones are evicted.
    pub budget: u64,
    /// Failure reasons (counted, for reports).
    failures: Mutex<HashMap<String, u64>>,
}

/// Maps a decoded image key to a detiler surface description.
pub fn surface_of(key: &ImageKey) -> Result<SurfaceDesc, Error> {
    let info = key
        .format
        .info()
        .ok_or_else(|| Error::Unsupported(format!("format {}", key.format.name())))?;
    let mode = Mode::from_raw(key.tile_mode.0)
        .ok_or_else(|| Error::Unsupported(format!("tile mode {}", key.tile_mode.name())))?;
    Ok(SurfaceDesc {
        element_bytes: info.element_bytes,
        texel_dim: info.texel_dim,
        mode,
        volume: key.dim == ImageDim::D3,
        width: key.width,
        height: key.height,
        depth: key.depth,
        levels: key.levels,
        layers: key.layers,
        samples: key.samples,
    })
}

/// Per-element bit rearrangement to the host packing (reference `transform_color`, to_host).
fn apply_transform(t: ColorTransform, data: &mut [u8]) {
    match t {
        ColorTransform::SwapBgra16 => {
            for e in data.chunks_exact_mut(8) {
                let x = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
                let y = u32::from_le_bytes([e[4], e[5], e[6], e[7]]);
                let nx = (y & 0xffff) | (x & 0xffff_0000);
                let ny = (x & 0xffff) | (y & 0xffff_0000);
                e[..4].copy_from_slice(&nx.to_le_bytes());
                e[4..].copy_from_slice(&ny.to_le_bytes());
            }
        }
        ColorTransform::Reverse10_11_11 => {
            for e in data.chunks_exact_mut(4) {
                let p = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
                let v = (p >> 21) | (((p >> 10) & 0x7ff) << 11) | ((p & 0x3ff) << 22);
                e.copy_from_slice(&v.to_le_bytes());
            }
        }
        ColorTransform::Rotate2_10_10_10 => {
            for e in data.chunks_exact_mut(4) {
                let p = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
                e.copy_from_slice(&p.rotate_right(2).to_le_bytes());
            }
        }
    }
}

fn is_srgb(f: vk::Format) -> bool {
    matches!(
        f,
        vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC7_SRGB_BLOCK
            | vk::Format::R8G8B8A8_UNORM
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC7_UNORM_BLOCK
    )
}

impl<'c> TextureCache<'c> {
    pub fn new(ctx: &'c Context, gpu: Gpu, coherence: Arc<dyn Coherence>, budget: u64) -> Self {
        Self::with_detiler(ctx, gpu, coherence, budget, Box::new(CpuDetiler::default()))
    }

    pub fn with_detiler(
        ctx: &'c Context,
        gpu: Gpu,
        coherence: Arc<dyn Coherence>,
        budget: u64,
        detiler: Box<dyn Detiler + Send + Sync + 'c>,
    ) -> Self {
        Self {
            gpu,
            ctx,
            images: RcuMap::new(),
            views: RcuMap::new(),
            targets: RcuMap::new(),
            depths: RcuMap::new(),
            by_addr: RcuMap::new(),
            raw: RcuMap::new(),
            pending: Mutex::new(Vec::new()),
            in_flight: Mutex::new(Vec::new()),
            detiler,
            coherence,
            counters: Counters::default(),
            aliases: AliasCounters::default(),
            budget,
            failures: Mutex::new(HashMap::new()),
        }
    }

    fn fail(&self, e: Error) -> Error {
        self.counters.failed();
        if let Ok(mut f) = self.failures.lock() {
            let k = match &e {
                Error::Unsupported(s) | Error::Vulkan(s) | Error::Memory(s) | Error::Detile(s) => {
                    s.split(':').next().unwrap_or(s).to_string()
                }
                other => other.to_string(),
            };
            *f.entry(k).or_default() += 1;
        }
        e
    }

    /// Failure reasons so far.
    pub fn failure_reasons(&self) -> Vec<(String, u64)> {
        let mut v: Vec<_> = self
            .failures
            .lock()
            .map(|f| f.clone().into_iter().collect())
            .unwrap_or_default();
        v.sort_by_key(|e| std::cmp::Reverse(e.1));
        v
    }

    /// The image view for a T# binding: the hit path is lock-free and writes no shared state
    /// (except a last-use stamp once per frame). On a miss the image is created from `mem`.
    pub fn view(
        &self,
        b: &TextureBinding,
        mem: &dyn GuestMemory,
        frame: u64,
        local: &mut LocalCounters,
    ) -> Result<vk::ImageView, Error> {
        local.lookups += 1;
        let key = (b.image, b.view);
        if let Some((v, fresh)) = self.views.peek(&key, |e| {
            e.touch(frame);
            e.value.image.touch(frame);
            (
                e.value.view.raw,
                e.value.image.value.checked.load(Ordering::Relaxed) >= frame,
            )
        }) {
            local.hits += 1;
            if !fresh {
                self.revalidate(&b.image, frame);
            }
            return Ok(v);
        }
        let image = self.image(&b.image, mem, frame)?;
        let view = self
            .make_view(&image, &b.image, &b.view)
            .map_err(|e| self.fail(e))?;
        let (e, _) = self.views.insert(
            key,
            ViewEntry {
                view,
                image_key: b.image,
                image,
            },
            0,
            frame,
        );
        Ok(e.value.view.raw)
    }

    /// The view for raw T# words: one hash of the words on a hit (no decoding); a miss decodes,
    /// derives the binding and goes through [`Self::view`].
    pub fn view_by_words(
        &self,
        words: &[u32; 8],
        dword_count: u32,
        usage: TextureUsage,
        mem: &dyn GuestMemory,
        frame: u64,
        local: &mut LocalCounters,
    ) -> Result<vk::ImageView, Error> {
        let rk = (*words, dword_count, usage);
        if let Some((v, fresh, key)) = self.raw.peek(&rk, |e| {
            let ve = &e.value.value;
            e.value.touch(frame);
            ve.image.touch(frame);
            (
                ve.view.raw,
                ve.image.value.checked.load(Ordering::Relaxed) >= frame,
                ve.image_key,
            )
        }) {
            local.lookups += 1;
            local.hits += 1;
            if !fresh {
                self.revalidate(&key, frame);
            }
            return Ok(v);
        }
        let b = TextureDescriptor::decode(words, dword_count)
            .binding(usage)
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        let v = self.view(&b, mem, frame, local)?;
        if let Some(e) = self.views.get(&(b.image, b.view)) {
            self.raw.insert(rk, e, 0, frame);
        }
        Ok(v)
    }

    fn drop_raw_for(&self, gone: &std::collections::HashSet<ImageKey>) {
        for (k, e) in self.raw.entries() {
            if gone.contains(&e.value.value.image_key) {
                self.raw.remove(&k);
            }
        }
    }

    /// Once per frame per image: asks coherence whether the guest range changed; if so, drops
    /// the image and its views so the next lookup rebuilds them.
    fn revalidate(&self, key: &ImageKey, frame: u64) {
        // Fast path: already checked this frame (no `Arc` clone, no shared write).
        if self
            .images
            .peek(key, |e| e.value.checked.load(Ordering::Relaxed) >= frame)
            .unwrap_or(true)
        {
            return;
        }
        let Some(img) = self.images.get(key) else {
            return;
        };
        let v = &img.value;
        let prev = v.checked.load(Ordering::Relaxed);
        if prev >= frame
            || v.checked
                .compare_exchange(prev, frame, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        if !v.range.is_empty() && self.coherence.changed(v.range.clone(), v.epoch) {
            if let Some(old) = self.images.remove(key) {
                self.drop_raw_for(&std::iter::once(*key).collect());
                for (k, _) in self.views.entries() {
                    if k.0 == *key {
                        if let Some(view) = self.views.remove(&k) {
                            self.gpu.retire(view);
                        }
                    }
                }
                self.gpu.retire(old);
            }
        }
    }

    fn image(
        &self,
        key: &ImageKey,
        mem: &dyn GuestMemory,
        frame: u64,
    ) -> Result<Arc<Entry<CachedImage>>, Error> {
        if let Some(e) = self.images.get(key) {
            e.touch(frame);
            return Ok(e);
        }
        if let Some(t) = self.by_addr.get(&key.address) {
            let info = key.format.info();
            if info.is_some_and(|i| i.element_bytes == t.value.element_bytes && i.texel_dim == 1)
                && t.value.width == key.width
                && t.value.height == key.height
            {
                self.aliases
                    .texture_is_target
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(Arc::clone(&t.value.image));
            }
            self.aliases
                .same_address_other_key
                .fetch_add(1, Ordering::Relaxed);
        }
        let img = self
            .create_texture(key, mem, frame)
            .map_err(|e| self.fail(e))?;
        Ok(img)
    }

    fn create_texture(
        &self,
        key: &ImageKey,
        mem: &dyn GuestMemory,
        frame: u64,
    ) -> Result<Arc<Entry<CachedImage>>, Error> {
        let host = texture_host_format(key.format);
        if host.conversion == Conversion::Unsupported {
            return Err(Error::Unsupported(format!(
                "no host format: {}",
                key.format.name()
            )));
        }
        let desc = surface_of(key)?;
        let layout =
            surface_layout(&desc).map_err(|e| Error::Unsupported(format!("layout: {e}")))?;
        if !layout.addressable() {
            return Err(Error::Unsupported(
                "MSAA texture upload: not detiled".into(),
            ));
        }
        // Guest read and detiling happen with no lock held.
        let mut guest = vec![0u8; layout.total_size as usize];
        mem.read(key.address, &mut guest)
            .map_err(|e| Error::Memory(format!("guest read: {e}")))?;
        let lin = layout.linear();
        let mut linear = vec![0u8; lin.size as usize];
        match layout.block {
            None => psvi_detile::CpuDetiler { threads: 1 }.detile(&layout, &guest, &mut linear),
            Some(_) => self.detiler.detile(&layout, &guest, &mut linear),
        }
        .map_err(|e| Error::Detile(format!("detile: {e}")))?;
        drop(guest);
        if let Conversion::ColorTransform(t) = host.conversion {
            apply_transform(t, &mut linear);
        }
        let mut flags = vk::ImageCreateFlags::empty();
        if !desc.volume && key.layers >= 6 && key.layers % 6 == 0 && key.width == key.height {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if is_srgb(host.format) {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }
        let spec = ImageSpec {
            format: host.format,
            volume: desc.volume,
            width: key.width,
            height: key.height,
            depth: key.depth,
            levels: key.levels,
            layers: key.layers,
            samples: 1,
            usage: vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
            flags,
        };
        let obj = ImageObj::new(&self.gpu, &spec, "texture")?;
        let mut staging = Buffer::new(
            self.ctx,
            &BufferDesc {
                name: "texture.staging",
                size: lin.size.max(4),
                usage: vk::BufferUsageFlags::TRANSFER_SRC,
                class: MemoryClass::Upload,
            },
        )
        .map_err(|e| Error::Vulkan(e.to_string()))?;
        staging
            .write(0, &linear)
            .map_err(|e| Error::Vulkan(e.to_string()))?;
        let regions = copy_regions(&layout, vk::ImageAspectFlags::COLOR);
        let bytes = obj.bytes;
        let raw = obj.raw;
        let cached = CachedImage {
            obj,
            aspect: vk::ImageAspectFlags::COLOR,
            range: key.address..key.address + layout.total_size,
            epoch: frame,
            checked: AtomicU64::new(frame),
            element_bytes: desc.element_bytes,
            width: key.width,
            height: key.height,
        };
        let (e, fresh) = self.images.insert(*key, cached, bytes, frame);
        if fresh {
            self.counters.created();
            self.counters.uploaded(lin.size);
            if let Ok(mut p) = self.pending.lock() {
                p.push(PendingUpload {
                    staging,
                    image: raw,
                    keep: Arc::clone(&e),
                    regions,
                });
            }
        }
        Ok(e)
    }

    fn make_view(
        &self,
        img: &Arc<Entry<CachedImage>>,
        key: &ImageKey,
        v: &ViewDesc,
    ) -> Result<ViewObj, Error> {
        let vt = match v.view_type {
            ViewType::CubeArray if !self.gpu.features.image_cube_array => {
                vk::ImageViewType::TYPE_2D_ARRAY
            }
            ViewType::Cube | ViewType::CubeArray
                if key.width != key.height || key.layers % 6 != 0 =>
            {
                vk::ImageViewType::TYPE_2D_ARRAY
            }
            t => t.to_vk(),
        };
        let range = vk::ImageSubresourceRange {
            aspect_mask: img.value.aspect,
            base_mip_level: v.base_level,
            level_count: v.level_count,
            base_array_layer: v.base_layer,
            layer_count: v.layer_count,
        };
        let mut fmt = vk::Format::from_raw(v.format);
        if fmt == vk::Format::UNDEFINED
            || (!is_srgb(img.value.obj.format) && fmt != img.value.obj.format)
        {
            fmt = img.value.obj.format;
        }
        let ci = vk::ImageViewCreateInfo::default()
            .view_type(vt)
            .format(fmt)
            .components(v.swizzle.to_vk())
            .subresource_range(range);
        let keep: Arc<dyn Send + Sync> = Arc::clone(img) as Arc<dyn Send + Sync>;
        ViewObj::new(&self.gpu, img.value.obj.raw, keep, &ci)
    }

    /// The image of a colour target (created on first use, never uploaded: targets are GPU-written).
    pub fn color_target(
        &self,
        t: &psvi_desc::ColorTarget,
        frame: u64,
        local: &mut LocalCounters,
    ) -> Result<vk::Image, Error> {
        local.lookups += 1;
        let key = t.key();
        if let Some(h) = self.targets.peek(&key, |e| {
            e.touch(frame);
            e.value.obj.raw
        }) {
            local.hits += 1;
            return Ok(h);
        }
        let (host, guest) = t
            .format(false)
            .ok_or_else(|| self.fail(Error::Unsupported("colour target format".into())))?;
        let spec = ImageSpec {
            format: host.format,
            volume: t.dimension == 2,
            width: t.width,
            height: t.height,
            depth: if t.dimension == 2 { t.depth } else { 1 },
            levels: t.max_mip + 1,
            layers: if t.dimension == 2 { 1 } else { t.slice_max + 1 },
            samples: 1 << t.num_samples_log2,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            flags: vk::ImageCreateFlags::empty(),
        };
        let obj = ImageObj::new(&self.gpu, &spec, "color-target").map_err(|e| self.fail(e))?;
        let bytes = obj.bytes;
        let eb = guest.element_bytes();
        let cached = CachedImage {
            obj,
            aspect: vk::ImageAspectFlags::COLOR,
            range: 0..0,
            epoch: frame,
            checked: AtomicU64::new(u64::MAX),
            element_bytes: eb,
            width: t.width,
            height: t.height,
        };
        let (e, fresh) = self.targets.insert(key, cached, bytes, frame);
        if fresh {
            self.counters.created();
            self.by_addr.insert(
                t.base,
                TargetRef {
                    image: Arc::clone(&e),
                    element_bytes: eb,
                    width: t.width,
                    height: t.height,
                },
                0,
                frame,
            );
        }
        Ok(e.value.obj.raw)
    }

    /// The image of a depth target.
    pub fn depth_target(
        &self,
        d: &psvi_desc::DepthTarget,
        frame: u64,
        local: &mut LocalCounters,
    ) -> Result<vk::Image, Error> {
        local.lookups += 1;
        let key = d.key();
        if let Some(h) = self.depths.peek(&key, |e| {
            e.touch(frame);
            e.value.obj.raw
        }) {
            local.hits += 1;
            return Ok(h);
        }
        let format = d.host_format();
        if format == vk::Format::UNDEFINED {
            return Err(self.fail(Error::Unsupported("depth format".into())));
        }
        let aspect = match (d.z_format != 0, d.stencil_format != 0) {
            (true, true) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            (true, false) => vk::ImageAspectFlags::DEPTH,
            _ => vk::ImageAspectFlags::STENCIL,
        };
        let spec = ImageSpec {
            format,
            volume: false,
            width: d.width,
            height: d.height,
            depth: 1,
            levels: u32::from(d.max_mip) + 1,
            layers: d.slice_max + 1,
            samples: 1 << d.num_samples_log2,
            usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
            flags: vk::ImageCreateFlags::empty(),
        };
        let obj = ImageObj::new(&self.gpu, &spec, "depth-target").map_err(|e| self.fail(e))?;
        let bytes = obj.bytes;
        let eb = if d.z_format == 1 { 2 } else { 4 };
        let cached = CachedImage {
            obj,
            aspect,
            range: 0..0,
            epoch: frame,
            checked: AtomicU64::new(u64::MAX),
            element_bytes: eb,
            width: d.width,
            height: d.height,
        };
        let (e, fresh) = self.depths.insert(key, cached, bytes, frame);
        if fresh {
            self.counters.created();
            self.by_addr.insert(
                d.z_read,
                TargetRef {
                    image: Arc::clone(&e),
                    element_bytes: eb,
                    width: d.width,
                    height: d.height,
                },
                0,
                frame,
            );
        }
        Ok(e.value.obj.raw)
    }

    /// Records the pending uploads (layout transition to GENERAL, buffer-to-image copies, a
    /// barrier to shader reads). Returns the bytes recorded. The staging buffers are kept until
    /// [`Self::end_frame`] after the submission carrying `rec`.
    pub fn record_uploads(&self, rec: &mut Recorder<'_>) -> Result<u64, Error> {
        let batch: Vec<PendingUpload> = match self.pending.lock() {
            Ok(mut p) => std::mem::take(&mut *p),
            Err(_) => return Err(Error::Poisoned),
        };
        if batch.is_empty() {
            return Ok(0);
        }
        let dev = &self.gpu.dev;
        let cb = rec.raw();
        let barrier = |img: &PendingUpload, old, new, src_s, src_a, dst_s, dst_a| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_s)
                .src_access_mask(src_a)
                .dst_stage_mask(dst_s)
                .dst_access_mask(dst_a)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(img.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: img.keep.value.aspect,
                    base_mip_level: 0,
                    level_count: vk::REMAINING_MIP_LEVELS,
                    base_array_layer: 0,
                    layer_count: vk::REMAINING_ARRAY_LAYERS,
                })
        };
        let pre: Vec<_> = batch
            .iter()
            .map(|u| {
                barrier(
                    u,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::NONE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                )
            })
            .collect();
        let mut bytes = 0;
        // SAFETY: recording command buffer; images and staging buffers stay alive until the
        // submission completes (kept in `in_flight` / by their cache entries and retired after
        // the timeline value); regions were computed from the same layout as the staging data.
        unsafe {
            dev.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&pre),
            );
            for u in &batch {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    u.staging.raw(),
                    u.image,
                    vk::ImageLayout::GENERAL,
                    &u.regions,
                );
                bytes += u.staging.size();
            }
        }
        let post: Vec<_> = batch
            .iter()
            .map(|u| {
                barrier(
                    u,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_READ,
                )
            })
            .collect();
        // SAFETY: as above.
        unsafe {
            dev.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&post),
            )
        };
        if let Ok(mut f) = self.in_flight.lock() {
            f.extend(batch.into_iter().map(|u| (u.staging, u.keep)));
        }
        Ok(bytes)
    }

    /// Frame end: retires staging buffers of submitted uploads and evicts least-recently-used
    /// images above the budget (not used since `keep_from_frame`); destruction waits for the
    /// GPU via the timeline.
    pub fn end_frame(&self, keep_from_frame: u64) {
        if let Ok(mut f) = self.in_flight.lock() {
            for b in f.drain(..) {
                self.gpu.retire(b);
            }
        }
        let ev = self.images.evict_to(self.budget, keep_from_frame);
        let bytes: u64 = ev.iter().map(|(_, e)| e.bytes).sum();
        self.counters.evicted(ev.len() as u64, bytes);
        if !ev.is_empty() {
            let gone: std::collections::HashSet<ImageKey> = ev.iter().map(|(k, _)| *k).collect();
            self.drop_raw_for(&gone);
            for (k, _) in self.views.entries() {
                if gone.contains(&k.0) {
                    if let Some(v) = self.views.remove(&k) {
                        self.gpu.retire(v);
                    }
                }
            }
        }
        for (_, e) in ev {
            self.gpu.retire(e);
        }
    }

    pub fn flush(&self, local: &mut LocalCounters) {
        self.counters.merge(local);
    }

    pub fn stats(&self) -> Snapshot {
        let bytes = self.images.bytes() + self.targets.bytes() + self.depths.bytes();
        self.counters.snapshot(
            bytes,
            self.images.len() + self.targets.len() + self.depths.len(),
            self.budget,
        )
    }

    /// The image of a cached texture key (diagnostics, tests).
    pub fn image_handle(&self, key: &ImageKey) -> Option<vk::Image> {
        self.images.peek(key, |e| e.value.obj.raw)
    }

    pub fn view_count(&self) -> usize {
        self.views.len()
    }
}

/// Buffer-to-image copies for the packed linear layout.
pub fn copy_regions(
    layout: &SurfaceLayout,
    aspect: vk::ImageAspectFlags,
) -> Vec<vk::BufferImageCopy> {
    let lin = layout.linear();
    let d = &layout.desc;
    lin.levels
        .iter()
        .enumerate()
        .map(|(l, lv)| {
            let (w, h, s) = d.mip_extent(l as u32);
            vk::BufferImageCopy {
                buffer_offset: lv.offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: aspect,
                    mip_level: l as u32,
                    base_array_layer: 0,
                    layer_count: if d.volume { 1 } else { s },
                },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D {
                    width: w,
                    height: h,
                    depth: if d.volume { s } else { 1 },
                },
            }
        })
        .collect()
}
