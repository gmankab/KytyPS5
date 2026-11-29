//! Images of any format/type through the wrapper's allocator ([`Image`], [`ImageView`]),
//! offscreen colour targets and readback to CPU pixels.

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};

use crate::commands::{ColorAttachment, CommandPool, ImageTransition, LoadOp, MemoryDependency};
use crate::context::{Context, DeviceContext, DeviceShared};
use crate::error::{VkError, VkResultExt};
use crate::format;
use crate::lifetime::Garbage;
use crate::memory::{Buffer, BufferDesc, MemoryClass};
use crate::queue::Batch;

/// A 2D colour image usable as attachment, transfer source/destination and sampled image.
pub struct OffscreenTarget {
    shared: Arc<DeviceShared>,
    image: vk::Image,
    view: vk::ImageView,
    alloc: Option<Allocation>,
    format: vk::Format,
    extent: vk::Extent2D,
}

/// Bytes per pixel of the formats the wrapper reads back.
fn bytes_per_pixel(f: vk::Format) -> Option<u64> {
    match f {
        vk::Format::R8G8B8A8_UNORM | vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
            Some(4)
        }
        vk::Format::R16G16B16A16_SFLOAT => Some(8),
        vk::Format::R32G32B32A32_SFLOAT => Some(16),
        _ => None,
    }
}

impl OffscreenTarget {
    /// Creates a target. Its initial layout is `UNDEFINED`.
    pub fn new(
        ctx: &Context,
        name: &str,
        format: vk::Format,
        extent: vk::Extent2D,
    ) -> Result<Self, VkError> {
        if bytes_per_pixel(format).is_none() {
            return Err(VkError::Unsupported(format!("offscreen format {format:?}")));
        }
        if extent.width == 0 || extent.height == 0 {
            return Err(VkError::Misuse("empty extent"));
        }
        let shared = Arc::clone(&ctx.shared);
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid device; local create info.
        let image = unsafe { shared.device.create_image(&ci, None) }.ctx("vkCreateImage")?;
        // SAFETY: image just created.
        let req = unsafe { shared.device.get_image_memory_requirements(image) };
        let alloc = shared.lock_allocator().allocate(&AllocationCreateDesc {
            name,
            requirements: req,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        });
        let alloc = match alloc {
            Ok(a) => a,
            Err(e) => {
                // SAFETY: unused image.
                unsafe { shared.device.destroy_image(image, None) };
                return Err(VkError::Allocation(e.to_string()));
            }
        };
        let mut t = Self {
            shared: Arc::clone(&shared),
            image,
            view: vk::ImageView::null(),
            alloc: Some(alloc),
            format,
            extent,
        };
        let a = t.alloc.as_ref().ok_or(VkError::Misuse("allocation"))?;
        // SAFETY: allocation satisfies the image's requirements.
        unsafe {
            shared
                .device
                .bind_image_memory(image, a.memory(), a.offset())
        }
        .ctx("vkBindImageMemory")?;
        let vci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: image is bound to memory.
        t.view = unsafe { shared.device.create_image_view(&vci, None) }.ctx("vkCreateImageView")?;
        shared.name(image, name);
        shared.name(t.view, &format!("{name}.view"));
        Ok(t)
    }

    #[must_use]
    pub fn image(&self) -> vk::Image {
        self.image
    }
    #[must_use]
    pub fn view(&self) -> vk::ImageView {
        self.view
    }
    #[must_use]
    pub fn format(&self) -> vk::Format {
        self.format
    }
    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }
    /// Tightly packed size in bytes.
    #[must_use]
    pub fn byte_size(&self) -> u64 {
        u64::from(self.extent.width)
            * u64::from(self.extent.height)
            * bytes_per_pixel(self.format).unwrap_or(4)
    }

    /// A colour attachment description for this target.
    #[must_use]
    pub fn attachment(&self, load: LoadOp) -> ColorAttachment {
        ColorAttachment {
            view: self.view,
            load,
            store: true,
        }
    }

    /// Transition helper: `UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL` (contents discarded).
    #[must_use]
    pub fn to_attachment_from_undefined(&self) -> ImageTransition {
        ImageTransition {
            image: self.image,
            old: vk::ImageLayout::UNDEFINED,
            new: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            dep: MemoryDependency {
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags2::COLOR_ATTACHMENT_READ,
            },
        }
    }

    /// Transition helper: `COLOR_ATTACHMENT_OPTIMAL -> TRANSFER_SRC_OPTIMAL` after rendering.
    #[must_use]
    pub fn attachment_to_transfer_src(&self) -> ImageTransition {
        ImageTransition {
            image: self.image,
            old: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            new: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dep: MemoryDependency {
                src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                dst_stage: vk::PipelineStageFlags2::COPY,
                dst_access: vk::AccessFlags2::TRANSFER_READ,
            },
        }
    }

    /// Reads the target back (blocking; a tool and test utility, not a steady-state path).
    /// `current` is the layout the target is in when the readback starts executing; the target is
    /// left in `TRANSFER_SRC_OPTIMAL`.
    pub fn readback(
        &self,
        ctx: &Context,
        pool: &mut CommandPool,
        current: vk::ImageLayout,
    ) -> Result<Vec<u8>, VkError> {
        let buf = Buffer::new(
            ctx,
            &BufferDesc {
                name: "psvi.readback",
                size: self.byte_size(),
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                class: MemoryClass::Readback,
            },
        )?;
        let mut r = pool.begin_primary()?;
        if current != vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
            r.transition_images(&[ImageTransition {
                image: self.image,
                old: current,
                new: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dep: MemoryDependency {
                    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    src_access: vk::AccessFlags2::MEMORY_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                },
            }]);
        }
        r.copy_target_to_buffer(self, &buf)?;
        r.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COPY,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::HOST,
            dst_access: vk::AccessFlags2::HOST_READ,
        });
        let list = r.finish()?;
        let v = ctx.queue().submit(Batch::new().with(list))?;
        ctx.queue().wait(v, Some(Duration::from_secs(30)))?;
        buf.read(0, self.byte_size())
    }
}

impl Drop for OffscreenTarget {
    fn drop(&mut self) {
        // Deferred until no recorded or in-flight work can use them.
        if self.view != vk::ImageView::null() {
            self.shared.retire(Garbage::ImageView(self.view));
        }
        self.shared
            .retire(Garbage::Image(self.image, self.alloc.take()));
    }
}

/// Image dimensionality. Arrays are expressed by `array_layers > 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageKind {
    D1,
    D2,
    D3,
    /// 2D, cube-compatible; `array_layers` must be a multiple of 6 (more than 6 = cube array).
    Cube,
}

/// How to create an [`Image`].
#[derive(Debug, Clone)]
pub struct ImageDesc<'a> {
    pub name: &'a str,
    pub kind: ImageKind,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
    /// Extra create flags (`MUTABLE_FORMAT`, `EXTENDED_USAGE`, `2D_ARRAY_COMPATIBLE`, ...);
    /// `CUBE_COMPATIBLE` is added for [`ImageKind::Cube`].
    pub flags: vk::ImageCreateFlags,
    pub tiling: vk::ImageTiling,
}

impl<'a> ImageDesc<'a> {
    /// A single-level, single-layer, single-sampled 2D image.
    #[must_use]
    pub fn new_2d(
        name: &'a str,
        format: vk::Format,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
    ) -> Self {
        Self {
            name,
            kind: ImageKind::D2,
            format,
            extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            flags: vk::ImageCreateFlags::empty(),
            tiling: vk::ImageTiling::OPTIMAL,
        }
    }
    #[must_use]
    pub fn kind(mut self, kind: ImageKind) -> Self {
        self.kind = kind;
        self
    }
    #[must_use]
    pub fn depth(mut self, depth: u32) -> Self {
        self.extent.depth = depth;
        self
    }
    #[must_use]
    pub fn mips(mut self, levels: u32) -> Self {
        self.mip_levels = levels;
        self
    }
    /// Full mip chain for the extent.
    #[must_use]
    pub fn full_mips(mut self) -> Self {
        self.mip_levels = full_mip_count(self.extent);
        self
    }
    #[must_use]
    pub fn layers(mut self, layers: u32) -> Self {
        self.array_layers = layers;
        self
    }
    #[must_use]
    pub fn samples(mut self, samples: vk::SampleCountFlags) -> Self {
        self.samples = samples;
        self
    }
    #[must_use]
    pub fn flags(mut self, flags: vk::ImageCreateFlags) -> Self {
        self.flags = flags;
        self
    }

    pub(crate) fn format_limits(&self, s: &DeviceShared) -> Option<format::ImageFormatLimits> {
        format::image_format_limits(
            s,
            self.format,
            self.vk_type(),
            self.tiling,
            self.usage,
            self.vk_flags(),
        )
    }

    fn vk_type(&self) -> vk::ImageType {
        match self.kind {
            ImageKind::D1 => vk::ImageType::TYPE_1D,
            ImageKind::D2 | ImageKind::Cube => vk::ImageType::TYPE_2D,
            ImageKind::D3 => vk::ImageType::TYPE_3D,
        }
    }
    fn vk_flags(&self) -> vk::ImageCreateFlags {
        if self.kind == ImageKind::Cube {
            self.flags | vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            self.flags
        }
    }
}

/// Memory for an optimal-tiling image in host memory ([`Image::new_host_memory`]): the memory
/// types of `type_bits` in heaps that are not device-local (system RAM). The CPU never maps
/// these images (contents go through transfer copies), so host visibility is not required:
/// NVIDIA allows optimal images in no host-visible type, only in its plain system-RAM type,
/// while RADV allows them in its host-visible GTT types (kept: the location as before).
/// Without such a type (all heaps device-local, UMA) the bits are left as they are.
fn host_image_location(shared: &DeviceShared, type_bits: &mut u32) -> MemoryLocation {
    // SAFETY: instance and physical device are valid for the device's lifetime.
    let mp = unsafe {
        shared
            .instance
            .get_physical_device_memory_properties(shared.physical)
    };
    let heaps = mp.memory_heaps_as_slice();
    let types = mp.memory_types_as_slice();
    let system: u32 = types
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            heaps
                .get(t.heap_index as usize)
                .is_some_and(|h| !h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        })
        .fold(0, |m, (i, _)| m | (1 << i));
    if *type_bits & system == 0 {
        return MemoryLocation::GpuToCpu;
    }
    *type_bits &= system;
    let host_visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mappable = types
        .iter()
        .enumerate()
        .any(|(i, t)| *type_bits & (1 << i) != 0 && t.property_flags.contains(host_visible));
    if mappable {
        MemoryLocation::GpuToCpu
    } else {
        MemoryLocation::Unknown
    }
}

/// Number of levels of a full mip chain.
#[must_use]
pub fn full_mip_count(e: vk::Extent3D) -> u32 {
    let m = e.width.max(e.height).max(e.depth).max(1);
    32 - m.leading_zeros()
}

/// Extent of mip `level` (each axis halved, at least 1).
pub fn mip_extent(e: vk::Extent3D, level: u32) -> vk::Extent3D {
    let f = |x: u32| x.checked_shr(level).unwrap_or(0).max(1);
    vk::Extent3D {
        width: f(e.width),
        height: f(e.height),
        depth: f(e.depth),
    }
}

/// An image with its memory (or a swapchain image, not owned). Destruction is deferred until
/// the GPU can no longer use it ([`crate::lifetime`]).
pub struct Image {
    shared: Arc<DeviceShared>,
    raw: vk::Image,
    alloc: Option<Allocation>,
    owned: bool,
    kind: ImageKind,
    format: vk::Format,
    extent: vk::Extent3D,
    mip_levels: u32,
    array_layers: u32,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
    aspects: vk::ImageAspectFlags,
    bytes: u64,
}

impl Image {
    /// Creates an image in device-local memory (host-visible for `LINEAR` tiling). Checked
    /// against the device's image-format limits first, so unsupported combinations return
    /// [`VkError::Unsupported`] instead of reaching the driver.
    pub fn new(ctx: &impl DeviceContext, d: &ImageDesc<'_>) -> Result<Self, VkError> {
        Self::new_at(ctx, d, false)
    }

    /// [`Self::new`] with an optimal-tiling image in host memory (system RAM the GPU reads over
    /// the bus) instead of device-local memory: for sampled textures beyond a VRAM budget.
    /// Slower to sample, identical contents.
    pub fn new_host_memory(ctx: &impl DeviceContext, d: &ImageDesc<'_>) -> Result<Self, VkError> {
        Self::new_at(ctx, d, true)
    }

    fn new_at(ctx: &impl DeviceContext, d: &ImageDesc<'_>, host: bool) -> Result<Self, VkError> {
        let shared = ctx.shared();
        let e = d.extent;
        if e.width == 0 || e.height == 0 || e.depth == 0 || d.mip_levels == 0 || d.array_layers == 0
        {
            return Err(VkError::Misuse(
                "image with an empty extent, level or layer count",
            ));
        }
        let shape_ok = match d.kind {
            ImageKind::D1 => e.height == 1 && e.depth == 1,
            ImageKind::D2 => e.depth == 1,
            ImageKind::D3 => d.array_layers == 1,
            ImageKind::Cube => e.depth == 1 && e.width == e.height && d.array_layers % 6 == 0,
        };
        if !shape_ok {
            return Err(VkError::Misuse("image extent/layers do not fit its kind"));
        }
        if d.mip_levels > full_mip_count(e) {
            return Err(VkError::Misuse("more mip levels than the extent allows"));
        }
        if d.kind == ImageKind::Cube && d.array_layers > 6 && !shared.caps.enabled.image_cube_array
        {
            return Err(VkError::Unsupported("cube arrays (imageCubeArray)".into()));
        }
        let lim = d.format_limits(shared).ok_or_else(|| {
            VkError::Unsupported(format!(
                "image {:?} {:?} usage {:?} tiling {:?}",
                d.format, d.kind, d.usage, d.tiling
            ))
        })?;
        if e.width > lim.max_extent[0]
            || e.height > lim.max_extent[1]
            || e.depth > lim.max_extent[2]
            || d.mip_levels > lim.max_mip_levels
            || d.array_layers > lim.max_array_layers
            || (lim.sample_counts & d.samples.as_raw()) == 0
        {
            return Err(VkError::Unsupported(format!(
                "image {:?} {}x{}x{} mips {} layers {} samples {:?} exceeds {lim:?}",
                d.format, e.width, e.height, e.depth, d.mip_levels, d.array_layers, d.samples
            )));
        }
        let ci = vk::ImageCreateInfo::default()
            .flags(d.vk_flags())
            .image_type(d.vk_type())
            .format(d.format)
            .extent(e)
            .mip_levels(d.mip_levels)
            .array_layers(d.array_layers)
            .samples(d.samples)
            .tiling(d.tiling)
            .usage(d.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid device; create info is a local and was checked against the limits.
        let raw = unsafe { shared.device.create_image(&ci, None) }.ctx("vkCreateImage")?;
        // SAFETY: raw was just created on this device.
        let mut req = unsafe { shared.device.get_image_memory_requirements(raw) };
        let linear = d.tiling == vk::ImageTiling::LINEAR;
        let bits0 = req.memory_type_bits;
        let location = if linear {
            MemoryLocation::CpuToGpu
        } else if host {
            host_image_location(shared, &mut req.memory_type_bits)
        } else {
            MemoryLocation::GpuOnly
        };
        let alloc = shared.lock_allocator().allocate(&AllocationCreateDesc {
            name: d.name,
            requirements: req,
            location,
            linear,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        });
        let alloc = match alloc {
            Ok(a) => a,
            Err(err) => {
                // SAFETY: unused image.
                unsafe { shared.device.destroy_image(raw, None) };
                return Err(VkError::Allocation(err.to_string()));
            }
        };
        if host && !linear && std::env::var("PSVI_VK_HOST_IMAGE_LOG").as_deref() == Ok("1") {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                eprintln!(
                    "[psvi-vk] host image {:?} {}x{} {} bytes: type bits {bits0:#b}, {:#b} after restriction, location {location:?}, memory {:?}",
                    d.format, e.width, e.height, req.size, req.memory_type_bits, alloc.memory_properties()
                );
            }
        }
        // SAFETY: the allocation satisfies `req`; memory and offset come from the allocator.
        let bound = unsafe {
            shared
                .device
                .bind_image_memory(raw, alloc.memory(), alloc.offset())
        };
        let img = Self {
            shared: Arc::clone(shared),
            raw,
            alloc: Some(alloc),
            owned: true,
            kind: d.kind,
            format: d.format,
            extent: e,
            mip_levels: d.mip_levels,
            array_layers: d.array_layers,
            samples: d.samples,
            usage: d.usage,
            aspects: format::aspects_of(d.format),
            bytes: req.size,
        };
        bound.ctx("vkBindImageMemory")?;
        shared.name(raw, d.name);
        Ok(img)
    }

    /// Wraps an image the wrapper does not own (swapchain images).
    pub(crate) fn external(
        shared: &Arc<DeviceShared>,
        raw: vk::Image,
        format: vk::Format,
        extent: vk::Extent2D,
        usage: vk::ImageUsageFlags,
    ) -> Self {
        Self {
            shared: Arc::clone(shared),
            raw,
            alloc: None,
            owned: false,
            kind: ImageKind::D2,
            format,
            extent: vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            aspects: vk::ImageAspectFlags::COLOR,
            bytes: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn raw(&self) -> vk::Image {
        self.raw
    }
    #[must_use]
    pub fn kind(&self) -> ImageKind {
        self.kind
    }
    #[must_use]
    pub fn format(&self) -> vk::Format {
        self.format
    }
    pub fn extent(&self) -> vk::Extent3D {
        self.extent
    }
    #[must_use]
    pub fn mip_levels(&self) -> u32 {
        self.mip_levels
    }
    #[must_use]
    pub fn array_layers(&self) -> u32 {
        self.array_layers
    }
    #[must_use]
    pub fn samples(&self) -> vk::SampleCountFlags {
        self.samples
    }
    #[must_use]
    pub fn usage(&self) -> vk::ImageUsageFlags {
        self.usage
    }
    /// The format's aspects (colour, depth, stencil).
    #[must_use]
    pub fn aspects(&self) -> vk::ImageAspectFlags {
        self.aspects
    }
    /// Size of the memory the image occupies.
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        self.bytes
    }
    /// Extent of a mip level.
    pub fn mip_extent(&self, level: u32) -> vk::Extent3D {
        mip_extent(self.extent, level)
    }
    /// All levels and layers, all aspects.
    pub fn full_range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: self.aspects,
            base_mip_level: 0,
            level_count: self.mip_levels,
            base_array_layer: 0,
            layer_count: self.array_layers,
        }
    }
    /// One level, all layers, the given aspect.
    pub fn layers_of(&self, mip: u32, aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: mip,
            base_array_layer: 0,
            layer_count: self.array_layers,
        }
    }

    pub(crate) fn check_range(&self, r: &vk::ImageSubresourceRange) -> Result<(), VkError> {
        let lv = if r.level_count == vk::REMAINING_MIP_LEVELS {
            self.mip_levels.saturating_sub(r.base_mip_level)
        } else {
            r.level_count
        };
        let ly = if r.layer_count == vk::REMAINING_ARRAY_LAYERS {
            self.array_layers.saturating_sub(r.base_array_layer)
        } else {
            r.layer_count
        };
        if lv == 0
            || ly == 0
            || r.base_mip_level
                .checked_add(lv)
                .is_none_or(|x| x > self.mip_levels)
            || r.base_array_layer
                .checked_add(ly)
                .is_none_or(|x| x > self.array_layers)
            || r.aspect_mask.is_empty()
            || !self.aspects.contains(r.aspect_mask)
        {
            return Err(VkError::Misuse("image subresource range outside the image"));
        }
        Ok(())
    }

    pub(crate) fn check_layers(&self, l: &vk::ImageSubresourceLayers) -> Result<(), VkError> {
        self.check_range(&vk::ImageSubresourceRange {
            aspect_mask: l.aspect_mask,
            base_mip_level: l.mip_level,
            level_count: 1,
            base_array_layer: l.base_array_layer,
            layer_count: l.layer_count,
        })
    }

    /// Checks that `offset + extent` lies inside mip `mip` (block-aligned except at the edge).
    pub(crate) fn check_region(
        &self,
        mip: u32,
        offset: vk::Offset3D,
        extent: vk::Extent3D,
    ) -> Result<(), VkError> {
        let m = self.mip_extent(mip);
        let fits = |o: i32, e: u32, max: u32| {
            o >= 0 && u64::from(o as u32) + u64::from(e) <= u64::from(max) && e > 0
        };
        if !fits(offset.x, extent.width, m.width)
            || !fits(offset.y, extent.height, m.height)
            || !fits(offset.z, extent.depth, m.depth)
        {
            return Err(VkError::Misuse("image region outside the mip level"));
        }
        Ok(())
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        if self.owned {
            self.shared
                .retire(Garbage::Image(self.raw, self.alloc.take()));
        }
    }
}

/// How to create an [`ImageView`]. `None` fields are derived from the image.
#[derive(Debug, Clone, Copy, Default)]
pub struct ViewDesc {
    pub view_type: Option<vk::ImageViewType>,
    pub format: Option<vk::Format>,
    pub components: vk::ComponentMapping,
    pub range: Option<vk::ImageSubresourceRange>,
    /// The view's usage, a subset of the image's (`VkImageViewUsageCreateInfo`); `None` = the
    /// image's usage. Needed for e.g. an sRGB attachment view of a storage-capable UNORM image.
    pub usage: Option<vk::ImageUsageFlags>,
}

/// An image view; keeps its image alive.
pub struct ImageView {
    shared: Arc<DeviceShared>,
    raw: vk::ImageView,
    image: Arc<Image>,
    view_type: vk::ImageViewType,
    format: vk::Format,
    range: vk::ImageSubresourceRange,
}

impl ImageView {
    /// Creates a view. The default type is the image's natural one (`1D`/`2D`/`3D`/`CUBE`, the
    /// `_ARRAY` variant with more than one layer, or more than six for cubes).
    pub fn new(
        ctx: &impl DeviceContext,
        image: &Arc<Image>,
        d: &ViewDesc,
    ) -> Result<Self, VkError> {
        let shared = ctx.shared();
        let range = d.range.unwrap_or_else(|| {
            let mut r = image.full_range();
            // Sampled views of depth/stencil images use one aspect.
            if r.aspect_mask.contains(vk::ImageAspectFlags::DEPTH) {
                r.aspect_mask = vk::ImageAspectFlags::DEPTH;
            }
            r
        });
        image.check_range(&range)?;
        let layers = if range.layer_count == vk::REMAINING_ARRAY_LAYERS {
            image.array_layers - range.base_array_layer
        } else {
            range.layer_count
        };
        let view_type = d.view_type.unwrap_or(match (image.kind, layers) {
            (ImageKind::D1, 1) => vk::ImageViewType::TYPE_1D,
            (ImageKind::D1, _) => vk::ImageViewType::TYPE_1D_ARRAY,
            (ImageKind::D2, 1) => vk::ImageViewType::TYPE_2D,
            (ImageKind::D2, _) => vk::ImageViewType::TYPE_2D_ARRAY,
            (ImageKind::D3, _) => vk::ImageViewType::TYPE_3D,
            (ImageKind::Cube, 6) => vk::ImageViewType::CUBE,
            (ImageKind::Cube, n) if n % 6 == 0 => vk::ImageViewType::CUBE_ARRAY,
            (ImageKind::Cube, 1) => vk::ImageViewType::TYPE_2D,
            (ImageKind::Cube, _) => vk::ImageViewType::TYPE_2D_ARRAY,
        });
        if view_type == vk::ImageViewType::CUBE_ARRAY && !shared.caps.enabled.image_cube_array {
            return Err(VkError::Unsupported(
                "cube-array views (imageCubeArray)".into(),
            ));
        }
        let format = d.format.unwrap_or(image.format);
        let mut usage_ci =
            vk::ImageViewUsageCreateInfo::default().usage(d.usage.unwrap_or_default());
        let mut ci = vk::ImageViewCreateInfo::default()
            .image(image.raw)
            .view_type(view_type)
            .format(format)
            .components(d.components)
            .subresource_range(range);
        if d.usage.is_some() {
            ci = ci.push_next(&mut usage_ci);
        }
        // SAFETY: the image is alive (held by the view) and bound to memory; the range was
        // checked against it.
        let raw = unsafe { shared.device.create_image_view(&ci, None) }.ctx("vkCreateImageView")?;
        Ok(Self {
            shared: Arc::clone(shared),
            raw,
            image: Arc::clone(image),
            view_type,
            format,
            range,
        })
    }

    #[inline]
    #[must_use]
    pub fn raw(&self) -> vk::ImageView {
        self.raw
    }
    #[must_use]
    pub fn image(&self) -> &Arc<Image> {
        &self.image
    }
    #[must_use]
    pub fn view_type(&self) -> vk::ImageViewType {
        self.view_type
    }
    #[must_use]
    pub fn format(&self) -> vk::Format {
        self.format
    }
    pub fn range(&self) -> vk::ImageSubresourceRange {
        self.range
    }
    /// Extent of the view's first level (attachment size).
    pub fn extent(&self) -> vk::Extent2D {
        let e = self.image.mip_extent(self.range.base_mip_level);
        vk::Extent2D {
            width: e.width,
            height: e.height,
        }
    }
}

impl Drop for ImageView {
    fn drop(&mut self) {
        self.shared.retire(Garbage::ImageView(self.raw));
    }
}
