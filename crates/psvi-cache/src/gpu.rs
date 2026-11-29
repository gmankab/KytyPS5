//! Raw Vulkan objects the caches own (images, views, samplers), destroyed on drop. `psvi-vk`
//! has no image/sampler API yet (see the requests in the crate docs), so these use the raw
//! `ash` device the context exposes. Every `unsafe` block states its contract.

use std::sync::Arc;

use ash::vk;
use psvi_vk::{Context, Timeline};

use crate::Error;

/// Device features the caches adapt to (the context does not report them yet; callers fill
/// this from what they enabled).
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceFeatures {
    pub sampler_anisotropy: bool,
    pub sampler_mirror_clamp_to_edge: bool,
    pub sampler_filter_minmax: bool,
    pub image_cube_array: bool,
    pub max_sampler_lod_bias: f32,
}

/// Shared device handle of a cache.
#[derive(Clone)]
pub struct Gpu {
    pub(crate) dev: Arc<ash::Device>,
    pub(crate) timeline: Arc<Timeline>,
    pub(crate) features: DeviceFeatures,
    /// Property flags of the device's memory types, by type index.
    pub(crate) memory_types: Arc<[vk::MemoryPropertyFlags]>,
}

impl Gpu {
    pub fn new(ctx: &Context, features: DeviceFeatures) -> Self {
        Self {
            dev: Arc::new(ctx.raw_device().clone()),
            timeline: Arc::clone(ctx.queue().timeline()),
            features,
            memory_types: ctx.memory_type_flags().into(),
        }
    }

    /// Drops `obj` once everything submitted so far has completed.
    pub fn retire(&self, obj: impl Send + 'static) {
        self.timeline
            .defer_until(self.timeline.last_submitted(), obj);
    }
}

pub(crate) fn vkerr(what: &str, e: vk::Result) -> Error {
    Error::Vulkan(format!("{what}: {e}"))
}

/// An image with its own memory allocation.
pub struct ImageObj {
    dev: Arc<ash::Device>,
    pub raw: vk::Image,
    memory: vk::DeviceMemory,
    pub format: vk::Format,
    pub bytes: u64,
}

/// What to create.
#[derive(Clone, Copy, Debug)]
pub struct ImageSpec {
    pub format: vk::Format,
    pub volume: bool,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub levels: u32,
    pub layers: u32,
    pub samples: u32,
    pub usage: vk::ImageUsageFlags,
    pub flags: vk::ImageCreateFlags,
}

impl ImageObj {
    pub fn new(gpu: &Gpu, s: &ImageSpec, name: &str) -> Result<Self, Error> {
        let samples = vk::SampleCountFlags::from_raw(s.samples.max(1));
        let ci = vk::ImageCreateInfo::default()
            .flags(s.flags)
            .image_type(if s.volume {
                vk::ImageType::TYPE_3D
            } else {
                vk::ImageType::TYPE_2D
            })
            .format(s.format)
            .extent(vk::Extent3D {
                width: s.width,
                height: s.height,
                depth: s.depth,
            })
            .mip_levels(s.levels)
            .array_layers(s.layers)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(s.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let dev = &gpu.dev;
        // SAFETY: valid device; create info is local and checked by the caller's derivation.
        let raw = unsafe { dev.create_image(&ci, None) }.map_err(|e| vkerr("vkCreateImage", e))?;
        // SAFETY: raw was created on this device.
        let req = unsafe { dev.get_image_memory_requirements(raw) };
        if req.memory_type_bits == 0 {
            // SAFETY: unused image.
            unsafe { dev.destroy_image(raw, None) };
            return Err(Error::Vulkan("image has no memory type".into()));
        }
        let type_index = psvi_vk::device_local_type_index(req.memory_type_bits, &gpu.memory_types);
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(type_index);
        // SAFETY: valid device; allocation size and type come from the requirements.
        let memory = match unsafe { dev.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused image.
                unsafe { dev.destroy_image(raw, None) };
                return Err(vkerr("vkAllocateMemory", e));
            }
        };
        // SAFETY: memory satisfies the image's requirements at offset 0.
        if let Err(e) = unsafe { dev.bind_image_memory(raw, memory, 0) } {
            // SAFETY: neither object is in use.
            unsafe {
                dev.destroy_image(raw, None);
                dev.free_memory(memory, None);
            }
            return Err(vkerr("vkBindImageMemory", e));
        }
        let _ = name;
        Ok(Self {
            dev: Arc::clone(dev),
            raw,
            memory,
            format: s.format,
            bytes: req.size,
        })
    }
}

impl Drop for ImageObj {
    fn drop(&mut self) {
        // SAFETY: owners drop images only through `Gpu::retire` (after the GPU finished) or
        // when nothing was ever recorded with them.
        unsafe {
            self.dev.destroy_image(self.raw, None);
            self.dev.free_memory(self.memory, None);
        }
    }
}

/// An image view; keeps its image alive.
pub struct ViewObj {
    dev: Arc<ash::Device>,
    pub raw: vk::ImageView,
    pub image: Arc<dyn Send + Sync>,
}

impl ViewObj {
    pub fn new(
        gpu: &Gpu,
        image: vk::Image,
        keep: Arc<dyn Send + Sync>,
        info: &vk::ImageViewCreateInfo<'_>,
    ) -> Result<Self, Error> {
        let ci = info.image(image);
        // SAFETY: the image is alive (held by `keep`), the create info is local.
        let raw = unsafe { gpu.dev.create_image_view(&ci, None) }
            .map_err(|e| vkerr("vkCreateImageView", e))?;
        Ok(Self {
            dev: Arc::clone(&gpu.dev),
            raw,
            image: keep,
        })
    }
}

impl Drop for ViewObj {
    fn drop(&mut self) {
        // SAFETY: as for images; the view is destroyed before its image (field order and the
        // `Arc` it holds).
        unsafe { self.dev.destroy_image_view(self.raw, None) };
    }
}

/// A sampler.
pub struct SamplerObj {
    dev: Arc<ash::Device>,
    pub raw: vk::Sampler,
}

impl SamplerObj {
    pub fn new(gpu: &Gpu, ci: &vk::SamplerCreateInfo<'_>) -> Result<Self, Error> {
        // SAFETY: valid device, local create info.
        let raw =
            unsafe { gpu.dev.create_sampler(ci, None) }.map_err(|e| vkerr("vkCreateSampler", e))?;
        Ok(Self {
            dev: Arc::clone(&gpu.dev),
            raw,
        })
    }
}

impl Drop for SamplerObj {
    fn drop(&mut self) {
        // SAFETY: as for images.
        unsafe { self.dev.destroy_sampler(self.raw, None) };
    }
}
