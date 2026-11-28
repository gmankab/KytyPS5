//! Offscreen colour targets and readback to CPU pixels.

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};

use crate::commands::{ColorAttachment, CommandPool, ImageTransition, LoadOp, MemoryDependency};
use crate::context::{Context, DeviceShared};
use crate::error::{VkError, VkResultExt};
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
        // SAFETY: the caller guarantees the GPU is done with the target (documented contract).
        unsafe {
            if self.view != vk::ImageView::null() {
                self.shared.device.destroy_image_view(self.view, None);
            }
            self.shared.device.destroy_image(self.image, None);
        }
        if let Some(a) = self.alloc.take() {
            let _ = self.shared.lock_allocator().free(a);
        }
    }
}
