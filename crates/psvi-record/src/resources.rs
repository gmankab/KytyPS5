//! Runtime resource table: plan [`ResourceId`]s, view ids and sampler ids -> Vulkan handles.
//!
//! Dense vectors indexed by id (no hashing on the hot path). The owner keeps the Vulkan objects
//! alive until the GPU is done with every submission that used them; the table only holds raw
//! handles plus the facts recording needs (sizes for range checks, formats for attachments).

use ash::vk;
use psvi_ir::plan::input::ResourceId;

/// A buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferEntry {
    pub raw: vk::Buffer,
    pub size: u64,
    /// CPU copy of the contents is readable (host-visible and written only by the host before
    /// submission; no GPU write to it in flight): indirect arguments in it are validated on the
    /// CPU unless an op of the frame writes the range (then they need the guard).
    pub host_readable: bool,
    /// Written only by PSVI's indirect guard ([`crate::guard`]): records in it are clamped and
    /// may be executed without CPU validation.
    pub guarded: bool,
}

/// One attachment view of an image: (mip, layer_base, layer_count) -> view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubView {
    pub mip: u8,
    pub layer_base: u16,
    pub layer_count: u16,
    pub view: vk::ImageView,
}

/// An image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageEntry {
    pub raw: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub mips: u8,
    pub layers: u16,
    pub samples: vk::SampleCountFlags,
    /// `VkImageAspectFlags` of the format (colour, or depth and/or stencil).
    pub aspects: u8,
    /// Attachment views (single mip, layer range). Searched linearly once per pass.
    pub views: Vec<SubView>,
}

impl ImageEntry {
    pub fn attachment_view(
        &self,
        mip: u8,
        layer_base: u16,
        layer_count: u16,
    ) -> Option<vk::ImageView> {
        self.views
            .iter()
            .find(|v| v.mip == mip && v.layer_base == layer_base && v.layer_count == layer_count)
            .map(|v| v.view)
    }
    pub fn mip_extent(&self, mip: u8) -> vk::Extent2D {
        vk::Extent2D {
            width: (self.extent.width >> mip).max(1),
            height: (self.extent.height >> mip).max(1),
        }
    }
}

/// A shader-visible view (descriptor use).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewEntry {
    pub raw: vk::ImageView,
    /// The image it views (for feedback checks and reports).
    pub image: ResourceId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Res {
    Buffer(BufferEntry),
    Image(Box<ImageEntry>),
}

/// The table.
#[derive(Default)]
pub struct ResourceTable {
    res: Vec<Option<Res>>,
    views: Vec<Option<ViewEntry>>,
    samplers: Vec<vk::Sampler>,
    /// The shared quad index buffer (u32 indices `4q + {0,1,2, 0,2,3}`), and how many quads it
    /// holds.
    pub quad_indices: Option<(vk::Buffer, u32)>,
    /// The image heap descriptor set (set 1), bound once per command buffer and layout.
    pub image_heap: Option<vk::DescriptorSet>,
}

impl ResourceTable {
    pub fn new() -> Self {
        Self::default()
    }

    fn slot(&mut self, id: ResourceId) -> &mut Option<Res> {
        let i = id as usize;
        if i >= self.res.len() {
            self.res.resize(i + 1, None);
        }
        &mut self.res[i]
    }

    pub fn set_buffer(&mut self, id: ResourceId, e: BufferEntry) {
        *self.slot(id) = Some(Res::Buffer(e));
    }
    pub fn set_image(&mut self, id: ResourceId, e: ImageEntry) {
        *self.slot(id) = Some(Res::Image(Box::new(e)));
    }
    pub fn remove(&mut self, id: ResourceId) {
        if let Some(s) = self.res.get_mut(id as usize) {
            *s = None;
        }
    }
    pub fn set_view(&mut self, id: u32, e: ViewEntry) {
        let i = id as usize;
        if i >= self.views.len() {
            self.views.resize(i + 1, None);
        }
        self.views[i] = Some(e);
    }
    /// Clears view slot `id` (its view was destroyed): a later use of the id finds no view.
    pub fn remove_view(&mut self, id: u32) {
        if let Some(s) = self.views.get_mut(id as usize) {
            *s = None;
        }
    }
    pub fn set_sampler(&mut self, id: u32, s: vk::Sampler) {
        let i = id as usize;
        if i >= self.samplers.len() {
            self.samplers.resize(i + 1, vk::Sampler::null());
        }
        self.samplers[i] = s;
    }

    #[inline]
    pub fn buffer(&self, id: ResourceId) -> Option<&BufferEntry> {
        match self.res.get(id as usize) {
            Some(Some(Res::Buffer(b))) => Some(b),
            _ => None,
        }
    }
    #[inline]
    pub fn image(&self, id: ResourceId) -> Option<&ImageEntry> {
        match self.res.get(id as usize) {
            Some(Some(Res::Image(i))) => Some(i),
            _ => None,
        }
    }
    #[inline]
    pub fn view(&self, id: u32) -> Option<&ViewEntry> {
        self.views.get(id as usize).and_then(Option::as_ref)
    }
    #[inline]
    pub fn sampler(&self, id: u32) -> Option<vk::Sampler> {
        self.samplers
            .get(id as usize)
            .copied()
            .filter(|s| *s != vk::Sampler::null())
    }
}
