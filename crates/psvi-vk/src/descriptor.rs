//! Descriptor-set layouts, pools and sets as plain builders, and the typed [`Descriptor`]
//! used by set updates and push descriptors.
//!
//! [`Descriptor`] borrows the wrapper objects it names, so a descriptor can only be written or
//! pushed while the object is alive; deferred destruction ([`crate::lifetime`]) keeps it alive
//! until the GPU is done.

use std::sync::Arc;

use ash::vk;

use crate::caps::Capabilities;
use crate::context::{DeviceContext, DeviceShared};
use crate::error::{VkError, VkResultExt};
use crate::image::ImageView;
use crate::lifetime::Garbage;
use crate::memory::Buffer;
use crate::sampler::Sampler;

/// One binding of a set layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindingDesc {
    pub binding: u32,
    pub ty: vk::DescriptorType,
    pub count: u32,
    pub stages: vk::ShaderStageFlags,
    /// `PARTIALLY_BOUND`, `UPDATE_AFTER_BIND`, `VARIABLE_DESCRIPTOR_COUNT`,
    /// `UPDATE_UNUSED_WHILE_PENDING`.
    pub flags: vk::DescriptorBindingFlags,
}

impl BindingDesc {
    #[must_use]
    pub fn new(binding: u32, ty: vk::DescriptorType, stages: vk::ShaderStageFlags) -> Self {
        Self {
            binding,
            ty,
            count: 1,
            stages,
            flags: vk::DescriptorBindingFlags::empty(),
        }
    }
    #[must_use]
    pub fn count(mut self, n: u32) -> Self {
        self.count = n;
        self
    }
    #[must_use]
    pub fn flags(mut self, f: vk::DescriptorBindingFlags) -> Self {
        self.flags = f;
        self
    }
    /// A bindless array: partially bound, update-after-bind, updatable while pending.
    #[must_use]
    pub fn bindless(mut self, n: u32) -> Self {
        self.count = n;
        self.flags = vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
        self
    }
}

/// How a set layout is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetLayoutKind {
    /// Allocated from a normal pool.
    Normal,
    /// Push descriptors (`vkCmdPushDescriptorSetKHR`), no pool.
    Push,
    /// Allocated from an update-after-bind pool (bindless heaps).
    UpdateAfterBind,
}

/// A descriptor-set layout.
pub struct DescriptorSetLayout {
    shared: Arc<DeviceShared>,
    raw: vk::DescriptorSetLayout,
    kind: SetLayoutKind,
    bindings: Vec<BindingDesc>,
}

fn check_uab(c: &Capabilities, b: &BindingDesc) -> Result<(), VkError> {
    if !b
        .flags
        .contains(vk::DescriptorBindingFlags::UPDATE_AFTER_BIND)
    {
        return Ok(());
    }
    let f = &c.enabled;
    let ok = match b.ty {
        vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
            f.sampled_image_update_after_bind
        }
        vk::DescriptorType::STORAGE_IMAGE => f.storage_image_update_after_bind,
        vk::DescriptorType::UNIFORM_BUFFER => f.uniform_buffer_update_after_bind,
        vk::DescriptorType::STORAGE_BUFFER => f.storage_buffer_update_after_bind,
        vk::DescriptorType::SAMPLER => true,
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(VkError::Unsupported(format!(
            "update-after-bind for {:?}",
            b.ty
        )))
    }
}

impl DescriptorSetLayout {
    pub fn new(
        ctx: &impl DeviceContext,
        name: &str,
        kind: SetLayoutKind,
        bindings: &[BindingDesc],
    ) -> Result<Self, VkError> {
        let shared = ctx.shared();
        let c = &shared.caps;
        let mut seen = std::collections::HashSet::new();
        for b in bindings {
            if !seen.insert(b.binding) {
                return Err(VkError::Misuse("duplicate binding in a set layout"));
            }
            if kind == SetLayoutKind::Push && !b.flags.is_empty() {
                return Err(VkError::Misuse(
                    "push-descriptor bindings take no binding flags",
                ));
            }
            if b.flags
                .contains(vk::DescriptorBindingFlags::UPDATE_AFTER_BIND)
                && kind != SetLayoutKind::UpdateAfterBind
            {
                return Err(VkError::Misuse(
                    "UPDATE_AFTER_BIND bindings need SetLayoutKind::UpdateAfterBind",
                ));
            }
            if b.flags
                .contains(vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT)
                && !c.enabled.variable_descriptor_count
            {
                return Err(VkError::Unsupported("variable descriptor counts".into()));
            }
            if b.flags
                .contains(vk::DescriptorBindingFlags::PARTIALLY_BOUND)
                && !c.enabled.descriptor_binding_partially_bound
            {
                return Err(VkError::Unsupported("partially bound descriptors".into()));
            }
            check_uab(c, b)?;
        }
        if kind == SetLayoutKind::Push {
            let n: u64 = bindings.iter().map(|b| u64::from(b.count)).sum();
            if n > u64::from(c.limits.max_push_descriptors) {
                return Err(VkError::Unsupported(format!(
                    "{n} push descriptors > {}",
                    c.limits.max_push_descriptors
                )));
            }
        }
        let vk_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = bindings
            .iter()
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b.binding)
                    .descriptor_type(b.ty)
                    .descriptor_count(b.count)
                    .stage_flags(b.stages)
            })
            .collect();
        let flags: Vec<vk::DescriptorBindingFlags> = bindings.iter().map(|b| b.flags).collect();
        let mut bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let mut ci = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&vk_bindings)
            .flags(match kind {
                SetLayoutKind::Normal => vk::DescriptorSetLayoutCreateFlags::empty(),
                SetLayoutKind::Push => vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR,
                SetLayoutKind::UpdateAfterBind => {
                    vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL
                }
            });
        if flags.iter().any(|f| !f.is_empty()) {
            ci = ci.push_next(&mut bf);
        }
        // SAFETY: valid device; create info and its arrays are locals; flags were checked
        // against the enabled features.
        let raw = unsafe { shared.device.create_descriptor_set_layout(&ci, None) }
            .ctx("vkCreateDescriptorSetLayout")?;
        shared.name(raw, name);
        Ok(Self {
            shared: Arc::clone(shared),
            raw,
            kind,
            bindings: bindings.to_vec(),
        })
    }

    #[inline]
    #[must_use]
    pub fn raw(&self) -> vk::DescriptorSetLayout {
        self.raw
    }
    #[must_use]
    pub fn kind(&self) -> SetLayoutKind {
        self.kind
    }
    #[must_use]
    pub fn bindings(&self) -> &[BindingDesc] {
        &self.bindings
    }
}

impl Drop for DescriptorSetLayout {
    fn drop(&mut self) {
        self.shared.retire(Garbage::DescriptorSetLayout(self.raw));
    }
}

/// What a descriptor points at.
#[derive(Clone, Copy)]
pub enum DescriptorResource<'a> {
    UniformBuffer {
        buffer: &'a Buffer,
        offset: u64,
        range: u64,
    },
    StorageBuffer {
        buffer: &'a Buffer,
        offset: u64,
        range: u64,
    },
    SampledImage {
        view: &'a ImageView,
        layout: vk::ImageLayout,
    },
    StorageImage {
        view: &'a ImageView,
        layout: vk::ImageLayout,
    },
    Sampler(&'a Sampler),
    CombinedImageSampler {
        view: &'a ImageView,
        layout: vk::ImageLayout,
        sampler: &'a Sampler,
    },
}

/// One descriptor write: binding, array element, resource.
#[derive(Clone, Copy)]
pub struct Descriptor<'a> {
    pub binding: u32,
    pub array_element: u32,
    pub resource: DescriptorResource<'a>,
}

impl<'a> Descriptor<'a> {
    /// A uniform buffer range (`range` may be `vk::WHOLE_SIZE`).
    #[inline]
    #[must_use]
    pub fn uniform(binding: u32, buffer: &'a Buffer, offset: u64, range: u64) -> Self {
        Self {
            binding,
            array_element: 0,
            resource: DescriptorResource::UniformBuffer {
                buffer,
                offset,
                range,
            },
        }
    }
    /// A storage buffer range.
    #[inline]
    #[must_use]
    pub fn storage(binding: u32, buffer: &'a Buffer, offset: u64, range: u64) -> Self {
        Self {
            binding,
            array_element: 0,
            resource: DescriptorResource::StorageBuffer {
                buffer,
                offset,
                range,
            },
        }
    }
    #[inline]
    #[must_use]
    pub fn sampled(binding: u32, view: &'a ImageView, layout: vk::ImageLayout) -> Self {
        Self {
            binding,
            array_element: 0,
            resource: DescriptorResource::SampledImage { view, layout },
        }
    }
    #[inline]
    #[must_use]
    pub fn storage_image(binding: u32, view: &'a ImageView, layout: vk::ImageLayout) -> Self {
        Self {
            binding,
            array_element: 0,
            resource: DescriptorResource::StorageImage { view, layout },
        }
    }
    #[inline]
    #[must_use]
    pub fn sampler(binding: u32, sampler: &'a Sampler) -> Self {
        Self {
            binding,
            array_element: 0,
            resource: DescriptorResource::Sampler(sampler),
        }
    }
    #[inline]
    #[must_use]
    pub fn combined(
        binding: u32,
        view: &'a ImageView,
        layout: vk::ImageLayout,
        sampler: &'a Sampler,
    ) -> Self {
        Self {
            binding,
            array_element: 0,
            resource: DescriptorResource::CombinedImageSampler {
                view,
                layout,
                sampler,
            },
        }
    }
    /// Array element (bindless heaps).
    #[inline]
    #[must_use]
    pub fn at(mut self, element: u32) -> Self {
        self.array_element = element;
        self
    }

    #[inline]
    pub(crate) fn ty(&self) -> vk::DescriptorType {
        match self.resource {
            DescriptorResource::UniformBuffer { .. } => vk::DescriptorType::UNIFORM_BUFFER,
            DescriptorResource::StorageBuffer { .. } => vk::DescriptorType::STORAGE_BUFFER,
            DescriptorResource::SampledImage { .. } => vk::DescriptorType::SAMPLED_IMAGE,
            DescriptorResource::StorageImage { .. } => vk::DescriptorType::STORAGE_IMAGE,
            DescriptorResource::Sampler(_) => vk::DescriptorType::SAMPLER,
            DescriptorResource::CombinedImageSampler { .. } => {
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            }
        }
    }

    /// Buffer range check (bounds and offset alignment); O(1).
    #[inline]
    pub(crate) fn check(&self, c: &Capabilities) -> Result<(), VkError> {
        let (buffer, offset, range, align) = match self.resource {
            DescriptorResource::UniformBuffer {
                buffer,
                offset,
                range,
            } => (
                buffer,
                offset,
                range,
                c.limits.min_uniform_buffer_offset_alignment,
            ),
            DescriptorResource::StorageBuffer {
                buffer,
                offset,
                range,
            } => (
                buffer,
                offset,
                range,
                c.limits.min_storage_buffer_offset_alignment,
            ),
            _ => return Ok(()),
        };
        let len = if range == vk::WHOLE_SIZE {
            buffer.size().saturating_sub(offset).max(1)
        } else {
            range
        };
        if range == 0
            || offset.checked_add(len).is_none_or(|e| e > buffer.size())
            || offset % align.max(1) != 0
        {
            return Err(VkError::OutOfBounds {
                what: "descriptor buffer range",
                offset,
                len,
                size: buffer.size(),
            });
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn buffer_info(&self) -> vk::DescriptorBufferInfo {
        match self.resource {
            DescriptorResource::UniformBuffer {
                buffer,
                offset,
                range,
            }
            | DescriptorResource::StorageBuffer {
                buffer,
                offset,
                range,
            } => vk::DescriptorBufferInfo {
                buffer: buffer.raw(),
                offset,
                range,
            },
            _ => vk::DescriptorBufferInfo::default(),
        }
    }

    #[inline]
    pub(crate) fn image_info(&self) -> vk::DescriptorImageInfo {
        match self.resource {
            DescriptorResource::SampledImage { view, layout }
            | DescriptorResource::StorageImage { view, layout } => vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: view.raw(),
                image_layout: layout,
            },
            DescriptorResource::Sampler(s) => vk::DescriptorImageInfo {
                sampler: s.raw(),
                image_view: vk::ImageView::null(),
                image_layout: vk::ImageLayout::UNDEFINED,
            },
            DescriptorResource::CombinedImageSampler {
                view,
                layout,
                sampler,
            } => vk::DescriptorImageInfo {
                sampler: sampler.raw(),
                image_view: view.raw(),
                image_layout: layout,
            },
            _ => vk::DescriptorImageInfo::default(),
        }
    }

    #[inline]
    pub(crate) fn is_buffer(&self) -> bool {
        matches!(
            self.resource,
            DescriptorResource::UniformBuffer { .. } | DescriptorResource::StorageBuffer { .. }
        )
    }
}

/// Builds the write structs for `d` into caller-provided info slots (one per descriptor).
#[inline]
pub(crate) fn make_write<'a>(
    d: &Descriptor<'_>,
    bi: &'a vk::DescriptorBufferInfo,
    ii: &'a vk::DescriptorImageInfo,
) -> vk::WriteDescriptorSet<'a> {
    let w = vk::WriteDescriptorSet::default()
        .dst_binding(d.binding)
        .dst_array_element(d.array_element)
        .descriptor_type(d.ty());
    if d.is_buffer() {
        w.buffer_info(std::slice::from_ref(bi))
    } else {
        w.image_info(std::slice::from_ref(ii))
    }
}

struct PoolInner {
    shared: Arc<DeviceShared>,
    raw: vk::DescriptorPool,
}

impl Drop for PoolInner {
    fn drop(&mut self) {
        // Sets of the pool die with it; deferred like every other object.
        self.shared.retire(Garbage::DescriptorPool(self.raw));
    }
}

/// A descriptor pool. Sets keep the pool alive; the pool is destroyed (freeing its sets) after
/// the last set is dropped and the GPU is done.
pub struct DescriptorPool {
    inner: Arc<PoolInner>,
    update_after_bind: bool,
    lock: std::sync::Mutex<()>,
}

impl DescriptorPool {
    /// Creates a pool for `max_sets` sets with the given descriptor counts. `update_after_bind`
    /// pools serve [`SetLayoutKind::UpdateAfterBind`] layouts.
    pub fn new(
        ctx: &impl DeviceContext,
        name: &str,
        max_sets: u32,
        sizes: &[vk::DescriptorPoolSize],
        update_after_bind: bool,
    ) -> Result<Self, VkError> {
        let shared = ctx.shared();
        if max_sets == 0 || sizes.is_empty() {
            return Err(VkError::Misuse("empty descriptor pool"));
        }
        let ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(max_sets)
            .pool_sizes(sizes)
            .flags(if update_after_bind {
                vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND
            } else {
                vk::DescriptorPoolCreateFlags::empty()
            });
        // SAFETY: valid device; create info is a local.
        let raw = unsafe { shared.device.create_descriptor_pool(&ci, None) }
            .ctx("vkCreateDescriptorPool")?;
        shared.name(raw, name);
        Ok(Self {
            inner: Arc::new(PoolInner {
                shared: Arc::clone(shared),
                raw,
            }),
            update_after_bind,
            lock: std::sync::Mutex::new(()),
        })
    }

    /// Allocates a set. `variable_count` sizes a `VARIABLE_DESCRIPTOR_COUNT` last binding.
    pub fn allocate(
        &self,
        layout: &Arc<DescriptorSetLayout>,
        variable_count: Option<u32>,
    ) -> Result<DescriptorSet, VkError> {
        match (layout.kind, self.update_after_bind) {
            (SetLayoutKind::Push, _) => {
                return Err(VkError::Misuse("push-descriptor layouts are not allocated"));
            }
            (SetLayoutKind::UpdateAfterBind, false) | (SetLayoutKind::Normal, true) => {
                return Err(VkError::Misuse(
                    "update-after-bind layouts need an update-after-bind pool (and only those)",
                ));
            }
            _ => {}
        }
        let layouts = [layout.raw];
        let counts = [variable_count.unwrap_or(0)];
        let mut vc = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
            .descriptor_counts(&counts);
        let mut ai = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.inner.raw)
            .set_layouts(&layouts);
        if variable_count.is_some() {
            ai = ai.push_next(&mut vc);
        }
        let _g = match self.lock.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        // SAFETY: pool access is serialised by the lock (pools need external synchronisation);
        // the layout is alive; arrays are locals.
        let sets = unsafe { self.inner.shared.device.allocate_descriptor_sets(&ai) }
            .ctx("vkAllocateDescriptorSets")?;
        let raw = sets
            .first()
            .copied()
            .ok_or(VkError::Misuse("no set returned"))?;
        Ok(DescriptorSet {
            raw,
            layout: Arc::clone(layout),
            _pool: Arc::clone(&self.inner),
        })
    }
}

/// A descriptor set; keeps its pool and layout alive.
pub struct DescriptorSet {
    raw: vk::DescriptorSet,
    layout: Arc<DescriptorSetLayout>,
    _pool: Arc<PoolInner>,
}

impl DescriptorSet {
    #[inline]
    #[must_use]
    pub fn raw(&self) -> vk::DescriptorSet {
        self.raw
    }
    #[must_use]
    pub fn layout(&self) -> &Arc<DescriptorSetLayout> {
        &self.layout
    }

    /// Writes descriptors (`vkUpdateDescriptorSets`). Bindings must exist in the layout with
    /// the matching type and the element inside the binding's count (checked). Normal sets must
    /// not be in use by pending work; update-after-bind bindings may be.
    pub fn write(&self, ds: &[Descriptor<'_>]) -> Result<(), VkError> {
        let c = &self.layout.shared.caps;
        for d in ds {
            d.check(c)?;
            let b = self
                .layout
                .bindings
                .iter()
                .find(|b| b.binding == d.binding)
                .ok_or(VkError::Misuse("descriptor binding not in the set layout"))?;
            if b.ty != d.ty() || d.array_element >= b.count {
                return Err(VkError::Misuse(
                    "descriptor type or array element does not match the layout",
                ));
            }
        }
        let bis: Vec<vk::DescriptorBufferInfo> = ds.iter().map(Descriptor::buffer_info).collect();
        let iis: Vec<vk::DescriptorImageInfo> = ds.iter().map(Descriptor::image_info).collect();
        let writes: Vec<vk::WriteDescriptorSet<'_>> = ds
            .iter()
            .zip(bis.iter().zip(iis.iter()))
            .map(|(d, (bi, ii))| make_write(d, bi, ii).dst_set(self.raw))
            .collect();
        // SAFETY: the set and every object the descriptors name are alive (borrowed); types,
        // elements and buffer ranges were checked against the layout and the limits.
        unsafe {
            self.layout
                .shared
                .device
                .update_descriptor_sets(&writes, &[]);
        }
        Ok(())
    }
}
