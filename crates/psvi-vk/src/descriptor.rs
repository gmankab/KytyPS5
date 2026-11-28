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

/// Storage of one descriptor's info: buffer and image infos are both 24 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union InfoSlot {
    pub(crate) buffer: vk::DescriptorBufferInfo,
    pub(crate) image: vk::DescriptorImageInfo,
}

/// One descriptor write: binding, array element and the object, already in the form the
/// write needs (constructors are `#[inline]` and do the per-type work at the call site, so a
/// push of N descriptors is a straight copy plus an O(1) range check per buffer).
///
/// It borrows the object it names (`'a`): a descriptor can only be written or pushed while
/// the object is alive, and deferred destruction keeps it alive until the GPU is done.
#[derive(Clone, Copy)]
pub struct Descriptor<'a> {
    pub(crate) binding: u32,
    pub(crate) array_element: u32,
    pub(crate) ty: vk::DescriptorType,
    pub(crate) is_buffer: bool,
    /// Buffer size for the range check (buffer descriptors).
    pub(crate) buffer_size: u64,
    pub(crate) info: InfoSlot,
    _borrow: std::marker::PhantomData<&'a ()>,
}

impl<'a> Descriptor<'a> {
    #[inline(always)]
    fn buffer(
        binding: u32,
        ty: vk::DescriptorType,
        b: &'a Buffer,
        offset: u64,
        range: u64,
    ) -> Self {
        Self {
            binding,
            array_element: 0,
            ty,
            is_buffer: true,
            buffer_size: b.size(),
            info: InfoSlot {
                buffer: vk::DescriptorBufferInfo {
                    buffer: b.raw(),
                    offset,
                    range,
                },
            },
            _borrow: std::marker::PhantomData,
        }
    }
    #[inline(always)]
    fn image(
        binding: u32,
        ty: vk::DescriptorType,
        sampler: vk::Sampler,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) -> Self {
        Self {
            binding,
            array_element: 0,
            ty,
            is_buffer: false,
            buffer_size: 0,
            info: InfoSlot {
                image: vk::DescriptorImageInfo {
                    sampler,
                    image_view: view,
                    image_layout: layout,
                },
            },
            _borrow: std::marker::PhantomData,
        }
    }
    /// A uniform buffer range (`range` may be `vk::WHOLE_SIZE`).
    #[inline(always)]
    #[must_use]
    pub fn uniform(binding: u32, buffer: &'a Buffer, offset: u64, range: u64) -> Self {
        Self::buffer(
            binding,
            vk::DescriptorType::UNIFORM_BUFFER,
            buffer,
            offset,
            range,
        )
    }
    /// A storage buffer range.
    #[inline(always)]
    #[must_use]
    pub fn storage(binding: u32, buffer: &'a Buffer, offset: u64, range: u64) -> Self {
        Self::buffer(
            binding,
            vk::DescriptorType::STORAGE_BUFFER,
            buffer,
            offset,
            range,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn sampled(binding: u32, view: &'a ImageView, layout: vk::ImageLayout) -> Self {
        Self::image(
            binding,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::Sampler::null(),
            view.raw(),
            layout,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn storage_image(binding: u32, view: &'a ImageView, layout: vk::ImageLayout) -> Self {
        Self::image(
            binding,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::Sampler::null(),
            view.raw(),
            layout,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn sampler(binding: u32, sampler: &'a Sampler) -> Self {
        Self::image(
            binding,
            vk::DescriptorType::SAMPLER,
            sampler.raw(),
            vk::ImageView::null(),
            vk::ImageLayout::UNDEFINED,
        )
    }
    #[inline(always)]
    #[must_use]
    pub fn combined(
        binding: u32,
        view: &'a ImageView,
        layout: vk::ImageLayout,
        sampler: &'a Sampler,
    ) -> Self {
        Self::image(
            binding,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            sampler.raw(),
            view.raw(),
            layout,
        )
    }
    /// Array element (bindless heaps).
    #[inline(always)]
    #[must_use]
    pub fn at(mut self, element: u32) -> Self {
        self.array_element = element;
        self
    }

    /// The descriptor type.
    #[must_use]
    pub fn ty(&self) -> vk::DescriptorType {
        self.ty
    }

    /// Range and alignment check of buffer descriptors (no division: offset alignments are
    /// powers of two by the spec). O(1).
    #[inline(always)]
    pub(crate) fn check_with(&self, ubo_align: u64, ssbo_align: u64) -> Result<(), VkError> {
        if !self.is_buffer {
            return Ok(());
        }
        // SAFETY: buffer descriptors always store the buffer variant.
        let b = unsafe { self.info.buffer };
        let size = self.buffer_size;
        let align = if self.ty == vk::DescriptorType::UNIFORM_BUFFER {
            ubo_align
        } else {
            ssbo_align
        };
        let ok = if b.range == vk::WHOLE_SIZE {
            b.offset < size
        } else {
            b.range != 0 && b.offset <= size && b.range <= size - b.offset
        };
        if !ok || b.offset & (align.max(1) - 1) != 0 {
            return Err(VkError::OutOfBounds {
                what: "descriptor buffer range",
                offset: b.offset,
                len: b.range,
                size,
            });
        }
        Ok(())
    }

    /// [`Descriptor::check_with`] as a plain bool (no error value built on the hot path).
    #[inline(always)]
    pub(crate) fn ok_with(&self, ubo_align: u64, ssbo_align: u64) -> bool {
        // SAFETY: the buffer variant is read only for buffer descriptors.
        let b = unsafe { self.info.buffer };
        let align = if self.ty == vk::DescriptorType::UNIFORM_BUFFER {
            ubo_align
        } else {
            ssbo_align
        };
        let size = self.buffer_size;
        let in_range = if b.range == vk::WHOLE_SIZE {
            b.offset < size
        } else {
            b.range != 0 && b.offset <= size && b.range <= size - b.offset
        };
        !self.is_buffer || (in_range & (b.offset & (align.max(1) - 1) == 0))
    }

    #[inline]
    pub(crate) fn check(&self, c: &Capabilities) -> Result<(), VkError> {
        self.check_with(
            c.limits.min_uniform_buffer_offset_alignment,
            c.limits.min_storage_buffer_offset_alignment,
        )
    }

    /// The write for this descriptor, pointing at `slot` (which must hold `self.info`).
    #[inline(always)]
    pub(crate) fn write_for(&self, slot: *const InfoSlot) -> vk::WriteDescriptorSet<'static> {
        vk::WriteDescriptorSet {
            dst_binding: self.binding,
            dst_array_element: self.array_element,
            descriptor_count: 1,
            descriptor_type: self.ty,
            p_image_info: if self.is_buffer {
                std::ptr::null()
            } else {
                slot.cast()
            },
            p_buffer_info: if self.is_buffer {
                slot.cast()
            } else {
                std::ptr::null()
            },
            ..vk::WriteDescriptorSet::default()
        }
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
        let slots: Vec<InfoSlot> = ds.iter().map(|d| d.info).collect();
        let writes: Vec<vk::WriteDescriptorSet<'_>> = ds
            .iter()
            .zip(slots.iter())
            .map(|(d, slot)| d.write_for(slot).dst_set(self.raw))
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
