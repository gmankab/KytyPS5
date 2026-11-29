//! Allocated set-0 descriptor sets for pipelines whose set 0 is not a push-descriptor set
//! (more set-0 descriptors than `maxPushDescriptors`, e.g. mesh + pixel programs with many
//! resources; the reference allocates such sets from pools, descriptors.cpp `CommitBindings`).
//!
//! One [`SetPools`] per recorded frame, shared by the record workers (allocation under a lock,
//! only for non-push pipelines). The pools are handed to psvi-vk's lifetime model after the
//! frame's submission ([`SetPools::retire`]), so they are destroyed once the GPU passed every
//! batch that may use their sets.
//!
//! # Safety contract (applies to every `unsafe` block in this module)
//! `device` is the live device the pools and layouts were created from; pool access is
//! serialised by the mutex; layouts passed to [`SetPools::allocate`] are alive for the call.

use std::sync::Mutex;

use ash::vk;
use psvi_vk::{Context, DeviceContext, RawObject};

/// Sets per pool and descriptors per type per pool.
const SETS: u32 = 512;
const PER_TYPE: u32 = 512 * 48;

/// The frame's descriptor pools.
pub struct SetPools<'d> {
    device: &'d ash::Device,
    pools: Mutex<Vec<vk::DescriptorPool>>,
}

impl<'d> SetPools<'d> {
    pub fn new(device: &'d ash::Device) -> Self {
        SetPools {
            device,
            pools: Mutex::new(Vec::new()),
        }
    }

    fn new_pool(&self) -> Option<vk::DescriptorPool> {
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: PER_TYPE,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: PER_TYPE,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: PER_TYPE / 4,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: PER_TYPE / 4,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: PER_TYPE / 16,
            },
        ];
        let ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(SETS)
            .pool_sizes(&sizes);
        // SAFETY: module contract; create info is a local.
        unsafe { self.device.create_descriptor_pool(&ci, None) }.ok()
    }

    /// Allocates one set of `layout` (a new pool when the current one is exhausted).
    pub fn allocate(&self, layout: vk::DescriptorSetLayout) -> Option<vk::DescriptorSet> {
        let mut pools = match self.pools.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        let layouts = [layout];
        for attempt in 0..2 {
            if pools.is_empty() || attempt == 1 {
                pools.push(self.new_pool()?);
            }
            let pool = *pools.last()?;
            let ai = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            // SAFETY: module contract (pool serialised by the lock, layout alive).
            if let Ok(s) = unsafe { self.device.allocate_descriptor_sets(&ai) } {
                return s.first().copied();
            }
        }
        None
    }

    /// Writes `writes` into `set` (their `dst_set` is replaced).
    pub fn update(&self, set: vk::DescriptorSet, writes: &mut [vk::WriteDescriptorSet<'_>]) {
        for w in writes.iter_mut() {
            w.dst_set = set;
        }
        // SAFETY: module contract; the set is not in use by any submitted command buffer yet
        // (allocated this frame, written once before it is bound); infos are alive for the call.
        unsafe { self.device.update_descriptor_sets(writes, &[]) };
    }

    /// Pools created so far.
    pub fn count(&self) -> usize {
        self.pools.lock().map_or(0, |p| p.len())
    }

    /// Hands every pool to the device's deferred destruction (after the frame's submissions).
    pub fn retire(self, ctx: &Context) {
        let pools = match self.pools.into_inner() {
            Ok(p) => p,
            Err(e) => e.into_inner(),
        };
        for p in pools {
            // SAFETY: the pool was created on this device and nobody else destroys it; the
            // lifetime model defers destruction past every batch submitted so far.
            unsafe { ctx.retire_raw(RawObject::DescriptorPool(p)) };
        }
    }
}
