//! psvi-pipeline's [`PipelineDevice`] on the recording context's device (pipelines must come
//! from the device that records and submits them).
//!
//! [`PipelineDevice::from_external`] is `unsafe` because the adopted device must outlive every
//! object made through it. [`with_pipeline_device`] makes that a scope: the device wrapper only
//! exists inside the closure; afterwards the queue is drained and the wrapper is dropped (which
//! destroys retired pipelines and layouts) only if nothing kept a reference, else it is leaked
//! (safe; the caller is told).

use std::sync::Arc;
use std::time::Duration;

use psvi_pipeline::device::{DeviceInfo, PipelineDevice};
use psvi_pipeline::layout::LayoutLimits;
use psvi_vk::Context;

/// Device facts of `ctx` in psvi-pipeline's terms. `heap_capacity` is the image-heap length the
/// stored SPIR-V declares (the store compiler replaces it with the store profile's value).
pub fn device_info(ctx: &Context, heap_capacity: u32) -> DeviceInfo {
    let c = ctx.caps();
    let mut limits = LayoutLimits::unlimited(c.limits.max_push_descriptors);
    limits.image_heap_capacity = heap_capacity;
    let e = &c.enabled;
    let ssc = subgroup_size_control(ctx);
    DeviceInfo {
        device_name: c.device_name.clone(),
        driver_name: c.driver_name.clone(),
        is_cpu: c.is_cpu,
        vendor_id: c.vendor_id,
        device_id: c.device_id,
        driver_version: 0,
        pipeline_cache_uuid: c.pipeline_cache_uuid,
        limits,
        subgroup_size: c.limits.subgroup_size,
        min_subgroup_size: c.limits.min_subgroup_size,
        max_subgroup_size: c.limits.max_subgroup_size,
        required_subgroup_size_stages: ssc.stages,
        compute_subgroup_size_control: ssc.compute,
        fragment_subgroup_size_control: ssc.fragment,
        provoking_vertex_last: e.provoking_vertex_last,
        // The record stage does not set the feedback-loop dynamic state (no feedback layouts yet).
        attachment_feedback_loop: false,
        depth_clip_control: e.depth_clip_control,
        depth_clip_enable: e.depth_clip_enable,
        depth_clamp: e.depth_clamp,
        mesh_shader: e.mesh_shader,
        graphics_pipeline_library: e.graphics_pipeline_library,
        gpl_fast_linking: e.graphics_pipeline_library && c.limits.gpl_fast_linking,
        maintenance5: e.maintenance5,
        max_compute_shared_memory: c.limits.max_compute_shared_memory_size,
    }
}

/// Whether `ctx` satisfies every Vulkan precondition for eliding explicit 32-bit storage-buffer
/// bounds checks on unformatted buffers in favor of hardware `robustBufferAccess2`:
/// `robustBufferAccess2`, `nullDescriptor`, and `robustStorageBufferAccessSizeAlignment` a power
/// of two dividing 4 (1, 2, or 4 — covering both NVIDIA alignment 1 and RADV alignment 4 when
/// unformatted descriptor ranges are bound as `(size + adj) & !3` via
/// [`crate::bind::BindOptions::hw_buffer_bounds`]; cf. reference `vulkanWindow.cpp:263, 689-691`).
#[must_use]
pub fn supports_hw_buffer_bounds(ctx: &Context) -> bool {
    let c = ctx.caps();
    let align = c.limits.robust_storage_buffer_access_size_alignment;
    c.enabled.robust_buffer_access2
        && c.enabled.null_descriptor
        && align > 0
        && align <= 4
        && align.is_power_of_two()
}

/// Required-subgroup-size support as the reference derives it (vulkanWindow.cpp: stages from
/// `requiredSubgroupSizeStages` when `subgroupSizeControl` is supported; compute when its stage
/// bit is set and 64 lies in [min, max]; fragment additionally when its bit is set). psvi-vk
/// enables every supported Vulkan 1.3 feature, `subgroupSizeControl` included. Without it the
/// driver picked the subgroup size of guest wave64 compute programs (32 on RADV): their
/// cross-lane code computed garbage and some loops never ended.
struct SubgroupSizeControl {
    stages: u32,
    compute: bool,
    fragment: bool,
}

fn subgroup_size_control(ctx: &Context) -> SubgroupSizeControl {
    let mut f13 = ash::vk::PhysicalDeviceVulkan13Features::default();
    let mut p13 = ash::vk::PhysicalDeviceVulkan13Properties::default();
    {
        let mut f2 = ash::vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
        let mut p2 = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
        // SAFETY: the context's own instance and physical device; the chained structs are
        // locals that outlive the calls.
        unsafe {
            ctx.raw_instance()
                .get_physical_device_features2(ctx.physical_device(), &mut f2);
            ctx.raw_instance()
                .get_physical_device_properties2(ctx.physical_device(), &mut p2);
        }
    }
    let stages = if f13.subgroup_size_control == ash::vk::TRUE {
        p13.required_subgroup_size_stages.as_raw()
    } else {
        0
    };
    let compute = stages & ash::vk::ShaderStageFlags::COMPUTE.as_raw() != 0
        && p13.min_subgroup_size <= 64
        && p13.max_subgroup_size >= 64;
    SubgroupSizeControl {
        stages,
        compute,
        fragment: compute && stages & ash::vk::ShaderStageFlags::FRAGMENT.as_raw() != 0,
    }
}

/// What happened to the device wrapper at the end of the scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeEnd {
    /// Dropped after the queue drained (retired objects destroyed).
    Dropped,
    /// Something still referenced it (or the queue did not drain): leaked.
    Leaked,
}

/// Runs `f` with a [`PipelineDevice`] adopting `ctx`'s device. Everything made through it must
/// be dropped inside `f` (otherwise the wrapper is leaked, never destroyed early).
pub fn with_pipeline_device<R>(
    ctx: &Context,
    info: DeviceInfo,
    f: impl FnOnce(&Arc<PipelineDevice>) -> R,
) -> (R, ScopeEnd) {
    // SAFETY: the wrapper lives only in this scope; `ctx` (owner of the device) is borrowed for
    // the whole scope, so the device outlives it. After `f` the queue is drained, so the GPU is
    // idle for this context's work when the last reference is dropped; if any other reference
    // survives (an object made through the wrapper), it is leaked instead of dropped. The
    // context enables the features the translator's SPIR-V needs (psvi-vk requested set).
    let dev = unsafe { PipelineDevice::from_external(ctx.raw_device().clone(), info) };
    let r = f(&dev);
    let drained = ctx
        .queue()
        .wait(
            ctx.queue().timeline().last_submitted(),
            Some(Duration::from_secs(30)),
        )
        .is_ok();
    if drained && Arc::strong_count(&dev) == 1 {
        drop(dev);
        (r, ScopeEnd::Dropped)
    } else {
        std::mem::forget(dev);
        (r, ScopeEnd::Leaked)
    }
}
