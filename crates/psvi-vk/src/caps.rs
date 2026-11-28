//! Runtime feature probing and the capability report.
//!
//! [`FEATURES`] lists every device feature the backend cares about, whether it is required, and
//! why. Probing reads what the device offers; device creation enables the required ones and every
//! available optional one. Nothing here assumes a platform.

use std::ffi::CStr;

use ash::vk;
use serde::{Deserialize, Serialize};

/// Device features (and feature-like extensions) the backend uses.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Features {
    pub timeline_semaphore: bool,
    pub synchronization2: bool,
    pub dynamic_rendering: bool,
    pub buffer_device_address: bool,
    pub shader_int64: bool,
    pub shader_int16: bool,
    pub shader_float64: bool,
    pub runtime_descriptor_array: bool,
    pub descriptor_binding_partially_bound: bool,
    pub sampled_image_update_after_bind: bool,
    pub storage_image_update_after_bind: bool,
    pub sampled_image_non_uniform_indexing: bool,
    pub push_descriptor: bool,
    pub host_query_reset: bool,
    pub multi_draw_indirect: bool,
    pub draw_indirect_first_instance: bool,
    pub draw_indirect_count: bool,
    pub scalar_block_layout: bool,
    pub vulkan_memory_model: bool,
    pub storage_buffer_8bit: bool,
    pub storage_buffer_16bit: bool,
    pub maintenance4: bool,
    pub graphics_pipeline_library: bool,
    pub memory_budget: bool,
    pub calibrated_timestamps: bool,
    pub buffer_marker_amd: bool,
    pub device_fault: bool,
}

/// One entry of the feature table.
#[derive(Debug, Clone, Copy)]
pub struct FeatureSpec {
    pub name: &'static str,
    pub required: bool,
    pub reason: &'static str,
    pub get: fn(&Features) -> bool,
}

macro_rules! spec {
    ($f:ident, $req:expr, $why:expr) => {
        FeatureSpec {
            name: stringify!($f),
            required: $req,
            reason: $why,
            get: |x: &Features| x.$f,
        }
    };
}

/// The feature table: required features fail device selection when absent.
pub const FEATURES: &[FeatureSpec] = &[
    spec!(
        timeline_semaphore,
        true,
        "one timeline per queue; completion events drive labels and reuse (ARCH 6)"
    ),
    spec!(
        synchronization2,
        true,
        "vkQueueSubmit2 with timeline values; one barrier set per pass (ARCH 4.1 plan)"
    ),
    spec!(
        dynamic_rendering,
        true,
        "passes without VkRenderPass objects; secondary buffers inherit rendering info"
    ),
    spec!(
        buffer_device_address,
        true,
        "mirror buffers addressed by device address; translator address page table (E2 1d)"
    ),
    spec!(
        shader_int64,
        true,
        "64-bit device addresses in translated shaders"
    ),
    spec!(
        runtime_descriptor_array,
        true,
        "bindless 2^18-slot image heap (E2 1d)"
    ),
    spec!(
        descriptor_binding_partially_bound,
        true,
        "image heap slots are sparsely filled"
    ),
    spec!(
        sampled_image_update_after_bind,
        true,
        "image heap updated while in use (E2 3)"
    ),
    spec!(
        sampled_image_non_uniform_indexing,
        true,
        "per-lane image heap indices"
    ),
    spec!(push_descriptor, true, "set 0 per draw is pushed (E2 3)"),
    spec!(
        host_query_reset,
        true,
        "timestamp pools reset from the host, no reset command between passes"
    ),
    spec!(
        multi_draw_indirect,
        true,
        "indirect draws stay indirect, several records per call (ARCH 7 class C)"
    ),
    spec!(
        draw_indirect_first_instance,
        false,
        "guest indirect records may carry a first instance"
    ),
    spec!(
        storage_image_update_after_bind,
        false,
        "storage images in the heap"
    ),
    spec!(draw_indirect_count, false, "GPU-written draw counts"),
    spec!(
        shader_int16,
        false,
        "16-bit integer ops in translated shaders"
    ),
    spec!(shader_float64, false, "rare double-precision guest ops"),
    spec!(
        scalar_block_layout,
        false,
        "tighter push and buffer layouts"
    ),
    spec!(
        vulkan_memory_model,
        false,
        "explicit coherence instead of volatile accesses (ARCH 11)"
    ),
    spec!(
        storage_buffer_8bit,
        false,
        "byte loads and stores without emulation"
    ),
    spec!(
        storage_buffer_16bit,
        false,
        "16-bit loads and stores without emulation"
    ),
    spec!(maintenance4, false, "larger buffers, local size id"),
    spec!(
        graphics_pipeline_library,
        false,
        "fast-link first-seen pipelines (ARCH 8 policy 2)"
    ),
    spec!(memory_budget, false, "memory headroom counters"),
    spec!(
        calibrated_timestamps,
        false,
        "GPU timestamps correlated with host time"
    ),
    spec!(
        buffer_marker_amd,
        false,
        "breadcrumbs without a barrier (falls back to fill + barrier)"
    ),
    spec!(
        device_fault,
        false,
        "fault address report after a device loss"
    ),
];

/// Limits the wrapper and its guards use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Limits {
    pub max_push_constants_size: u32,
    pub max_draw_indirect_count: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_storage_buffer_range: u32,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_update_after_bind_sampled_images: u32,
    pub max_push_descriptors: u32,
    pub non_coherent_atom_size: u64,
    pub timestamp_period_ns: f32,
    pub timestamp_compute_and_graphics: bool,
    pub max_buffer_size: u64,
}

/// What the chosen device offers, and what was enabled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Capabilities {
    pub device_name: String,
    pub device_type: String,
    pub is_cpu: bool,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_name: String,
    pub driver_info: String,
    pub api_version: [u32; 3],
    pub queue_family: u32,
    pub timestamp_valid_bits: u32,
    /// Features the device offers.
    pub available: Features,
    /// Features enabled on the logical device (required plus available optional).
    pub enabled: Features,
    pub limits: Limits,
}

/// One line of the capability report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureStatus {
    pub name: String,
    pub required: bool,
    pub available: bool,
    pub enabled: bool,
    pub reason: String,
}

impl Capabilities {
    /// The feature table evaluated for this device.
    #[must_use]
    pub fn report(&self) -> Vec<FeatureStatus> {
        FEATURES
            .iter()
            .map(|s| FeatureStatus {
                name: s.name.to_string(),
                required: s.required,
                available: (s.get)(&self.available),
                enabled: (s.get)(&self.enabled),
                reason: s.reason.to_string(),
            })
            .collect()
    }

    /// Whether GPU timestamps on the queue are usable.
    #[must_use]
    pub fn timestamps_usable(&self) -> bool {
        self.timestamp_valid_bits > 0
            && self.limits.timestamp_period_ns > 0.0
            && self.enabled.host_query_reset
    }
}

/// Names of required features the device lacks.
#[must_use]
pub fn missing_required(f: &Features) -> Vec<&'static str> {
    FEATURES
        .iter()
        .filter(|s| s.required && !(s.get)(f))
        .map(|s| s.name)
        .collect()
}

/// Features to enable: required ones plus every available optional one.
#[must_use]
pub fn to_enable(available: &Features) -> Features {
    *available
}

pub(crate) const EXT_PUSH_DESCRIPTOR: &CStr = c"VK_KHR_push_descriptor";
pub(crate) const EXT_GPL: &CStr = c"VK_EXT_graphics_pipeline_library";
pub(crate) const EXT_PIPELINE_LIBRARY: &CStr = c"VK_KHR_pipeline_library";
pub(crate) const EXT_MEMORY_BUDGET: &CStr = c"VK_EXT_memory_budget";
pub(crate) const EXT_CALIBRATED: &CStr = c"VK_EXT_calibrated_timestamps";
pub(crate) const EXT_BUFFER_MARKER: &CStr = c"VK_AMD_buffer_marker";
pub(crate) const EXT_DEVICE_FAULT: &CStr = c"VK_EXT_device_fault";

/// Raw probe result of one physical device.
pub(crate) struct Probe {
    pub caps: Capabilities,
    pub extensions: Vec<String>,
}

pub(crate) fn device_type_name(t: vk::PhysicalDeviceType) -> &'static str {
    match t {
        vk::PhysicalDeviceType::CPU => "cpu",
        vk::PhysicalDeviceType::DISCRETE_GPU => "discrete-gpu",
        vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated-gpu",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual-gpu",
        _ => "other",
    }
}

fn cstr_field(r: Result<&CStr, std::ffi::FromBytesUntilNulError>) -> String {
    r.map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Probes one physical device.
///
/// # Safety
/// `pd` must be a physical device of `instance`.
pub(crate) unsafe fn probe(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Probe {
    // SAFETY: valid instance and physical device (caller contract); all out-structs are
    // default-initialised with correct sType and chained only for the duration of the call.
    unsafe {
        let extensions: Vec<String> = instance
            .enumerate_device_extension_properties(pd)
            .unwrap_or_default()
            .iter()
            .map(|e| cstr_field(e.extension_name_as_c_str()))
            .collect();
        let has = |n: &CStr| extensions.iter().any(|e| e.as_bytes() == n.to_bytes());

        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut p_push = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p11 = vk::PhysicalDeviceMaintenance4Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut p12)
            .push_next(&mut p13)
            .push_next(&mut p11);
        if has(EXT_PUSH_DESCRIPTOR) {
            p2 = p2.push_next(&mut p_push);
        }
        instance.get_physical_device_properties2(pd, &mut p2);
        let props = p2.properties;
        let lim = props.limits;

        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut fgpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        if has(EXT_GPL) {
            f2 = f2.push_next(&mut fgpl);
        }
        instance.get_physical_device_features2(pd, &mut f2);
        let f10 = f2.features;
        let b = |x: vk::Bool32| x == vk::TRUE;

        let queue_families = instance.get_physical_device_queue_family_properties(pd);
        let qf = queue_families
            .iter()
            .position(|q| {
                q.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .unwrap_or(usize::MAX);
        let timestamp_valid_bits = queue_families.get(qf).map_or(0, |q| q.timestamp_valid_bits);

        let available = Features {
            timeline_semaphore: b(f12.timeline_semaphore),
            synchronization2: b(f13.synchronization2),
            dynamic_rendering: b(f13.dynamic_rendering),
            buffer_device_address: b(f12.buffer_device_address),
            shader_int64: b(f10.shader_int64),
            shader_int16: b(f10.shader_int16),
            shader_float64: b(f10.shader_float64),
            runtime_descriptor_array: b(f12.runtime_descriptor_array),
            descriptor_binding_partially_bound: b(f12.descriptor_binding_partially_bound),
            sampled_image_update_after_bind: b(
                f12.descriptor_binding_sampled_image_update_after_bind
            ),
            storage_image_update_after_bind: b(
                f12.descriptor_binding_storage_image_update_after_bind
            ),
            sampled_image_non_uniform_indexing: b(
                f12.shader_sampled_image_array_non_uniform_indexing
            ),
            push_descriptor: has(EXT_PUSH_DESCRIPTOR),
            host_query_reset: b(f12.host_query_reset),
            multi_draw_indirect: b(f10.multi_draw_indirect),
            draw_indirect_first_instance: b(f10.draw_indirect_first_instance),
            draw_indirect_count: b(f12.draw_indirect_count),
            scalar_block_layout: b(f12.scalar_block_layout),
            vulkan_memory_model: b(f12.vulkan_memory_model),
            storage_buffer_8bit: b(f12.storage_buffer8_bit_access),
            storage_buffer_16bit: b(f11.storage_buffer16_bit_access),
            maintenance4: b(f13.maintenance4),
            graphics_pipeline_library: has(EXT_GPL)
                && has(EXT_PIPELINE_LIBRARY)
                && b(fgpl.graphics_pipeline_library),
            memory_budget: has(EXT_MEMORY_BUDGET),
            calibrated_timestamps: has(EXT_CALIBRATED),
            buffer_marker_amd: has(EXT_BUFFER_MARKER),
            device_fault: has(EXT_DEVICE_FAULT),
        };
        let api = props.api_version;
        let caps = Capabilities {
            device_name: cstr_field(props.device_name_as_c_str()),
            device_type: device_type_name(props.device_type).to_string(),
            is_cpu: props.device_type == vk::PhysicalDeviceType::CPU,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            driver_name: cstr_field(p12.driver_name_as_c_str()),
            driver_info: cstr_field(p12.driver_info_as_c_str()),
            api_version: [
                vk::api_version_major(api),
                vk::api_version_minor(api),
                vk::api_version_patch(api),
            ],
            queue_family: u32::try_from(qf).unwrap_or(u32::MAX),
            timestamp_valid_bits,
            available,
            enabled: Features::default(),
            limits: Limits {
                max_push_constants_size: lim.max_push_constants_size,
                max_draw_indirect_count: lim.max_draw_indirect_count,
                max_compute_work_group_count: lim.max_compute_work_group_count,
                max_storage_buffer_range: lim.max_storage_buffer_range,
                max_bound_descriptor_sets: lim.max_bound_descriptor_sets,
                max_per_stage_update_after_bind_sampled_images: p12
                    .max_per_stage_descriptor_update_after_bind_sampled_images,
                max_push_descriptors: p_push.max_push_descriptors,
                non_coherent_atom_size: lim.non_coherent_atom_size,
                timestamp_period_ns: lim.timestamp_period,
                timestamp_compute_and_graphics: lim.timestamp_compute_and_graphics == vk::TRUE,
                max_buffer_size: p11.max_buffer_size,
            },
        };
        Probe { caps, extensions }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_names_unique_and_required_subset() {
        let mut names: Vec<_> = FEATURES.iter().map(|f| f.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), FEATURES.len());
        let none = Features::default();
        assert_eq!(
            missing_required(&none).len(),
            FEATURES.iter().filter(|f| f.required).count()
        );
    }
}
