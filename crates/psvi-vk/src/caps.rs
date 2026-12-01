//! Runtime feature probing and the capability report.
//!
//! [`FEATURES`] lists every device feature the backend cares about, whether it is required, and
//! why. Probing reads what the device offers; device creation enables the required ones and every
//! available optional one. Nothing here assumes a platform.

use std::ffi::CStr;

use ash::vk;
use serde::{Deserialize, Serialize};

/// Device features (and feature-like extensions) the backend uses.
///
/// Device creation enables every available core feature except the robustness and
/// capture-replay ones (translated SPIR-V needs a wide core set); this struct reports the subset
/// the wrapper and its callers decide on.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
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
    pub texture_compression_bc: bool,
    pub sampler_anisotropy: bool,
    pub sampler_mirror_clamp_to_edge: bool,
    pub sampler_filter_minmax: bool,
    pub image_cube_array: bool,
    pub independent_blend: bool,
    pub dual_src_blend: bool,
    pub fragment_stores_and_atomics: bool,
    pub vertex_pipeline_stores_and_atomics: bool,
    pub storage_image_write_without_format: bool,
    pub storage_image_read_without_format: bool,
    pub descriptor_binding_update_unused_while_pending: bool,
    pub uniform_buffer_update_after_bind: bool,
    pub storage_buffer_update_after_bind: bool,
    pub variable_descriptor_count: bool,
    /// `VK_EXT_robustness2` robustBufferAccess2 offered (enabled only on request: it needs
    /// robustBufferAccess, which costs on every access; see [`Limits::robust_storage_buffer_access_size_alignment`]).
    pub robust_buffer_access2: bool,
    pub robust_image_access2: bool,
    /// `VK_EXT_robustness2` null descriptors (enabled whenever offered).
    pub null_descriptor: bool,
    /// Core robustBufferAccess (enabled only together with robust_buffer_access2 on request).
    pub robust_buffer_access: bool,
    pub pipeline_executable_properties: bool,
    /// `VK_KHR_swapchain` (enabled when the context was created with surface support).
    pub swapchain: bool,
    pub separate_depth_stencil_layouts: bool,
    pub depth_clamp: bool,
    pub depth_clip_control: bool,
    pub depth_clip_enable: bool,
    pub provoking_vertex_last: bool,
    pub image_view_min_lod: bool,
    pub image_int64_atomics: bool,
    pub workgroup_memory_explicit_layout: bool,
    pub compute_shader_derivatives: bool,
    pub shader_clock: bool,
    pub fragment_shader_barycentric: bool,
    /// `VK_EXT_mesh_shader` meshShader (direct and indirect mesh draws).
    pub mesh_shader: bool,
    /// taskShader. Reported separately: task+mesh INDIRECT draws have hung RADV before; the
    /// wrapper's tests never exercise them.
    pub task_shader: bool,
    pub attachment_feedback_loop_layout: bool,
    pub attachment_feedback_loop_dynamic_state: bool,
    pub maintenance5: bool,
    pub maintenance8: bool,
    /// `VK_KHR_acceleration_structure` accelerationStructure (with deferred host operations).
    /// Opt-in: enabled only with `DeviceOptions::ray_query`, together with [`Self::ray_query`].
    pub acceleration_structure: bool,
    /// `VK_KHR_ray_query` rayQuery (ray-query modules). Opt-in like `acceleration_structure`.
    pub ray_query: bool,
    /// `VK_EXT_external_memory_host`: host memory (guest memory) imported as device memory, read
    /// by the GPU in place ([`crate::host_import`]).
    #[serde(default)]
    pub external_memory_host: bool,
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
    spec!(
        texture_compression_bc,
        false,
        "BC textures sampled directly (else CPU/GPU decode)"
    ),
    spec!(
        sampler_anisotropy,
        false,
        "guest anisotropic filtering (else clamped to 1)"
    ),
    spec!(
        sampler_mirror_clamp_to_edge,
        false,
        "guest mirror-once wrap mode"
    ),
    spec!(
        sampler_filter_minmax,
        false,
        "guest min/max reduction filters"
    ),
    spec!(
        image_cube_array,
        false,
        "cube-array views of guest textures"
    ),
    spec!(independent_blend, false, "per-target blend state"),
    spec!(dual_src_blend, false, "dual-source blending"),
    spec!(
        fragment_stores_and_atomics,
        false,
        "pixel shaders writing memory"
    ),
    spec!(
        vertex_pipeline_stores_and_atomics,
        false,
        "vertex-stage memory writes"
    ),
    spec!(
        storage_image_write_without_format,
        false,
        "typeless storage image writes"
    ),
    spec!(
        storage_image_read_without_format,
        false,
        "typeless storage image reads"
    ),
    spec!(
        descriptor_binding_update_unused_while_pending,
        false,
        "heap slots rewritten while frames are in flight"
    ),
    spec!(
        uniform_buffer_update_after_bind,
        false,
        "update-after-bind uniform buffers"
    ),
    spec!(
        storage_buffer_update_after_bind,
        false,
        "update-after-bind storage buffers"
    ),
    spec!(
        variable_descriptor_count,
        false,
        "heap set sized at allocation"
    ),
    spec!(
        robust_buffer_access2,
        false,
        "hardware bounds checks instead of explicit ones (ARCH 11); enabled on request only"
    ),
    spec!(
        robust_image_access2,
        false,
        "out-of-bounds image access returns zero; enabled on request only"
    ),
    spec!(
        null_descriptor,
        false,
        "empty heap slots as null descriptors"
    ),
    spec!(
        robust_buffer_access,
        false,
        "prerequisite of robust_buffer_access2; enabled with it only"
    ),
    spec!(
        pipeline_executable_properties,
        false,
        "compiler statistics of pipelines (compile-only study)"
    ),
    spec!(swapchain, false, "presentation (with surface support)"),
    spec!(
        separate_depth_stencil_layouts,
        false,
        "depth and stencil aspects in different layouts"
    ),
    spec!(depth_clamp, false, "guest depth clamp"),
    spec!(depth_clip_control, false, "guest [-1,1] clip-space depth"),
    spec!(depth_clip_enable, false, "guest depth clip disable"),
    spec!(
        provoking_vertex_last,
        false,
        "guest provoking vertex convention"
    ),
    spec!(image_view_min_lod, false, "guest min LOD clamp on views"),
    spec!(
        image_int64_atomics,
        false,
        "64-bit image atomics in translated shaders"
    ),
    spec!(
        workgroup_memory_explicit_layout,
        false,
        "LDS aliasing in translated compute"
    ),
    spec!(
        compute_shader_derivatives,
        false,
        "derivatives in translated compute"
    ),
    spec!(shader_clock, false, "guest clock reads"),
    spec!(
        fragment_shader_barycentric,
        false,
        "guest barycentric inputs"
    ),
    spec!(
        mesh_shader,
        false,
        "primitive-shader draws run as mesh shaders (no fallback: required for them)"
    ),
    spec!(
        task_shader,
        false,
        "task stage; task+mesh indirect draws have hung RADV, not exercised in tests"
    ),
    spec!(
        attachment_feedback_loop_layout,
        false,
        "sampling a bound render target"
    ),
    spec!(
        attachment_feedback_loop_dynamic_state,
        false,
        "feedback loops as dynamic state"
    ),
    spec!(
        maintenance5,
        false,
        "translated SPIR-V parity with the renderer"
    ),
    spec!(
        maintenance8,
        false,
        "translated SPIR-V parity with the renderer"
    ),
    spec!(
        acceleration_structure,
        false,
        "host BVH mirrors for ray-query modules (opt-in)"
    ),
    spec!(ray_query, false, "ray-query modules (opt-in)"),
    spec!(
        external_memory_host,
        false,
        "GPU reads of CPU-written guest memory in place, no upload copy"
    ),
];

/// Limits the wrapper and its guards use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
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
    pub max_sampler_lod_bias: f32,
    pub max_sampler_anisotropy: f32,
    /// robustness2: storage-buffer range granularity of hardware bounds checks (0 = extension
    /// absent). Accesses are only checked to this alignment: with 4, a 1-byte-past-the-end
    /// access inside the last dword is not caught.
    pub robust_storage_buffer_access_size_alignment: u64,
    /// robustness2: the same for uniform buffers.
    pub robust_uniform_buffer_access_size_alignment: u64,
    pub min_storage_buffer_offset_alignment: u64,
    pub min_uniform_buffer_offset_alignment: u64,
    pub min_texel_buffer_offset_alignment: u64,
    pub optimal_buffer_copy_offset_alignment: u64,
    pub optimal_buffer_copy_row_pitch_alignment: u64,
    pub buffer_image_granularity: u64,
    pub max_image_dimension_1d: u32,
    pub max_image_dimension_2d: u32,
    pub max_image_dimension_3d: u32,
    pub max_image_dimension_cube: u32,
    pub max_image_array_layers: u32,
    pub max_color_attachments: u32,
    pub max_viewports: u32,
    /// Render area bound of a render pass without attachments.
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    pub framebuffer_color_sample_counts: u32,
    pub framebuffer_depth_sample_counts: u32,
    pub sampled_image_color_sample_counts: u32,
    pub storage_image_sample_counts: u32,
    pub max_per_set_update_after_bind_sampled_images: u32,
    pub max_update_after_bind_descriptors_in_all_pools: u32,
    pub max_memory_allocation_count: u32,
    pub max_memory_allocation_size: u64,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    /// Graphics pipeline library: fast linking without link-time optimisation is fast.
    pub gpl_fast_linking: bool,
    pub gpl_independent_interpolation_decoration: bool,
    pub max_compute_shared_memory_size: u32,
    pub max_viewport_dimensions: [u32; 2],
    /// `maxFramebufferWidth`, `maxFramebufferHeight`.
    pub max_framebuffer_extent: [u32; 2],
    /// VK_EXT_external_memory_host `minImportedHostPointerAlignment` (0 without the extension):
    /// imported host pointers and sizes are multiples of it.
    pub min_imported_host_pointer_alignment: u64,
    /// VK_EXT_mesh_shader limits (all zero without the extension).
    pub mesh: MeshLimits,
}

/// The `VkPhysicalDeviceMeshShaderPropertiesEXT` limits the reference's mesh path reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MeshLimits {
    pub max_mesh_work_group_invocations: u32,
    pub max_mesh_work_group_size: [u32; 3],
    pub max_mesh_shared_memory_size: u32,
    pub max_mesh_payload_and_shared_memory_size: u32,
    pub max_mesh_output_vertices: u32,
    pub max_mesh_output_primitives: u32,
    pub max_mesh_work_group_count: [u32; 3],
    pub max_mesh_work_group_total_count: u32,
}

/// One memory heap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeapInfo {
    pub size: u64,
    pub device_local: bool,
    /// Some memory type of the heap is both device-local and host-visible (resizable BAR / UMA).
    pub host_visible: bool,
}

/// What the chosen device offers, and what was enabled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Capabilities {
    pub device_name: String,
    pub device_type: String,
    pub is_cpu: bool,
    pub vendor_id: u32,
    pub device_id: u32,
    /// `VkDriverId` (raw).
    #[serde(default)]
    pub driver_id: i32,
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
    /// `pipelineCacheUUID`: pipeline cache data from another driver/device is not reused.
    #[serde(default)]
    pub pipeline_cache_uuid: [u8; 16],
    /// Memory heaps (sizes; live budgets come from [`crate::Context::memory_budget`]).
    #[serde(default)]
    pub heaps: Vec<HeapInfo>,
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

/// Features to enable with default options: required ones plus every available optional one,
/// except the robustness features and the swapchain (both on request only).
#[must_use]
pub fn to_enable(available: &Features) -> Features {
    to_enable_with(available, &crate::context::DeviceOptions::default())
}

/// Features to enable under `opts`.
#[must_use]
pub fn to_enable_with(available: &Features, opts: &crate::context::DeviceOptions) -> Features {
    let mut e = *available;
    e.robust_buffer_access2 &= opts.robust_buffer_access2;
    e.robust_buffer_access = e.robust_buffer_access2;
    e.robust_image_access2 &= opts.robust_image_access2;
    e.swapchain &= opts.surfaces != crate::context::SurfaceSupport::None;
    e.acceleration_structure &= opts.ray_query;
    e.ray_query &= opts.ray_query;
    e
}

pub(crate) const EXT_PUSH_DESCRIPTOR: &CStr = c"VK_KHR_push_descriptor";
pub(crate) const EXT_GPL: &CStr = c"VK_EXT_graphics_pipeline_library";
pub(crate) const EXT_PIPELINE_LIBRARY: &CStr = c"VK_KHR_pipeline_library";
pub(crate) const EXT_MEMORY_BUDGET: &CStr = c"VK_EXT_memory_budget";
pub(crate) const EXT_CALIBRATED: &CStr = c"VK_EXT_calibrated_timestamps";
pub(crate) const EXT_BUFFER_MARKER: &CStr = c"VK_AMD_buffer_marker";
pub(crate) const EXT_DEVICE_FAULT: &CStr = c"VK_EXT_device_fault";
pub(crate) const EXT_ROBUSTNESS2: &CStr = c"VK_EXT_robustness2";
pub(crate) const EXT_PIPELINE_EXEC: &CStr = c"VK_KHR_pipeline_executable_properties";
pub(crate) const EXT_SWAPCHAIN: &CStr = c"VK_KHR_swapchain";
pub(crate) const EXT_MESH_SHADER: &CStr = c"VK_EXT_mesh_shader";
pub(crate) const EXT_DEFERRED_HOST_OPS: &CStr = c"VK_KHR_deferred_host_operations";
pub(crate) const EXT_EXTERNAL_MEMORY_HOST: &CStr = c"VK_EXT_external_memory_host";

/// Raw probe result of one physical device.
pub(crate) struct Probe {
    pub caps: Capabilities,
    pub extensions: Vec<String>,
    pub ext_features: Vec<crate::extfeat::ExtProbe>,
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
        let mut pv11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p_rob2 = vk::PhysicalDeviceRobustness2PropertiesEXT::default();
        let mut p_gpl = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut p_mesh = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut p_host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut p12)
            .push_next(&mut p13)
            .push_next(&mut p11)
            .push_next(&mut pv11);
        if has(EXT_MESH_SHADER) {
            p2 = p2.push_next(&mut p_mesh);
        }
        if has(EXT_PUSH_DESCRIPTOR) {
            p2 = p2.push_next(&mut p_push);
        }
        if has(EXT_ROBUSTNESS2) {
            p2 = p2.push_next(&mut p_rob2);
        }
        if has(EXT_GPL) {
            p2 = p2.push_next(&mut p_gpl);
        }
        if has(EXT_EXTERNAL_MEMORY_HOST) {
            p2 = p2.push_next(&mut p_host);
        }
        instance.get_physical_device_properties2(pd, &mut p2);
        let props = p2.properties;
        let lim = props.limits;

        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut fgpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut frob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut fexec = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        if has(EXT_GPL) {
            f2 = f2.push_next(&mut fgpl);
        }
        if has(EXT_ROBUSTNESS2) {
            f2 = f2.push_next(&mut frob2);
        }
        if has(EXT_PIPELINE_EXEC) {
            f2 = f2.push_next(&mut fexec);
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
            texture_compression_bc: b(f10.texture_compression_bc),
            sampler_anisotropy: b(f10.sampler_anisotropy),
            sampler_mirror_clamp_to_edge: b(f12.sampler_mirror_clamp_to_edge),
            sampler_filter_minmax: b(f12.sampler_filter_minmax),
            image_cube_array: b(f10.image_cube_array),
            independent_blend: b(f10.independent_blend),
            dual_src_blend: b(f10.dual_src_blend),
            fragment_stores_and_atomics: b(f10.fragment_stores_and_atomics),
            vertex_pipeline_stores_and_atomics: b(f10.vertex_pipeline_stores_and_atomics),
            storage_image_write_without_format: b(f10.shader_storage_image_write_without_format),
            storage_image_read_without_format: b(f10.shader_storage_image_read_without_format),
            descriptor_binding_update_unused_while_pending: b(
                f12.descriptor_binding_update_unused_while_pending
            ),
            uniform_buffer_update_after_bind: b(
                f12.descriptor_binding_uniform_buffer_update_after_bind
            ),
            storage_buffer_update_after_bind: b(
                f12.descriptor_binding_storage_buffer_update_after_bind
            ),
            variable_descriptor_count: b(f12.descriptor_binding_variable_descriptor_count),
            robust_buffer_access2: has(EXT_ROBUSTNESS2)
                && b(frob2.robust_buffer_access2)
                && b(f10.robust_buffer_access),
            robust_image_access2: has(EXT_ROBUSTNESS2) && b(frob2.robust_image_access2),
            null_descriptor: has(EXT_ROBUSTNESS2) && b(frob2.null_descriptor),
            robust_buffer_access: b(f10.robust_buffer_access),
            pipeline_executable_properties: has(EXT_PIPELINE_EXEC)
                && b(fexec.pipeline_executable_info),
            swapchain: has(EXT_SWAPCHAIN),
            separate_depth_stencil_layouts: b(f12.separate_depth_stencil_layouts),
            depth_clamp: b(f10.depth_clamp),
            external_memory_host: has(EXT_EXTERNAL_MEMORY_HOST),
            ..Features::default()
        };
        let ext_features = crate::extfeat::probe(instance, pd, &has);
        let mut available = available;
        let get = |n: &str| {
            crate::extfeat::EXT_FEATURES
                .iter()
                .position(|s| s.name == n)
                .and_then(|i| ext_features.get(i))
        };
        let on = |n: &str| get(n).is_some_and(crate::extfeat::ExtProbe::available);
        available.depth_clip_control = on("depth_clip_control");
        available.depth_clip_enable = on("depth_clip_enable");
        available.provoking_vertex_last = on("provoking_vertex_last");
        available.image_view_min_lod = on("image_view_min_lod");
        available.image_int64_atomics = on("image_int64_atomics");
        available.workgroup_memory_explicit_layout = on("workgroup_memory_explicit_layout");
        available.compute_shader_derivatives = on("compute_shader_derivatives");
        available.shader_clock = on("shader_clock");
        available.fragment_shader_barycentric = on("fragment_shader_barycentric");
        // EXT_mesh_shader members: taskShader (0), meshShader (1).
        let mesh = get("mesh_shader");
        available.task_shader = mesh.is_some_and(|m| m.ext.is_some() && m.offered[0] == vk::TRUE);
        available.mesh_shader = mesh.is_some_and(|m| m.ext.is_some() && m.offered[1] == vk::TRUE);
        available.attachment_feedback_loop_layout = on("attachment_feedback_loop_layout");
        available.attachment_feedback_loop_dynamic_state =
            on("attachment_feedback_loop_dynamic_state");
        available.maintenance5 = on("maintenance5");
        available.maintenance8 = on("maintenance8");
        // both or neither, and only with deferred host operations (a dependency of
        // VK_KHR_acceleration_structure)
        let deferred = extensions.iter().any(|e| e == "VK_KHR_deferred_host_operations");
        let rt = deferred && on("acceleration_structure") && on("ray_query");
        available.acceleration_structure = rt;
        available.ray_query = rt;
        let mem = instance.get_physical_device_memory_properties(pd);
        let heaps: Vec<HeapInfo> = mem
            .memory_heaps_as_slice()
            .iter()
            .enumerate()
            .map(|(i, h)| HeapInfo {
                size: h.size,
                device_local: h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                host_visible: mem.memory_types_as_slice().iter().any(|t| {
                    t.heap_index as usize == i
                        && t.property_flags.contains(
                            vk::MemoryPropertyFlags::DEVICE_LOCAL
                                | vk::MemoryPropertyFlags::HOST_VISIBLE,
                        )
                }),
            })
            .collect();
        let api = props.api_version;
        let caps = Capabilities {
            device_name: cstr_field(props.device_name_as_c_str()),
            device_type: device_type_name(props.device_type).to_string(),
            is_cpu: props.device_type == vk::PhysicalDeviceType::CPU,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            driver_id: p12.driver_id.as_raw(),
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
                max_sampler_lod_bias: lim.max_sampler_lod_bias,
                max_sampler_anisotropy: lim.max_sampler_anisotropy,
                robust_storage_buffer_access_size_alignment: p_rob2
                    .robust_storage_buffer_access_size_alignment,
                robust_uniform_buffer_access_size_alignment: p_rob2
                    .robust_uniform_buffer_access_size_alignment,
                min_storage_buffer_offset_alignment: lim.min_storage_buffer_offset_alignment,
                min_uniform_buffer_offset_alignment: lim.min_uniform_buffer_offset_alignment,
                min_texel_buffer_offset_alignment: lim.min_texel_buffer_offset_alignment,
                optimal_buffer_copy_offset_alignment: lim.optimal_buffer_copy_offset_alignment,
                optimal_buffer_copy_row_pitch_alignment: lim
                    .optimal_buffer_copy_row_pitch_alignment,
                buffer_image_granularity: lim.buffer_image_granularity,
                max_image_dimension_1d: lim.max_image_dimension1_d,
                max_image_dimension_2d: lim.max_image_dimension2_d,
                max_image_dimension_3d: lim.max_image_dimension3_d,
                max_image_dimension_cube: lim.max_image_dimension_cube,
                max_image_array_layers: lim.max_image_array_layers,
                max_color_attachments: lim.max_color_attachments,
                max_viewports: lim.max_viewports,
                max_framebuffer_width: lim.max_framebuffer_width,
                max_framebuffer_height: lim.max_framebuffer_height,
                framebuffer_color_sample_counts: lim.framebuffer_color_sample_counts.as_raw(),
                framebuffer_depth_sample_counts: lim.framebuffer_depth_sample_counts.as_raw(),
                sampled_image_color_sample_counts: lim.sampled_image_color_sample_counts.as_raw(),
                storage_image_sample_counts: lim.storage_image_sample_counts.as_raw(),
                max_per_set_update_after_bind_sampled_images: p12
                    .max_descriptor_set_update_after_bind_sampled_images,
                max_update_after_bind_descriptors_in_all_pools: p12
                    .max_update_after_bind_descriptors_in_all_pools,
                max_memory_allocation_count: lim.max_memory_allocation_count,
                max_memory_allocation_size: pv11.max_memory_allocation_size,
                subgroup_size: pv11.subgroup_size,
                min_subgroup_size: p13.min_subgroup_size,
                max_subgroup_size: p13.max_subgroup_size,
                gpl_fast_linking: p_gpl.graphics_pipeline_library_fast_linking == vk::TRUE,
                gpl_independent_interpolation_decoration: p_gpl
                    .graphics_pipeline_library_independent_interpolation_decoration
                    == vk::TRUE,
                max_compute_shared_memory_size: lim.max_compute_shared_memory_size,
                max_viewport_dimensions: lim.max_viewport_dimensions,
                max_framebuffer_extent: [lim.max_framebuffer_width, lim.max_framebuffer_height],
                min_imported_host_pointer_alignment: if has(EXT_EXTERNAL_MEMORY_HOST) {
                    p_host.min_imported_host_pointer_alignment
                } else {
                    0
                },
                mesh: MeshLimits {
                    max_mesh_work_group_invocations: p_mesh.max_mesh_work_group_invocations,
                    max_mesh_work_group_size: p_mesh.max_mesh_work_group_size,
                    max_mesh_shared_memory_size: p_mesh.max_mesh_shared_memory_size,
                    max_mesh_payload_and_shared_memory_size: p_mesh
                        .max_mesh_payload_and_shared_memory_size,
                    max_mesh_output_vertices: p_mesh.max_mesh_output_vertices,
                    max_mesh_output_primitives: p_mesh.max_mesh_output_primitives,
                    max_mesh_work_group_count: p_mesh.max_mesh_work_group_count,
                    max_mesh_work_group_total_count: p_mesh.max_mesh_work_group_total_count,
                },
            },
            pipeline_cache_uuid: props.pipeline_cache_uuid,
            heaps,
        };
        Probe {
            caps,
            extensions,
            ext_features,
        }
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
