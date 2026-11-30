//! The device pipelines are created on, and a compile-only device of our own.
//!
//! [`PipelineDevice`] wraps an `ash::Device` plus the facts pipeline creation needs
//! ([`DeviceInfo`]). It never retrieves a queue, never creates a command pool and never submits:
//! the compile path cannot touch the GPU's command processor. (A unit test checks that this crate's
//! sources contain no such call.)
//!
//! [`PipelineDevice::create_compile_device`] makes its own instance + device with the feature set
//! the renderer enables for translated SPIR-V (vulkanWindow.cpp), restricted to what the device
//! offers. CPU devices (lavapipe) only, unless the caller asks for a real GPU AND
//! `PSVI_ALLOW_REAL_GPU=1` is set; even then only modules, layouts and pipelines are created.
//! [`PipelineDevice::from_external`] adopts a device created elsewhere (e.g. `psvi-vk`), which
//! must then enable the same features (see [`REQUIRED_FEATURES_NOTE`]).
#![allow(unsafe_code)]

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use serde::{Deserialize, Serialize};

use crate::Error;
use crate::layout::LayoutLimits;

/// Environment variable that must be `1` before a real GPU may be selected.
pub const ALLOW_REAL_GPU_ENV: &str = "PSVI_ALLOW_REAL_GPU";

/// What an adopted device must enable for the stored SPIR-V to be valid (from the renderer).
pub const REQUIRED_FEATURES_NOTE: &str = "core: fragmentStoresAndAtomics vertexPipelineStoresAndAtomics \
shaderStorageImageWriteWithoutFormat shaderStorageImageReadWithoutFormat shaderImageGatherExtended \
shaderResourceMinLod independentBlend dualSrcBlend tessellationShader sampleRateShading depthClamp \
depthBounds depthBiasClamp shaderClipDistance shaderCullDistance largePoints multiViewport \
fillModeNonSolid shaderInt64 shaderFloat64 shaderInt16 robustBufferAccess; 1.1: storageBuffer16BitAccess \
shaderDrawParameters; 1.2: storageBuffer8BitAccess shaderBufferInt64Atomics shaderSharedInt64Atomics \
shaderFloat16 shaderInt8 non-uniform indexing (sampled/storage buffer/storage image) \
descriptorBindingSampledImageUpdateAfterBind descriptorBindingUpdateUnusedWhilePending \
descriptorBindingPartiallyBound bufferDeviceAddress shaderOutputViewportIndex shaderOutputLayer \
samplerFilterMinmax vulkanMemoryModel; 1.3: dynamicRendering synchronization2 subgroupSizeControl \
computeFullSubgroups robustImageAccess shaderDemoteToHelperInvocation; extensions: push_descriptor \
depth_clip_control depth_clip_enable provoking_vertex robustness2 image_view_min_lod \
shader_image_atomic_int64 workgroup_memory_explicit_layout compute_shader_derivatives shader_clock \
fragment_shader_barycentric mesh_shader attachment_feedback_loop_layout/_dynamic_state maintenance5 \
maintenance8 graphics_pipeline_library (optional)";

/// Validation messages captured by our messenger.
#[derive(Debug, Default)]
pub struct ValidationLog {
    errors: AtomicU64,
    warnings: AtomicU64,
    messages: Mutex<Vec<String>>,
    print: bool,
}

impl ValidationLog {
    const KEEP: usize = 512;
    #[must_use]
    pub fn error_count(&self) -> u64 {
        self.errors.load(Ordering::Relaxed)
    }
    #[must_use]
    pub fn warning_count(&self) -> u64 {
        self.warnings.load(Ordering::Relaxed)
    }
    /// The first messages (bounded), each prefixed `E: ` (validation error) or `W: `.
    #[must_use]
    pub fn messages(&self) -> Vec<String> {
        self.messages.lock().map(|g| g.clone()).unwrap_or_default()
    }
    /// Takes the stored messages (counters are kept).
    pub fn drain(&self) -> Vec<String> {
        self.messages
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default()
    }
    fn record(&self, error: bool, text: String) {
        if error {
            self.errors.fetch_add(1, Ordering::Relaxed);
        } else {
            self.warnings.fetch_add(1, Ordering::Relaxed);
        }
        if self.print {
            eprintln!("[vulkan {}] {text}", if error { "ERROR" } else { "warn" });
        }
        if let Ok(mut g) = self.messages.lock()
            && g.len() < Self::KEEP
        {
            g.push(format!("{}{text}", if error { "E: " } else { "W: " }));
        }
    }
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    if user.is_null() || data.is_null() {
        return vk::FALSE;
    }
    // SAFETY: `user` is the ValidationLog kept alive (Arc in PipelineDevice) until the messenger
    // is destroyed; `data` is valid during the callback (spec).
    let (log, data) = unsafe { (&*(user as *const ValidationLog), &*data) };
    let msg = if data.p_message.is_null() {
        String::new()
    } else {
        // SAFETY: NUL-terminated string from the loader.
        unsafe { CStr::from_ptr(data.p_message) }
            .to_string_lossy()
            .into_owned()
    };
    let error = severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        && ty.contains(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION);
    log.record(error, msg);
    vk::FALSE
}

/// Facts about the device that change how layouts and pipelines are created.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub device_name: String,
    pub driver_name: String,
    pub is_cpu: bool,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub limits: LayoutLimits,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    /// `requiredSubgroupSizeStages` if subgroupSizeControl is enabled, else 0.
    pub required_subgroup_size_stages: u32,
    /// The renderer's `compute_subgroup_size_control_enabled`.
    pub compute_subgroup_size_control: bool,
    /// The renderer's `fragment_subgroup_size_control_enabled`.
    pub fragment_subgroup_size_control: bool,
    pub provoking_vertex_last: bool,
    pub attachment_feedback_loop: bool,
    pub depth_clip_control: bool,
    pub depth_clip_enable: bool,
    pub depth_clamp: bool,
    pub mesh_shader: bool,
    pub graphics_pipeline_library: bool,
    /// GPL: `graphicsPipelineLibraryFastLinking`.
    pub gpl_fast_linking: bool,
    pub maintenance5: bool,
    pub max_compute_shared_memory: u32,
}

impl DeviceInfo {
    /// `GraphicContext::SupportsComputeWave64` as the renderer uses it.
    #[must_use]
    pub fn supports_compute_wave64(&self) -> bool {
        self.compute_subgroup_size_control && self.max_subgroup_size >= 64
    }
}

struct Owned {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
}

/// A device for creating layouts, modules and pipelines. Never submits.
pub struct PipelineDevice {
    pub(crate) raw: ash::Device,
    pub(crate) info: DeviceInfo,
    pub(crate) push_descriptor_flag_ok: bool,
    log: Arc<ValidationLog>,
    owned: Option<Owned>,
    pub(crate) heap_layout: Mutex<Option<vk::DescriptorSetLayout>>,
    graveyard: Mutex<Graveyard>,
}

/// How to create the compile-only device.
#[derive(Clone, Debug)]
pub struct CompileDeviceConfig {
    /// Select a real GPU (requires `PSVI_ALLOW_REAL_GPU=1` as well).
    pub real_gpu: bool,
    /// Enable `VK_LAYER_KHRONOS_validation`.
    pub validation: bool,
    /// Echo validation messages to stderr.
    pub print_validation: bool,
}

impl Default for CompileDeviceConfig {
    fn default() -> Self {
        Self {
            real_gpu: false,
            validation: true,
            print_validation: false,
        }
    }
}

fn has_ext(list: &[vk::ExtensionProperties], name: &CStr) -> bool {
    list.iter()
        .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
}

/// `VkPhysicalDeviceMaintenance8FeaturesKHR` (not in this ash version).
#[repr(C)]
struct Maintenance8Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    maintenance8: vk::Bool32,
}
const STRUCTURE_TYPE_MAINTENANCE8_FEATURES: i32 = 1_000_574_000;
const KHR_MAINTENANCE8: &CStr = c"VK_KHR_maintenance8";
const KHR_COMPUTE_SHADER_DERIVATIVES: &CStr = c"VK_KHR_compute_shader_derivatives";

impl PipelineDevice {
    /// Creates the compile-only instance + device. See the module docs for the GPU policy.
    pub fn create_compile_device(config: &CompileDeviceConfig) -> Result<Arc<Self>, Error> {
        let allow = std::env::var(ALLOW_REAL_GPU_ENV).is_ok_and(|v| v == "1");
        if config.real_gpu && !allow {
            return Err(Error::Device(format!(
                "a real GPU needs {ALLOW_REAL_GPU_ENV}=1"
            )));
        }
        // SAFETY: loads the system Vulkan loader.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| Error::Device(e.to_string()))?;
        let log = Arc::new(ValidationLog {
            print: config.print_validation,
            ..Default::default()
        });
        // SAFETY: enumeration has no preconditions.
        let layers =
            unsafe { entry.enumerate_instance_layer_properties() }.map_err(vkerr("layers"))?;
        // SAFETY: as above.
        let iexts = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(vkerr("instance extensions"))?;
        let vlayer = c"VK_LAYER_KHRONOS_validation";
        let mut layer_ptrs = Vec::new();
        if config.validation {
            if !layers
                .iter()
                .any(|l| l.layer_name_as_c_str().is_ok_and(|n| n == vlayer))
            {
                return Err(Error::Device("validation layer not installed".into()));
            }
            layer_ptrs.push(vlayer.as_ptr());
        }
        let debug_utils = has_ext(&iexts, ash::ext::debug_utils::NAME);
        let mut ext_ptrs = Vec::new();
        if debug_utils {
            ext_ptrs.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"psvi-compile")
            .engine_name(c"psvi")
            .api_version(vk::API_VERSION_1_3);
        let mut messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
            )
            .pfn_user_callback(Some(debug_callback))
            .user_data(Arc::as_ptr(&log) as *mut c_void);
        let mut ici = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layer_ptrs)
            .enabled_extension_names(&ext_ptrs);
        if debug_utils {
            ici = ici.push_next(&mut messenger_info);
        }
        // SAFETY: all pointers reference locals alive for the call.
        let instance =
            unsafe { entry.create_instance(&ici, None) }.map_err(vkerr("vkCreateInstance"))?;
        let debug = if debug_utils {
            let di = ash::ext::debug_utils::Instance::new(&entry, &instance);
            // SAFETY: valid instance; user data outlives the messenger.
            let m = unsafe { di.create_debug_utils_messenger(&messenger_info, None) }
                .unwrap_or_default();
            Some((di, m))
        } else {
            None
        };
        let owned = Owned {
            _entry: entry,
            instance: instance.clone(),
            debug,
        };
        match Self::finish_compile_device(config, &instance, allow) {
            Ok((raw, info, pd_ok)) => Ok(Arc::new(Self {
                raw,
                info,
                push_descriptor_flag_ok: pd_ok,
                log,
                owned: Some(owned),
                heap_layout: Mutex::new(None),
                graveyard: Mutex::new(Graveyard::default()),
            })),
            Err(e) => {
                // SAFETY: nothing else uses these objects.
                unsafe {
                    if let Some((di, m)) = &owned.debug {
                        di.destroy_debug_utils_messenger(*m, None);
                    }
                    owned.instance.destroy_instance(None);
                }
                Err(e)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn finish_compile_device(
        config: &CompileDeviceConfig,
        instance: &ash::Instance,
        allow: bool,
    ) -> Result<(ash::Device, DeviceInfo, bool), Error> {
        // SAFETY: valid instance.
        let pds =
            unsafe { instance.enumerate_physical_devices() }.map_err(vkerr("enumerate devices"))?;
        let mut chosen = None;
        for pd in pds {
            // SAFETY: pd from this instance.
            let p = unsafe { instance.get_physical_device_properties(pd) };
            let cpu = p.device_type == vk::PhysicalDeviceType::CPU;
            let ok = if config.real_gpu { !cpu && allow } else { cpu };
            if ok && p.api_version >= vk::API_VERSION_1_3 {
                chosen = Some((pd, p));
                break;
            }
        }
        let Some((pd, props)) = chosen else {
            return Err(Error::Device(format!(
                "no {} Vulkan 1.3 device",
                if config.real_gpu { "real GPU" } else { "CPU" }
            )));
        };
        // Final policy check on the choice.
        let is_cpu = props.device_type == vk::PhysicalDeviceType::CPU;
        if !is_cpu && !(config.real_gpu && allow) {
            return Err(Error::Device("refusing a non-CPU device".into()));
        }
        // SAFETY: pd from this instance.
        let dexts = unsafe { instance.enumerate_device_extension_properties(pd) }
            .map_err(vkerr("device extensions"))?;

        // Supported features.
        let mut s11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut s12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut s13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut s_clip_ctl = vk::PhysicalDeviceDepthClipControlFeaturesEXT::default();
        let mut s_clip_en = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
        let mut s_prov = vk::PhysicalDeviceProvokingVertexFeaturesEXT::default();
        let mut s_rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut s_minlod = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
        let mut s_ia64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut s_wg = vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default();
        let mut s_deriv = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        let mut s_clock = vk::PhysicalDeviceShaderClockFeaturesKHR::default();
        let mut s_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut s_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut s_fbl = vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT::default();
        let mut s_fbd = vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT::default();
        let mut s_m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        let mut s_gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut s_m8 = Maintenance8Features {
            s_type: vk::StructureType::from_raw(STRUCTURE_TYPE_MAINTENANCE8_FEATURES),
            p_next: std::ptr::null_mut(),
            maintenance8: vk::FALSE,
        };
        let e = |n: &CStr| has_ext(&dexts, n);
        let x_clip_ctl = e(ash::ext::depth_clip_control::NAME);
        let x_clip_en = e(ash::ext::depth_clip_enable::NAME);
        let x_prov = e(ash::ext::provoking_vertex::NAME);
        let x_rob2 = e(ash::ext::robustness2::NAME);
        let x_minlod = e(ash::ext::image_view_min_lod::NAME);
        let x_ia64 = e(ash::ext::shader_image_atomic_int64::NAME);
        let x_wg = e(ash::khr::workgroup_memory_explicit_layout::NAME);
        let x_deriv_khr = e(KHR_COMPUTE_SHADER_DERIVATIVES);
        let x_deriv = x_deriv_khr || e(ash::nv::compute_shader_derivatives::NAME);
        let x_clock = e(ash::khr::shader_clock::NAME);
        let x_bary = e(ash::khr::fragment_shader_barycentric::NAME);
        let x_mesh = e(ash::ext::mesh_shader::NAME);
        let x_fb = e(ash::ext::attachment_feedback_loop_layout::NAME)
            && e(ash::ext::attachment_feedback_loop_dynamic_state::NAME);
        let x_m5 = e(ash::khr::maintenance5::NAME);
        let x_gpl =
            e(ash::ext::graphics_pipeline_library::NAME) && e(ash::khr::pipeline_library::NAME);
        let x_m8 = e(KHR_MAINTENANCE8);
        let x_push = e(ash::khr::push_descriptor::NAME);
        if !x_push {
            return Err(Error::Device("VK_KHR_push_descriptor missing".into()));
        }
        {
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut s11)
                .push_next(&mut s12)
                .push_next(&mut s13);
            if x_clip_ctl {
                f2 = f2.push_next(&mut s_clip_ctl);
            }
            if x_clip_en {
                f2 = f2.push_next(&mut s_clip_en);
            }
            if x_prov {
                f2 = f2.push_next(&mut s_prov);
            }
            if x_rob2 {
                f2 = f2.push_next(&mut s_rob2);
            }
            if x_minlod {
                f2 = f2.push_next(&mut s_minlod);
            }
            if x_ia64 {
                f2 = f2.push_next(&mut s_ia64);
            }
            if x_wg {
                f2 = f2.push_next(&mut s_wg);
            }
            if x_deriv {
                f2 = f2.push_next(&mut s_deriv);
            }
            if x_clock {
                f2 = f2.push_next(&mut s_clock);
            }
            if x_bary {
                f2 = f2.push_next(&mut s_bary);
            }
            if x_mesh {
                f2 = f2.push_next(&mut s_mesh);
            }
            if x_fb {
                f2 = f2.push_next(&mut s_fbl).push_next(&mut s_fbd);
            }
            if x_m5 {
                f2 = f2.push_next(&mut s_m5);
            }
            if x_gpl {
                f2 = f2.push_next(&mut s_gpl);
            }
            if x_m8 {
                // Prepend the raw struct: it points at the current chain head.
                s_m8.p_next = f2.p_next;
                f2.p_next = (&raw mut s_m8).cast();
            }
            // SAFETY: the chain consists of valid, writable feature structs alive for the call.
            unsafe { instance.get_physical_device_features2(pd, &mut f2) };
            let sf = f2.features;
            Self::create_device(
                instance,
                pd,
                &props,
                sf,
                &Supported {
                    s11,
                    s12,
                    s13,
                    clip_ctl: x_clip_ctl && s_clip_ctl.depth_clip_control != 0,
                    clip_en: x_clip_en && s_clip_en.depth_clip_enable != 0,
                    prov_last: x_prov && s_prov.provoking_vertex_last != 0,
                    rob2: x_rob2.then_some(s_rob2),
                    minlod: x_minlod && s_minlod.min_lod != 0,
                    ia64: x_ia64 && s_ia64.shader_image_int64_atomics != 0,
                    wg: x_wg.then_some(s_wg),
                    deriv: x_deriv.then_some((s_deriv, x_deriv_khr)),
                    clock: x_clock.then_some(s_clock),
                    bary: x_bary && s_bary.fragment_shader_barycentric != 0,
                    mesh: x_mesh && s_mesh.mesh_shader != 0 && s_mesh.task_shader != 0,
                    fb: x_fb
                        && s_fbl.attachment_feedback_loop_layout != 0
                        && s_fbd.attachment_feedback_loop_dynamic_state != 0,
                    m5: x_m5 && s_m5.maintenance5 != 0,
                    gpl: x_gpl && s_gpl.graphics_pipeline_library != 0,
                    m8: x_m8 && s_m8.maintenance8 != 0,
                },
            )
        }
    }

    #[allow(clippy::too_many_lines)]
    fn create_device(
        instance: &ash::Instance,
        pd: vk::PhysicalDevice,
        props: &vk::PhysicalDeviceProperties,
        sf: vk::PhysicalDeviceFeatures,
        s: &Supported<'_>,
    ) -> Result<(ash::Device, DeviceInfo, bool), Error> {
        // Properties.
        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut ppush = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
        let mut pgpl = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut pdrv = vk::PhysicalDeviceDriverProperties::default();
        {
            let mut p2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut p11)
                .push_next(&mut p12)
                .push_next(&mut p13)
                .push_next(&mut ppush)
                .push_next(&mut pdrv);
            if s.gpl {
                p2 = p2.push_next(&mut pgpl);
            }
            // SAFETY: valid chain of writable property structs.
            unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
        }
        let b = |x: vk::Bool32| x != 0;
        // Core features: the renderer's list, restricted to what is offered.
        let f = vk::PhysicalDeviceFeatures {
            robust_buffer_access: sf.robust_buffer_access,
            fragment_stores_and_atomics: sf.fragment_stores_and_atomics,
            vertex_pipeline_stores_and_atomics: sf.vertex_pipeline_stores_and_atomics,
            sampler_anisotropy: sf.sampler_anisotropy,
            depth_bounds: sf.depth_bounds,
            depth_clamp: sf.depth_clamp,
            shader_storage_image_write_without_format: sf.shader_storage_image_write_without_format,
            shader_storage_image_read_without_format: sf.shader_storage_image_read_without_format,
            shader_storage_image_multisample: sf.shader_storage_image_multisample,
            shader_image_gather_extended: sf.shader_image_gather_extended,
            shader_resource_min_lod: sf.shader_resource_min_lod,
            independent_blend: sf.independent_blend,
            dual_src_blend: sf.dual_src_blend,
            tessellation_shader: sf.tessellation_shader,
            draw_indirect_first_instance: sf.draw_indirect_first_instance,
            multi_draw_indirect: sf.multi_draw_indirect,
            sample_rate_shading: sf.sample_rate_shading,
            depth_bias_clamp: sf.depth_bias_clamp,
            shader_clip_distance: sf.shader_clip_distance,
            shader_cull_distance: sf.shader_cull_distance,
            large_points: sf.large_points,
            multi_viewport: sf.multi_viewport,
            fill_mode_non_solid: sf.fill_mode_non_solid,
            occlusion_query_precise: sf.occlusion_query_precise,
            shader_int64: sf.shader_int64,
            shader_int16: sf.shader_int16,
            shader_float64: sf.shader_float64,
            image_cube_array: sf.image_cube_array,
            geometry_shader: sf.geometry_shader,
            ..Default::default()
        };
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(b(s.s11.storage_buffer16_bit_access))
            .uniform_and_storage_buffer16_bit_access(b(s
                .s11
                .uniform_and_storage_buffer16_bit_access))
            .shader_draw_parameters(b(s.s11.shader_draw_parameters));
        let s12 = &s.s12;
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .sampler_mirror_clamp_to_edge(b(s12.sampler_mirror_clamp_to_edge))
            .storage_buffer8_bit_access(b(s12.storage_buffer8_bit_access))
            .uniform_and_storage_buffer8_bit_access(b(s12.uniform_and_storage_buffer8_bit_access))
            .shader_buffer_int64_atomics(b(s12.shader_buffer_int64_atomics))
            .shader_shared_int64_atomics(b(s12.shader_shared_int64_atomics))
            .shader_float16(b(s12.shader_float16))
            .shader_int8(b(s12.shader_int8))
            .shader_sampled_image_array_non_uniform_indexing(b(
                s12.shader_sampled_image_array_non_uniform_indexing
            ))
            .shader_storage_buffer_array_non_uniform_indexing(b(
                s12.shader_storage_buffer_array_non_uniform_indexing
            ))
            .shader_storage_image_array_non_uniform_indexing(b(
                s12.shader_storage_image_array_non_uniform_indexing
            ))
            .descriptor_binding_sampled_image_update_after_bind(b(
                s12.descriptor_binding_sampled_image_update_after_bind
            ))
            .descriptor_binding_update_unused_while_pending(b(
                s12.descriptor_binding_update_unused_while_pending
            ))
            .descriptor_binding_partially_bound(b(s12.descriptor_binding_partially_bound))
            .runtime_descriptor_array(b(s12.runtime_descriptor_array))
            .descriptor_indexing(b(s12.descriptor_indexing))
            .timeline_semaphore(b(s12.timeline_semaphore))
            .buffer_device_address(b(s12.buffer_device_address))
            .shader_output_viewport_index(b(s12.shader_output_viewport_index))
            .shader_output_layer(b(s12.shader_output_layer))
            .sampler_filter_minmax(b(s12.sampler_filter_minmax))
            .draw_indirect_count(b(s12.draw_indirect_count))
            .host_query_reset(b(s12.host_query_reset))
            .scalar_block_layout(b(s12.scalar_block_layout))
            .vulkan_memory_model(b(s12.vulkan_memory_model))
            .vulkan_memory_model_device_scope(b(s12.vulkan_memory_model_device_scope))
            .shader_subgroup_extended_types(b(s12.shader_subgroup_extended_types))
            .separate_depth_stencil_layouts(b(s12.separate_depth_stencil_layouts));
        let s13 = &s.s13;
        let subgroup_size_control = b(s13.subgroup_size_control);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(b(s13.synchronization2))
            .dynamic_rendering(b(s13.dynamic_rendering))
            .robust_image_access(b(s13.robust_image_access))
            .subgroup_size_control(subgroup_size_control)
            .compute_full_subgroups(b(s13.compute_full_subgroups))
            .shader_demote_to_helper_invocation(b(s13.shader_demote_to_helper_invocation))
            .shader_integer_dot_product(b(s13.shader_integer_dot_product))
            .maintenance4(b(s13.maintenance4))
            .shader_terminate_invocation(b(s13.shader_terminate_invocation));
        if !b(s13.dynamic_rendering) {
            return Err(Error::Device("dynamicRendering missing".into()));
        }

        let mut exts: Vec<*const i8> = vec![ash::khr::push_descriptor::NAME.as_ptr()];
        let mut clip_ctl =
            vk::PhysicalDeviceDepthClipControlFeaturesEXT::default().depth_clip_control(true);
        let mut clip_en =
            vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(true);
        let mut prov =
            vk::PhysicalDeviceProvokingVertexFeaturesEXT::default().provoking_vertex_last(true);
        let mut rob2 = s.rob2.map(|r| {
            vk::PhysicalDeviceRobustness2FeaturesEXT::default()
                .robust_buffer_access2(b(r.robust_buffer_access2))
                .robust_image_access2(b(r.robust_image_access2))
                .null_descriptor(b(r.null_descriptor))
        });
        let mut minlod = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default().min_lod(true);
        let mut ia64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
            .shader_image_int64_atomics(true);
        let mut wg = s.wg.map(|w| {
            vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default()
                .workgroup_memory_explicit_layout(b(w.workgroup_memory_explicit_layout))
                .workgroup_memory_explicit_layout_scalar_block_layout(b(
                    w.workgroup_memory_explicit_layout_scalar_block_layout
                ))
                .workgroup_memory_explicit_layout8_bit_access(b(
                    w.workgroup_memory_explicit_layout8_bit_access
                ))
                .workgroup_memory_explicit_layout16_bit_access(b(
                    w.workgroup_memory_explicit_layout16_bit_access
                ))
        });
        let mut deriv = s.deriv.map(|(d, _)| {
            vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
                .compute_derivative_group_quads(b(d.compute_derivative_group_quads))
                .compute_derivative_group_linear(b(d.compute_derivative_group_linear))
        });
        let mut clock = s.clock.map(|c| {
            vk::PhysicalDeviceShaderClockFeaturesKHR::default()
                .shader_subgroup_clock(b(c.shader_subgroup_clock))
                .shader_device_clock(b(c.shader_device_clock))
        });
        let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default()
            .fragment_shader_barycentric(true);
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
            .mesh_shader(true)
            .task_shader(true);
        let mut fbl = vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT::default()
            .attachment_feedback_loop_layout(true);
        let mut fbd = vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT::default()
            .attachment_feedback_loop_dynamic_state(true);
        let mut m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
        let mut gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
            .graphics_pipeline_library(true);
        let mut m8 = Maintenance8Features {
            s_type: vk::StructureType::from_raw(STRUCTURE_TYPE_MAINTENANCE8_FEATURES),
            p_next: std::ptr::null_mut(),
            maintenance8: vk::TRUE,
        };
        let prio = [1.0f32];
        // One queue must be requested to create a device; it is never retrieved.
        let qfam = {
            // SAFETY: pd from this instance.
            let fams = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            fams.iter().position(|q| q.queue_count > 0).unwrap_or(0) as u32
        };
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfam)
            .queue_priorities(&prio)];
        let mut f2 = vk::PhysicalDeviceFeatures2::default().features(f);
        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .push_next(&mut f2)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        if s.clip_ctl {
            exts.push(ash::ext::depth_clip_control::NAME.as_ptr());
            dci = dci.push_next(&mut clip_ctl);
        }
        if s.clip_en {
            exts.push(ash::ext::depth_clip_enable::NAME.as_ptr());
            dci = dci.push_next(&mut clip_en);
        }
        if s.prov_last {
            exts.push(ash::ext::provoking_vertex::NAME.as_ptr());
            dci = dci.push_next(&mut prov);
        }
        if let Some(r) = rob2.as_mut() {
            exts.push(ash::ext::robustness2::NAME.as_ptr());
            dci = dci.push_next(r);
        }
        if s.minlod {
            exts.push(ash::ext::image_view_min_lod::NAME.as_ptr());
            dci = dci.push_next(&mut minlod);
        }
        if s.ia64 {
            exts.push(ash::ext::shader_image_atomic_int64::NAME.as_ptr());
            dci = dci.push_next(&mut ia64);
        }
        if let Some(w) = wg.as_mut() {
            exts.push(ash::khr::workgroup_memory_explicit_layout::NAME.as_ptr());
            dci = dci.push_next(w);
        }
        if let (Some(d), Some((_, khr))) = (deriv.as_mut(), s.deriv) {
            exts.push(if khr {
                KHR_COMPUTE_SHADER_DERIVATIVES.as_ptr()
            } else {
                ash::nv::compute_shader_derivatives::NAME.as_ptr()
            });
            dci = dci.push_next(d);
        }
        if let Some(c) = clock.as_mut() {
            exts.push(ash::khr::shader_clock::NAME.as_ptr());
            dci = dci.push_next(c);
        }
        if s.bary {
            exts.push(ash::khr::fragment_shader_barycentric::NAME.as_ptr());
            dci = dci.push_next(&mut bary);
        }
        if s.mesh {
            exts.push(ash::ext::mesh_shader::NAME.as_ptr());
            dci = dci.push_next(&mut mesh);
        }
        if s.fb {
            exts.push(ash::ext::attachment_feedback_loop_layout::NAME.as_ptr());
            exts.push(ash::ext::attachment_feedback_loop_dynamic_state::NAME.as_ptr());
            dci = dci.push_next(&mut fbl).push_next(&mut fbd);
        }
        if s.m5 {
            exts.push(ash::khr::maintenance5::NAME.as_ptr());
            dci = dci.push_next(&mut m5);
        }
        if s.gpl {
            exts.push(ash::ext::graphics_pipeline_library::NAME.as_ptr());
            exts.push(ash::khr::pipeline_library::NAME.as_ptr());
            dci = dci.push_next(&mut gpl);
        }
        if s.m8 {
            exts.push(KHR_MAINTENANCE8.as_ptr());
            m8.p_next = dci.p_next.cast_mut();
            dci.p_next = (&raw const m8).cast();
        }
        dci = dci.enabled_extension_names(&exts);
        // SAFETY: pd from this instance; every chained struct is a local alive for the call and
        // only features the device reported are enabled.
        let raw =
            unsafe { instance.create_device(pd, &dci, None) }.map_err(vkerr("vkCreateDevice"))?;

        let l = &props.limits;
        let heap_limit = p12
            .max_descriptor_set_update_after_bind_sampled_images
            .min(p12.max_per_stage_descriptor_update_after_bind_sampled_images)
            .min(p12.max_per_stage_update_after_bind_resources);
        let image_heap_capacity = if heap_limit == 0 {
            0
        } else {
            crate::layout::IMAGE_HEAP_CAPACITY.min(1 << heap_limit.ilog2())
        };
        let stages = if subgroup_size_control {
            p13.required_subgroup_size_stages.as_raw()
        } else {
            0
        };
        let compute_ssc = subgroup_size_control
            && stages & vk::ShaderStageFlags::COMPUTE.as_raw() != 0
            && p13.min_subgroup_size <= 64
            && p13.max_subgroup_size >= 64;
        let info = DeviceInfo {
            device_name: props
                .device_name_as_c_str()
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default(),
            driver_name: pdrv
                .driver_name_as_c_str()
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default(),
            is_cpu: props.device_type == vk::PhysicalDeviceType::CPU,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            driver_version: props.driver_version,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
            limits: LayoutLimits {
                max_push_descriptors: ppush.max_push_descriptors,
                max_per_stage_storage_buffers: l.max_per_stage_descriptor_storage_buffers,
                max_per_stage_resources: l.max_per_stage_resources,
                max_per_stage_samplers: l.max_per_stage_descriptor_samplers,
                max_set_storage_buffers: l.max_descriptor_set_storage_buffers,
                max_set_samplers: l.max_descriptor_set_samplers,
                image_heap_capacity,
            },
            subgroup_size: p11.subgroup_size,
            min_subgroup_size: p13.min_subgroup_size,
            max_subgroup_size: p13.max_subgroup_size,
            required_subgroup_size_stages: stages,
            compute_subgroup_size_control: compute_ssc,
            fragment_subgroup_size_control: compute_ssc
                && stages & vk::ShaderStageFlags::FRAGMENT.as_raw() != 0,
            provoking_vertex_last: s.prov_last,
            attachment_feedback_loop: s.fb,
            depth_clip_control: s.clip_ctl,
            depth_clip_enable: s.clip_en,
            depth_clamp: b(sf.depth_clamp),
            mesh_shader: s.mesh,
            graphics_pipeline_library: s.gpl,
            gpl_fast_linking: s.gpl && b(pgpl.graphics_pipeline_library_fast_linking),
            maintenance5: s.m5,
            max_compute_shared_memory: l.max_compute_shared_memory_size,
        };
        Ok((raw, info, true))
    }

    /// Adopts a device created elsewhere.
    ///
    /// # Safety
    /// `raw` must stay valid (not destroyed) for the lifetime of the returned value and every
    /// object created through it; the GPU must be idle when the last reference is dropped
    /// (retired objects are destroyed then). Pipelines and layouts dropped earlier are deferred
    /// until [`Self::seal_retired`] + [`Self::retire_before`] release them, and must have been created from `physical` with the features
    /// in [`REQUIRED_FEATURES_NOTE`] that the SPIR-V uses. `info` must describe that device.
    pub unsafe fn from_external(raw: ash::Device, info: DeviceInfo) -> Arc<Self> {
        let s = Self {
            raw,
            info,
            push_descriptor_flag_ok: true,
            log: Arc::new(ValidationLog::default()),
            owned: None,
            heap_layout: Mutex::new(None),
            graveyard: Mutex::new(Graveyard {
                deferred: true,
                ..Graveyard::default()
            }),
        };
        Arc::new(s)
    }

    /// Test helper: adopts `owner`'s device handle with deferred destruction.
    ///
    /// # Safety
    /// `owner` must outlive the result, and the result's objects must be gone (or released)
    /// before `owner` is dropped.
    #[doc(hidden)]
    pub unsafe fn from_external_for_test(owner: &Arc<Self>) -> Arc<Self> {
        // SAFETY: forwarded caller contract.
        unsafe { Self::from_external(owner.raw.clone(), owner.info.clone()) }
    }

    /// Device facts.
    #[must_use]
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// Validation messages (own instance only; empty for adopted devices).
    #[must_use]
    pub fn validation(&self) -> &ValidationLog {
        &self.log
    }
}

/// A retired Vulkan object waiting until the GPU is done with it.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Retired {
    Pipeline(vk::Pipeline),
    PipelineLayout(vk::PipelineLayout),
    SetLayout(vk::DescriptorSetLayout),
}

/// Deferred destruction (review B2). Objects dropped while command lists may still reference
/// them wait here; the submit side seals them with a timeline value and releases them once the
/// GPU has passed it. On the compile-only device (which cannot submit) nothing is deferred.
#[derive(Default)]
struct Graveyard {
    deferred: bool,
    /// Dropped since the last seal.
    unsealed: Vec<Retired>,
    /// (timeline value, objects), ascending.
    sealed: std::collections::VecDeque<(u64, Vec<Retired>)>,
}

impl PipelineDevice {
    pub(crate) fn retire(&self, r: Retired) {
        let mut g = self
            .graveyard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.deferred {
            g.unsealed.push(r);
        } else {
            drop(g);
            // SAFETY: compile-only device: no command buffer can exist, so nothing uses `r`.
            unsafe { self.destroy_retired(r) };
        }
    }

    /// # Safety
    /// The GPU must be done with the object; it is destroyed exactly once.
    unsafe fn destroy_retired(&self, r: Retired) {
        // SAFETY: caller contract.
        unsafe {
            match r {
                Retired::Pipeline(p) => self.raw.destroy_pipeline(p, None),
                Retired::PipelineLayout(l) => self.raw.destroy_pipeline_layout(l, None),
                Retired::SetLayout(l) => self.raw.destroy_descriptor_set_layout(l, None),
            }
        }
    }

    /// Seals every object dropped so far with `timeline_value`: the value of the last batch that
    /// contains, or will contain, any command list begun before this call. Call it from the
    /// submit side (e.g. right after submitting, with the value of that submit, when no
    /// recorded-but-unsubmitted list from before remains, or with the value those lists will
    /// get). Values must not decrease.
    pub fn seal_retired(&self, timeline_value: u64) {
        let mut g = self
            .graveyard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.unsealed.is_empty() {
            return;
        }
        let objs = std::mem::take(&mut g.unsealed);
        match g.sealed.back_mut() {
            Some((v, list)) if *v >= timeline_value => list.extend(objs),
            _ => g.sealed.push_back((timeline_value, objs)),
        }
    }

    /// Destroys sealed objects whose value the GPU has completed (`completed >= value`).
    /// Returns how many were destroyed.
    pub fn retire_before(&self, completed: u64) -> usize {
        let ready: Vec<Retired> = {
            let mut g = self
                .graveyard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut out = Vec::new();
            while g.sealed.front().is_some_and(|(v, _)| *v <= completed) {
                if let Some((_, l)) = g.sealed.pop_front() {
                    out.extend(l);
                }
            }
            out
        };
        for r in &ready {
            // SAFETY: sealed with a value the GPU has completed; no later list can reference a
            // dropped object (wrappers are borrowed while recording).
            unsafe { self.destroy_retired(*r) };
        }
        ready.len()
    }

    /// Objects waiting (unsealed, sealed).
    #[must_use]
    pub fn retired_pending(&self) -> (usize, usize) {
        let g = self
            .graveyard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            g.unsealed.len(),
            g.sealed.iter().map(|(_, l)| l.len()).sum(),
        )
    }
}

impl Drop for PipelineDevice {
    fn drop(&mut self) {
        // SAFETY: all objects created through this device hold an Arc to it, so they are gone.
        // Retired objects: an adopted device's owner must have waited for the GPU to go idle
        // before dropping the last reference (documented on `from_external`).
        unsafe {
            let g = std::mem::take(
                &mut *self
                    .graveyard
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            for r in g
                .unsealed
                .into_iter()
                .chain(g.sealed.into_iter().flat_map(|(_, l)| l))
            {
                self.destroy_retired(r);
            }
            if let Ok(mut g) = self.heap_layout.lock()
                && let Some(l) = g.take()
            {
                self.raw.destroy_descriptor_set_layout(l, None);
            }
            if let Some(o) = self.owned.take() {
                self.raw.destroy_device(None);
                if let Some((di, m)) = &o.debug {
                    di.destroy_debug_utils_messenger(*m, None);
                }
                o.instance.destroy_instance(None);
            }
        }
    }
}

struct Supported<'a> {
    s11: vk::PhysicalDeviceVulkan11Features<'a>,
    s12: vk::PhysicalDeviceVulkan12Features<'a>,
    s13: vk::PhysicalDeviceVulkan13Features<'a>,
    clip_ctl: bool,
    clip_en: bool,
    prov_last: bool,
    rob2: Option<vk::PhysicalDeviceRobustness2FeaturesEXT<'a>>,
    minlod: bool,
    ia64: bool,
    wg: Option<vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR<'a>>,
    deriv: Option<(
        vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV<'a>,
        bool,
    )>,
    clock: Option<vk::PhysicalDeviceShaderClockFeaturesKHR<'a>>,
    bary: bool,
    mesh: bool,
    fb: bool,
    m5: bool,
    gpl: bool,
    m8: bool,
}

pub(crate) fn vkerr(what: &'static str) -> impl Fn(vk::Result) -> Error {
    move |r| Error::Vulkan {
        what,
        result: r.as_raw(),
    }
}

#[cfg(test)]
mod tests {
    /// The compile path must not be able to submit work: no queue retrieval, command pool,
    /// command buffer or submit call anywhere in this crate.
    #[test]
    fn crate_sources_never_submit() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let forbidden = [
            ["get_device", "_queue"].concat(),
            ["queue", "_submit"].concat(),
            ["create_command", "_pool"].concat(),
            ["allocate_command", "_buffers"].concat(),
            ["cmd_", "dispatch"].concat(),
            ["cmd_", "draw"].concat(),
        ];
        // Sub-modules in folders (src/fuel) are checked too.
        let mut dirs = vec![dir];
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    dirs.push(p);
                    continue;
                }
                let text = std::fs::read_to_string(&p).unwrap();
                for f in &forbidden {
                    assert!(!text.contains(f.as_str()), "{} contains {f}", p.display());
                }
            }
        }
    }
}
