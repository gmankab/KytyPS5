//! Instance and device creation, device selection policy, validation capture.

use std::ffi::{CStr, CString, c_void};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::caps::{self, Capabilities, Features};
use crate::error::{VkError, VkResultExt};
use crate::queue::SubmitQueue;

/// Environment variable that must be `1` before any non-CPU device may be selected.
pub const ALLOW_REAL_GPU_ENV: &str = "PSVI_ALLOW_REAL_GPU";

/// Which physical devices may be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevicePolicy {
    /// Only CPU (software) devices such as lavapipe. The default: cannot hang the desktop.
    #[default]
    CpuOnly,
    /// Prefer a real GPU, but only if `PSVI_ALLOW_REAL_GPU=1` is set; otherwise behaves like
    /// [`DevicePolicy::CpuOnly`].
    RealGpuIfAllowed,
}

/// How to create a [`Context`].
#[derive(Debug, Clone)]
pub struct ContextConfig {
    pub app_name: String,
    pub policy: DevicePolicy,
    /// Enable `VK_LAYER_KHRONOS_validation` (fails if not installed).
    pub validation: bool,
    /// Echo validation messages to stderr.
    pub print_validation: bool,
    /// With `validation`: also enable synchronization validation (missing barriers, hazards).
    pub sync_validation: bool,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            app_name: "psvi".into(),
            policy: DevicePolicy::CpuOnly,
            validation: false,
            print_validation: true,
            sync_validation: false,
        }
    }
}

/// Validation and debug messages captured by the messenger.
#[derive(Debug, Default)]
pub struct ValidationLog {
    errors: AtomicU64,
    warnings: AtomicU64,
    messages: Mutex<Vec<String>>,
    print: bool,
}

impl ValidationLog {
    const KEEP: usize = 256;

    /// Number of error-severity validation messages so far.
    pub fn error_count(&self) -> u64 {
        self.errors.load(Ordering::Relaxed)
    }
    /// Number of other messages (warnings, performance, loader/general errors) so far.
    pub fn warning_count(&self) -> u64 {
        self.warnings.load(Ordering::Relaxed)
    }
    /// The first messages (errors and warnings), bounded.
    pub fn messages(&self) -> Vec<String> {
        match self.messages.lock() {
            Ok(g) => g.clone(),
            Err(e) => e.into_inner().clone(),
        }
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
        let mut g = match self.messages.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        if g.len() < Self::KEEP {
            g.push(text);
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
    // SAFETY: `user` is the `ValidationLog` kept alive by `DeviceShared` until after the
    // messenger is destroyed; `data` is valid for the duration of the callback per the spec.
    let (log, data) = unsafe { (&*(user as *const ValidationLog), &*data) };
    let msg = if data.p_message.is_null() {
        String::new()
    } else {
        // SAFETY: the loader passes a NUL-terminated string.
        unsafe { CStr::from_ptr(data.p_message) }
            .to_string_lossy()
            .into_owned()
    };
    let error = severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR);
    // Only validation-type errors count as errors. General messages (the loader complaining
    // about a broken third-party implicit layer, for example) are recorded as warnings.
    log.record(
        error && ty.contains(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION),
        msg,
    );
    vk::FALSE
}

/// Everything resources need to destroy themselves. Shared by `Arc`; destroyed last.
pub(crate) struct DeviceShared {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub debug_instance: Option<ash::ext::debug_utils::Instance>,
    pub messenger: vk::DebugUtilsMessengerEXT,
    pub log: Arc<ValidationLog>,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub debug_device: Option<ash::ext::debug_utils::Device>,
    pub push_descriptor: Option<ash::khr::push_descriptor::Device>,
    pub allocator: ManuallyDrop<Mutex<gpu_allocator::vulkan::Allocator>>,
    pub caps: Capabilities,
}

impl DeviceShared {
    /// Names a Vulkan object for debuggers and validation messages (no-op without debug utils).
    pub fn name<H: vk::Handle>(&self, handle: H, name: &str) {
        let Some(d) = &self.debug_device else { return };
        let Ok(c) = CString::new(name) else { return };
        let info = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(handle)
            .object_name(&c);
        // SAFETY: handle belongs to this device; the name string outlives the call.
        let _ = unsafe { d.set_debug_utils_object_name(&info) };
    }

    pub fn lock_allocator(&self) -> std::sync::MutexGuard<'_, gpu_allocator::vulkan::Allocator> {
        match self.allocator.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        }
    }
}

impl Drop for DeviceShared {
    fn drop(&mut self) {
        // SAFETY: last reference: every resource holding an Arc is gone, so nothing uses the
        // device. Teardown order: wait idle, allocator (frees memory), device, messenger, instance.
        unsafe {
            let _ = self.device.device_wait_idle();
            ManuallyDrop::drop(&mut self.allocator);
            self.device.destroy_device(None);
            if let Some(d) = &self.debug_instance {
                if self.messenger != vk::DebugUtilsMessengerEXT::null() {
                    d.destroy_debug_utils_messenger(self.messenger, None);
                }
            }
            self.instance.destroy_instance(None);
        }
        let _ = &self.entry;
    }
}

/// The explicit Vulkan context: instance, one device, its graphics+compute queue with one
/// timeline semaphore. No globals: every resource is created from a context.
pub struct Context {
    pub(crate) shared: Arc<DeviceShared>,
    queue: SubmitQueue,
}

fn real_gpu_allowed() -> bool {
    std::env::var(ALLOW_REAL_GPU_ENV).is_ok_and(|v| v == "1")
}

/// Decides whether a probed device is acceptable under the policy. Pure, for tests.
pub fn device_acceptable(
    policy: DevicePolicy,
    is_cpu: bool,
    allow_env: bool,
) -> Result<(), &'static str> {
    if is_cpu {
        return Ok(());
    }
    match policy {
        DevicePolicy::CpuOnly => Err("not a CPU device and the policy is CpuOnly"),
        DevicePolicy::RealGpuIfAllowed if allow_env => Ok(()),
        DevicePolicy::RealGpuIfAllowed => {
            Err("not a CPU device and PSVI_ALLOW_REAL_GPU=1 is not set")
        }
    }
}

impl Context {
    /// Creates instance, selects a device by policy, creates the device and its queue.
    pub fn new(config: &ContextConfig) -> Result<Self, VkError> {
        // SAFETY: loading the system Vulkan loader; its initialisation has no preconditions.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| VkError::Loading(e.to_string()))?;
        let log = Arc::new(ValidationLog {
            print: config.print_validation,
            ..ValidationLog::default()
        });

        // SAFETY: entry is valid; enumeration calls have no other preconditions.
        let layers = unsafe { entry.enumerate_instance_layer_properties() }
            .ctx("vkEnumerateInstanceLayerProperties")?;
        // SAFETY: as above.
        let inst_exts = unsafe { entry.enumerate_instance_extension_properties(None) }
            .ctx("vkEnumerateInstanceExtensionProperties")?;
        let has_layer = |n: &CStr| {
            layers
                .iter()
                .any(|l| l.layer_name_as_c_str().is_ok_and(|x| x == n))
        };
        let has_iext = |n: &CStr| {
            inst_exts
                .iter()
                .any(|e| e.extension_name_as_c_str().is_ok_and(|x| x == n))
        };

        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        let mut layer_ptrs = Vec::new();
        if config.validation {
            if !has_layer(validation_layer) {
                return Err(VkError::MissingValidationLayer);
            }
            layer_ptrs.push(validation_layer.as_ptr());
        }
        let debug_utils = has_iext(ash::ext::debug_utils::NAME);
        let mut ext_ptrs = Vec::new();
        if debug_utils {
            ext_ptrs.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let mut flags = vk::InstanceCreateFlags::empty();
        if has_iext(ash::khr::portability_enumeration::NAME) {
            ext_ptrs.push(ash::khr::portability_enumeration::NAME.as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        let mut sync_validation = false;
        if config.validation && config.sync_validation {
            // SAFETY: entry is valid; the layer name is a NUL-terminated literal.
            let lexts =
                unsafe { entry.enumerate_instance_extension_properties(Some(validation_layer)) }
                    .unwrap_or_default();
            if lexts.iter().any(|e| {
                e.extension_name_as_c_str()
                    .is_ok_and(|x| x == ash::ext::validation_features::NAME)
            }) {
                ext_ptrs.push(ash::ext::validation_features::NAME.as_ptr());
                sync_validation = true;
            }
        }
        let enabled_vf = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut vf = vk::ValidationFeaturesEXT::default().enabled_validation_features(&enabled_vf);
        let app_name = CString::new(config.app_name.clone()).unwrap_or_default();
        let app = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .engine_name(c"psvi")
            .api_version(vk::API_VERSION_1_3);
        let mut messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(debug_callback))
            .user_data(Arc::as_ptr(&log) as *mut c_void);
        let mut ici = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layer_ptrs)
            .enabled_extension_names(&ext_ptrs)
            .flags(flags);
        if debug_utils {
            ici = ici.push_next(&mut messenger_info);
        }
        if sync_validation {
            ici = ici.push_next(&mut vf);
        }
        // SAFETY: all pointers in `ici` reference locals alive for this call.
        let instance = unsafe { entry.create_instance(&ici, None) }.ctx("vkCreateInstance")?;

        // From here on, errors must destroy the instance.
        let mut owned = false;
        let result = Self::finish(
            config,
            entry.clone(),
            instance.clone(),
            debug_utils,
            &messenger_info,
            log,
            &mut owned,
        );
        if result.is_err() && !owned {
            // SAFETY: nothing else references the instance on this path (finish cleans its own
            // objects before returning an error, and `owned` is false until DeviceShared exists).
            unsafe { instance.destroy_instance(None) };
        }
        result
    }

    fn finish(
        config: &ContextConfig,
        entry: ash::Entry,
        instance: ash::Instance,
        debug_utils: bool,
        messenger_info: &vk::DebugUtilsMessengerCreateInfoEXT<'_>,
        log: Arc<ValidationLog>,
        owned: &mut bool,
    ) -> Result<Self, VkError> {
        let allow_env = real_gpu_allowed();
        // SAFETY: valid instance.
        let pds =
            unsafe { instance.enumerate_physical_devices() }.ctx("vkEnumeratePhysicalDevices")?;
        let mut rejected = Vec::new();
        let mut best: Option<(i32, vk::PhysicalDevice, caps::Probe)> = None;
        for pd in pds {
            // SAFETY: pd comes from this instance.
            let probe = unsafe { caps::probe(&instance, pd) };
            let c = &probe.caps;
            let reject = |why: String| format!("{} ({}): {why}", c.device_name, c.device_type);
            if let Err(why) = device_acceptable(config.policy, c.is_cpu, allow_env) {
                rejected.push(reject(why.to_string()));
                continue;
            }
            if c.api_version[0] < 1 || (c.api_version[0] == 1 && c.api_version[1] < 3) {
                rejected.push(reject(format!("Vulkan {:?} < 1.3", c.api_version)));
                continue;
            }
            if c.queue_family == u32::MAX {
                rejected.push(reject("no graphics+compute queue".into()));
                continue;
            }
            let missing = caps::missing_required(&c.available);
            if !missing.is_empty() {
                rejected.push(reject(format!("missing {missing:?}")));
                continue;
            }
            let score = match (config.policy, c.is_cpu) {
                (DevicePolicy::RealGpuIfAllowed, false) => 2,
                _ => 1,
            };
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, pd, probe));
            }
        }
        let Some((_, physical, probe)) = best else {
            return Err(VkError::NoSuitableDevice(if rejected.is_empty() {
                "no Vulkan devices".into()
            } else {
                rejected.join("; ")
            }));
        };
        let mut caps = probe.caps;
        // Belt and braces: the policy check is repeated on the final choice.
        if let Err(why) = device_acceptable(config.policy, caps.is_cpu, allow_env) {
            return Err(VkError::NoSuitableDevice(why.into()));
        }
        let en = caps::to_enable(&caps.available);
        caps.enabled = en;

        let mut dev_exts: Vec<*const i8> = vec![caps::EXT_PUSH_DESCRIPTOR.as_ptr()];
        if en.graphics_pipeline_library {
            dev_exts.push(caps::EXT_GPL.as_ptr());
            dev_exts.push(caps::EXT_PIPELINE_LIBRARY.as_ptr());
        }
        for (on, name) in [
            (en.memory_budget, caps::EXT_MEMORY_BUDGET),
            (en.calibrated_timestamps, caps::EXT_CALIBRATED),
            (en.buffer_marker_amd, caps::EXT_BUFFER_MARKER),
            (en.device_fault, caps::EXT_DEVICE_FAULT),
        ] {
            if on {
                dev_exts.push(name.as_ptr());
            }
        }
        let _ = &probe.extensions;
        let f10 = vk::PhysicalDeviceFeatures::default()
            .shader_int64(en.shader_int64)
            .shader_int16(en.shader_int16)
            .shader_float64(en.shader_float64)
            .multi_draw_indirect(en.multi_draw_indirect)
            .draw_indirect_first_instance(en.draw_indirect_first_instance);
        let mut f2 = vk::PhysicalDeviceFeatures2::default().features(f10);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(en.storage_buffer_16bit);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(en.timeline_semaphore)
            .buffer_device_address(en.buffer_device_address)
            .runtime_descriptor_array(en.runtime_descriptor_array)
            .descriptor_binding_partially_bound(en.descriptor_binding_partially_bound)
            .descriptor_binding_sampled_image_update_after_bind(en.sampled_image_update_after_bind)
            .descriptor_binding_storage_image_update_after_bind(en.storage_image_update_after_bind)
            .shader_sampled_image_array_non_uniform_indexing(en.sampled_image_non_uniform_indexing)
            .host_query_reset(en.host_query_reset)
            .draw_indirect_count(en.draw_indirect_count)
            .scalar_block_layout(en.scalar_block_layout)
            .vulkan_memory_model(en.vulkan_memory_model)
            .storage_buffer8_bit_access(en.storage_buffer_8bit);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(en.synchronization2)
            .dynamic_rendering(en.dynamic_rendering)
            .maintenance4(en.maintenance4);
        let mut fgpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
            .graphics_pipeline_library(en.graphics_pipeline_library);
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(caps.queue_family)
            .queue_priorities(&prio)];
        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&dev_exts)
            .push_next(&mut f2)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        if en.graphics_pipeline_library {
            dci = dci.push_next(&mut fgpl);
        }
        // SAFETY: physical comes from this instance; all chained structs are locals alive for
        // the call; only features the probe reported as available are enabled.
        let device =
            unsafe { instance.create_device(physical, &dci, None) }.ctx("vkCreateDevice")?;

        let (debug_instance, messenger, debug_device) = if debug_utils {
            let di = ash::ext::debug_utils::Instance::new(&entry, &instance);
            // SAFETY: valid instance; the user-data pointer is kept alive by `log` in DeviceShared.
            let m = unsafe { di.create_debug_utils_messenger(messenger_info, None) }
                .unwrap_or_default();
            let dd = ash::ext::debug_utils::Device::new(&instance, &device);
            (Some(di), m, Some(dd))
        } else {
            (None, vk::DebugUtilsMessengerEXT::null(), None)
        };
        let push_descriptor = Some(ash::khr::push_descriptor::Device::new(&instance, &device));
        let allocator =
            gpu_allocator::vulkan::Allocator::new(&gpu_allocator::vulkan::AllocatorCreateDesc {
                instance: instance.clone(),
                device: device.clone(),
                physical_device: physical,
                debug_settings: gpu_allocator::AllocatorDebugSettings::default(),
                buffer_device_address: en.buffer_device_address,
                allocation_sizes: gpu_allocator::AllocationSizes::default(),
            });
        let allocator = match allocator {
            Ok(a) => a,
            Err(e) => {
                // SAFETY: device and messenger were just created and are unused.
                unsafe {
                    device.destroy_device(None);
                    if let Some(di) = &debug_instance {
                        di.destroy_debug_utils_messenger(messenger, None);
                    }
                }
                return Err(VkError::Allocation(e.to_string()));
            }
        };
        // SAFETY: queue family index and queue index 0 were requested in `qci`.
        let raw_queue = unsafe { device.get_device_queue(caps.queue_family, 0) };
        let shared = Arc::new(DeviceShared {
            entry,
            instance,
            debug_instance,
            messenger,
            log,
            physical,
            device,
            debug_device,
            push_descriptor,
            allocator: ManuallyDrop::new(Mutex::new(allocator)),
            caps,
        });
        // The instance is owned by `shared` from here; its Drop destroys everything.
        *owned = true;
        shared.name(raw_queue, "psvi.queue.graphics");
        let queue = SubmitQueue::new(Arc::clone(&shared), raw_queue, "psvi.timeline.graphics")?;
        Ok(Self { shared, queue })
    }

    /// The capabilities of the selected device (what is available and what is enabled).
    #[must_use]
    pub fn caps(&self) -> &Capabilities {
        &self.shared.caps
    }

    /// Enabled features.
    #[must_use]
    pub fn features(&self) -> &Features {
        &self.shared.caps.enabled
    }

    /// Validation messages captured so far.
    #[must_use]
    pub fn validation(&self) -> &ValidationLog {
        &self.shared.log
    }

    /// The graphics+compute queue with its timeline.
    #[must_use]
    pub fn queue(&self) -> &SubmitQueue {
        &self.queue
    }

    /// Names any Vulkan object of this device.
    pub fn name_object<H: vk::Handle>(&self, handle: H, name: &str) {
        self.shared.name(handle, name);
    }

    /// The push-descriptor extension functions (required feature).
    #[must_use]
    pub fn push_descriptor(&self) -> Option<&ash::khr::push_descriptor::Device> {
        self.shared.push_descriptor.as_ref()
    }

    /// The selected physical device.
    #[must_use]
    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.shared.physical
    }

    /// The raw `ash` device, for code that needs a call the wrapper does not cover.
    #[must_use]
    pub fn raw_device(&self) -> &ash::Device {
        &self.shared.device
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_refuses_real_gpu_without_opt_in() {
        assert!(device_acceptable(DevicePolicy::CpuOnly, true, false).is_ok());
        assert!(device_acceptable(DevicePolicy::CpuOnly, false, true).is_err());
        assert!(device_acceptable(DevicePolicy::RealGpuIfAllowed, false, false).is_err());
        assert!(device_acceptable(DevicePolicy::RealGpuIfAllowed, false, true).is_ok());
    }
}
