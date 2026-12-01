//! Instance and device creation, device selection policy, validation capture.

use std::ffi::{CStr, CString, c_void};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::caps::{self, Capabilities, Features};
use crate::error::{VkError, VkResultExt};
use crate::lifetime::{Garbage, Lifetimes};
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

/// Which window-system extensions the instance enables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceSupport {
    /// No surfaces (the default; no WSI extension is enabled).
    #[default]
    None,
    /// `VK_KHR_surface` + `VK_EXT_headless_surface` (when the loader offers it).
    Headless,
    /// `VK_KHR_surface`, every platform surface extension the loader offers for this OS
    /// (Wayland/Xlib/XCB on Unix, Win32 on Windows, Metal on macOS) and headless when offered.
    Platform,
}

/// Device options beyond [`ContextConfig`] (kept separate so existing config literals compile).
#[derive(Debug, Clone, Default)]
pub struct DeviceOptions {
    /// Window-system support; `VK_KHR_swapchain` is enabled with any value but `None`.
    pub surfaces: SurfaceSupport,
    /// Enable `robustBufferAccess` + `robustBufferAccess2` when offered (hardware bounds
    /// checks; costs on every buffer access, so off by default).
    pub robust_buffer_access2: bool,
    /// Enable `robustImageAccess2` (and core `robustImageAccess`) when offered.
    pub robust_image_access2: bool,
    /// Debug object names and command labels. `None`: on with validation or in debug builds,
    /// off otherwise, so release recording pays nothing for them.
    pub debug_markers: Option<bool>,
    /// Enable `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` (with deferred host
    /// operations) when the device offers all three; off by default. Ray-query modules and the
    /// BVH mirror of the GPU test harness need it.
    pub ray_query: bool,
}

/// Live memory budget of one heap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HeapBudget {
    pub size: u64,
    /// Bytes this process may use (`VK_EXT_memory_budget`; the heap size without it).
    pub budget: u64,
    /// Bytes this process uses (`VK_EXT_memory_budget`; the allocator's own count without it).
    pub usage: u64,
    pub device_local: bool,
    pub host_visible: bool,
}

/// Memory budgets for the caches (ARCHITECTURE §7.2).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemoryBudget {
    pub heaps: Vec<HeapBudget>,
    /// Whether `budget`/`usage` come from `VK_EXT_memory_budget`.
    pub from_extension: bool,
}

impl MemoryBudget {
    /// Sum of the budgets of device-local heaps (VRAM on a discrete card).
    #[must_use]
    pub fn device_local_budget(&self) -> u64 {
        self.heaps
            .iter()
            .filter(|h| h.device_local)
            .map(|h| h.budget)
            .sum()
    }
    /// Sum of the sizes of device-local heaps (fixed, unlike the budget).
    #[must_use]
    pub fn device_local_size(&self) -> u64 {
        self.heaps
            .iter()
            .filter(|h| h.device_local)
            .map(|h| h.size)
            .sum()
    }
    /// Sum of device-local usage.
    #[must_use]
    pub fn device_local_usage(&self) -> u64 {
        self.heaps
            .iter()
            .filter(|h| h.device_local)
            .map(|h| h.usage)
            .sum()
    }
    /// Sum of the budgets of the other heaps (system memory the device can reach).
    #[must_use]
    pub fn host_budget(&self) -> u64 {
        self.heaps
            .iter()
            .filter(|h| !h.device_local)
            .map(|h| h.budget)
            .sum()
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
#[doc(hidden)]
pub struct DeviceShared {
    pub(crate) entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) debug_instance: Option<ash::ext::debug_utils::Instance>,
    pub(crate) messenger: vk::DebugUtilsMessengerEXT,
    pub(crate) log: Arc<ValidationLog>,
    pub(crate) physical: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    pub(crate) debug_device: Option<ash::ext::debug_utils::Device>,
    pub(crate) push_descriptor: Option<ash::khr::push_descriptor::Device>,
    pub(crate) surface_fn: Option<ash::khr::surface::Instance>,
    pub(crate) headless_fn: Option<ash::ext::headless_surface::Instance>,
    pub(crate) swapchain_fn: Option<ash::khr::swapchain::Device>,
    pub(crate) exec_fn: Option<ash::khr::pipeline_executable_properties::Device>,
    pub(crate) mesh_fn: Option<ash::ext::mesh_shader::Device>,
    pub(crate) accel_fn: Option<ash::khr::acceleration_structure::Device>,
    pub(crate) instance_extensions: Vec<String>,
    pub(crate) allocator: ManuallyDrop<Mutex<gpu_allocator::vulkan::Allocator>>,
    pub(crate) caps: Capabilities,
    /// Highest timeline value submitted on the device's queue (0 for compile-only devices).
    pub(crate) submitted: AtomicU64,
    pub(crate) lifetimes: Mutex<Lifetimes>,
    /// Whether the lifetimes queue may hold entries (cheap check on the submit path).
    pub(crate) garbage_pending: std::sync::atomic::AtomicBool,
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

    fn lock_lifetimes(&self) -> std::sync::MutexGuard<'_, Lifetimes> {
        match self.lifetimes.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        }
    }

    /// A command list starts recording; returns its sequence number.
    pub(crate) fn begin_recording(&self) -> u64 {
        self.lock_lifetimes().begin()
    }

    /// A command list was submitted or abandoned.
    pub(crate) fn end_recording(&self, seq: u64) {
        self.lock_lifetimes().resolve(seq);
    }

    pub(crate) fn note_submitted(&self, v: u64) {
        self.submitted.fetch_max(v, Ordering::AcqRel);
    }

    /// Hands a raw object over for deferred destruction (see [`crate::lifetime`]).
    pub(crate) fn retire(&self, g: Garbage) {
        let now = {
            let mut l = self.lock_lifetimes();
            let r = l.push(g, self.submitted.load(Ordering::Acquire));
            if r.is_none() {
                self.garbage_pending.store(true, Ordering::Release);
            }
            r
        };
        if let Some(g) = now {
            // SAFETY: no command list could have recorded the object and nothing was submitted.
            unsafe { g.destroy(self) };
        }
    }

    /// Destroys what the timeline value `completed` frees. Returns how many objects.
    pub(crate) fn collect_garbage(&self, completed: u64) -> usize {
        let ready = {
            let mut l = self.lock_lifetimes();
            let r = l.take_ready(self.submitted.load(Ordering::Acquire), completed);
            if l.is_empty() {
                self.garbage_pending.store(false, Ordering::Release);
            }
            r
        };
        let n = ready.len();
        for g in ready {
            // SAFETY: the lifetimes queue released it: no open list can reference it and the
            // timeline passed every submission that could.
            unsafe { g.destroy(self) };
        }
        n
    }

    pub(crate) fn memory_budget(&self) -> MemoryBudget {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let ext = self.caps.enabled.memory_budget;
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default();
        if ext {
            p2 = p2.push_next(&mut b);
        }
        // SAFETY: physical device of this instance; the chained struct is a local.
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical, &mut p2)
        };
        let mp = p2.memory_properties;
        let mut alloc_usage = vec![0u64; mp.memory_heap_count as usize];
        if !ext {
            let total = self.lock_allocator().generate_report().total_capacity_bytes;
            // Without the extension the allocator's total is charged to the first
            // device-local heap: a coarse fallback.
            if let Some(i) = mp
                .memory_heaps_as_slice()
                .iter()
                .position(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            {
                alloc_usage[i] = total;
            }
        }
        let heaps = mp
            .memory_heaps_as_slice()
            .iter()
            .enumerate()
            .map(|(i, h)| HeapBudget {
                size: h.size,
                budget: if ext { b.heap_budget[i] } else { h.size },
                usage: if ext { b.heap_usage[i] } else { alloc_usage[i] },
                device_local: h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                host_visible: self.caps.heaps.get(i).is_some_and(|x| x.host_visible),
            })
            .collect();
        MemoryBudget {
            heaps,
            from_extension: ext,
        }
    }

    pub(crate) fn has_garbage(&self) -> bool {
        self.garbage_pending.load(Ordering::Acquire)
    }
}

impl Drop for DeviceShared {
    fn drop(&mut self) {
        // SAFETY: last reference: every resource holding an Arc is gone, so nothing uses the
        // device. Teardown order: wait idle, allocator (frees memory), device, messenger, instance.
        unsafe {
            let _ = self.device.device_wait_idle();
            let all = match self.lifetimes.get_mut() {
                Ok(l) => l.take_all(),
                Err(e) => e.into_inner().take_all(),
            };
            for g in all {
                g.destroy(self);
            }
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

/// Environment variable naming the device to use (a case-insensitive part of its name, e.g.
/// `4070 Ti`): every device whose name does not contain it is rejected. Unset or empty: no
/// restriction. For hosts with several GPUs, where the first acceptable one would be taken.
pub const DEVICE_NAME_ENV: &str = "PSVI_VK_DEVICE";

/// Whether `name` passes the [`DEVICE_NAME_ENV`] filter `filter`. Pure, for tests.
#[must_use]
pub fn device_name_selected(filter: Option<&str>, name: &str) -> bool {
    match filter.map(str::trim) {
        None | Some("") => true,
        Some(f) => name.to_lowercase().contains(&f.to_lowercase()),
    }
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

pub(crate) mod sealed {
    /// Access to the shared device of a context flavour (not nameable outside the crate).
    pub trait Sealed {
        fn shared(&self) -> &std::sync::Arc<super::DeviceShared>;
    }
}

/// A context flavour objects can be created from: [`Context`] (full: queue, submission) or
/// [`crate::CompileContext`] (compile-only: no queue, cannot submit). Sealed.
pub trait DeviceContext: sealed::Sealed {
    /// The device's capabilities.
    fn capabilities(&self) -> &Capabilities {
        &self.shared().caps
    }
    /// Validation messages captured so far.
    fn validation_log(&self) -> &ValidationLog {
        &self.shared().log
    }
    /// Hands a raw object created on this device to the lifetime model: it is destroyed once
    /// no command list that was begun before this call can still execute (see the crate docs).
    ///
    /// # Safety
    /// `obj` must be a live object of this device, owned by the caller and not used (recorded,
    /// written into descriptors, destroyed) by anyone after this call.
    unsafe fn retire_raw(&self, obj: crate::lifetime::RawObject) {
        self.shared().retire(obj.into());
    }
    /// Takes ownership of a raw object created on this device; it is retired (deferred
    /// destruction) when the returned value is dropped. Raw objects of other crates thereby
    /// share the wrapper's one lifetime model instead of destroying handles themselves.
    ///
    /// # Safety
    /// `obj` must be a live object of this device that nobody else destroys.
    unsafe fn adopt(&self, obj: crate::lifetime::RawObject) -> crate::lifetime::Adopted {
        crate::lifetime::Adopted {
            shared: std::sync::Arc::clone(self.shared()),
            obj,
        }
    }
    /// What the device supports for `format` (sampled, storage, attachment, blit, ...).
    fn format_support(&self, format: vk::Format) -> crate::format::FormatSupport {
        crate::format::format_support(self.shared(), format)
    }
    /// The device's limits for an image description; `None` when the combination is not
    /// supported at all.
    fn image_format_limits(
        &self,
        d: &crate::image::ImageDesc<'_>,
    ) -> Option<crate::format::ImageFormatLimits> {
        d.format_limits(self.shared())
    }
}

impl sealed::Sealed for Context {
    #[inline]
    fn shared(&self) -> &Arc<DeviceShared> {
        &self.shared
    }
}
impl DeviceContext for Context {}

#[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
const PLATFORM_SURFACES: &[&CStr] = &[
    c"VK_KHR_wayland_surface",
    c"VK_KHR_xlib_surface",
    c"VK_KHR_xcb_surface",
];
#[cfg(windows)]
const PLATFORM_SURFACES: &[&CStr] = &[c"VK_KHR_win32_surface"];
#[cfg(target_os = "macos")]
const PLATFORM_SURFACES: &[&CStr] = &[c"VK_EXT_metal_surface"];
#[cfg(target_os = "android")]
const PLATFORM_SURFACES: &[&CStr] = &[c"VK_KHR_android_surface"];
#[cfg(not(any(unix, windows)))]
const PLATFORM_SURFACES: &[&CStr] = &[];

/// Creates instance and device. `fetch_queue = false` creates a compile-only device: the queue
/// is never retrieved, so nothing can be submitted on it.
pub(crate) fn create_shared(
    config: &ContextConfig,
    options: &DeviceOptions,
    fetch_queue: bool,
) -> Result<(Arc<DeviceShared>, Option<vk::Queue>), VkError> {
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
    let mut ext_names: Vec<&CStr> = Vec::new();
    if debug_utils {
        ext_names.push(ash::ext::debug_utils::NAME);
    }
    let mut flags = vk::InstanceCreateFlags::empty();
    if has_iext(ash::khr::portability_enumeration::NAME) {
        ext_names.push(ash::khr::portability_enumeration::NAME);
        flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
    }
    let mut surfaces = false;
    let mut headless = false;
    if options.surfaces != SurfaceSupport::None && has_iext(ash::khr::surface::NAME) {
        surfaces = true;
        ext_names.push(ash::khr::surface::NAME);
        if has_iext(ash::ext::headless_surface::NAME) {
            headless = true;
            ext_names.push(ash::ext::headless_surface::NAME);
        }
        if options.surfaces == SurfaceSupport::Platform {
            for n in PLATFORM_SURFACES {
                if has_iext(n) {
                    ext_names.push(n);
                }
            }
        }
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
            ext_names.push(ash::ext::validation_features::NAME);
            sync_validation = true;
        }
    }
    let ext_ptrs: Vec<*const std::ffi::c_char> = ext_names.iter().map(|n| n.as_ptr()).collect();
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
    let instance_extensions: Vec<String> = ext_names
        .iter()
        .map(|n| n.to_string_lossy().into_owned())
        .collect();

    // From here on, errors must destroy the instance.
    let mut owned = false;
    let result = finish(
        config,
        options,
        fetch_queue,
        Instance {
            entry: entry.clone(),
            instance: instance.clone(),
            debug_utils,
            surfaces,
            headless,
            extensions: instance_extensions,
        },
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

struct Instance {
    entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: bool,
    surfaces: bool,
    headless: bool,
    extensions: Vec<String>,
}

#[allow(clippy::too_many_lines)]
fn finish(
    config: &ContextConfig,
    options: &DeviceOptions,
    fetch_queue: bool,
    inst: Instance,
    messenger_info: &vk::DebugUtilsMessengerCreateInfoEXT<'_>,
    log: Arc<ValidationLog>,
    owned: &mut bool,
) -> Result<(Arc<DeviceShared>, Option<vk::Queue>), VkError> {
    let Instance {
        entry,
        instance,
        debug_utils,
        surfaces,
        headless,
        extensions: instance_extensions,
    } = inst;
    let allow_env = real_gpu_allowed();
    let name_filter = std::env::var(DEVICE_NAME_ENV).ok();
    // SAFETY: valid instance.
    let pds = unsafe { instance.enumerate_physical_devices() }.ctx("vkEnumeratePhysicalDevices")?;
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
        if !device_name_selected(name_filter.as_deref(), &c.device_name) {
            rejected.push(reject(format!(
                "name does not contain {DEVICE_NAME_ENV}={:?}",
                name_filter.as_deref().unwrap_or_default()
            )));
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
    let mut en = caps::to_enable_with(&caps.available, options);
    en.swapchain &= surfaces;
    caps.enabled = en;
    let _ = &probe.extensions;

    let mut dev_exts: Vec<*const std::ffi::c_char> = vec![caps::EXT_PUSH_DESCRIPTOR.as_ptr()];
    if en.graphics_pipeline_library {
        dev_exts.push(caps::EXT_GPL.as_ptr());
        dev_exts.push(caps::EXT_PIPELINE_LIBRARY.as_ptr());
    }
    let robustness2 = en.null_descriptor || en.robust_buffer_access2 || en.robust_image_access2;
    for (on, name) in [
        (en.memory_budget, caps::EXT_MEMORY_BUDGET),
        (en.calibrated_timestamps, caps::EXT_CALIBRATED),
        (en.buffer_marker_amd, caps::EXT_BUFFER_MARKER),
        (en.device_fault, caps::EXT_DEVICE_FAULT),
        (robustness2, caps::EXT_ROBUSTNESS2),
        (en.pipeline_executable_properties, caps::EXT_PIPELINE_EXEC),
        (en.swapchain, caps::EXT_SWAPCHAIN),
        (en.external_memory_host, caps::EXT_EXTERNAL_MEMORY_HOST),
    ] {
        if on {
            dev_exts.push(name.as_ptr());
        }
    }

    // Every available core feature is enabled (translated SPIR-V needs a wide set), except
    // robustness (costs on every access; on request only), sparse residency, protected memory
    // and buffer-address capture/replay.
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let f10 = {
        let mut q = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        // SAFETY: physical device of this instance; chained structs are locals.
        unsafe { instance.get_physical_device_features2(physical, &mut q) };
        let mut f10 = q.features;
        f10.robust_buffer_access = vk::Bool32::from(en.robust_buffer_access);
        f10.sparse_binding = vk::FALSE;
        f10.sparse_residency_buffer = vk::FALSE;
        f10.sparse_residency_image2_d = vk::FALSE;
        f10.sparse_residency_image3_d = vk::FALSE;
        f10.sparse_residency2_samples = vk::FALSE;
        f10.sparse_residency4_samples = vk::FALSE;
        f10.sparse_residency8_samples = vk::FALSE;
        f10.sparse_residency16_samples = vk::FALSE;
        f10.sparse_residency_aliased = vk::FALSE;
        f10
    };
    // The query chained the structs together; unlink before re-chaining for device creation.
    f11.p_next = std::ptr::null_mut();
    f12.p_next = std::ptr::null_mut();
    f13.p_next = std::ptr::null_mut();
    f11.protected_memory = vk::FALSE;
    f12.buffer_device_address_capture_replay = vk::FALSE;
    f12.buffer_device_address_multi_device = vk::FALSE;
    f13.robust_image_access =
        vk::Bool32::from(f13.robust_image_access == vk::TRUE && options.robust_image_access2);
    let mut f2 = vk::PhysicalDeviceFeatures2::default().features(f10);
    let mut fgpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
        .graphics_pipeline_library(en.graphics_pipeline_library);
    let mut frob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
        .robust_buffer_access2(en.robust_buffer_access2)
        .robust_image_access2(en.robust_image_access2)
        .null_descriptor(en.null_descriptor);
    let mut fexec = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
        .pipeline_executable_info(en.pipeline_executable_properties);
    let prio = [1.0f32];
    let qci = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(caps.queue_family)
        .queue_priorities(&prio)];
    let mut ext_blocks = Vec::new();
    let ext_idx =
        crate::extfeat::enable_blocks(&probe.ext_features, &mut ext_blocks, &mut dev_exts, en.ray_query);
    if en.acceleration_structure {
        dev_exts.push(caps::EXT_DEFERRED_HOST_OPS.as_ptr());
    }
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
    if robustness2 {
        dci = dci.push_next(&mut frob2);
    }
    if en.pipeline_executable_properties {
        dci = dci.push_next(&mut fexec);
    }
    // The blocks go in front of the chain built above; they live in `ext_blocks` (not moved)
    // until the device is created.
    crate::extfeat::chain(&mut ext_blocks, &ext_idx, &mut dci.p_next);
    // SAFETY: physical comes from this instance; all chained structs are locals alive for
    // the call; only features the device reported as available are enabled.
    let device = unsafe { instance.create_device(physical, &dci, None) }.ctx("vkCreateDevice")?;

    let markers = options
        .debug_markers
        .unwrap_or(config.validation || cfg!(debug_assertions));
    let (debug_instance, messenger, debug_device) = if debug_utils {
        let di = ash::ext::debug_utils::Instance::new(&entry, &instance);
        // SAFETY: valid instance; the user-data pointer is kept alive by `log` in DeviceShared.
        let m =
            unsafe { di.create_debug_utils_messenger(messenger_info, None) }.unwrap_or_default();
        let dd = markers.then(|| ash::ext::debug_utils::Device::new(&instance, &device));
        (Some(di), m, dd)
    } else {
        (None, vk::DebugUtilsMessengerEXT::null(), None)
    };
    let push_descriptor = Some(ash::khr::push_descriptor::Device::new(&instance, &device));
    let surface_fn = surfaces.then(|| ash::khr::surface::Instance::new(&entry, &instance));
    let headless_fn =
        headless.then(|| ash::ext::headless_surface::Instance::new(&entry, &instance));
    let swapchain_fn = en
        .swapchain
        .then(|| ash::khr::swapchain::Device::new(&instance, &device));
    let exec_fn = en
        .pipeline_executable_properties
        .then(|| ash::khr::pipeline_executable_properties::Device::new(&instance, &device));
    let mesh_fn = en
        .mesh_shader
        .then(|| ash::ext::mesh_shader::Device::new(&instance, &device));
    let accel_fn = en
        .acceleration_structure
        .then(|| ash::khr::acceleration_structure::Device::new(&instance, &device));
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
    let raw_queue = if fetch_queue {
        // SAFETY: queue family index and queue index 0 were requested in `qci`.
        Some(unsafe { device.get_device_queue(caps.queue_family, 0) })
    } else {
        None
    };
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
        surface_fn,
        headless_fn,
        swapchain_fn,
        exec_fn,
        mesh_fn,
        accel_fn,
        instance_extensions,
        allocator: ManuallyDrop::new(Mutex::new(allocator)),
        caps,
        submitted: AtomicU64::new(0),
        lifetimes: Mutex::new(Lifetimes::default()),
        garbage_pending: std::sync::atomic::AtomicBool::new(false),
    });
    // The instance is owned by `shared` from here; its Drop destroys everything.
    *owned = true;
    Ok((shared, raw_queue))
}

impl Context {
    /// Creates instance, selects a device by policy, creates the device and its queue.
    pub fn new(config: &ContextConfig) -> Result<Self, VkError> {
        Self::with_options(config, &DeviceOptions::default())
    }

    /// As [`Context::new`], with [`DeviceOptions`] (surfaces, robustness, debug markers).
    pub fn with_options(config: &ContextConfig, options: &DeviceOptions) -> Result<Self, VkError> {
        let (shared, raw_queue) = create_shared(config, options, true)?;
        let raw_queue = raw_queue.ok_or(VkError::Misuse("no queue"))?;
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

    /// The mesh-shader extension functions (`None` when `VK_EXT_mesh_shader` is not enabled), for
    /// recorders that issue raw mesh draws on command buffers they record themselves.
    #[must_use]
    pub fn mesh_shader(&self) -> Option<&ash::ext::mesh_shader::Device> {
        self.shared.mesh_fn.as_ref()
    }

    /// The acceleration-structure extension functions (`None` unless `DeviceOptions::ray_query`
    /// was set and the device offers acceleration structures and ray queries).
    pub fn acceleration_structure(&self) -> Option<&ash::khr::acceleration_structure::Device> {
        self.shared.accel_fn.as_ref()
    }

    /// The selected physical device.
    #[must_use]
    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.shared.physical
    }

    /// Property flags of the device's memory types, by type index (for code that allocates
    /// outside the wrapper's allocator: [`crate::device_local_type_index`]).
    #[must_use]
    pub fn memory_type_flags(&self) -> Vec<vk::MemoryPropertyFlags> {
        // SAFETY: instance and physical device are valid for the context's lifetime.
        let mp = unsafe {
            self.shared
                .instance
                .get_physical_device_memory_properties(self.shared.physical)
        };
        mp.memory_types_as_slice()
            .iter()
            .map(|t| t.property_flags)
            .collect()
    }

    /// The raw `ash` device, for code that needs a call the wrapper does not cover.
    #[must_use]
    pub fn raw_device(&self) -> &ash::Device {
        &self.shared.device
    }

    /// The raw `ash` instance (window code creating platform surfaces needs it).
    #[must_use]
    pub fn raw_instance(&self) -> &ash::Instance {
        &self.shared.instance
    }

    /// The loader entry points.
    #[must_use]
    pub fn entry(&self) -> &ash::Entry {
        &self.shared.entry
    }

    /// Instance extensions that were enabled.
    #[must_use]
    pub fn instance_extensions(&self) -> &[String] {
        &self.shared.instance_extensions
    }

    /// Live memory budget per heap (`VK_EXT_memory_budget` when enabled).
    #[must_use]
    pub fn memory_budget(&self) -> MemoryBudget {
        self.shared.memory_budget()
    }

    /// Destroys deferred objects the GPU is done with (also happens on every submit). Returns
    /// how many were destroyed.
    pub fn collect_garbage(&self) -> Result<usize, VkError> {
        let mut n = self.queue.timeline().collect()?;
        if self.shared.has_garbage() {
            let done = self.queue.timeline().completed()?;
            n += self.shared.collect_garbage(done);
        }
        Ok(n)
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

    #[test]
    fn device_name_filter() {
        let a = "NVIDIA GeForce RTX 4070 Ti";
        let b = "NVIDIA GeForce RTX 5060 Ti";
        assert!(device_name_selected(None, a) && device_name_selected(Some(" "), b));
        assert!(device_name_selected(Some("4070 ti"), a));
        assert!(!device_name_selected(Some("4070 Ti"), b));
        assert!(!device_name_selected(Some("llvmpipe"), a));
    }
}
