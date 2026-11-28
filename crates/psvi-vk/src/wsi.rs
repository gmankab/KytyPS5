//! Window-system integration: surfaces (headless, Wayland/Xlib/XCB, Win32, or adopted from
//! window code), the facts a swapchain policy needs, and a swapchain with acquire/present.
//!
//! Requires a [`crate::Context`] created with [`crate::DeviceOptions::surfaces`] set. The
//! method set mirrors `psvi-present`'s `Surface`/`SwapchainBackend` traits, so their Vulkan
//! implementation is a thin adapter: `capabilities` = [`Surface::info`], `create` =
//! [`Swapchain::new`] (with the previous one as `old`), `acquire` = [`Swapchain::acquire`],
//! submit with [`crate::Batch::presenting`], `present` = [`crate::SubmitQueue::present`].

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ash::vk;

use crate::context::{Context, DeviceShared};
use crate::error::{VkError, VkResultExt};
use crate::image::Image;
use crate::lifetime::Garbage;
use crate::queue::{QueueInner, SubmitQueue};

/// A presentation surface. Destroyed (deferred) on drop.
pub struct Surface {
    shared: Arc<DeviceShared>,
    raw: vk::SurfaceKHR,
}

/// What a surface offers (`vkGetPhysicalDeviceSurface*`), shaped like `psvi-present`'s
/// `SurfaceCaps`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceInfo {
    pub formats: Vec<(vk::Format, vk::ColorSpaceKHR)>,
    pub present_modes: Vec<vk::PresentModeKHR>,
    pub min_images: u32,
    /// 0 = no limit.
    pub max_images: u32,
    /// `None` = the surface size follows the swapchain.
    pub current_extent: Option<(u32, u32)>,
    pub min_extent: (u32, u32),
    pub max_extent: (u32, u32),
    /// Surface formats usable as blit destination with optimal tiling.
    pub blit_dst: Vec<vk::Format>,
    pub supported_usage: vk::ImageUsageFlags,
    pub current_transform: vk::SurfaceTransformFlagsKHR,
    pub composite_alpha: vk::CompositeAlphaFlagsKHR,
}

fn surface_fn(shared: &DeviceShared) -> Result<&ash::khr::surface::Instance, VkError> {
    shared.surface_fn.as_ref().ok_or_else(|| {
        VkError::Unsupported("surfaces (create the context with DeviceOptions::surfaces)".into())
    })
}

impl Surface {
    /// A headless surface (`VK_EXT_headless_surface`): presentation without a window, for tests
    /// and tools.
    pub fn headless(ctx: &Context) -> Result<Self, VkError> {
        let shared = &ctx.shared;
        surface_fn(shared)?;
        let h = shared
            .headless_fn
            .as_ref()
            .ok_or_else(|| VkError::Unsupported("VK_EXT_headless_surface".into()))?;
        let ci = vk::HeadlessSurfaceCreateInfoEXT::default();
        // SAFETY: instance with VK_EXT_headless_surface enabled; local create info.
        let raw =
            unsafe { h.create_headless_surface(&ci, None) }.ctx("vkCreateHeadlessSurfaceEXT")?;
        Ok(Self {
            shared: Arc::clone(shared),
            raw,
        })
    }

    /// Adopts a surface created by window code on [`Context::raw_instance`]; it is destroyed
    /// with this object.
    ///
    /// # Safety
    /// `raw` must be a valid surface of the context's instance, owned by nobody else.
    pub unsafe fn from_raw(ctx: &Context, raw: vk::SurfaceKHR) -> Result<Self, VkError> {
        surface_fn(&ctx.shared)?;
        Ok(Self {
            shared: Arc::clone(&ctx.shared),
            raw,
        })
    }

    /// A Wayland surface.
    ///
    /// # Safety
    /// `display` and `surface` must be live `wl_display` / `wl_surface` pointers that outlive
    /// the surface.
    #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
    pub unsafe fn wayland(
        ctx: &Context,
        display: *mut std::ffi::c_void,
        surface: *mut std::ffi::c_void,
    ) -> Result<Self, VkError> {
        let s = &ctx.shared;
        surface_fn(s)?;
        let f = ash::khr::wayland_surface::Instance::new(&s.entry, &s.instance);
        let ci = vk::WaylandSurfaceCreateInfoKHR::default()
            .display(display.cast())
            .surface(surface.cast());
        // SAFETY: caller contract for the pointers; the extension is enabled with Platform
        // surfaces (the call fails cleanly otherwise).
        let raw =
            unsafe { f.create_wayland_surface(&ci, None) }.ctx("vkCreateWaylandSurfaceKHR")?;
        Ok(Self {
            shared: Arc::clone(s),
            raw,
        })
    }

    /// An Xlib surface.
    ///
    /// # Safety
    /// `display` must be a live `Display*` and `window` a window of it, both outliving the
    /// surface.
    #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
    pub unsafe fn xlib(
        ctx: &Context,
        display: *mut std::ffi::c_void,
        window: std::ffi::c_ulong,
    ) -> Result<Self, VkError> {
        let s = &ctx.shared;
        surface_fn(s)?;
        let f = ash::khr::xlib_surface::Instance::new(&s.entry, &s.instance);
        let ci = vk::XlibSurfaceCreateInfoKHR::default()
            .dpy(display.cast())
            .window(window);
        // SAFETY: caller contract for the handles.
        let raw = unsafe { f.create_xlib_surface(&ci, None) }.ctx("vkCreateXlibSurfaceKHR")?;
        Ok(Self {
            shared: Arc::clone(s),
            raw,
        })
    }

    /// An XCB surface.
    ///
    /// # Safety
    /// `connection` must be a live `xcb_connection_t*` and `window` a window of it.
    #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
    pub unsafe fn xcb(
        ctx: &Context,
        connection: *mut std::ffi::c_void,
        window: u32,
    ) -> Result<Self, VkError> {
        let s = &ctx.shared;
        surface_fn(s)?;
        let f = ash::khr::xcb_surface::Instance::new(&s.entry, &s.instance);
        let ci = vk::XcbSurfaceCreateInfoKHR::default()
            .connection(connection.cast())
            .window(window);
        // SAFETY: caller contract for the handles.
        let raw = unsafe { f.create_xcb_surface(&ci, None) }.ctx("vkCreateXcbSurfaceKHR")?;
        Ok(Self {
            shared: Arc::clone(s),
            raw,
        })
    }

    /// A Win32 surface.
    ///
    /// # Safety
    /// `hinstance`/`hwnd` must be a live module instance and window handle.
    #[cfg(windows)]
    pub unsafe fn win32(ctx: &Context, hinstance: isize, hwnd: isize) -> Result<Self, VkError> {
        let s = &ctx.shared;
        surface_fn(s)?;
        let f = ash::khr::win32_surface::Instance::new(&s.entry, &s.instance);
        let ci = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(hinstance)
            .hwnd(hwnd);
        // SAFETY: caller contract for the handles.
        let raw = unsafe { f.create_win32_surface(&ci, None) }.ctx("vkCreateWin32SurfaceKHR")?;
        Ok(Self {
            shared: Arc::clone(s),
            raw,
        })
    }

    #[must_use]
    pub fn raw(&self) -> vk::SurfaceKHR {
        self.raw
    }

    /// Whether the context's queue can present to this surface.
    pub fn supported(&self) -> Result<bool, VkError> {
        let f = surface_fn(&self.shared)?;
        // SAFETY: physical device and surface of this instance.
        unsafe {
            f.get_physical_device_surface_support(
                self.shared.physical,
                self.shared.caps.queue_family,
                self.raw,
            )
        }
        .ctx("vkGetPhysicalDeviceSurfaceSupportKHR")
    }

    /// Formats, present modes, image counts and extents the surface offers now.
    pub fn info(&self) -> Result<SurfaceInfo, VkError> {
        let s = &self.shared;
        let f = surface_fn(s)?;
        // SAFETY: physical device and surface of this instance (all three queries).
        let (caps, formats, modes) = unsafe {
            (
                f.get_physical_device_surface_capabilities(s.physical, self.raw)
                    .ctx("vkGetPhysicalDeviceSurfaceCapabilitiesKHR")?,
                f.get_physical_device_surface_formats(s.physical, self.raw)
                    .ctx("vkGetPhysicalDeviceSurfaceFormatsKHR")?,
                f.get_physical_device_surface_present_modes(s.physical, self.raw)
                    .ctx("vkGetPhysicalDeviceSurfacePresentModesKHR")?,
            )
        };
        let formats: Vec<(vk::Format, vk::ColorSpaceKHR)> =
            formats.iter().map(|f| (f.format, f.color_space)).collect();
        let mut blit_dst: Vec<vk::Format> = formats
            .iter()
            .map(|(f, _)| *f)
            .filter(|f| crate::format::format_support(s, *f).blit_dst())
            .collect();
        blit_dst.dedup();
        let ce = caps.current_extent;
        Ok(SurfaceInfo {
            formats,
            present_modes: modes,
            min_images: caps.min_image_count,
            max_images: caps.max_image_count,
            current_extent: (ce.width != u32::MAX).then_some((ce.width, ce.height)),
            min_extent: (caps.min_image_extent.width, caps.min_image_extent.height),
            max_extent: (caps.max_image_extent.width, caps.max_image_extent.height),
            blit_dst,
            supported_usage: caps.supported_usage_flags,
            current_transform: caps.current_transform,
            composite_alpha: caps.supported_composite_alpha,
        })
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        self.shared.retire(Garbage::Surface(self.raw));
    }
}

/// How to create a [`Swapchain`] (shaped like `psvi-present`'s `SwapchainConfig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapchainDesc {
    pub format: vk::Format,
    pub color_space: vk::ColorSpaceKHR,
    pub extent: (u32, u32),
    pub image_count: u32,
    pub present_mode: vk::PresentModeKHR,
    /// Image usage (default: colour attachment + transfer destination).
    pub usage: vk::ImageUsageFlags,
}

impl SwapchainDesc {
    #[must_use]
    pub fn new(
        format: vk::Format,
        color_space: vk::ColorSpaceKHR,
        extent: (u32, u32),
        image_count: u32,
        present_mode: vk::PresentModeKHR,
    ) -> Self {
        Self {
            format,
            color_space,
            extent,
            image_count,
            present_mode,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
        }
    }
}

/// Semaphores of one acquired frame, carried by a [`crate::Batch`].
pub(crate) struct FrameSync {
    pub(crate) wait: vk::Semaphore,
    pub(crate) signal: vk::Semaphore,
    /// Timeline value of the submit that waited on `wait` (its acquire slot is reusable after).
    pub(crate) consumed_at: Arc<AtomicU64>,
}

/// An acquired swapchain image. Submit one batch with [`crate::Batch::presenting`], then pass
/// the frame to [`crate::SubmitQueue::present`].
pub struct Frame {
    pub index: u32,
    pub suboptimal: bool,
    wait: vk::Semaphore,
    signal: vk::Semaphore,
    consumed_at: Arc<AtomicU64>,
    swapchain: vk::SwapchainKHR,
}

impl Frame {
    pub(crate) fn sync(&self) -> FrameSync {
        FrameSync {
            wait: self.wait,
            signal: self.signal,
            consumed_at: Arc::clone(&self.consumed_at),
        }
    }
}

/// Outcome of [`Swapchain::acquire`] (like `psvi-present`'s `Acquired`).
pub enum Acquired {
    Image(Frame),
    OutOfDate,
    SurfaceLost,
    Timeout,
    /// Any other error (the reference treats it as "recreate").
    Unknown(vk::Result),
}

/// Outcome of a present (like `psvi-present`'s `Presented`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Presented {
    Ok,
    Suboptimal,
    OutOfDate,
    SurfaceLost,
}

struct AcquireSlot {
    sem: vk::Semaphore,
    consumed_at: Arc<AtomicU64>,
}

/// A swapchain with its images, acquire semaphores (images + 1, reused after the timeline
/// passed the submit that consumed them) and one present semaphore per image.
pub struct Swapchain {
    shared: Arc<DeviceShared>,
    queue: Arc<Mutex<QueueInner>>,
    timeline: Arc<crate::queue::Timeline>,
    raw: vk::SwapchainKHR,
    images: Vec<Arc<Image>>,
    acquire: Vec<AcquireSlot>,
    present: Vec<vk::Semaphore>,
    next: usize,
    desc: SwapchainDesc,
    retired_sems: Vec<vk::Semaphore>,
    _surface: Arc<Surface>,
}

fn semaphore(d: &ash::Device) -> Result<vk::Semaphore, VkError> {
    // SAFETY: valid device; default binary semaphore.
    unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
        .ctx("vkCreateSemaphore")
}

impl Swapchain {
    /// Creates a swapchain on `surface`; `old` (being replaced) is passed as `oldSwapchain`.
    pub fn new(
        ctx: &Context,
        surface: &Arc<Surface>,
        desc: &SwapchainDesc,
        old: Option<&Swapchain>,
    ) -> Result<Self, VkError> {
        let shared = &ctx.shared;
        let f = shared
            .swapchain_fn
            .as_ref()
            .ok_or_else(|| VkError::Unsupported("VK_KHR_swapchain".into()))?;
        if !surface.supported()? {
            return Err(VkError::Unsupported(
                "the queue cannot present to the surface".into(),
            ));
        }
        let info = surface.info()?;
        if desc.extent.0 == 0 || desc.extent.1 == 0 {
            return Err(VkError::Misuse("swapchain with an empty extent"));
        }
        if !info.formats.contains(&(desc.format, desc.color_space))
            || !info.present_modes.contains(&desc.present_mode)
            || !info.supported_usage.contains(desc.usage)
        {
            return Err(VkError::Unsupported(format!(
                "swapchain {:?}/{:?}/{:?}/{:?} not offered",
                desc.format, desc.color_space, desc.present_mode, desc.usage
            )));
        }
        let count = desc
            .image_count
            .max(info.min_images)
            .min(if info.max_images == 0 {
                u32::MAX
            } else {
                info.max_images
            });
        let alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|a| info.composite_alpha.contains(*a))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);
        let ci = vk::SwapchainCreateInfoKHR::default()
            .surface(surface.raw)
            .min_image_count(count)
            .image_format(desc.format)
            .image_color_space(desc.color_space)
            .image_extent(vk::Extent2D {
                width: desc.extent.0,
                height: desc.extent.1,
            })
            .image_array_layers(1)
            .image_usage(desc.usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(info.current_transform)
            .composite_alpha(alpha)
            .present_mode(desc.present_mode)
            .clipped(true)
            .old_swapchain(old.map_or(vk::SwapchainKHR::null(), |o| o.raw));
        // SAFETY: surface of this instance, parameters checked against what it offers; the old
        // swapchain (if any) is alive.
        let raw = unsafe { f.create_swapchain(&ci, None) }.ctx("vkCreateSwapchainKHR")?;
        // SAFETY: swapchain just created on this device.
        let raws = match unsafe { f.get_swapchain_images(raw) } {
            Ok(r) => r,
            Err(e) => {
                // SAFETY: unused swapchain.
                unsafe { f.destroy_swapchain(raw, None) };
                return Err(crate::error::vk_err("vkGetSwapchainImagesKHR", e));
            }
        };
        let extent = vk::Extent2D {
            width: desc.extent.0,
            height: desc.extent.1,
        };
        let images = raws
            .iter()
            .map(|&i| Arc::new(Image::external(shared, i, desc.format, extent, desc.usage)))
            .collect::<Vec<_>>();
        let mut me = Self {
            shared: Arc::clone(shared),
            queue: Arc::clone(&ctx.queue().inner),
            timeline: Arc::clone(ctx.queue().timeline()),
            raw,
            images,
            acquire: Vec::new(),
            present: Vec::new(),
            next: 0,
            retired_sems: Vec::new(),
            desc: SwapchainDesc {
                image_count: raws.len() as u32,
                ..*desc
            },
            _surface: Arc::clone(surface),
        };
        for _ in 0..=raws.len() {
            me.acquire.push(AcquireSlot {
                sem: semaphore(&shared.device)?,
                consumed_at: Arc::new(AtomicU64::new(0)),
            });
        }
        for _ in 0..raws.len() {
            me.present.push(semaphore(&shared.device)?);
        }
        Ok(me)
    }

    /// The swapchain images (not owned: never destroyed by the wrapper).
    #[must_use]
    pub fn images(&self) -> &[Arc<Image>] {
        &self.images
    }
    #[must_use]
    pub fn desc(&self) -> &SwapchainDesc {
        &self.desc
    }
    #[must_use]
    pub fn raw(&self) -> vk::SwapchainKHR {
        self.raw
    }

    /// Acquires the next image. Waits (on the timeline, bounded by `timeout`) only when the
    /// acquire semaphore it reuses is still pending.
    pub fn acquire(&mut self, timeout: Option<Duration>) -> Result<Acquired, VkError> {
        let f = self
            .shared
            .swapchain_fn
            .as_ref()
            .ok_or_else(|| VkError::Unsupported("VK_KHR_swapchain".into()))?;
        let n = self.acquire.len();
        let used = self.acquire[self.next % n]
            .consumed_at
            .load(Ordering::Acquire);
        if used == u64::MAX {
            // The frame acquired with this slot was never submitted: its semaphore stays
            // signalled. Replace it (the old one is destroyed once the queue is idle at the
            // latest, at swapchain drop or context teardown).
            let fresh = semaphore(&self.shared.device)?;
            let slot = &mut self.acquire[self.next % n];
            let old = std::mem::replace(&mut slot.sem, fresh);
            slot.consumed_at = Arc::new(AtomicU64::new(0));
            self.retired_sems.push(old);
        } else if used > 0 {
            self.timeline.wait(used, timeout)?;
        }
        let slot = &self.acquire[self.next % n];
        let ns = timeout.map_or(u64::MAX, |d| {
            u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
        });
        // SAFETY: swapchain of this device; the semaphore is unsignalled and not pending (the
        // submit that waited on it completed, checked above).
        let r = unsafe { f.acquire_next_image(self.raw, ns, slot.sem, vk::Fence::null()) };
        let (index, suboptimal) = match r {
            Ok(v) => v,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(Acquired::OutOfDate),
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => return Ok(Acquired::SurfaceLost),
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return Ok(Acquired::Timeout),
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                return Err(VkError::DeviceLost {
                    call: "vkAcquireNextImageKHR",
                });
            }
            Err(e) => return Ok(Acquired::Unknown(e)),
        };
        let signal = *self
            .present
            .get(index as usize)
            .ok_or(VkError::Misuse("image index out of range"))?;
        slot.consumed_at.store(u64::MAX, Ordering::Release);
        let frame = Frame {
            index,
            suboptimal,
            wait: slot.sem,
            signal,
            consumed_at: Arc::clone(&slot.consumed_at),
            swapchain: self.raw,
        };
        self.next += 1;
        Ok(Acquired::Image(frame))
    }

    pub(crate) fn present_on(&self, q: &SubmitQueue, frame: Frame) -> Result<Presented, VkError> {
        if frame.swapchain != self.raw {
            return Err(VkError::Misuse("frame of another swapchain"));
        }
        if frame.consumed_at.load(Ordering::Acquire) == u64::MAX {
            return Err(VkError::Misuse(
                "present before a batch built with Batch::presenting was submitted",
            ));
        }
        let f = self
            .shared
            .swapchain_fn
            .as_ref()
            .ok_or_else(|| VkError::Unsupported("VK_KHR_swapchain".into()))?;
        let waits = [frame.signal];
        let scs = [self.raw];
        let idx = [frame.index];
        let pi = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&scs)
            .image_indices(&idx);
        let g = match q.inner.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        // SAFETY: queue access serialised by its lock; the semaphore is signalled by the
        // submitted batch; image index from this swapchain's acquire.
        let r = unsafe { f.queue_present(g.raw, &pi) };
        drop(g);
        Ok(match r {
            Ok(false) => Presented::Ok,
            Ok(true) => Presented::Suboptimal,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Presented::OutOfDate,
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => Presented::SurfaceLost,
            Err(e) => return Err(crate::error::vk_err("vkQueuePresentKHR", e)),
        })
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        // Presentation is not on the timeline: wait for the queue (under its lock, so no
        // concurrent submit) before the semaphores and the swapchain go.
        {
            let g = match self.queue.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            // SAFETY: queue access serialised by its lock.
            let _ = unsafe { self.shared.device.queue_wait_idle(g.raw) };
        }
        for s in self.acquire.drain(..) {
            self.shared.retire(Garbage::Semaphore(s.sem));
        }
        for s in self.present.drain(..).chain(self.retired_sems.drain(..)) {
            self.shared.retire(Garbage::Semaphore(s));
        }
        self.images.clear();
        self.shared.retire(Garbage::Swapchain(self.raw));
    }
}
