//! Swapchain management behind a [`Surface`] + [`SwapchainBackend`] abstraction, so the
//! emulator's window (or a headless surface in tools) plugs in later.
//!
//! The policy is the reference presenter's (`window/swapchain.cpp`):
//! - format: HDR10 (`A2B10G10R10`/`A2R10G10B10` + `HDR10_ST2084`, blit-capable) while HDR is
//!   enabled, supported and requested by the frame (PQ main frame); else an sRGB-nonlinear UNORM
//!   (`B8G8R8A8` or `R8G8B8A8`); a surface reporting only `UNDEFINED` gets `R8G8B8A8_UNORM`;
//! - extent: the surface's current extent, or the window size clamped to the limits;
//!   `minImageCount + 1` images (capped by `maxImageCount`); no swapchain while minimized;
//! - present mode: the configured one if offered, else FIFO;
//! - a frame: recreate when the window size changed or the HDR state flips; acquire; on
//!   suboptimal / out-of-date / unknown: recreate and retry; surface lost: recreate the surface
//!   too; two attempts, then the frame is dropped and counted.
//!
//! The Vulkan implementation of [`SwapchainBackend`] (VK_KHR_swapchain on a window or
//! `VK_EXT_headless_surface`) needs instance-level WSI from psvi-vk (requested); tests drive the
//! manager with a scripted backend.

use ash::vk;
use serde::{Deserialize, Serialize};

use crate::PresentError;
use crate::flip::FramePacing;

/// What the surface offers (vkGetPhysicalDeviceSurface*).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceCaps {
    pub formats: Vec<(vk::Format, vk::ColorSpaceKHR)>,
    pub present_modes: Vec<vk::PresentModeKHR>,
    pub min_images: u32,
    /// 0 = no limit.
    pub max_images: u32,
    /// `None` = the surface size follows the swapchain (`currentExtent` = 0xFFFFFFFF).
    pub current_extent: Option<(u32, u32)>,
    pub min_extent: (u32, u32),
    pub max_extent: (u32, u32),
    /// Formats usable as blit destination (`BLIT_DST` optimal-tiling feature).
    pub blit_dst: Vec<vk::Format>,
}

/// The window side.
pub trait Surface {
    /// Drawable size in pixels now.
    fn window_extent(&self) -> (u32, u32);
    fn capabilities(&mut self) -> Result<SurfaceCaps, PresentError>;
    /// Recreates the surface after `VK_ERROR_SURFACE_LOST_KHR`.
    fn recreate(&mut self) -> Result<(), PresentError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapchainConfig {
    pub format: vk::Format,
    pub color_space: vk::ColorSpaceKHR,
    pub extent: (u32, u32),
    pub image_count: u32,
    pub present_mode: vk::PresentModeKHR,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Acquired {
    Image(u32),
    Suboptimal,
    OutOfDate,
    SurfaceLost,
    /// Any other error the reference treats as "recreate" (`VK_ERROR_UNKNOWN`).
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Presented {
    Ok,
    Suboptimal,
    OutOfDate,
    SurfaceLost,
}

/// The swapchain itself (create/destroy/acquire/present). Semaphores and the submit of the
/// recorded commands belong to the backend.
pub trait SwapchainBackend {
    /// Creates the swapchain; returns the number of images.
    fn create(&mut self, config: &SwapchainConfig) -> Result<u32, PresentError>;
    fn destroy(&mut self);
    fn acquire(&mut self) -> Acquired;
    fn present(&mut self, image: u32) -> Presented;
}

/// Presentation settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwapchainSettings {
    pub hdr_enabled: bool,
    pub pacing: FramePacing,
}

impl Default for SwapchainSettings {
    fn default() -> Self {
        Self {
            hdr_enabled: false,
            pacing: FramePacing::FollowFlipRate,
        }
    }
}

fn is_hdr_format(f: vk::Format) -> bool {
    matches!(
        f,
        vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32
    )
}

/// `SelectFormat`: (format, colour space, HDR active, HDR supported).
pub fn select_format(
    caps: &SurfaceCaps,
    hdr_enabled: bool,
    hdr_requested: bool,
) -> Result<(vk::Format, vk::ColorSpaceKHR, bool, bool), PresentError> {
    let hdr = caps.formats.iter().find(|(f, cs)| {
        *cs == vk::ColorSpaceKHR::HDR10_ST2084_EXT && is_hdr_format(*f) && caps.blit_dst.contains(f)
    });
    let supported = hdr_enabled && hdr.is_some();
    if let (true, true, Some(&(f, cs))) = (supported, hdr_requested, hdr) {
        return Ok((f, cs, true, supported));
    }
    if caps.formats.len() == 1 && caps.formats[0].0 == vk::Format::UNDEFINED {
        return Ok((
            vk::Format::R8G8B8A8_UNORM,
            vk::ColorSpaceKHR::SRGB_NONLINEAR,
            false,
            supported,
        ));
    }
    caps.formats
        .iter()
        .find(|(f, cs)| {
            *cs == vk::ColorSpaceKHR::SRGB_NONLINEAR
                && matches!(*f, vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM)
        })
        .map(|&(f, cs)| (f, cs, false, supported))
        .ok_or(PresentError::Misuse("no supported UNORM swapchain format"))
}

/// The present mode for a pacing setting, falling back to FIFO (always available).
pub fn select_present_mode(caps: &SurfaceCaps, pacing: FramePacing) -> vk::PresentModeKHR {
    let wanted: &[vk::PresentModeKHR] = match pacing {
        FramePacing::Vsync => &[vk::PresentModeKHR::FIFO],
        // Flips are paced by the host vblank clock; presents must not add a second wait.
        FramePacing::FollowFlipRate => &[vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::FIFO],
        FramePacing::Uncapped => &[vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX],
    };
    wanted
        .iter()
        .copied()
        .find(|m| caps.present_modes.contains(m))
        .unwrap_or(vk::PresentModeKHR::FIFO)
}

/// Extent and image count of `Swapchain::Create`.
pub fn select_extent_and_count(caps: &SurfaceCaps, window: (u32, u32)) -> ((u32, u32), u32) {
    let extent = caps.current_extent.unwrap_or((
        window
            .0
            .clamp(caps.min_extent.0, caps.max_extent.0.max(caps.min_extent.0)),
        window
            .1
            .clamp(caps.min_extent.1, caps.max_extent.1.max(caps.min_extent.1)),
    ));
    let mut count = caps.min_images + 1;
    if caps.max_images != 0 {
        count = count.min(caps.max_images);
    }
    (extent, count)
}

/// Counters of the manager.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwapchainCounters {
    pub recreations: u64,
    pub surface_recreations: u64,
    pub dropped: u64,
    pub presented: u64,
}

/// Outcome of [`SwapchainManager::frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameOutcome {
    Presented,
    /// Minimized (no area): nothing presented.
    NoSwapchain,
    /// Both attempts failed; the frame is dropped.
    Dropped,
}

pub struct SwapchainManager<S: Surface, B: SwapchainBackend> {
    pub surface: S,
    pub backend: B,
    settings: SwapchainSettings,
    config: Option<SwapchainConfig>,
    window_at_create: (u32, u32),
    hdr_requested: bool,
    hdr_active: bool,
    hdr_supported: bool,
    images: u32,
    counters: SwapchainCounters,
}

impl<S: Surface, B: SwapchainBackend> SwapchainManager<S, B> {
    pub fn new(surface: S, backend: B, settings: SwapchainSettings) -> Result<Self, PresentError> {
        let mut m = Self {
            surface,
            backend,
            settings,
            config: None,
            window_at_create: (0, 0),
            hdr_requested: false,
            hdr_active: false,
            hdr_supported: false,
            images: 0,
            counters: SwapchainCounters::default(),
        };
        m.create()?;
        Ok(m)
    }

    pub fn config(&self) -> Option<SwapchainConfig> {
        self.config
    }

    pub fn counters(&self) -> SwapchainCounters {
        self.counters
    }

    pub fn hdr_supported(&self) -> bool {
        self.hdr_supported
    }

    pub fn hdr_active(&self) -> bool {
        self.hdr_active
    }

    fn create(&mut self) -> Result<(), PresentError> {
        let window = self.surface.window_extent();
        self.window_at_create = window;
        let caps = self.surface.capabilities()?;
        let (format, color_space, hdr_active, hdr_supported) =
            select_format(&caps, self.settings.hdr_enabled, self.hdr_requested)?;
        self.hdr_active = hdr_active;
        self.hdr_supported = hdr_supported;
        let (extent, image_count) = select_extent_and_count(&caps, window);
        if extent.0 == 0 || extent.1 == 0 {
            self.config = None;
            self.images = 0;
            return Ok(());
        }
        let config = SwapchainConfig {
            format,
            color_space,
            extent,
            image_count,
            present_mode: select_present_mode(&caps, self.settings.pacing),
        };
        self.images = self.backend.create(&config)?;
        self.config = Some(config);
        Ok(())
    }

    fn recreate(&mut self, surface_lost: bool) -> Result<(), PresentError> {
        self.backend.destroy();
        self.config = None;
        self.counters.recreations += 1;
        if surface_lost {
            self.surface.recreate()?;
            self.counters.surface_recreations += 1;
        }
        self.create()
    }

    /// One presented frame. `hdr_frame`: the main frame is PQ (switches HDR when supported).
    /// `record(image, config)` records and submits the frame's commands into swapchain image
    /// `image` (signalling what the backend's present waits on).
    pub fn frame(
        &mut self,
        hdr_frame: bool,
        mut record: impl FnMut(u32, &SwapchainConfig) -> Result<(), PresentError>,
    ) -> Result<FrameOutcome, PresentError> {
        let hdr_changed = self.hdr_active != (hdr_frame && self.hdr_supported);
        self.hdr_requested = hdr_frame;
        if hdr_changed
            || self.config.is_none()
            || self.surface.window_extent() != self.window_at_create
        {
            self.recreate(false)?;
        }
        for _ in 0..2 {
            let Some(config) = self.config else {
                return Ok(FrameOutcome::NoSwapchain);
            };
            let image = match self.backend.acquire() {
                Acquired::Image(i) if i < self.images => i,
                Acquired::Image(_) => {
                    return Err(PresentError::Misuse("acquired image index out of range"));
                }
                Acquired::SurfaceLost => {
                    self.recreate(true)?;
                    continue;
                }
                Acquired::Suboptimal | Acquired::OutOfDate | Acquired::Unknown => {
                    self.recreate(false)?;
                    continue;
                }
            };
            record(image, &config)?;
            match self.backend.present(image) {
                Presented::Ok => {
                    self.counters.presented += 1;
                    return Ok(FrameOutcome::Presented);
                }
                Presented::SurfaceLost => self.recreate(true)?,
                Presented::Suboptimal | Presented::OutOfDate => self.recreate(false)?,
            }
        }
        self.counters.dropped += 1;
        Ok(FrameOutcome::Dropped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    struct FakeSurface {
        extent: (u32, u32),
        caps: SurfaceCaps,
        recreated: u32,
    }

    impl Surface for FakeSurface {
        fn window_extent(&self) -> (u32, u32) {
            self.extent
        }
        fn capabilities(&mut self) -> Result<SurfaceCaps, PresentError> {
            Ok(self.caps.clone())
        }
        fn recreate(&mut self) -> Result<(), PresentError> {
            self.recreated += 1;
            Ok(())
        }
    }

    #[derive(Default)]
    struct Script {
        acquires: VecDeque<Acquired>,
        presents: VecDeque<Presented>,
        created: Vec<SwapchainConfig>,
        destroyed: u32,
    }

    impl SwapchainBackend for Script {
        fn create(&mut self, c: &SwapchainConfig) -> Result<u32, PresentError> {
            self.created.push(*c);
            Ok(c.image_count)
        }
        fn destroy(&mut self) {
            self.destroyed += 1;
        }
        fn acquire(&mut self) -> Acquired {
            self.acquires.pop_front().unwrap_or(Acquired::Image(0))
        }
        fn present(&mut self, _: u32) -> Presented {
            self.presents.pop_front().unwrap_or(Presented::Ok)
        }
    }

    fn caps() -> SurfaceCaps {
        SurfaceCaps {
            formats: vec![
                (vk::Format::B8G8R8A8_SRGB, vk::ColorSpaceKHR::SRGB_NONLINEAR),
                (
                    vk::Format::B8G8R8A8_UNORM,
                    vk::ColorSpaceKHR::SRGB_NONLINEAR,
                ),
                (
                    vk::Format::A2B10G10R10_UNORM_PACK32,
                    vk::ColorSpaceKHR::HDR10_ST2084_EXT,
                ),
            ],
            present_modes: vec![vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX],
            min_images: 2,
            max_images: 3,
            current_extent: None,
            min_extent: (1, 1),
            max_extent: (4096, 4096),
            blit_dst: vec![
                vk::Format::B8G8R8A8_UNORM,
                vk::Format::A2B10G10R10_UNORM_PACK32,
            ],
        }
    }

    fn manager(hdr: bool) -> SwapchainManager<FakeSurface, Script> {
        SwapchainManager::new(
            FakeSurface {
                extent: (1920, 1080),
                caps: caps(),
                recreated: 0,
            },
            Script::default(),
            SwapchainSettings {
                hdr_enabled: hdr,
                pacing: FramePacing::FollowFlipRate,
            },
        )
        .unwrap()
    }

    #[test]
    fn selection_policy() {
        let c = caps();
        assert_eq!(
            select_format(&c, false, true).unwrap().0,
            vk::Format::B8G8R8A8_UNORM
        );
        assert_eq!(
            select_format(&c, true, false).unwrap().0,
            vk::Format::B8G8R8A8_UNORM
        );
        assert_eq!(
            select_format(&c, true, true).unwrap().0,
            vk::Format::A2B10G10R10_UNORM_PACK32
        );
        let undefined = SurfaceCaps {
            formats: vec![(vk::Format::UNDEFINED, vk::ColorSpaceKHR::SRGB_NONLINEAR)],
            ..c.clone()
        };
        assert_eq!(
            select_format(&undefined, false, false).unwrap().0,
            vk::Format::R8G8B8A8_UNORM
        );
        assert_eq!(
            select_present_mode(&c, FramePacing::Uncapped),
            vk::PresentModeKHR::MAILBOX
        );
        assert_eq!(
            select_present_mode(&c, FramePacing::Vsync),
            vk::PresentModeKHR::FIFO
        );
        assert_eq!(select_extent_and_count(&c, (5000, 0)), ((4096, 1), 3));
        let fixed = SurfaceCaps {
            current_extent: Some((800, 600)),
            max_images: 0,
            ..c
        };
        assert_eq!(select_extent_and_count(&fixed, (1, 1)), ((800, 600), 3));
    }

    #[test]
    fn resize_and_errors_recreate() {
        let mut m = manager(false);
        assert_eq!(m.config().unwrap().extent, (1920, 1080));
        assert_eq!(
            m.frame(false, |_, _| Ok(())).unwrap(),
            FrameOutcome::Presented
        );
        m.surface.extent = (1280, 720);
        assert_eq!(
            m.frame(false, |_, c| {
                assert_eq!(c.extent, (1280, 720));
                Ok(())
            })
            .unwrap(),
            FrameOutcome::Presented
        );
        m.backend.acquires.push_back(Acquired::OutOfDate);
        assert_eq!(
            m.frame(false, |_, _| Ok(())).unwrap(),
            FrameOutcome::Presented
        );
        m.backend.acquires.push_back(Acquired::SurfaceLost);
        assert_eq!(
            m.frame(false, |_, _| Ok(())).unwrap(),
            FrameOutcome::Presented
        );
        assert_eq!(m.surface.recreated, 1);
        m.backend
            .presents
            .extend([Presented::Suboptimal, Presented::OutOfDate]);
        assert_eq!(
            m.frame(false, |_, _| Ok(())).unwrap(),
            FrameOutcome::Dropped
        );
        let c = m.counters();
        assert_eq!(
            (c.recreations, c.surface_recreations, c.dropped, c.presented),
            (5, 1, 1, 4)
        );
    }

    #[test]
    fn hdr_follows_the_frame_and_minimize() {
        let mut m = manager(true);
        assert!(m.hdr_supported() && !m.hdr_active());
        m.frame(true, |_, c| {
            assert_eq!(c.color_space, vk::ColorSpaceKHR::HDR10_ST2084_EXT);
            Ok(())
        })
        .unwrap();
        assert!(m.hdr_active());
        m.frame(false, |_, c| {
            assert_eq!(c.format, vk::Format::B8G8R8A8_UNORM);
            Ok(())
        })
        .unwrap();
        m.surface.extent = (0, 0);
        m.surface.caps.min_extent = (0, 0);
        assert_eq!(
            m.frame(false, |_, _| Ok(())).unwrap(),
            FrameOutcome::NoSwapchain
        );
    }
}
