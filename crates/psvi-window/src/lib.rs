//! Presentation into the emulator's window from PSVI's own Vulkan device (ARCHITECTURE §2
//! "presentation", milestone M6 "drive" mode).
//!
//! The emulator hands over the native handle of its window ([`NativeWindow`]: Xlib display +
//! window, Wayland display + surface, Win32 instance + window) after it released its own
//! swapchain (a native window has at most one live swapchain, across all Vulkan instances of
//! the process). [`WindowPresenter`] then owns a `psvi_vk::Context` with platform surfaces, a
//! surface for that window and a swapchain, all on a presenter thread of its own.
//!
//! Without a rendering stage each title flip presents a **diagnostic frame** built on the CPU
//! into a small canvas, uploaded and blitted (nearest) to the window: no shaders, so this is
//! tier-1 GPU work (copy + blit only). The frame visibly animates at the title's flip rate (see
//! [`draw`] for the layout). Flips arrive through [`WindowPresenter::frame`], which never blocks:
//! the newest frame wins, so a slow present can never stall the caller (the complete stage).
//!
//! With live rendering the presenter runs on the RENDERING device
//! ([`WindowPresenter::start_shared`]: the renderer's `Context`, created with platform surfaces)
//! and [`WindowPresenter::image`] presents the image the title flipped, as the renderer produced
//! it (RGBA8, already converted), scaled to the window (linear blit). Copy + blit only.
//! [`WindowPresenter::gpu_image`] presents a frame the renderer copied into a device buffer
//! on the same queue, without a CPU round trip (see [`gpu`]).

#![deny(unsafe_code)]

pub mod draw;
pub mod gpu;

use psvi_vk::vk;
use psvi_vk::{
    Acquired, Batch, Buffer, BufferDesc, CommandPool, Context, ContextConfig, DeviceOptions,
    DevicePolicy, Image, ImageBarrier, ImageDesc, MemoryClass, MemoryDependency, Presented,
    Surface, SurfaceSupport, Swapchain, SwapchainDesc,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

pub use draw::{CANVAS_H, CANVAS_W, DiagFrame};
pub use gpu::{GpuFrame, GpuSlot, gpu_frame_bytes, gpu_frame_format};

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Vk(#[from] psvi_vk::VkError),
    #[error("{0}")]
    Setup(String),
}

/// The emulator's window, as raw native handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeWindow {
    /// `Display*` and `Window` (X11).
    Xlib { display: usize, window: u64 },
    /// `wl_display*` and `wl_surface*`.
    Wayland { display: usize, surface: usize },
    /// `HINSTANCE` and `HWND`.
    Win32 { hinstance: isize, hwnd: isize },
    /// `VK_EXT_headless_surface` (tests, tools).
    Headless,
}

/// Switches.
#[derive(Clone, Debug)]
pub struct PresenterConfig {
    /// `VK_LAYER_KHRONOS_validation` on PSVI's own instance.
    pub validation: bool,
    /// Use a real GPU (needs `PSVI_ALLOW_REAL_GPU=1`); else lavapipe.
    pub real_gpu: bool,
    /// Prefer MAILBOX / IMMEDIATE over FIFO (the presenter never paces the title).
    pub low_latency: bool,
}

impl Default for PresenterConfig {
    fn default() -> Self {
        Self {
            validation: false,
            real_gpu: true,
            low_latency: true,
        }
    }
}

/// Counters (cumulative).
#[derive(Debug, Default)]
pub struct PresenterStats {
    pub frames_in: AtomicU64,
    pub frames_dropped: AtomicU64,
    pub presented: AtomicU64,
    pub recreated: AtomicU64,
    pub errors: AtomicU64,
    pub validation_errors: AtomicU64,
    pub width: AtomicU64,
    pub height: AtomicU64,
    pub running: AtomicBool,
    /// Rendered images handed over / presented.
    pub images_in: AtomicU64,
    pub images_presented: AtomicU64,
    /// Rendered images presented through the GPU path ([`WindowPresenter::gpu_image`]) / the
    /// CPU path ([`WindowPresenter::image`]), and the presenter thread's time for them (µs,
    /// acquire to present, retries included).
    pub gpu_presented: AtomicU64,
    pub cpu_presented: AtomicU64,
    pub gpu_present_us: AtomicU64,
    pub cpu_present_us: AtomicU64,
    /// Presents skipped because the window is minimised (zero surface extent).
    pub minimized: AtomicU64,
}

/// What the presenter thread reports once at start.
#[derive(Clone, Debug, Default)]
pub struct StartInfo {
    pub device: String,
    pub format: String,
    pub present_mode: String,
    pub extent: (u32, u32),
    /// The surface composites opaquely (the swapchain ignores alpha): the GPU path's alpha
    /// then cannot differ from the CPU path's forced opaque alpha.
    pub opaque: bool,
}

enum Msg {
    /// A frame waits in the slot.
    Frame,
    Stop,
}

/// A rendered image to present: tightly packed RGBA8 rows (`width * height * 4` bytes).
#[derive(Clone, Debug, Default)]
pub struct ImageFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// The caller's id for the image (the live renderer: its flip number); only traced.
    pub tag: u64,
}

/// A log sink for the per-present trace ([`WindowPresenter::set_trace`]).
pub type TraceSink = Arc<dyn Fn(&str) + Send + Sync>;

/// What the last present attempt did (for the trace).
#[derive(Clone, Copy, Debug, Default)]
struct PresentNote {
    /// Swapchain image index acquired, whether acquire said suboptimal.
    image: Option<u32>,
    suboptimal: bool,
    acquire: &'static str,
    present: &'static str,
}

fn presented_name(p: &Presented) -> &'static str {
    match p {
        Presented::Ok => "ok",
        Presented::Suboptimal => "suboptimal",
        Presented::OutOfDate => "out-of-date",
        Presented::SurfaceLost => "surface-lost",
    }
}

fn acquired_name(a: &Acquired) -> &'static str {
    match a {
        Acquired::Image(_) => "image",
        Acquired::OutOfDate => "out-of-date",
        Acquired::SurfaceLost => "surface-lost",
        Acquired::Timeout => "timeout",
        Acquired::Unknown(_) => "unknown",
    }
}

/// What waits in the presenter's slot.
enum Pending {
    Diag(DiagFrame),
    Image(ImageFrame),
    Gpu(GpuFrame),
}

impl Pending {
    /// Tag and extent of a rendered image (`None`: a diagnostic frame).
    fn rendered(&self) -> Option<(u64, u32, u32, &'static str)> {
        match self {
            Pending::Diag(_) => None,
            Pending::Image(i) => Some((i.tag, i.width, i.height, "cpu")),
            Pending::Gpu(g) => Some((g.tag, g.width, g.height, "gpu")),
        }
    }
}

/// The presenter: a thread with its own Vulkan device presenting into the window.
pub struct WindowPresenter {
    tx: SyncSender<Msg>,
    /// The newest frame not yet taken by the presenter thread (newest wins: a frame handed
    /// over while one waits replaces it; the replaced one counts as dropped).
    pending: Arc<Mutex<Option<Pending>>>,
    thread: Mutex<Option<JoinHandle<()>>>,
    pub stats: Arc<PresenterStats>,
    pub info: StartInfo,
    /// Per-present trace sink (none: no trace).
    trace: Arc<Mutex<Option<TraceSink>>>,
    /// GPU path slot buffers (presenter on the rendering device only).
    slots: Option<Arc<gpu::SlotPool>>,
    /// Frame formats checked for the GPU path: (frame format, the device can blit it).
    gpu_formats: Mutex<Vec<(vk::Format, bool)>>,
}

const WAIT: Option<Duration> = Some(Duration::from_secs(2));

pub(crate) const XFER: MemoryDependency = MemoryDependency {
    src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    src_access: vk::AccessFlags2::TRANSFER_WRITE,
    dst_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    dst_access: vk::AccessFlags2::from_raw(
        vk::AccessFlags2::TRANSFER_READ.as_raw() | vk::AccessFlags2::TRANSFER_WRITE.as_raw(),
    ),
};
pub(crate) const TO_PRESENT: MemoryDependency = MemoryDependency {
    src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    src_access: vk::AccessFlags2::TRANSFER_WRITE,
    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    dst_access: vk::AccessFlags2::NONE,
};
pub(crate) const FROM_ANY: MemoryDependency = MemoryDependency {
    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    src_access: vk::AccessFlags2::NONE,
    dst_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
};

/// Creates the surface for `w` on `ctx`.
fn make_surface(ctx: &Context, w: NativeWindow) -> Result<Surface, Error> {
    Ok(match w {
        NativeWindow::Headless => Surface::headless(ctx)?,
        #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
        #[allow(unsafe_code)]
        // SAFETY: the emulator guarantees the handles stay valid until the presenter stops
        // (interface contract of `psvi_ffi_attach_window`).
        NativeWindow::Xlib { display, window } => unsafe {
            Surface::xlib(ctx, display as *mut _, window as std::ffi::c_ulong)?
        },
        #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
        #[allow(unsafe_code)]
        // SAFETY: as above.
        NativeWindow::Wayland { display, surface } => unsafe {
            Surface::wayland(ctx, display as *mut _, surface as *mut _)?
        },
        #[cfg(windows)]
        #[allow(unsafe_code)]
        // SAFETY: as above.
        NativeWindow::Win32 { hinstance, hwnd } => unsafe { Surface::win32(ctx, hinstance, hwnd)? },
        #[allow(unreachable_patterns)]
        other => return Err(Error::Setup(format!("unsupported window kind {other:?} on this OS"))),
    })
}

struct Gpu {
    ctx: Arc<Context>,
    surface: Arc<Surface>,
    swapchain: Option<Swapchain>,
    desc: SwapchainDesc,
    canvas: Image,
    staging: Vec<(Buffer, u64)>,
    pool: CommandPool,
    slot: usize,
    canvas_fresh: bool,
    /// Rendered-image path: the frame image (RGBA8, the image's size) and its upload buffers.
    frame_img: Option<(Image, u32, u32)>,
    frame_fresh: bool,
    frame_staging: Vec<(Buffer, u64)>,
    frame_slot: usize,
    /// GPU path: the frame image (frame format and size) the slots are copied into, and
    /// whether it is still in its initial (undefined) layout.
    gpu_img: Option<(Image, vk::Format, u32, u32)>,
    gpu_fresh: bool,
    /// The last `present_image` / `present_gpu` attempt (trace).
    note: PresentNote,
}

fn choose_desc(surface: &Surface, low_latency: bool, old: Option<&SwapchainDesc>) -> Result<SwapchainDesc, Error> {
    let info = surface.info()?;
    let pick = info
        .formats
        .iter()
        .copied()
        .find(|(f, _)| {
            matches!(*f, vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM)
                && info.blit_dst.contains(f)
        })
        .or_else(|| info.formats.iter().copied().find(|(f, _)| info.blit_dst.contains(f)))
        .ok_or_else(|| Error::Setup("no blit-capable surface format".into()))?;
    let extent = info
        .current_extent
        .or(old.map(|d| d.extent))
        .unwrap_or((1280, 720));
    let extent = (
        extent.0.clamp(info.min_extent.0.max(1), info.max_extent.0.max(1)),
        extent.1.clamp(info.min_extent.1.max(1), info.max_extent.1.max(1)),
    );
    let mut count = info.min_images + 1;
    if info.max_images != 0 {
        count = count.min(info.max_images);
    }
    let mode = if low_latency {
        [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE]
            .into_iter()
            .find(|m| info.present_modes.contains(m))
            .unwrap_or(vk::PresentModeKHR::FIFO)
    } else {
        vk::PresentModeKHR::FIFO
    };
    Ok(SwapchainDesc::new(pick.0, pick.1, extent, count, mode))
}

impl Gpu {
    fn new(w: NativeWindow, cfg: &PresenterConfig) -> Result<Self, Error> {
        let ctx = Arc::new(Context::with_options(
            &ContextConfig {
                app_name: "psvi-window".into(),
                policy: if cfg.real_gpu {
                    DevicePolicy::RealGpuIfAllowed
                } else {
                    DevicePolicy::CpuOnly
                },
                validation: cfg.validation,
                print_validation: true,
                sync_validation: false,
            },
            &DeviceOptions {
                surfaces: if w == NativeWindow::Headless {
                    SurfaceSupport::Headless
                } else {
                    SurfaceSupport::Platform
                },
                ..DeviceOptions::default()
            },
        )?);
        Self::on(ctx, w, cfg)
    }

    /// On an existing context (the rendering device; it must have platform surfaces).
    fn on(ctx: Arc<Context>, w: NativeWindow, cfg: &PresenterConfig) -> Result<Self, Error> {
        let surface = Arc::new(make_surface(&ctx, w)?);
        if !surface.supported()? {
            return Err(Error::Setup("the queue cannot present to this surface".into()));
        }
        let desc = choose_desc(&surface, cfg.low_latency, None)?;
        let swapchain = Some(Swapchain::new(&ctx, &surface, &desc, None)?);
        let canvas = Image::new(
            &*ctx,
            &ImageDesc::new_2d(
                "psvi-diag-canvas",
                vk::Format::R8G8B8A8_UNORM,
                CANVAS_W,
                CANVAS_H,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
            ),
        )?;
        let mut staging = Vec::new();
        for _ in 0..3 {
            staging.push((
                Buffer::new(
                    &*ctx,
                    &BufferDesc {
                        name: "psvi-diag-staging",
                        size: u64::from(CANVAS_W * CANVAS_H * 4),
                        usage: vk::BufferUsageFlags::TRANSFER_SRC,
                        class: MemoryClass::Upload,
                    },
                )?,
                0u64,
            ));
        }
        let pool = CommandPool::new(&ctx, "psvi-diag")?;
        Ok(Self {
            ctx,
            surface,
            swapchain,
            desc,
            canvas,
            staging,
            pool,
            slot: 0,
            canvas_fresh: true,
            frame_img: None,
            frame_fresh: true,
            frame_staging: Vec::new(),
            frame_slot: 0,
            gpu_img: None,
            gpu_fresh: true,
            note: PresentNote::default(),
        })
    }

    /// The window is minimised (the surface reports a zero extent): nothing can be presented
    /// and a swapchain cannot be created until it is restored.
    fn minimized(&self) -> bool {
        self.surface
            .info()
            .is_ok_and(|i| matches!(i.current_extent, Some((0, _)) | Some((_, 0))))
    }

    /// Uploads a rendered image and presents it scaled to the window (linear blit).
    /// `Ok(false)`: the swapchain needs recreating.
    #[allow(clippy::too_many_lines)]
    fn present_image(&mut self, f: &ImageFrame) -> Result<bool, Error> {
        let (iw, ih) = (f.width.max(1), f.height.max(1));
        let bytes = u64::from(iw) * u64::from(ih) * 4;
        if f.rgba.len() as u64 != bytes {
            return Err(Error::Setup("image frame size does not match its extent".into()));
        }
        // (Re)create the frame image and its staging buffers on a size change.
        if self.frame_img.as_ref().is_none_or(|(_, w, h)| (*w, *h) != (iw, ih)) {
            let last = self.ctx.queue().timeline().last_submitted();
            self.ctx.queue().wait(last, WAIT)?;
            self.frame_img = Some((
                Image::new(
                    &*self.ctx,
                    &ImageDesc::new_2d(
                        "psvi-present-frame",
                        vk::Format::R8G8B8A8_UNORM,
                        iw,
                        ih,
                        vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
                    ),
                )?,
                iw,
                ih,
            ));
            self.frame_fresh = true;
            self.frame_staging.clear();
            for _ in 0..2 {
                self.frame_staging.push((
                    Buffer::new(
                        &*self.ctx,
                        &BufferDesc {
                            name: "psvi-present-staging",
                            size: bytes,
                            usage: vk::BufferUsageFlags::TRANSFER_SRC,
                            class: MemoryClass::Upload,
                        },
                    )?,
                    0,
                ));
            }
            self.frame_slot = 0;
        }
        {
            let (buf, last) = &mut self.frame_staging[self.frame_slot];
            if *last != 0 {
                self.ctx.queue().wait(*last, WAIT)?;
            }
            buf.mapped_mut(0, bytes)?.copy_from_slice(&f.rgba);
            buf.flush_range(0, bytes)?;
        }
        self.note = PresentNote {
            acquire: "no-swapchain",
            present: "-",
            ..PresentNote::default()
        };
        let Some(sc) = self.swapchain.as_mut() else {
            return Ok(false);
        };
        let acquired = sc.acquire(WAIT)?;
        self.note.acquire = acquired_name(&acquired);
        let frame = match acquired {
            Acquired::Image(fr) => fr,
            Acquired::Timeout => return Ok(true),
            Acquired::OutOfDate | Acquired::SurfaceLost | Acquired::Unknown(_) => return Ok(false),
        };
        self.note.image = Some(frame.index);
        self.note.suboptimal = frame.suboptimal;
        let img = Arc::clone(&sc.images()[frame.index as usize]);
        let Some((fimg, _, _)) = self.frame_img.as_ref() else {
            return Ok(false);
        };
        let (buf, last) = &mut self.frame_staging[self.frame_slot];
        let mut r = self.pool.begin_primary()?;
        let old = if self.frame_fresh {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        r.barrier(
            &[],
            &[],
            &[
                ImageBarrier::new(fimg, old, vk::ImageLayout::TRANSFER_DST_OPTIMAL, FROM_ANY),
                ImageBarrier::new(&img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, FROM_ANY),
            ],
        )?;
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        r.copy_buffer_to_image(
            buf,
            fimg,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: layers,
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D {
                    width: iw,
                    height: ih,
                    depth: 1,
                },
            }],
        )?;
        r.barrier(
            &[],
            &[],
            &[ImageBarrier::new(
                fimg,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                XFER,
            )],
        )?;
        let (w, h) = self.desc.extent;
        r.blit_image(
            fimg,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[vk::ImageBlit {
                src_subresource: layers,
                src_offsets: [
                    vk::Offset3D::default(),
                    vk::Offset3D {
                        x: iw as i32,
                        y: ih as i32,
                        z: 1,
                    },
                ],
                dst_subresource: layers,
                dst_offsets: [
                    vk::Offset3D::default(),
                    vk::Offset3D {
                        x: w as i32,
                        y: h as i32,
                        z: 1,
                    },
                ],
            }],
            vk::Filter::LINEAR,
        )?;
        r.barrier(
            &[],
            &[],
            &[ImageBarrier::new(
                &img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                TO_PRESENT,
            )],
        )?;
        let list = r.finish()?;
        let v = self.ctx.queue().submit(Batch::new().with(list).presenting(&frame))?;
        *last = v;
        self.frame_fresh = false;
        self.frame_slot = (self.frame_slot + 1) % self.frame_staging.len();
        let p = self.ctx.queue().present(sc, frame)?;
        self.note.present = presented_name(&p);
        Ok(matches!(p, Presented::Ok))
    }

    fn recreate(&mut self, cfg: &PresenterConfig) -> Result<(), Error> {
        let desc = choose_desc(&self.surface, cfg.low_latency, Some(&self.desc))?;
        let old = self.swapchain.take();
        let sc = Swapchain::new(&self.ctx, &self.surface, &desc, old.as_ref())?;
        drop(old);
        self.swapchain = Some(sc);
        self.desc = desc;
        Ok(())
    }

    /// Draws, uploads and presents one diagnostic frame. `Ok(false)`: the swapchain needs
    /// recreating (nothing presented).
    fn present(&mut self, f: &DiagFrame) -> Result<bool, Error> {
        // The staging slot's previous copy must be done before the CPU rewrites it.
        let (buf, last) = &mut self.staging[self.slot];
        if *last != 0 {
            self.ctx.queue().wait(*last, WAIT)?;
        }
        draw::draw(f, buf.mapped_mut(0, u64::from(CANVAS_W * CANVAS_H * 4))?);
        buf.flush_range(0, u64::from(CANVAS_W * CANVAS_H * 4))?;
        let Some(sc) = self.swapchain.as_mut() else {
            return Ok(false);
        };
        let frame = match sc.acquire(WAIT)? {
            Acquired::Image(fr) => fr,
            Acquired::Timeout => return Ok(true),
            Acquired::OutOfDate | Acquired::SurfaceLost | Acquired::Unknown(_) => return Ok(false),
        };
        let img = Arc::clone(&sc.images()[frame.index as usize]);
        let (buf, last) = &mut self.staging[self.slot];
        let mut r = self.pool.begin_primary()?;
        let canvas_old = if self.canvas_fresh {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        r.barrier(
            &[],
            &[],
            &[
                ImageBarrier::new(&self.canvas, canvas_old, vk::ImageLayout::TRANSFER_DST_OPTIMAL, FROM_ANY),
                ImageBarrier::new(&img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, FROM_ANY),
            ],
        )?;
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        r.copy_buffer_to_image(
            buf,
            &self.canvas,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: layers,
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D {
                    width: CANVAS_W,
                    height: CANVAS_H,
                    depth: 1,
                },
            }],
        )?;
        r.barrier(
            &[],
            &[],
            &[ImageBarrier::new(
                &self.canvas,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                XFER,
            )],
        )?;
        let (w, h) = self.desc.extent;
        r.blit_image(
            &self.canvas,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[vk::ImageBlit {
                src_subresource: layers,
                src_offsets: [
                    vk::Offset3D::default(),
                    vk::Offset3D {
                        x: CANVAS_W as i32,
                        y: CANVAS_H as i32,
                        z: 1,
                    },
                ],
                dst_subresource: layers,
                dst_offsets: [
                    vk::Offset3D::default(),
                    vk::Offset3D {
                        x: w as i32,
                        y: h as i32,
                        z: 1,
                    },
                ],
            }],
            vk::Filter::NEAREST,
        )?;
        r.barrier(
            &[],
            &[],
            &[ImageBarrier::new(
                &img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                TO_PRESENT,
            )],
        )?;
        let list = r.finish()?;
        let v = self.ctx.queue().submit(Batch::new().with(list).presenting(&frame))?;
        *last = v;
        self.canvas_fresh = false;
        self.slot = (self.slot + 1) % self.staging.len();
        let p = self.ctx.queue().present(sc, frame)?;
        Ok(matches!(p, Presented::Ok))
    }
}

impl WindowPresenter {
    /// Creates PSVI's device, the surface on `w` and the swapchain (on the presenter thread);
    /// returns once the first swapchain exists, or the setup error.
    pub fn start(w: NativeWindow, cfg: PresenterConfig) -> Result<Self, Error> {
        Self::spawn(w, cfg, None)
    }

    /// Like [`Self::start`], on an existing context (the rendering device, created with
    /// `SurfaceSupport::Platform`): rendered images are presented from the device that made them.
    /// The presenter shares the context's queue (submissions are serialised by psvi-vk).
    pub fn start_shared(w: NativeWindow, ctx: Arc<Context>, cfg: PresenterConfig) -> Result<Self, Error> {
        Self::spawn(w, cfg, Some(ctx))
    }

    fn spawn(w: NativeWindow, cfg: PresenterConfig, ctx: Option<Arc<Context>>) -> Result<Self, Error> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Msg>(1);
        let (itx, irx) = std::sync::mpsc::channel::<Result<StartInfo, String>>();
        let stats = Arc::new(PresenterStats::default());
        let st = stats.clone();
        let pending: Arc<Mutex<Option<Pending>>> = Arc::default();
        let pend = pending.clone();
        let trace: Arc<Mutex<Option<TraceSink>>> = Arc::default();
        let tr = trace.clone();
        let slots = ctx.as_ref().map(|c| Arc::new(gpu::SlotPool::new(Arc::clone(c))));
        let thread = std::thread::Builder::new()
            .name("psvi-present".into())
            .spawn(move || run(w, cfg, ctx, rx, itx, st, pend, tr))
            .map_err(|e| Error::Setup(e.to_string()))?;
        match irx.recv() {
            Ok(Ok(info)) => Ok(Self {
                tx,
                pending,
                thread: Mutex::new(Some(thread)),
                stats,
                info,
                trace,
                slots,
                gpu_formats: Mutex::new(Vec::new()),
            }),
            Ok(Err(e)) => {
                let _ = thread.join();
                Err(Error::Setup(e))
            }
            Err(_) => {
                let _ = thread.join();
                Err(Error::Setup("presenter thread ended during setup".into()))
            }
        }
    }

    /// Logs one line per rendered-image present attempt through `sink` (`None`: off): the
    /// image's tag, the swapchain image index, acquire and present results, the window extent
    /// and the drop / recreate counters.
    pub fn set_trace(&self, sink: Option<TraceSink>) {
        if let Ok(mut t) = self.trace.lock() {
            *t = sink;
        }
    }

    /// Hands a frame to the presenter; never blocks (a frame still waiting is replaced).
    pub fn frame(&self, f: DiagFrame) {
        if self.stats.images_in.load(Relaxed) > 0 {
            // A rendered image is being shown: diagnostic frames no longer replace it.
            return;
        }
        self.offer(Pending::Diag(f));
    }

    /// Hands a rendered image to the presenter; never blocks (newest wins, like [`Self::frame`]).
    pub fn image(&self, f: ImageFrame) {
        self.stats.images_in.fetch_add(1, Relaxed);
        self.offer(Pending::Image(f));
    }

    /// Whether frames of the display format `format` rendered on `ctx` can take the GPU path
    /// ([`Self::gpu_slot`], [`Self::gpu_image`]); `Err`: why they keep the CPU path.
    pub fn gpu_path(&self, ctx: &Context, format: vk::Format) -> Result<(), &'static str> {
        let Some(pool) = self.slots.as_ref() else {
            return Err("presenter not on the rendering device");
        };
        if !std::ptr::eq(Arc::as_ptr(pool.ctx()), ctx) {
            return Err("presenter on another device than the renderer");
        }
        if !self.info.opaque {
            return Err("window surface not opaque (alpha would show)");
        }
        let frame = gpu_frame_format(format)?;
        let mut known = self.gpu_formats.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let ok = match known.iter().find(|(f, _)| *f == frame) {
            Some(&(_, ok)) => ok,
            None => {
                let ok = gpu::device_supports(ctx, frame);
                known.push((frame, ok));
                ok
            }
        };
        if ok {
            Ok(())
        } else {
            Err("device cannot copy and linearly blit the frame format")
        }
    }

    /// A device buffer of at least `bytes` for one frame of the GPU path (`None`: every slot
    /// is still in use, or no presenter on the rendering device). The renderer copies the frame
    /// into it within a unit, then hands it over with [`Self::gpu_image`]; dropping it unused
    /// releases it.
    pub fn gpu_slot(&self, bytes: u64) -> Option<GpuSlot> {
        self.slots.as_ref()?.take(bytes)
    }

    /// Hands a frame in a slot to the presenter (call after submitting the work that writes
    /// the slot); never blocks (newest wins: a replaced frame's slot is released).
    pub fn gpu_image(&self, f: GpuFrame) {
        self.stats.images_in.fetch_add(1, Relaxed);
        self.offer(Pending::Gpu(f));
    }

    fn offer(&self, f: Pending) {
        self.stats.frames_in.fetch_add(1, Relaxed);
        let replaced = match self.pending.lock() {
            Ok(mut p) => p.replace(f).is_some(),
            Err(_) => true,
        };
        if replaced {
            self.stats.frames_dropped.fetch_add(1, Relaxed);
        }
        // A wake token; one already queued covers this frame too.
        match self.tx.try_send(Msg::Frame) {
            Ok(()) | Err(TrySendError::Full(_)) => {}
            Err(TrySendError::Disconnected(_)) => {}
        }
    }

    /// Stops the thread (waits for the GPU to finish what it presented). Idempotent.
    pub fn stop(&self) {
        let h = self.thread.lock().ok().and_then(|mut t| t.take());
        if let Some(h) = h {
            let _ = self.tx.send(Msg::Stop);
            let _ = h.join();
        }
    }
}

impl Drop for WindowPresenter {
    fn drop(&mut self) {
        self.stop();
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    w: NativeWindow,
    cfg: PresenterConfig,
    ctx: Option<Arc<Context>>,
    rx: Receiver<Msg>,
    info: std::sync::mpsc::Sender<Result<StartInfo, String>>,
    st: Arc<PresenterStats>,
    pending: Arc<Mutex<Option<Pending>>>,
    trace: Arc<Mutex<Option<TraceSink>>>,
) {
    let made = match ctx {
        Some(c) => Gpu::on(c, w, &cfg),
        None => Gpu::new(w, &cfg),
    };
    let mut gpu = match made {
        Ok(g) => g,
        Err(e) => {
            let _ = info.send(Err(e.to_string()));
            return;
        }
    };
    // The swapchain takes OPAQUE composite alpha whenever the surface offers it (psvi-vk).
    let opaque = gpu
        .surface
        .info()
        .is_ok_and(|i| i.composite_alpha.contains(vk::CompositeAlphaFlagsKHR::OPAQUE));
    let _ = info.send(Ok(StartInfo {
        device: gpu.ctx.caps().device_name.clone(),
        format: format!("{:?}", gpu.desc.format),
        present_mode: format!("{:?}", gpu.desc.present_mode),
        extent: gpu.desc.extent,
        opaque,
    }));
    st.running.store(true, Relaxed);
    while let Ok(Msg::Frame) = rx.recv() {
        let Some(f) = pending.lock().ok().and_then(|mut p| p.take()) else {
            continue;
        };
        st.width.store(u64::from(gpu.desc.extent.0), Relaxed);
        st.height.store(u64::from(gpu.desc.extent.1), Relaxed);
        let mut tries = 0;
        let sink = f
            .rendered()
            .and_then(|_| trace.lock().ok().and_then(|t| t.clone()));
        let started = std::time::Instant::now();
        loop {
            let t0 = std::time::Instant::now();
            let r = match &f {
                Pending::Diag(d) => gpu.present(d),
                Pending::Image(i) => gpu.present_image(i),
                Pending::Gpu(g) => gpu.present_gpu(g),
            };
            if let (Some(s), Some(what)) = (&sink, f.rendered()) {
                s(&trace_line(what, tries, &gpu.note, &r, gpu.desc.extent, &st, t0.elapsed()));
            }
            match r {
                Ok(true) => {
                    st.presented.fetch_add(1, Relaxed);
                    let us = started.elapsed().as_micros() as u64;
                    match f {
                        Pending::Image(_) => {
                            st.images_presented.fetch_add(1, Relaxed);
                            st.cpu_presented.fetch_add(1, Relaxed);
                            st.cpu_present_us.fetch_add(us, Relaxed);
                        }
                        Pending::Gpu(_) => {
                            st.images_presented.fetch_add(1, Relaxed);
                            st.gpu_presented.fetch_add(1, Relaxed);
                            st.gpu_present_us.fetch_add(us, Relaxed);
                        }
                        Pending::Diag(_) => {}
                    }
                    break;
                }
                // Minimised: no swapchain can be made for a zero extent; the next flip after
                // the window is restored recreates it (acquire / present report out-of-date).
                Ok(false) if gpu.minimized() => {
                    st.minimized.fetch_add(1, Relaxed);
                    break;
                }
                Ok(false) if tries < 2 => {
                    tries += 1;
                    st.recreated.fetch_add(1, Relaxed);
                    if gpu.recreate(&cfg).is_err() {
                        st.errors.fetch_add(1, Relaxed);
                        break;
                    }
                }
                Ok(false) => break,
                Err(_) => {
                    st.errors.fetch_add(1, Relaxed);
                    break;
                }
            }
        }
        // A GPU frame's slot is released here, after the presenter's submit (if any).
        drop(f);
        st.validation_errors
            .store(gpu.ctx.validation().error_count(), Relaxed);
    }
    // Let the GPU finish before the swapchain and device go away.
    let last = gpu.ctx.queue().timeline().last_submitted();
    let _ = gpu.ctx.queue().wait(last, WAIT);
    st.validation_errors
        .store(gpu.ctx.validation().error_count(), Relaxed);
    st.running.store(false, Relaxed);
}

/// One trace line for a rendered-image present attempt: `what` is (tag, width, height, path).
fn trace_line(
    what: (u64, u32, u32, &'static str),
    attempt: u32,
    n: &PresentNote,
    r: &Result<bool, Error>,
    extent: (u32, u32),
    st: &PresenterStats,
    took: Duration,
) -> String {
    let (tag, width, height, path) = what;
    format!(
        "PSVI-PRESENT-WIN: tag={} attempt={} result={} acquire={} sc_image={} suboptimal={} present={} src={}x{} window={}x{} us={} dropped={} recreated={} errors={} path={path}",
        tag,
        attempt,
        match r {
            Ok(true) => "presented".to_string(),
            Ok(false) => "recreate".to_string(),
            Err(e) => format!("error({e})"),
        },
        n.acquire,
        n.image.map_or("-".to_string(), |x| x.to_string()),
        n.suboptimal,
        n.present,
        width,
        height,
        extent.0,
        extent.1,
        took.as_micros(),
        st.frames_dropped.load(Relaxed),
        st.recreated.load(Relaxed),
        st.errors.load(Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_line_names_the_outcome() {
        let st = PresenterStats::default();
        st.frames_dropped.store(3, Relaxed);
        let f = Pending::Image(ImageFrame {
            width: 4,
            height: 2,
            rgba: vec![0; 32],
            tag: 77,
        })
        .rendered()
        .unwrap();
        let n = PresentNote {
            image: Some(2),
            suboptimal: false,
            acquire: acquired_name(&Acquired::Timeout),
            present: presented_name(&Presented::Suboptimal),
        };
        let s = trace_line(f, 1, &n, &Ok(false), (1920, 1080), &st, Duration::from_micros(5));
        assert!(s.starts_with("PSVI-PRESENT-WIN: tag=77 attempt=1 result=recreate acquire=timeout sc_image=2"), "{s}");
        assert!(s.contains("present=suboptimal src=4x2 window=1920x1080 us=5 dropped=3"), "{s}");
        assert!(s.ends_with(" path=cpu"), "{s}");
        let s = trace_line(f, 0, &PresentNote::default(), &Ok(true), (1, 1), &st, Duration::ZERO);
        assert!(s.contains("result=presented") && s.contains("sc_image=-"), "{s}");
        assert!(Pending::Diag(DiagFrame::default()).rendered().is_none());
    }

    /// Headless end to end on lavapipe with validation: start, 30 frames, a resize-free
    /// recreate path, stop; no validation errors.
    #[test]
    fn headless_presenter_with_validation() {
        if std::env::var_os("VK_DRIVER_FILES").is_none() && std::env::var_os("PSVI_WINDOW_TEST").is_none() {
            eprintln!("SKIP: set VK_DRIVER_FILES (lavapipe) or PSVI_WINDOW_TEST=1");
            return;
        }
        let p = match WindowPresenter::start(
            NativeWindow::Headless,
            PresenterConfig {
                validation: true,
                real_gpu: false,
                low_latency: true,
            },
        ) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("SKIP: {e}");
                return;
            }
        };
        eprintln!("presenter: {:?}", p.info);
        for i in 0..30u64 {
            p.frame(DiagFrame {
                flip: i,
                fps: 60.0,
                ..Default::default()
            });
            std::thread::sleep(Duration::from_millis(5));
        }
        p.stop();
        let s = &p.stats;
        eprintln!(
            "presented {} dropped {} recreated {} errors {} validation {}",
            s.presented.load(Relaxed),
            s.frames_dropped.load(Relaxed),
            s.recreated.load(Relaxed),
            s.errors.load(Relaxed),
            s.validation_errors.load(Relaxed)
        );
        assert!(s.presented.load(Relaxed) > 0);
        assert_eq!(s.errors.load(Relaxed), 0);
        assert_eq!(s.validation_errors.load(Relaxed), 0);
    }
}
