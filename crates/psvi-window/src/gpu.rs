//! GPU-only presentation of rendered frames (live rendering on the shared device).
//!
//! The CPU path reads the flipped display target back, converts it to RGBA8 on the CPU and
//! uploads it again ([`crate::WindowPresenter::image`]). The GPU path never leaves the device:
//!
//! 1. the renderer asks for a [`GpuSlot`] (a device-local buffer) and lets its unit's readback of
//!    the flip target go into it: a planned image-to-buffer copy, so the renderer's planner
//!    orders it against the target's writes and keeps the target's layout (the presenter never
//!    touches the renderer's images);
//! 2. after the unit's submit the renderer hands the slot over ([`crate::WindowPresenter::gpu_image`]);
//! 3. the presenter thread copies the slot into a frame image of the target's (bit-identical)
//!    format and blits it, scaled and converted, into the swapchain image.
//!
//! Synchronisation (one queue, one timeline; submissions are serialised by psvi-vk):
//! - the presenter submits after the unit in queue submission order (the slot is handed over
//!   after the unit's submit returned); its first barrier makes the unit's transfer writes of
//!   the slot visible to its own transfer reads;
//! - a slot is reused only after the GPU completed every submission made before the slot was
//!   released, and it is released when its handle drops (the timeline's last submitted value at
//!   that moment): after the presenter's submit, when a newer frame replaced it, or when the
//!   renderer did not use it. So no later write of a slot can overlap an earlier read or write;
//! - the frame image is the presenter thread's alone (its layout is tracked there); old frame
//!   images and slot buffers are destroyed through psvi-vk's deferred destruction.
//!
//! Formats: the 8-bit and 10-bit unorm display formats, for which a blit gives what the CPU
//! conversion gives (values as stored, sRGB formats taken as their unorm twins). Float formats
//! keep the CPU path (it encodes linear to sRGB; a blit into the unorm swapchain would not).

use std::sync::{Arc, Mutex};

use psvi_vk::vk;
use psvi_vk::{
    Acquired, Batch, Buffer, BufferDesc, Context, DeviceContext, Image, ImageBarrier, ImageDesc,
    MemoryClass, MemoryDependency, Presented,
};

use crate::{Error, FROM_ANY, Gpu, PresentNote, TO_PRESENT, WAIT, XFER, acquired_name, presented_name};

/// Slot buffers per presenter (one being written by a unit, one waiting or being presented,
/// one whose last read the GPU is still finishing): at most 3 x 33 MB at 3840x2160. When none
/// is free the frame takes the CPU path, which also bounds how far the renderer can run ahead
/// of the GPU without the CPU path's readback wait.
pub const MAX_SLOTS: usize = 3;

/// The frame-image format the GPU path copies a display target's texels into (bit-identical to
/// the target) and blits from, or why the frame keeps the CPU path.
pub fn gpu_frame_format(display: vk::Format) -> Result<vk::Format, &'static str> {
    use vk::Format as F;
    match display {
        // The CPU path passes the bytes as stored (no sRGB decode): the unorm twins.
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => Ok(F::R8G8B8A8_UNORM),
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => Ok(F::B8G8R8A8_UNORM),
        F::A2B10G10R10_UNORM_PACK32 => Ok(F::A2B10G10R10_UNORM_PACK32),
        F::A2R10G10B10_UNORM_PACK32 => Ok(F::A2R10G10B10_UNORM_PACK32),
        F::R16G16B16A16_SFLOAT | F::B10G11R11_UFLOAT_PACK32 => {
            Err("float display format (the CPU path encodes linear to sRGB)")
        }
        _ => Err("display format without a GPU conversion"),
    }
}

/// Bytes of one frame of `display` in a slot (`None`: no GPU path for the format).
pub fn gpu_frame_bytes(display: vk::Format, width: u32, height: u32) -> Option<u64> {
    gpu_frame_format(display).ok()?;
    Some(u64::from(width.max(1)) * u64::from(height.max(1)) * 4)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    /// Reusable once the timeline completed `reusable_at`.
    Free { reusable_at: u64 },
    /// Handed out (a [`GpuSlot`] exists).
    Busy,
}

/// Which slot [`SlotTable::pick`] chose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pick {
    /// A free slot with a buffer large enough.
    Reuse(usize),
    /// A free slot whose buffer is too small: give it a new buffer.
    Replace(usize),
    /// A new slot (needs a buffer).
    New(usize),
    /// Every slot is busy or still in use by the GPU.
    Exhausted,
}

/// Slot bookkeeping (no Vulkan): sizes and states.
#[derive(Debug, Default)]
pub(crate) struct SlotTable {
    slots: Vec<(u64, SlotState)>,
}

impl SlotTable {
    /// A slot for `bytes` given the completed timeline value; marks it busy.
    pub(crate) fn pick(&mut self, bytes: u64, completed: u64, max: usize) -> Pick {
        let ready = |s: &SlotState| matches!(*s, SlotState::Free { reusable_at } if reusable_at <= completed);
        let fit = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, (b, s))| *b >= bytes && ready(s))
            .min_by_key(|(_, (b, _))| *b)
            .map(|(i, _)| i);
        if let Some(i) = fit {
            self.slots[i].1 = SlotState::Busy;
            return Pick::Reuse(i);
        }
        if self.slots.len() < max {
            self.slots.push((bytes, SlotState::Busy));
            return Pick::New(self.slots.len() - 1);
        }
        if let Some(i) = self.slots.iter().position(|(_, s)| ready(s)) {
            self.slots[i] = (bytes, SlotState::Busy);
            return Pick::Replace(i);
        }
        Pick::Exhausted
    }

    /// The slot's handle is gone: reusable once the timeline completed `at`.
    pub(crate) fn release(&mut self, i: usize, at: u64) {
        if let Some(s) = self.slots.get_mut(i) {
            s.1 = SlotState::Free { reusable_at: at };
        }
    }

    /// A picked slot got no buffer: free, and no size (replaced on the next pick).
    pub(crate) fn failed(&mut self, i: usize) {
        if let Some(s) = self.slots.get_mut(i) {
            *s = (0, SlotState::Free { reusable_at: 0 });
        }
    }

    #[cfg(test)]
    fn busy(&self) -> usize {
        self.slots.iter().filter(|(_, s)| *s == SlotState::Busy).count()
    }
}

struct PoolInner {
    table: SlotTable,
    buffers: Vec<Option<Arc<Buffer>>>,
}

/// The slot buffers of one presenter (shared device only).
pub(crate) struct SlotPool {
    ctx: Arc<Context>,
    inner: Mutex<PoolInner>,
}

impl SlotPool {
    pub(crate) fn new(ctx: Arc<Context>) -> Self {
        Self {
            ctx,
            inner: Mutex::new(PoolInner {
                table: SlotTable::default(),
                buffers: Vec::new(),
            }),
        }
    }

    pub(crate) fn ctx(&self) -> &Arc<Context> {
        &self.ctx
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PoolInner> {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A slot of at least `bytes` (`None`: all slots in use, or no memory).
    pub(crate) fn take(self: &Arc<Self>, bytes: u64) -> Option<GpuSlot> {
        let completed = self.ctx.queue().timeline().completed().ok()?;
        let mut g = self.lock();
        let i = match g.table.pick(bytes, completed, MAX_SLOTS) {
            Pick::Exhausted => return None,
            Pick::Reuse(i) => i,
            Pick::New(i) | Pick::Replace(i) => {
                // A replaced buffer is destroyed through deferred destruction (the GPU
                // finished with it: the slot was free at `completed`).
                let made = Buffer::new(
                    &*self.ctx,
                    &BufferDesc {
                        name: "psvi-present-gpu-slot",
                        size: bytes,
                        usage: vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
                        class: MemoryClass::GpuOnly,
                    },
                );
                if g.buffers.len() <= i {
                    g.buffers.resize_with(i + 1, || None);
                }
                match made {
                    Ok(b) => g.buffers[i] = Some(Arc::new(b)),
                    Err(_) => {
                        g.buffers[i] = None;
                        g.table.failed(i);
                        return None;
                    }
                }
                i
            }
        };
        let Some(buffer) = g.buffers.get(i).cloned().flatten() else {
            g.table.failed(i);
            return None;
        };
        Some(GpuSlot {
            pool: Arc::clone(self),
            index: i,
            buffer,
        })
    }

    fn release(&self, i: usize, at: u64) {
        self.lock().table.release(i, at);
    }
}

/// A device buffer a rendered frame is copied into for the GPU present path. Dropping it
/// releases the slot: it is reused only after the GPU completed everything submitted so far.
pub struct GpuSlot {
    pool: Arc<SlotPool>,
    index: usize,
    buffer: Arc<Buffer>,
}

impl GpuSlot {
    /// The buffer (transfer destination and source, device-local).
    #[must_use]
    pub fn buffer(&self) -> &Arc<Buffer> {
        &self.buffer
    }
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.buffer.size()
    }
}

impl std::fmt::Debug for GpuSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuSlot")
            .field("index", &self.index)
            .field("bytes", &self.buffer.size())
            .finish()
    }
}

impl Drop for GpuSlot {
    fn drop(&mut self) {
        let at = self.pool.ctx.queue().timeline().last_submitted();
        self.pool.release(self.index, at);
    }
}

/// A rendered frame in a slot, for [`crate::WindowPresenter::gpu_image`]: the slot holds the
/// display target's texels (`format`, tightly packed rows), written by a unit already submitted.
#[derive(Debug)]
pub struct GpuFrame {
    pub slot: GpuSlot,
    /// The display target's format.
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    /// The caller's id for the image (the live renderer: its flip number); only traced.
    pub tag: u64,
}

/// Whether the device can copy into and blit (linear) from frame images of `frame_format`.
pub(crate) fn device_supports(ctx: &Context, frame_format: vk::Format) -> bool {
    let s = ctx.format_support(frame_format);
    s.transfer() && s.blit_src() && s.filter_linear()
}

/// The slot's transfer writes (the renderer's unit, earlier in submission order) before the
/// presenter's transfer reads.
const SLOT_READ: MemoryDependency = MemoryDependency {
    src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    src_access: vk::AccessFlags2::TRANSFER_WRITE,
    dst_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    dst_access: vk::AccessFlags2::TRANSFER_READ,
};

impl Gpu {
    /// Presents a frame from its slot: copy into the frame image, linear blit into the
    /// swapchain image. `Ok(false)`: the swapchain needs recreating.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn present_gpu(&mut self, f: &GpuFrame) -> Result<bool, Error> {
        let fmt = gpu_frame_format(f.format).map_err(|e| Error::Setup(e.into()))?;
        let (iw, ih) = (f.width.max(1), f.height.max(1));
        let bytes = u64::from(iw) * u64::from(ih) * 4;
        if f.slot.bytes() < bytes {
            return Err(Error::Setup("GPU frame slot smaller than the frame".into()));
        }
        if self
            .gpu_img
            .as_ref()
            .is_none_or(|(_, ff, w, h)| (*ff, *w, *h) != (fmt, iw, ih))
        {
            // The old image (if any) goes through deferred destruction.
            self.gpu_img = Some((
                Image::new(
                    &*self.ctx,
                    &ImageDesc::new_2d(
                        "psvi-present-gpu-frame",
                        fmt,
                        iw,
                        ih,
                        vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
                    ),
                )?,
                fmt,
                iw,
                ih,
            ));
            self.gpu_fresh = true;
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
        let Some((fimg, _, _, _)) = self.gpu_img.as_ref() else {
            return Ok(false);
        };
        let mut r = self.pool.begin_primary()?;
        let old = if self.gpu_fresh {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        r.barrier(
            &[SLOT_READ],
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
            f.slot.buffer(),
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
        self.ctx.queue().submit(Batch::new().with(list).presenting(&frame))?;
        // From here the frame image is in TRANSFER_SRC_OPTIMAL (the submit recorded it so).
        self.gpu_fresh = false;
        let p = self.ctx.queue().present(sc, frame)?;
        self.note.present = presented_name(&p);
        Ok(matches!(p, Presented::Ok))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_that_take_the_gpu_path() {
        use vk::Format as F;
        assert_eq!(gpu_frame_format(F::R8G8B8A8_SRGB), Ok(F::R8G8B8A8_UNORM));
        assert_eq!(gpu_frame_format(F::B8G8R8A8_SRGB), Ok(F::B8G8R8A8_UNORM));
        assert_eq!(gpu_frame_format(F::B8G8R8A8_UNORM), Ok(F::B8G8R8A8_UNORM));
        assert_eq!(gpu_frame_format(F::A2R10G10B10_UNORM_PACK32), Ok(F::A2R10G10B10_UNORM_PACK32));
        assert!(gpu_frame_format(F::R16G16B16A16_SFLOAT).is_err());
        assert!(gpu_frame_format(F::B10G11R11_UFLOAT_PACK32).is_err());
        assert!(gpu_frame_format(F::R8G8_UNORM).is_err());
        assert_eq!(gpu_frame_bytes(F::R8G8B8A8_UNORM, 3840, 2160), Some(3840 * 2160 * 4));
        assert_eq!(gpu_frame_bytes(F::R16G16B16A16_SFLOAT, 4, 4), None);
    }

    #[test]
    fn slots_are_reused_only_after_the_gpu_passed_their_release() {
        let mut t = SlotTable::default();
        // Three frames in flight: three new slots.
        assert_eq!(t.pick(100, 0, 3), Pick::New(0));
        assert_eq!(t.pick(100, 0, 3), Pick::New(1));
        assert_eq!(t.pick(100, 0, 3), Pick::New(2));
        assert_eq!(t.pick(100, 0, 3), Pick::Exhausted);
        // Slot 0 released at value 10: not reusable before the GPU completed 10.
        t.release(0, 10);
        assert_eq!(t.pick(100, 9, 3), Pick::Exhausted);
        assert_eq!(t.pick(100, 10, 3), Pick::Reuse(0));
        assert_eq!(t.busy(), 3);
    }

    #[test]
    fn slots_grow_and_prefer_the_smallest_fit() {
        let mut t = SlotTable::default();
        assert_eq!(t.pick(100, 0, 2), Pick::New(0));
        assert_eq!(t.pick(400, 0, 2), Pick::New(1));
        t.release(0, 1);
        t.release(1, 1);
        // Both fit 50: the smaller one is taken.
        assert_eq!(t.pick(50, 5, 2), Pick::Reuse(0));
        // 800 fits none and the table is full: the free slot gets a new buffer.
        assert_eq!(t.pick(800, 5, 2), Pick::Replace(1));
        t.release(1, 7);
        assert_eq!(t.pick(800, 7, 2), Pick::Reuse(1));
    }

    #[test]
    fn a_failed_slot_is_replaced_next_time() {
        let mut t = SlotTable::default();
        assert_eq!(t.pick(100, 0, 1), Pick::New(0));
        t.failed(0);
        assert_eq!(t.pick(100, 0, 1), Pick::Replace(0));
    }
}
