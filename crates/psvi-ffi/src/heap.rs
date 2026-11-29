//! The image heap on the live path (`PSVI_RENDER_HEAP=1`): the host's heap slot for the shared
//! renderer (`psvi_backend::render::HeapHost`), after the offline template
//! `psvi_replayd::render_heap::ReplayHeap`.
//!
//! - Set 1 and the slot-word arena (`psvi_imageheap::GpuHeap`) are created before resolve, and
//!   resolve's walks are answered by a mirror whose slot store is that arena
//!   (`ResolveStage::set_heap`): the flattened SRTs carry real slot addresses.
//! - Every resolve call of the live renderer is one mirror batch; its packet (slot words, new
//!   elements, released elements) is queued here and its new element keys go to the renderer's
//!   residency (`Lowering::heap_admit`) before the batch's ops are pushed.
//! - Before a unit is submitted the queued packets are applied in batch order (descriptor writes
//!   through the renderer's element views, slot words in an own submit, waited); the mirror is
//!   lent to the slot for that call (it lives in resolve otherwise).
//! - Completion is not waited for: the unit's (timeline value, last batch) is recorded and the
//!   mirror learns `gpu_completed` once the timeline passed it.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::time::Duration;

use ash::vk;
use psvi_backend::render::{HeapElementView, HeapHost, HeapKey};
use psvi_imageheap::mirror::TextureInfo;
use psvi_imageheap::{
    ElementKey, ElementView, GpuHeap, Mirror, NewElement, Packet, Resolved, TextureSource,
    Unresolved,
};
use psvi_vk::Context;

/// The renderer's key of a mirror element.
pub fn heap_key(k: &ElementKey) -> HeapKey {
    HeapKey {
        dwords: k.dwords,
        dimension: k.dimension,
        r128: k.r128,
        depth_view: k.depth_view,
    }
}

struct Views<'a>(&'a dyn Fn(&HeapKey) -> Option<HeapElementView>);

impl TextureSource for Views<'_> {
    fn resolve(&self, e: &NewElement) -> Result<Resolved, Unresolved> {
        let Some(v) = (self.0)(&heap_key(&e.key)) else {
            return Err(Unresolved::Permanent("not resident".into()));
        };
        Ok(Resolved {
            view: ElementView::Raw(v.view),
            layout: v.layout,
            keep: None,
            texture: TextureInfo {
                range: v.range,
                bytes: v.bytes,
            },
        })
    }
}

/// Counters of the live heap slot.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct HeapSlotStats {
    pub batches: u64,
    pub packets: u64,
    pub new_elements: u64,
    pub slot_upload_bytes: u64,
    pub slot_submits: u64,
    pub slot_wait_ns: u64,
}

/// State shared between the live renderer (scan thread) and the slot inside the device half.
#[derive(Default)]
pub struct HeapShared {
    /// The mirror while it is lent to the slot (during a flush); `None` otherwise.
    pub mirror: Option<Mirror>,
    /// Packets not yet applied, in batch order.
    pub packets: VecDeque<Packet>,
    /// Submitted units: (timeline value, last batch applied before it).
    pub inflight: VecDeque<(u64, u64)>,
    pub stats: HeapSlotStats,
}

/// The heap slot handed to the device half.
pub struct LiveHeap {
    pub gpu: GpuHeap,
    pub shared: Rc<RefCell<HeapShared>>,
    applied_batch: u64,
}

impl LiveHeap {
    pub fn new(gpu: GpuHeap, shared: Rc<RefCell<HeapShared>>) -> Self {
        Self {
            gpu,
            shared,
            applied_batch: 0,
        }
    }
}

impl HeapHost for LiveHeap {
    fn descriptor_set(&self) -> vk::DescriptorSet {
        self.gpu.set().raw()
    }

    fn before_unit(
        &mut self,
        ctx: &Context,
        views: &dyn Fn(&HeapKey) -> Option<HeapElementView>,
        note: &dyn Fn(&str),
    ) -> Result<(), String> {
        let src = Views(views);
        let mut sh = self.shared.borrow_mut();
        let sh = &mut *sh;
        let Some(mirror) = sh.mirror.as_mut() else {
            if sh.packets.is_empty() {
                return Ok(());
            }
            return Err("image heap: packets queued but the mirror was not lent".into());
        };
        while let Some(pk) = sh.packets.pop_front() {
            self.gpu.prepare(&pk, mirror, &src);
            sh.stats.packets += 1;
            sh.stats.new_elements += pk.new_elements.len() as u64;
            if pk.upload_bytes() > 0 {
                let e = |w: &str, x: String| format!("heap slots {w}: {x}");
                let mut pool = psvi_vk::CommandPool::new(ctx, "heap-slots")
                    .map_err(|x| e("pool", x.to_string()))?;
                let mut r = pool
                    .begin_primary()
                    .map_err(|x| e("begin", x.to_string()))?;
                self.gpu
                    .record(ctx, &pk, &mut r)
                    .map_err(|x| e("record", x.to_string()))?;
                let list = r.finish().map_err(|x| e("finish", x.to_string()))?;
                note(&format!(
                    "image heap batch {}: {} slot uploads ({} KiB), {} new elements",
                    pk.batch,
                    pk.uploads.len(),
                    pk.upload_bytes() / 1024,
                    pk.new_elements.len()
                ));
                let t = std::time::Instant::now();
                let v = ctx
                    .queue()
                    .submit(psvi_vk::Batch::new().with(list))
                    .map_err(|x| e("submit", x.to_string()))?;
                // In-place slot writes: every earlier unit must have completed (ordered queue)
                // and this upload too before the unit that reads them.
                ctx.queue()
                    .wait(v, Some(Duration::from_secs(20)))
                    .map_err(|x| e("wait", x.to_string()))?;
                sh.stats.slot_wait_ns += t.elapsed().as_nanos() as u64;
                sh.stats.slot_upload_bytes += pk.upload_bytes();
                sh.stats.slot_submits += 1;
            }
            self.applied_batch = self.applied_batch.max(pk.batch);
        }
        Ok(())
    }

    fn after_unit(&mut self, _ctx: &Context, value: Option<u64>) {
        if let Some(v) = value {
            self.shared
                .borrow_mut()
                .inflight
                .push_back((v, self.applied_batch));
        }
    }
}

/// The mirror for live resolve: slot addresses from the heap's slot arena.
pub fn create(ctx: &Context, capacity: u32) -> Result<(GpuHeap, Mirror), String> {
    let (h, arena) = GpuHeap::new(
        ctx,
        psvi_imageheap::HeapConfig {
            capacity,
            arena_bytes: 128 << 20,
        },
    )
    .map_err(|e| format!("image heap: {e}"))?;
    let m = Mirror::new(
        Box::new(psvi_imageheap::mirror::TranslatorClassifier),
        Box::new(arena),
        h.capacity(),
    );
    Ok((h, m))
}
