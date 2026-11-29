//! The host's image-heap slot for the shared renderer (`psvi_backend::render::HeapHost`): set 1
//! and the slot-word arena (`psvi_imageheap::GpuHeap`), the mirror the walks were answered with,
//! and its packets, applied per unit in batch order (descriptor writes of the new elements, then
//! the slot words in their own submit, waited: every earlier unit completed first, so in-place
//! slot writes are safe). Hosts that link the translator (the offline replay, the live entry)
//! own it; the reloadable backend sees only the trait.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Mutex;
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

/// Element keys of packets, in packet order (what `Lowering::heap_admit` takes).
pub fn packet_keys<'p>(packets: impl IntoIterator<Item = &'p Packet>) -> Vec<HeapKey> {
    packets
        .into_iter()
        .flat_map(|p| p.new_elements.iter().map(|e| heap_key(&e.key)))
        .collect()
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

/// Counters of the slot.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeapSlotStats {
    pub packets: u64,
    pub new_elements: u64,
    pub slot_upload_bytes: u64,
    pub slot_submits: u64,
}

/// The heap slot of an offline replay: packets come from the drive's mirror, one batch per
/// unit (`batch` is set by the replay before each flush: packets with a batch up to it apply).
pub struct ReplayHeap {
    pub gpu: GpuHeap,
    pub mirror: Mutex<Mirror>,
    pub packets: Vec<Packet>,
    next: usize,
    pub batch: Rc<Cell<u64>>,
    applied_batch: u64,
    pub stats: Rc<Cell<HeapSlotStats>>,
}

impl ReplayHeap {
    pub fn new(gpu: GpuHeap, mirror: Mutex<Mirror>, packets: Vec<Packet>) -> Self {
        Self {
            gpu,
            mirror,
            packets,
            next: 0,
            batch: Rc::new(Cell::new(0)),
            applied_batch: 0,
            stats: Rc::new(Cell::new(HeapSlotStats::default())),
        }
    }

    /// Whether packets `[next, up to batch b]` rewrite slot words an earlier packet of the same
    /// range uploads (then one unit cannot hold them: each batch must see its own words).
    pub fn conflicts(&self, from_batch: u64, to_batch: u64) -> bool {
        let mut seen: std::collections::HashMap<(u64, u32), u32> = Default::default();
        for p in self
            .packets
            .iter()
            .filter(|p| p.batch >= from_batch && p.batch <= to_batch)
        {
            for u in &p.uploads {
                for (k, w) in u.words.iter().enumerate() {
                    let key = (u.address, u.offset_words + k as u32);
                    if let Some(old) = seen.insert(key, *w)
                        && old != *w
                    {
                        return true;
                    }
                }
            }
        }
        false
    }
}

impl HeapHost for ReplayHeap {
    fn descriptor_set(&self) -> vk::DescriptorSet {
        self.gpu.set().raw()
    }

    fn before_unit(
        &mut self,
        ctx: &Context,
        views: &dyn Fn(&HeapKey) -> Option<HeapElementView>,
        note: &dyn Fn(&str),
    ) -> Result<(), String> {
        let b = self.batch.get();
        let src = Views(views);
        let mut st = self.stats.get();
        while self.next < self.packets.len() && self.packets[self.next].batch <= b {
            let pk = &self.packets[self.next];
            let mut m = self.mirror.lock().map_err(|_| "heap mirror poisoned")?;
            self.gpu.prepare(pk, &mut m, &src);
            drop(m);
            st.packets += 1;
            st.new_elements += pk.new_elements.len() as u64;
            if pk.upload_bytes() > 0 {
                let e = |w: &str, x: String| format!("heap slots {w}: {x}");
                let mut pool = psvi_vk::CommandPool::new(ctx, "heap-slots")
                    .map_err(|x| e("pool", x.to_string()))?;
                let mut r = pool
                    .begin_primary()
                    .map_err(|x| e("begin", x.to_string()))?;
                self.gpu
                    .record(ctx, pk, &mut r)
                    .map_err(|x| e("record", x.to_string()))?;
                let list = r.finish().map_err(|x| e("finish", x.to_string()))?;
                note(&format!(
                    "image heap batch {}: {} slot uploads ({} KiB), {} new elements",
                    pk.batch,
                    pk.uploads.len(),
                    pk.upload_bytes() / 1024,
                    pk.new_elements.len()
                ));
                let v = ctx
                    .queue()
                    .submit(psvi_vk::Batch::new().with(list))
                    .map_err(|x| e("submit", x.to_string()))?;
                ctx.queue()
                    .wait(v, Some(Duration::from_secs(20)))
                    .map_err(|x| e("wait", x.to_string()))?;
                st.slot_upload_bytes += pk.upload_bytes();
                st.slot_submits += 1;
            }
            self.applied_batch = self.applied_batch.max(pk.batch);
            self.next += 1;
        }
        self.stats.set(st);
        Ok(())
    }

    fn after_unit(&mut self, ctx: &Context, value: Option<u64>) {
        if let Some(v) = value {
            let _ = ctx.queue().wait(v, Some(Duration::from_secs(20)));
        }
        if let Ok(mut m) = self.mirror.lock() {
            self.gpu.gpu_completed(self.applied_batch, &mut m);
        }
    }
}
