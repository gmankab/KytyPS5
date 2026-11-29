//! Pipeline slots: each frame names its pipelines once (`RecordInput::pipelines`); a slot is
//! resolved at most once per frame, on first use by whichever worker records it, through a
//! [`PipelineSource`] that applies the first-seen policy (ARCHITECTURE §8). Per draw the hot
//! path is one `OnceLock` load (an atomic) and an index.
//!
//! [`ServiceSource`] adapts psvi-compile's service (ready-once handles, first-seen policies);
//! any other source (tests, a fixed set) implements the trait directly.

use std::any::Any;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use ash::vk;
#[cfg(feature = "compile")]
use psvi_compile::service::{Compiler, DrawDecision, Service};
#[cfg(feature = "compile")]
use psvi_compile::store::BuiltPipeline;

use crate::input::PipelineKey;

/// What recording needs of a ready pipeline (plain handles).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundPipeline {
    pub raw: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub bind_point: vk::PipelineBindPoint,
    pub push_stages: vk::ShaderStageFlags,
    /// Set 0 is a push-descriptor set (otherwise a set is allocated per descriptor change).
    pub set0_push: bool,
    /// Set 1 (image heap) is part of the layout.
    pub uses_heap: bool,
    /// The set-0 layout (allocated sets when `set0_push` is false).
    pub set0_layout: vk::DescriptorSetLayout,
}

/// The decision for one slot in this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Ready(BoundPipeline),
    /// Not ready and the policy says skip (counted per op).
    Skip,
    /// Cannot be built: the ops go to the safe lane (counted per op; nothing is recorded).
    SafeLane,
}

/// Something that turns pipeline keys into pipelines. `resolve` may block (wait policy).
pub trait PipelineSource: Send + Sync {
    /// The slot decision and an owner that keeps the pipeline alive while the frame is in
    /// flight.
    fn resolve(&self, key: PipelineKey) -> (Slot, Option<Arc<dyn Any + Send + Sync>>);
}

/// One resolved slot.
pub struct Resolved {
    pub slot: Slot,
    pub keep: Option<Arc<dyn Any + Send + Sync>>,
    /// Time the first requester spent waiting (hitch), ns.
    pub wait_ns: u64,
}

/// The per-frame table of slots.
pub struct PipelineTable {
    keys: Vec<PipelineKey>,
    slots: Vec<OnceLock<Resolved>>,
}

impl PipelineTable {
    pub fn new(keys: &[PipelineKey]) -> Self {
        PipelineTable {
            keys: keys.to_vec(),
            slots: (0..keys.len()).map(|_| OnceLock::new()).collect(),
        }
    }

    /// The slot, resolving it on first use.
    #[inline]
    pub fn get(&self, slot: u32, src: &dyn PipelineSource) -> Slot {
        let Some(cell) = self.slots.get(slot as usize) else {
            return Slot::SafeLane;
        };
        if let Some(r) = cell.get() {
            return r.slot;
        }
        cell.get_or_init(|| {
            let t = Instant::now();
            let (slot, keep) = src.resolve(self.keys[slot as usize]);
            Resolved {
                slot,
                keep,
                wait_ns: t.elapsed().as_nanos() as u64,
            }
        })
        .slot
    }

    /// Resolve every slot now (for callers that want the first-seen waits before recording).
    pub fn resolve_all(&self, src: &dyn PipelineSource) {
        for i in 0..self.slots.len() {
            self.get(i as u32, src);
        }
    }

    /// Owners of every resolved pipeline (keep them until the frame's last batch completes).
    pub fn keepalive(&self) -> Vec<Arc<dyn Any + Send + Sync>> {
        self.slots
            .iter()
            .filter_map(|s| s.get().and_then(|r| r.keep.clone()))
            .collect()
    }

    /// Total first-use wait, ns.
    pub fn wait_ns(&self) -> u64 {
        self.slots
            .iter()
            .filter_map(|s| s.get())
            .map(|r| r.wait_ns)
            .sum()
    }
}

/// psvi-compile's built pipeline as a bound pipeline (feature `compile`: the host side; the
/// shared renderer takes bound pipelines from a host-provided source).
#[cfg(feature = "compile")]
pub fn bound_from_built(b: &BuiltPipeline) -> BoundPipeline {
    let d = b.layout();
    BoundPipeline {
        raw: b.pipeline.raw(),
        layout: b.pipeline.layout.raw(),
        bind_point: b.pipeline.bind_point,
        push_stages: vk::ShaderStageFlags::from_raw(d.push_stages),
        set0_push: d.push_descriptor,
        uses_heap: d.uses_image_heap,
        set0_layout: b.pipeline.layout.set0(),
    }
}

/// Outputs of a [`Compiler`] that can be bound.
pub trait AsBound: Send + Sync + 'static {
    fn bound(&self) -> BoundPipeline;
}

#[cfg(feature = "compile")]
impl AsBound for BuiltPipeline {
    fn bound(&self) -> BoundPipeline {
        bound_from_built(self)
    }
}

/// psvi-compile's service as a source: key `k` is request `requests[k]`; the service applies
/// its first-seen policy (`for_draw`: wait, fast-link, or skip).
#[cfg(feature = "compile")]
pub struct ServiceSource<'s, C: Compiler>
where
    C::Output: AsBound,
{
    pub service: &'s Service<C>,
    pub requests: Vec<C::Request>,
}

#[cfg(feature = "compile")]
impl<C: Compiler> PipelineSource for ServiceSource<'_, C>
where
    C::Output: AsBound,
{
    fn resolve(&self, key: PipelineKey) -> (Slot, Option<Arc<dyn Any + Send + Sync>>) {
        let Some(req) = self.requests.get(key as usize) else {
            return (Slot::SafeLane, None);
        };
        match self.service.for_draw(req.clone()) {
            DrawDecision::Use(p) => {
                let b = p.bound();
                (Slot::Ready(b), Some(p as Arc<dyn Any + Send + Sync>))
            }
            DrawDecision::Skip => (Slot::Skip, None),
            DrawDecision::SafeLane(_) => (Slot::SafeLane, None),
        }
    }
}
