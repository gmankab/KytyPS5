//! Sampler cache keyed by the decoded Vulkan sampler state (equal state from different S#
//! words shares one sampler).

use ash::vk;
use psvi_desc::sampler::{AddressMode, SamplerParams};
use psvi_desc::{SamplerDescriptor, SamplerUsage};

use crate::Error;
use crate::gpu::{Gpu, SamplerObj};
use crate::map::RcuMap;
use crate::stats::{Counters, LocalCounters, Snapshot};

/// The sampler cache.
pub struct SamplerCache {
    gpu: Gpu,
    map: RcuMap<[u32; 8], SamplerObj>,
    /// Raw S# words + usage -> sampler, so hits skip the state derivation.
    raw: RcuMap<([u32; 4], SamplerUsage), std::sync::Arc<crate::map::Entry<SamplerObj>>>,
    counters: Counters,
    /// Maximum number of samplers kept (drivers limit live samplers; 4000 is the Vulkan minimum
    /// of `maxSamplerAllocationCount`).
    pub budget: u64,
}

impl SamplerCache {
    pub fn new(gpu: Gpu, budget: u64) -> Self {
        Self {
            gpu,
            map: RcuMap::new(),
            raw: RcuMap::new(),
            counters: Counters::default(),
            budget,
        }
    }

    /// Adapts state to the device's enabled features (recorded as approximations).
    fn adapt(&self, mut p: SamplerParams) -> SamplerParams {
        let f = self.gpu.features;
        if !f.sampler_anisotropy {
            p.anisotropy = None;
        }
        if !f.sampler_mirror_clamp_to_edge {
            for a in &mut p.address {
                if *a == AddressMode::MirrorClampToEdge {
                    *a = AddressMode::ClampToEdge;
                }
            }
        }
        if !f.sampler_filter_minmax {
            p.reduction = None;
        }
        p
    }

    /// The sampler for an S#. Hits take no lock and write no shared state.
    pub fn get(
        &self,
        s: &SamplerDescriptor,
        usage: SamplerUsage,
        frame: u64,
        local: &mut LocalCounters,
    ) -> Result<vk::Sampler, Error> {
        local.lookups += 1;
        if let Some(h) = self.raw.peek(&(s.words, usage), |e| {
            e.value.touch(frame);
            e.value.value.raw
        }) {
            local.hits += 1;
            return Ok(h);
        }
        local.lookups -= 1;
        let bias = if self.gpu.features.max_sampler_lod_bias > 0.0 {
            self.gpu.features.max_sampler_lod_bias
        } else {
            15.0
        };
        let p = self.adapt(s.params(usage, bias));
        let key = p.key();
        local.lookups += 1;
        if let Some(e) = self.map.get(&key) {
            e.touch(frame);
            local.hits += 1;
            let h = e.value.raw;
            self.raw.insert((s.words, usage), e, 0, frame);
            return Ok(h);
        }
        let mut red = vk::SamplerReductionModeCreateInfo::default();
        let mut ci = p.to_vk();
        if let Some(r) = p.reduction {
            red = red.reduction_mode(vk::SamplerReductionMode::from_raw(i32::from(r)));
            ci = ci.push_next(&mut red);
        }
        let obj = match SamplerObj::new(&self.gpu, &ci) {
            Ok(o) => o,
            Err(e) => {
                self.counters.failed();
                return Err(e);
            }
        };
        let (e, fresh) = self.map.insert(key, obj, 1, frame);
        if fresh {
            self.counters.created();
        }
        let h = e.value.raw;
        self.raw.insert((s.words, usage), e, 0, frame);
        Ok(h)
    }

    pub fn flush(&self, local: &mut LocalCounters) {
        self.counters.merge(local);
    }

    /// Evicts samplers above the budget that were not used since `keep_from_frame`.
    pub fn end_frame(&self, keep_from_frame: u64) {
        let ev = self.map.evict_to(self.budget, keep_from_frame);
        if !ev.is_empty() {
            // Raw aliases may name evicted samplers: drop them all (evictions are rare).
            for (k, _) in self.raw.entries() {
                self.raw.remove(&k);
            }
        }
        self.counters.evicted(ev.len() as u64, ev.len() as u64);
        for (_, e) in ev {
            self.gpu.retire(e);
        }
    }

    pub fn stats(&self) -> Snapshot {
        self.counters
            .snapshot(self.map.bytes(), self.map.len(), self.budget)
    }
}
