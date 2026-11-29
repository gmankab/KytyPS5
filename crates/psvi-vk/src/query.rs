//! GPU timestamps per region, reset from the host.

use std::sync::Arc;

use ash::vk;

use crate::context::{Context, DeviceShared};
use crate::error::{VkError, VkResultExt};

/// A timestamp query pool. Regions use two consecutive slots (begin, end).
pub struct TimestampPool {
    shared: Arc<DeviceShared>,
    raw: vk::QueryPool,
    capacity: u32,
    period_ns: f64,
    mask: u64,
}

/// One region's measured GPU time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionTime {
    pub begin_ticks: u64,
    pub end_ticks: u64,
    pub nanoseconds: f64,
}

impl TimestampPool {
    /// Creates a pool with `capacity` slots, all reset. Fails if timestamps are not usable on the
    /// queue (checked at runtime: valid bits, period, host query reset).
    pub fn new(ctx: &Context, name: &str, capacity: u32) -> Result<Self, VkError> {
        let c = ctx.caps();
        if !c.timestamps_usable() {
            return Err(VkError::Unsupported(format!(
                "timestamps (valid bits {}, period {} ns, host reset {})",
                c.timestamp_valid_bits, c.limits.timestamp_period_ns, c.enabled.host_query_reset
            )));
        }
        if capacity == 0 {
            return Err(VkError::Misuse("empty timestamp pool"));
        }
        let shared = Arc::clone(&ctx.shared);
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(capacity);
        // SAFETY: valid device; local create info.
        let raw = unsafe { shared.device.create_query_pool(&ci, None) }.ctx("vkCreateQueryPool")?;
        shared.name(raw, name);
        let bits = c.timestamp_valid_bits;
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let p = Self {
            shared,
            raw,
            capacity,
            period_ns: f64::from(c.limits.timestamp_period_ns),
            mask,
        };
        p.reset(0, capacity)?;
        Ok(p)
    }

    #[must_use]
    pub fn raw(&self) -> vk::QueryPool {
        self.raw
    }
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Resets slots from the host (no command needed). The slots must not be in use by the GPU.
    pub fn reset(&self, first: u32, count: u32) -> Result<(), VkError> {
        if first.checked_add(count).is_none_or(|e| e > self.capacity) {
            return Err(VkError::OutOfBounds {
                what: "timestamp pool",
                offset: u64::from(first),
                len: u64::from(count),
                size: u64::from(self.capacity),
            });
        }
        // SAFETY: range checked; hostQueryReset is enabled (checked in new).
        unsafe { self.shared.device.reset_query_pool(self.raw, first, count) };
        Ok(())
    }

    /// Raw results for slots `[first, first+count)`: `None` where not yet available.
    pub fn results(&self, first: u32, count: u32) -> Result<Vec<Option<u64>>, VkError> {
        if first.checked_add(count).is_none_or(|e| e > self.capacity) {
            return Err(VkError::OutOfBounds {
                what: "timestamp pool",
                offset: u64::from(first),
                len: u64::from(count),
                size: u64::from(self.capacity),
            });
        }
        if count == 0 {
            // vkGetQueryPoolResults requires dataSize > 0.
            return Ok(Vec::new());
        }
        let mut data = vec![[0u64; 2]; count as usize];
        // SAFETY: range checked; each element holds value + availability (64-bit).
        let r = unsafe {
            self.shared.device.get_query_pool_results(
                self.raw,
                first,
                &mut data,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        match r {
            Ok(()) | Err(vk::Result::NOT_READY) => {}
            Err(e) => return Err(crate::error::vk_err("vkGetQueryPoolResults", e)),
        }
        Ok(data
            .iter()
            .map(|[v, a]| if *a != 0 { Some(v & self.mask) } else { None })
            .collect())
    }

    /// Time of the region whose begin is slot `begin` and end slot `begin + 1`. `None` if not
    /// available or not sane (end before begin within the valid bits).
    pub fn region(&self, begin: u32) -> Result<Option<RegionTime>, VkError> {
        let r = self.results(begin, 2)?;
        let (Some(b), Some(e)) = (r[0], r[1]) else {
            return Ok(None);
        };
        let ticks = e.wrapping_sub(b) & self.mask;
        if ticks > self.mask / 2 {
            return Ok(None);
        }
        Ok(Some(RegionTime {
            begin_ticks: b,
            end_ticks: e,
            nanoseconds: ticks as f64 * self.period_ns,
        }))
    }
}

impl Drop for TimestampPool {
    fn drop(&mut self) {
        self.shared
            .retire(crate::lifetime::Garbage::QueryPool(self.raw));
    }
}
