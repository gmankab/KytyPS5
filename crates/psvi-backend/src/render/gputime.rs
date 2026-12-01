//! GPU time per plan node (pass or dispatch group) and per guest program for the shared
//! renderer (`PSVI_GPU_TIME=1`, live and replay).
//!
//! The record stage writes a top-of-pipe and a bottom-of-pipe timestamp around every node into
//! a pool handed to it per unit ([`psvi_record::RecordConfig::timing`]). The unit's pool waits
//! here with the unit's last timeline value and is read only once the timeline reports that
//! value done, so a read never waits for the GPU. Results go to a [`psvi_gputime::Reporter`],
//! whose report lines are those of the reference GPU timing (`[gpu-time]`, `[gpu-time-cat]`,
//! `[gpu-time-top]`, ...), so its `gtsum.py` summarises PSVI logs too.
//!
//! Node stamps are per node, not per draw: a pass node is attributed to the first program it
//! draws with. With breadcrumbs on (live default) every node ends in a full barrier, so node
//! times include the drain of the node before.

use std::collections::VecDeque;

use psvi_gputime::{BufferKind, Category, Op, Reporter, ResolvedBuffer};
use psvi_ir::plan::output::Plan;
use psvi_record::stage::FrameTiming;
use psvi_vk::{Context, TimestampPool, VkError};

/// Free pools kept for reuse.
const FREE_POOLS: usize = 16;
/// Smallest pool created (stamps).
const MIN_STAMPS: u32 = 64;

/// Stamps a plan of `nodes` nodes needs: two per node, at least two.
#[must_use]
pub fn stamps_for(nodes: usize) -> u32 {
    (2 * nodes).max(2) as u32
}

/// One unit's node stamps as one reporter buffer: a start stamp, then per node its region
/// (top-of-pipe to bottom-of-pipe) followed by an `EmuOther` region up to the next node's start
/// (barriers, breadcrumb drains, queue gaps between batches), so every node counts as a region
/// (the reporter does not count a buffer's first region) and the unit is one span. `raw`: the
/// pool's results, slots `2n` and `2n + 1` per node; a node with a missing stamp is left out
/// (its time goes to the region before it). `None` when no node was stamped.
#[must_use]
pub fn unit_buffer(nodes: &[(Category, u64)], raw: &[Option<u64>]) -> Option<ResolvedBuffer> {
    let other = Op {
        category: Category::EmuOther,
        hash: 0,
    };
    let mut ops = vec![other];
    let mut ticks = Vec::with_capacity(1 + 2 * nodes.len());
    for (i, (category, hash)) in nodes.iter().enumerate() {
        let (Some(Some(a)), Some(Some(b))) = (raw.get(2 * i), raw.get(2 * i + 1)) else {
            continue;
        };
        if ticks.is_empty() {
            ticks.push(*a);
        }
        ticks.push(*a);
        ops.push(Op {
            category: *category,
            hash: *hash,
        });
        ticks.push((*b).max(*a));
        ops.push(other);
    }
    if ticks.is_empty() {
        return None;
    }
    Some(ResolvedBuffer {
        kind: BufferKind::Main,
        marks: true,
        ops,
        ticks,
        dropped: 0,
    })
}

/// Index of the smallest free pool of at least `need` stamps.
#[must_use]
pub fn pick_pool(capacities: &[u32], need: u32) -> Option<usize> {
    capacities
        .iter()
        .enumerate()
        .filter(|(_, c)| **c >= need)
        .min_by_key(|(_, c)| **c)
        .map(|(i, _)| i)
}

/// Capacity of a new pool for `need` stamps (rounded up so pools are reused across units).
#[must_use]
pub fn new_capacity(need: u32) -> u32 {
    need.max(MIN_STAMPS).next_power_of_two()
}

/// Pending units, free pools and the report state of one queue timeline.
pub struct UnitTimer {
    reporter: Reporter,
    pending: VecDeque<(u64, FrameTiming)>,
    free: Vec<TimestampPool>,
    /// Units whose stamps were read / that could not be read.
    pub units_read: u64,
    pub unreadable: u64,
}

impl UnitTimer {
    /// `None` when the device has no usable timestamps on its queue.
    #[must_use]
    pub fn new(ctx: &Context) -> Option<Self> {
        let caps = ctx.caps();
        if !caps.timestamps_usable() {
            return None;
        }
        Some(Self {
            reporter: Reporter::new(f64::from(caps.limits.timestamp_period_ns)),
            pending: VecDeque::new(),
            free: Vec::new(),
            units_read: 0,
            unreadable: 0,
        })
    }

    /// A host-reset pool for `plan`'s nodes (reused when one is free).
    pub fn pool(&mut self, ctx: &Context, plan: &Plan) -> Result<TimestampPool, VkError> {
        self.pool_for(ctx, plan.nodes.len())
    }

    /// A host-reset pool for `nodes` nodes (reused when one is free).
    pub fn pool_for(&mut self, ctx: &Context, nodes: usize) -> Result<TimestampPool, VkError> {
        let need = stamps_for(nodes);
        let caps: Vec<u32> = self.free.iter().map(TimestampPool::capacity).collect();
        let pool = match pick_pool(&caps, need) {
            Some(i) => self.free.swap_remove(i),
            None => TimestampPool::new(ctx, "psvi-backend.gputime", new_capacity(need))?,
        };
        pool.reset(0, pool.capacity())?;
        Ok(pool)
    }

    /// The unit was submitted; its last batch signals `value`.
    pub fn submitted(&mut self, value: u64, pool: TimestampPool, nodes: Vec<(Category, u64)>) {
        self.pending.push_back((value, FrameTiming { pool, nodes }));
    }

    /// The unit submitted nothing: the pool goes back unread.
    pub fn discard(&mut self, pool: TimestampPool) {
        self.keep(pool);
    }

    fn keep(&mut self, pool: TimestampPool) {
        if self.free.len() < FREE_POOLS {
            self.free.push(pool);
        }
    }

    /// Units waiting for their batch.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Reads every unit whose last value is `<= completed` into the report window. Never
    /// waits. Returns the units read.
    pub fn poll(&mut self, completed: u64) -> u32 {
        let mut n = 0;
        while self.pending.front().is_some_and(|(v, _)| *v <= completed) {
            let Some((_, ft)) = self.pending.pop_front() else {
                break;
            };
            let stamps = (2 * ft.nodes.len()) as u32;
            match ft.pool.results(0, stamps.min(ft.pool.capacity())) {
                Ok(raw) => {
                    if let Some(b) = unit_buffer(&ft.nodes, &raw) {
                        self.reporter.add(&b);
                    }
                    self.units_read += 1;
                    n += 1;
                }
                Err(_) => {
                    self.unreadable += 1;
                    self.reporter.unmeasured += 1;
                }
            }
            self.keep(ft.pool);
        }
        n
    }

    /// The report lines of the window that ends now (`seconds` long, `frames` flips in it, `t`
    /// seconds since start); the window restarts.
    pub fn report(&mut self, seconds: f64, frames: u64, t: f64) -> String {
        self.reporter.report(seconds, frames, t)
    }

    pub fn reporter(&mut self) -> &mut Reporter {
        &mut self.reporter
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_smallest_fitting_pool() {
        assert_eq!(pick_pool(&[], 2), None);
        assert_eq!(pick_pool(&[64, 256, 128], 100), Some(2));
        assert_eq!(pick_pool(&[64, 256, 128], 64), Some(0));
        assert_eq!(pick_pool(&[64, 128], 300), None);
    }

    #[test]
    fn capacity_rounds_up() {
        assert_eq!(new_capacity(2), 64);
        assert_eq!(new_capacity(64), 64);
        assert_eq!(new_capacity(65), 128);
        assert_eq!(new_capacity(1000), 1024);
    }

    #[test]
    fn unit_buffer_counts_every_node_as_a_region() {
        let nodes = [
            (Category::GuestDispatch, 7),
            (Category::Upload, 0),
            (Category::GuestDraw, 9),
        ];
        // node 0: 100..150, node 1: 160..170, node 2: 200..260
        let raw = [Some(100), Some(150), Some(160), Some(170), Some(200), Some(260)];
        let b = unit_buffer(&nodes, &raw).unwrap();
        assert_eq!(b.ticks, vec![100, 100, 150, 160, 170, 200, 260]);
        assert_eq!(b.ops.len(), b.ticks.len());
        let mut w = psvi_gputime::Window::default();
        w.add(&b, &[1_000_000; 4]);
        let c = |c: Category| c as usize;
        // Every node is a counted region (the first region of a buffer is not).
        assert_eq!(w.category_ops[c(Category::GuestDispatch)], 1);
        assert_eq!(w.category_ops[c(Category::Upload)], 1);
        assert_eq!(w.category_ops[c(Category::GuestDraw)], 1);
        assert_eq!(w.category_ticks[c(Category::GuestDispatch)], 50);
        assert_eq!(w.category_ticks[c(Category::Upload)], 10);
        assert_eq!(w.category_ticks[c(Category::GuestDraw)], 60);
        // Gaps between nodes: 10 + 30.
        assert_eq!(w.category_ticks[c(Category::EmuOther)], 40);
        // One span for the unit.
        assert_eq!(w.kind_buffers[BufferKind::Main as usize], 1);
        assert_eq!(w.kind_ticks[BufferKind::Main as usize], 160);
        assert_eq!(w.programs[&7].ticks, 50);
        assert_eq!(w.programs[&9].ticks, 60);
    }

    #[test]
    fn unit_buffer_skips_unstamped_nodes() {
        let nodes = [(Category::GuestDraw, 1), (Category::GuestDraw, 2)];
        assert!(unit_buffer(&nodes, &[None, None, None, None]).is_none());
        let b = unit_buffer(&nodes, &[None, Some(5), Some(10), Some(30)]).unwrap();
        assert_eq!(b.ticks, vec![10, 10, 30]);
        assert_eq!(b.ops[1].hash, 2);
        // A bottom stamp before its top (wrap or reorder) never makes a negative region.
        let b = unit_buffer(&nodes[..1], &[Some(50), Some(40)]).unwrap();
        assert_eq!(b.ticks, vec![50, 50, 50]);
    }

    #[test]
    fn stamps_two_per_node() {
        assert_eq!(stamps_for(0), 2);
        assert_eq!(stamps_for(1), 2);
        assert_eq!(stamps_for(5), 10);
    }
}
