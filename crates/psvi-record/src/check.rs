//! CPU-side validation of what recording hands to the GPU (ARCHITECTURE §3.4, worker rules:
//! every indirect argument and bound range is checked before submission).
//!
//! - Calls: indirect buffer ranges, alignment, stride, record count against the device limit;
//!   index ranges of direct indexed draws; descriptor ranges; work-group counts.
//! - Records: indirect arguments whose buffer is CPU-readable (host-written before submission)
//!   and whose range no op of the frame writes ([`GpuWrites`], from the plan input's access
//!   sets, the page-table wildcard included) are read and validated record by record
//!   ([`HostBuffers`]). Everything else is GPU-written and is accepted only from a guard buffer
//!   ([`crate::guard`], clamped on the GPU before use; counted as `indirect_gpu_written`);
//!   otherwise the op is rejected ([`Reject::UnguardedIndirect`]).

use psvi_ir::plan::input::{AccessKind, PlanInput, Range, ResourceId};
use psvi_vk::indirect::{
    self, DispatchIndirect, DrawIndexedIndirect, DrawIndirect, IndirectLimits,
};

/// CPU access to the contents of host-readable buffers (indirect argument validation).
pub trait HostBuffers: Sync {
    /// Fills `out` with the bytes at `offset` of buffer `res`; false if not readable.
    fn read(&self, res: ResourceId, offset: u64, out: &mut [u8]) -> bool;
}

/// Why an op was not recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Reject {
    /// A referenced buffer/image/view/sampler is not in the resource table.
    MissingResource,
    /// A buffer range (descriptor, vertex, index) is outside its buffer or misaligned.
    BadRange,
    /// The indirect call (offset, stride, count) is invalid.
    BadIndirectCall,
    /// A CPU-readable indirect record failed validation.
    BadIndirectRecord,
    /// Direct counts/work-group counts exceed the limits.
    BadCounts,
    /// The pipeline uses a feature recording does not support (non-push set 0, no heap set,
    /// mesh draws without the extension, indirect count without the feature).
    Unsupported,
    /// The pipeline slot was skipped by the first-seen policy.
    PipelineSkipped,
    /// The pipeline cannot be built (safe lane).
    PipelineSafeLane,
    /// The op kind does not belong in this node kind.
    WrongNode,
    /// GPU-written (or not CPU-validatable) indirect arguments outside a guard buffer.
    UnguardedIndirect,
}

impl Reject {
    pub const COUNT: usize = 10;
    pub const NAMES: [&'static str; Self::COUNT] = [
        "missing_resource",
        "bad_range",
        "bad_indirect_call",
        "bad_indirect_record",
        "bad_counts",
        "unsupported",
        "pipeline_skipped",
        "pipeline_safe_lane",
        "wrong_node",
        "unguarded_indirect",
    ];
}

/// Buffer ranges written by some op of a frame (any op: a record read on the CPU must not be
/// overwritten by the GPU before or after its reader in the same submission).
#[derive(Default, Debug)]
pub struct GpuWrites {
    /// (resource, start, end) of every buffer write.
    ranges: Vec<(ResourceId, u64, u64)>,
    /// A write through the address page table (`Range::Memory`): every buffer may be written.
    wildcard: bool,
}

impl GpuWrites {
    #[must_use]
    pub fn from_plan_input(pi: &PlanInput) -> Self {
        let mut w = Self::default();
        for a in &pi.accesses {
            if !matches!(a.kind, AccessKind::Write | AccessKind::ReadWrite) {
                continue;
            }
            match a.range {
                Range::Buffer { offset, len } => {
                    w.ranges.push((a.res, offset, offset.saturating_add(len)))
                }
                Range::Memory => w.wildcard = true,
                _ => {}
            }
        }
        w
    }

    /// Whether `[offset, offset + len)` of `res` may be written by the GPU in this frame.
    #[must_use]
    pub fn writes(&self, res: ResourceId, offset: u64, len: u64) -> bool {
        let end = offset.saturating_add(len);
        self.wildcard
            || self
                .ranges
                .iter()
                .any(|&(r, s, e)| r == res && s < end && offset < e)
    }
}

#[inline]
pub fn range_ok(offset: u64, len: u64, size: u64) -> bool {
    offset.checked_add(len).is_some_and(|e| e <= size)
}

/// Checks an indirect draw call and its records: `Ok(true)` validated on the CPU (`host_readable`
/// must already exclude ranges the frame writes), `Ok(false)` from a guard buffer.
#[allow(clippy::too_many_arguments)]
pub fn indirect_draw(
    limits: &IndirectLimits,
    host: Option<&dyn HostBuffers>,
    res: ResourceId,
    size: u64,
    host_readable: bool,
    guarded: bool,
    offset: u64,
    count: u32,
    stride: u32,
    indexed: bool,
    index_capacity: Option<u64>,
) -> Result<bool, Reject> {
    let rec = if indexed {
        indirect::DRAW_INDEXED_RECORD_SIZE
    } else {
        indirect::DRAW_RECORD_SIZE
    };
    let stride = if count <= 1 { stride.max(rec) } else { stride };
    indirect::check_indirect_call(size, offset, count, stride, rec, limits.max_draw_count)
        .map_err(|_| Reject::BadIndirectCall)?;
    if guarded {
        return Ok(false);
    }
    let Some(h) = host.filter(|_| host_readable) else {
        return Err(Reject::UnguardedIndirect);
    };
    let mut l = *limits;
    l.index_capacity = index_capacity;
    let mut buf = [0u8; 20];
    for i in 0..count {
        let off = offset + u64::from(i) * u64::from(stride);
        let b = &mut buf[..rec as usize];
        if !h.read(res, off, b) {
            return Err(Reject::BadIndirectRecord);
        }
        let w = |k: usize| u32::from_le_bytes([b[k * 4], b[k * 4 + 1], b[k * 4 + 2], b[k * 4 + 3]]);
        let ok = if indexed {
            let d = DrawIndexedIndirect {
                index_count: w(0),
                instance_count: w(1),
                first_index: w(2),
                vertex_offset: w(3) as i32,
                first_instance: w(4),
            };
            indirect::validate_draw_indexed(&d, &l).is_ok()
        } else {
            let d = DrawIndirect {
                vertex_count: w(0),
                instance_count: w(1),
                first_vertex: w(2),
                first_instance: w(3),
            };
            indirect::validate_draw(&d, &l).is_ok()
        };
        if !ok {
            return Err(Reject::BadIndirectRecord);
        }
    }
    Ok(true)
}

/// Checks an indirect dispatch call and its record (as [`indirect_draw`]).
pub fn indirect_dispatch(
    limits: &IndirectLimits,
    host: Option<&dyn HostBuffers>,
    res: ResourceId,
    size: u64,
    host_readable: bool,
    guarded: bool,
    offset: u64,
) -> Result<bool, Reject> {
    if offset % 4 != 0 || !range_ok(offset, u64::from(indirect::DISPATCH_RECORD_SIZE), size) {
        return Err(Reject::BadIndirectCall);
    }
    if guarded {
        return Ok(false);
    }
    let Some(h) = host.filter(|_| host_readable) else {
        return Err(Reject::UnguardedIndirect);
    };
    let mut b = [0u8; 12];
    if !h.read(res, offset, &mut b) {
        return Err(Reject::BadIndirectRecord);
    }
    let w = |k: usize| u32::from_le_bytes([b[k * 4], b[k * 4 + 1], b[k * 4 + 2], b[k * 4 + 3]]);
    let d = DispatchIndirect {
        x: w(0),
        y: w(1),
        z: w(2),
    };
    indirect::validate_dispatch(&d, limits).map_err(|_| Reject::BadIndirectRecord)?;
    Ok(true)
}

/// Direct work-group counts.
pub fn dispatch_counts(limits: &IndirectLimits, x: u32, y: u32, z: u32) -> Result<(), Reject> {
    let d = DispatchIndirect { x, y, z };
    indirect::validate_dispatch(&d, limits).map_err(|_| Reject::BadCounts)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mem(Vec<u8>);
    impl HostBuffers for Mem {
        fn read(&self, _res: ResourceId, offset: u64, out: &mut [u8]) -> bool {
            let o = offset as usize;
            match self.0.get(o..o + out.len()) {
                Some(s) => {
                    out.copy_from_slice(s);
                    true
                }
                None => false,
            }
        }
    }

    fn limits() -> IndirectLimits {
        IndirectLimits {
            max_vertices_per_draw: 1 << 20,
            max_instances: 1 << 16,
            vertex_capacity: None,
            index_capacity: None,
            instance_capacity: None,
            max_workgroups: [65535; 3],
            max_draw_count: 1 << 20,
        }
    }

    #[test]
    fn frame_writes_cover_ranges_and_the_page_table_wildcard() {
        let mut w = GpuWrites::default();
        w.ranges.push((3, 100, 200));
        assert!(w.writes(3, 190, 16));
        assert!(!w.writes(3, 200, 16));
        assert!(!w.writes(4, 150, 4));
        w.wildcard = true;
        assert!(w.writes(4, 150, 4));
    }

    #[test]
    fn indirect_records_are_validated() {
        let l = limits();
        let mut v = Vec::new();
        for w in [3u32, 1, 0, 0, u32::MAX, 1, 0, 0] {
            v.extend_from_slice(&w.to_le_bytes());
        }
        let m = Mem(v);
        assert_eq!(
            indirect_draw(&l, Some(&m), 0, 32, true, false, 0, 1, 16, false, None),
            Ok(true)
        );
        assert_eq!(
            indirect_draw(&l, Some(&m), 0, 32, true, false, 16, 1, 16, false, None),
            Err(Reject::BadIndirectRecord)
        );
        assert_eq!(
            indirect_draw(&l, Some(&m), 0, 32, true, false, 0, 3, 16, false, None),
            Err(Reject::BadIndirectCall)
        );
        // Not CPU-readable (or written by the frame): only a guard buffer is accepted.
        assert_eq!(
            indirect_draw(&l, Some(&m), 0, 32, false, false, 16, 1, 16, false, None),
            Err(Reject::UnguardedIndirect)
        );
        assert_eq!(
            indirect_draw(&l, Some(&m), 0, 32, false, true, 16, 1, 16, false, None),
            Ok(false)
        );
        assert_eq!(
            indirect_draw(&l, None, 0, 32, true, false, 2, 1, 16, false, None),
            Err(Reject::BadIndirectCall)
        );
        assert_eq!(
            indirect_dispatch(&l, None, 0, 12, false, false, 0),
            Err(Reject::UnguardedIndirect)
        );
        assert!(indirect_dispatch(&l, None, 0, 12, false, true, 0).is_ok());
        assert_eq!(
            indirect_dispatch(&l, None, 0, 12, false, true, 4),
            Err(Reject::BadIndirectCall)
        );
        assert!(dispatch_counts(&l, 70000, 1, 1).is_err());
    }
}
