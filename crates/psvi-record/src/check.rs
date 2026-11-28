//! CPU-side validation of what recording hands to the GPU (ARCHITECTURE §3.4, worker rules:
//! every indirect argument and bound range is checked before submission).
//!
//! - Calls: indirect buffer ranges, alignment, stride, record count against the device limit;
//!   index ranges of direct indexed draws; descriptor ranges; work-group counts.
//! - Records: indirect arguments whose buffer is CPU-readable (host-written before submission)
//!   are read and validated record by record ([`HostBuffers`]). GPU-written arguments cannot be
//!   read before execution; their calls are still checked and the producing shader must clamp
//!   (counted as `gpu_written_indirect`).

use psvi_plan::model::ResourceId;
use psvi_vk::indirect::{self, DispatchIndirect, DrawIndexedIndirect, DrawIndirect, IndirectLimits};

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
}

impl Reject {
    pub const COUNT: usize = 9;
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
    ];
}

#[inline]
pub fn range_ok(offset: u64, len: u64, size: u64) -> bool {
    offset.checked_add(len).is_some_and(|e| e <= size)
}

/// Checks an indirect draw call and, when readable, its records.
#[allow(clippy::too_many_arguments)]
pub fn indirect_draw(
    limits: &IndirectLimits,
    host: Option<&dyn HostBuffers>,
    res: ResourceId,
    size: u64,
    host_readable: bool,
    offset: u64,
    count: u32,
    stride: u32,
    indexed: bool,
    index_capacity: Option<u64>,
) -> Result<bool, Reject> {
    let rec = if indexed { indirect::DRAW_INDEXED_RECORD_SIZE } else { indirect::DRAW_RECORD_SIZE };
    let stride = if count <= 1 { stride.max(rec) } else { stride };
    indirect::check_indirect_call(size, offset, count, stride, rec, limits.max_draw_count).map_err(|_| Reject::BadIndirectCall)?;
    let Some(h) = host.filter(|_| host_readable) else { return Ok(false) };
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
            let d = DrawIndexedIndirect { index_count: w(0), instance_count: w(1), first_index: w(2), vertex_offset: w(3) as i32, first_instance: w(4) };
            indirect::validate_draw_indexed(&d, &l).is_ok()
        } else {
            let d = DrawIndirect { vertex_count: w(0), instance_count: w(1), first_vertex: w(2), first_instance: w(3) };
            indirect::validate_draw(&d, &l).is_ok()
        };
        if !ok {
            return Err(Reject::BadIndirectRecord);
        }
    }
    Ok(true)
}

/// Checks an indirect dispatch call and, when readable, its record.
pub fn indirect_dispatch(limits: &IndirectLimits, host: Option<&dyn HostBuffers>, res: ResourceId, size: u64, host_readable: bool, offset: u64) -> Result<bool, Reject> {
    if offset % 4 != 0 || !range_ok(offset, u64::from(indirect::DISPATCH_RECORD_SIZE), size) {
        return Err(Reject::BadIndirectCall);
    }
    let Some(h) = host.filter(|_| host_readable) else { return Ok(false) };
    let mut b = [0u8; 12];
    if !h.read(res, offset, &mut b) {
        return Err(Reject::BadIndirectRecord);
    }
    let w = |k: usize| u32::from_le_bytes([b[k * 4], b[k * 4 + 1], b[k * 4 + 2], b[k * 4 + 3]]);
    let d = DispatchIndirect { x: w(0), y: w(1), z: w(2) };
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
    fn indirect_records_are_validated() {
        let l = limits();
        let mut v = Vec::new();
        for w in [3u32, 1, 0, 0, u32::MAX, 1, 0, 0] {
            v.extend_from_slice(&w.to_le_bytes());
        }
        let m = Mem(v);
        assert_eq!(indirect_draw(&l, Some(&m), 0, 32, true, 0, 1, 16, false, None), Ok(true));
        assert_eq!(indirect_draw(&l, Some(&m), 0, 32, true, 16, 1, 16, false, None), Err(Reject::BadIndirectRecord));
        assert_eq!(indirect_draw(&l, Some(&m), 0, 32, true, 0, 3, 16, false, None), Err(Reject::BadIndirectCall));
        assert_eq!(indirect_draw(&l, Some(&m), 0, 32, false, 16, 1, 16, false, None), Ok(false));
        assert_eq!(indirect_draw(&l, None, 0, 32, true, 2, 1, 16, false, None), Err(Reject::BadIndirectCall));
        assert!(indirect_dispatch(&l, None, 0, 12, false, 0).is_ok());
        assert_eq!(indirect_dispatch(&l, None, 0, 12, false, 4), Err(Reject::BadIndirectCall));
        assert!(dispatch_counts(&l, 70000, 1, 1).is_err());
    }
}
