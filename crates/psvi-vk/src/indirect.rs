//! CPU-side guards for indirect arguments and buffer ranges (ARCHITECTURE §3.4): every indirect
//! record the CPU can see is validated before submission; GPU-written records are clamped in the
//! producing shader. Pure code.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::caps::Capabilities;
use crate::error::VkError;

/// `VkDrawIndirectCommand` size.
pub const DRAW_RECORD_SIZE: u32 = 16;
/// `VkDrawIndexedIndirectCommand` size.
pub const DRAW_INDEXED_RECORD_SIZE: u32 = 20;
/// `VkDispatchIndirectCommand` size.
pub const DISPATCH_RECORD_SIZE: u32 = 12;

/// `VkDrawIndirectCommand`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DrawIndirect {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

/// `VkDrawIndexedIndirectCommand`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DrawIndexedIndirect {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

/// `VkDispatchIndirectCommand`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DispatchIndirect {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// Limits records are validated against. `None` capacities are not checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndirectLimits {
    /// Upper bound on vertices (or indices) per draw.
    pub max_vertices_per_draw: u32,
    /// Upper bound on instances per draw.
    pub max_instances: u32,
    /// Vertices addressable by the bound vertex data (non-indexed draws).
    pub vertex_capacity: Option<u64>,
    /// Indices in the bound index buffer (indexed draws).
    pub index_capacity: Option<u64>,
    /// Instances addressable by bound per-instance data.
    pub instance_capacity: Option<u64>,
    /// Device work-group count limits.
    pub max_workgroups: [u32; 3],
    /// Device limit on records per indirect call.
    pub max_draw_count: u32,
}

impl IndirectLimits {
    /// Device limits, with generous per-draw caps and no capacity checks.
    #[must_use]
    pub fn from_caps(c: &Capabilities) -> Self {
        Self {
            max_vertices_per_draw: 1 << 26,
            max_instances: 1 << 24,
            vertex_capacity: None,
            index_capacity: None,
            instance_capacity: None,
            max_workgroups: c.limits.max_compute_work_group_count,
            max_draw_count: c.limits.max_draw_indirect_count,
        }
    }
}

/// Why a record or call was rejected.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum IndirectViolation {
    #[error("vertex/index count {count} exceeds {max}")]
    CountTooLarge { count: u32, max: u32 },
    #[error("instance count {count} exceeds {max}")]
    InstancesTooLarge { count: u32, max: u32 },
    #[error("{what} range {first}+{count} exceeds capacity {capacity}")]
    RangeOutOfBounds {
        what: String,
        first: u64,
        count: u64,
        capacity: u64,
    },
    #[error("work-group count {value} on axis {axis} exceeds {max}")]
    WorkgroupCount { axis: u8, value: u32, max: u32 },
    #[error("draw count {count} exceeds {max}")]
    DrawCountTooLarge { count: u32, max: u32 },
    #[error("stride {stride} invalid (must be a multiple of 4 and >= {min})")]
    BadStride { stride: u32, min: u32 },
    #[error("offset {offset} is not 4-byte aligned")]
    Misaligned { offset: u64 },
    #[error("{what}: range {offset:#x}+{len:#x} exceeds buffer size {size:#x}")]
    BufferRange {
        what: String,
        offset: u64,
        len: u64,
        size: u64,
    },
    #[error("record {index}: {inner}")]
    Record {
        index: u32,
        inner: Box<IndirectViolation>,
    },
}

fn range_ok(what: &str, first: u64, count: u64, cap: Option<u64>) -> Result<(), IndirectViolation> {
    if let Some(capacity) = cap {
        if first.checked_add(count).is_none_or(|e| e > capacity) {
            return Err(IndirectViolation::RangeOutOfBounds {
                what: what.into(),
                first,
                count,
                capacity,
            });
        }
    }
    Ok(())
}

/// Validates one non-indexed draw record.
pub fn validate_draw(d: &DrawIndirect, l: &IndirectLimits) -> Result<(), IndirectViolation> {
    if d.vertex_count > l.max_vertices_per_draw {
        return Err(IndirectViolation::CountTooLarge {
            count: d.vertex_count,
            max: l.max_vertices_per_draw,
        });
    }
    if d.instance_count > l.max_instances {
        return Err(IndirectViolation::InstancesTooLarge {
            count: d.instance_count,
            max: l.max_instances,
        });
    }
    if d.vertex_count > 0 && d.instance_count > 0 {
        range_ok(
            "vertex",
            u64::from(d.first_vertex),
            u64::from(d.vertex_count),
            l.vertex_capacity,
        )?;
        range_ok(
            "instance",
            u64::from(d.first_instance),
            u64::from(d.instance_count),
            l.instance_capacity,
        )?;
    }
    Ok(())
}

/// Validates one indexed draw record.
pub fn validate_draw_indexed(
    d: &DrawIndexedIndirect,
    l: &IndirectLimits,
) -> Result<(), IndirectViolation> {
    if d.index_count > l.max_vertices_per_draw {
        return Err(IndirectViolation::CountTooLarge {
            count: d.index_count,
            max: l.max_vertices_per_draw,
        });
    }
    if d.instance_count > l.max_instances {
        return Err(IndirectViolation::InstancesTooLarge {
            count: d.instance_count,
            max: l.max_instances,
        });
    }
    if d.index_count > 0 && d.instance_count > 0 {
        range_ok(
            "index",
            u64::from(d.first_index),
            u64::from(d.index_count),
            l.index_capacity,
        )?;
        range_ok(
            "instance",
            u64::from(d.first_instance),
            u64::from(d.instance_count),
            l.instance_capacity,
        )?;
    }
    Ok(())
}

/// Validates a dispatch against the work-group count limits.
pub fn validate_dispatch(
    d: &DispatchIndirect,
    l: &IndirectLimits,
) -> Result<(), IndirectViolation> {
    for (axis, (v, m)) in [d.x, d.y, d.z]
        .into_iter()
        .zip(l.max_workgroups)
        .enumerate()
    {
        if v > m {
            return Err(IndirectViolation::WorkgroupCount {
                axis: axis as u8,
                value: v,
                max: m,
            });
        }
    }
    Ok(())
}

/// Checks `offset + len <= size` without overflow.
pub fn check_buffer_range(
    what: &'static str,
    offset: u64,
    len: u64,
    size: u64,
) -> Result<(), VkError> {
    if offset.checked_add(len).is_none_or(|e| e > size) {
        return Err(VkError::OutOfBounds {
            what,
            offset,
            len,
            size,
        });
    }
    Ok(())
}

/// Validates the parameters of an indirect call: alignment, stride, count limit, and that every
/// record lies inside the buffer.
pub fn check_indirect_call(
    buffer_size: u64,
    offset: u64,
    count: u32,
    stride: u32,
    record_size: u32,
    max_count: u32,
) -> Result<(), IndirectViolation> {
    if offset % 4 != 0 {
        return Err(IndirectViolation::Misaligned { offset });
    }
    if count > max_count {
        return Err(IndirectViolation::DrawCountTooLarge {
            count,
            max: max_count,
        });
    }
    if count > 1 && (stride % 4 != 0 || stride < record_size) {
        return Err(IndirectViolation::BadStride {
            stride,
            min: record_size,
        });
    }
    if count == 0 {
        return Ok(());
    }
    let len = u64::from(count - 1) * u64::from(stride) + u64::from(record_size);
    if offset.checked_add(len).is_none_or(|e| e > buffer_size) {
        return Err(IndirectViolation::BufferRange {
            what: "indirect".into(),
            offset,
            len,
            size: buffer_size,
        });
    }
    Ok(())
}

fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// Parses `count` draw records from bytes (little endian) at `offset` with `stride`.
pub fn parse_draw_records(
    bytes: &[u8],
    offset: u64,
    count: u32,
    stride: u32,
) -> Result<Vec<DrawIndirect>, IndirectViolation> {
    check_indirect_call(
        bytes.len() as u64,
        offset,
        count,
        stride,
        DRAW_RECORD_SIZE,
        u32::MAX,
    )?;
    Ok((0..count)
        .map(|i| {
            let o = (offset + u64::from(i) * u64::from(stride)) as usize;
            DrawIndirect {
                vertex_count: word(bytes, o),
                instance_count: word(bytes, o + 4),
                first_vertex: word(bytes, o + 8),
                first_instance: word(bytes, o + 12),
            }
        })
        .collect())
}

/// Encodes draw records tightly (stride 16).
#[must_use]
pub fn encode_draw_records(records: &[DrawIndirect]) -> Vec<u8> {
    let mut v = Vec::with_capacity(records.len() * 16);
    for r in records {
        for w in [
            r.vertex_count,
            r.instance_count,
            r.first_vertex,
            r.first_instance,
        ] {
            v.extend_from_slice(&w.to_le_bytes());
        }
    }
    v
}

/// Validates every draw record of a CPU-visible indirect buffer; reports the first bad record.
pub fn validate_draw_buffer(
    bytes: &[u8],
    offset: u64,
    count: u32,
    stride: u32,
    l: &IndirectLimits,
) -> Result<Vec<DrawIndirect>, IndirectViolation> {
    if count > l.max_draw_count {
        return Err(IndirectViolation::DrawCountTooLarge {
            count,
            max: l.max_draw_count,
        });
    }
    let recs = parse_draw_records(bytes, offset, count, stride)?;
    for (i, r) in recs.iter().enumerate() {
        validate_draw(r, l).map_err(|e| IndirectViolation::Record {
            index: i as u32,
            inner: Box::new(e),
        })?;
    }
    Ok(recs)
}

/// Returns the record unchanged if valid, otherwise a no-op record (zero instances). For the
/// "skip bad draws" policy.
#[must_use]
pub fn sanitize_draw(d: DrawIndirect, l: &IndirectLimits) -> DrawIndirect {
    if validate_draw(&d, l).is_ok() {
        d
    } else {
        DrawIndirect {
            instance_count: 0,
            ..d
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lim() -> IndirectLimits {
        IndirectLimits {
            max_vertices_per_draw: 1000,
            max_instances: 10,
            vertex_capacity: Some(300),
            index_capacity: Some(600),
            instance_capacity: None,
            max_workgroups: [65535, 65535, 65535],
            max_draw_count: 100,
        }
    }

    #[test]
    fn draw_checks() {
        let l = lim();
        assert!(
            validate_draw(
                &DrawIndirect {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 297,
                    first_instance: 0
                },
                &l
            )
            .is_ok()
        );
        assert!(matches!(
            validate_draw(
                &DrawIndirect {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 298,
                    first_instance: 0
                },
                &l
            ),
            Err(IndirectViolation::RangeOutOfBounds { .. })
        ));
        assert!(matches!(
            validate_draw(
                &DrawIndirect {
                    vertex_count: 1001,
                    instance_count: 1,
                    ..Default::default()
                },
                &l
            ),
            Err(IndirectViolation::CountTooLarge { .. })
        ));
        // Overflowing first + count is caught.
        assert!(
            validate_draw(
                &DrawIndirect {
                    vertex_count: 5,
                    instance_count: 1,
                    first_vertex: u32::MAX,
                    first_instance: 0
                },
                &l
            )
            .is_err()
        );
        // Zero instances: nothing is fetched, so the range is not checked.
        assert!(
            validate_draw(
                &DrawIndirect {
                    vertex_count: 5,
                    instance_count: 0,
                    first_vertex: u32::MAX,
                    first_instance: 0
                },
                &l
            )
            .is_ok()
        );
        assert_eq!(
            sanitize_draw(
                DrawIndirect {
                    vertex_count: 5000,
                    instance_count: 1,
                    ..Default::default()
                },
                &l
            )
            .instance_count,
            0
        );
    }

    #[test]
    fn indexed_and_dispatch() {
        let l = lim();
        assert!(
            validate_draw_indexed(
                &DrawIndexedIndirect {
                    index_count: 600,
                    instance_count: 1,
                    ..Default::default()
                },
                &l
            )
            .is_ok()
        );
        assert!(
            validate_draw_indexed(
                &DrawIndexedIndirect {
                    index_count: 6,
                    instance_count: 1,
                    first_index: 595,
                    ..Default::default()
                },
                &l
            )
            .is_err()
        );
        assert!(
            validate_dispatch(
                &DispatchIndirect {
                    x: 65535,
                    y: 1,
                    z: 1
                },
                &l
            )
            .is_ok()
        );
        assert_eq!(
            validate_dispatch(
                &DispatchIndirect {
                    x: 1,
                    y: 70000,
                    z: 1
                },
                &l
            ),
            Err(IndirectViolation::WorkgroupCount {
                axis: 1,
                value: 70000,
                max: 65535
            })
        );
    }

    #[test]
    fn call_checks() {
        assert!(check_indirect_call(64, 0, 4, 16, 16, 100).is_ok());
        assert!(check_indirect_call(64, 16, 4, 16, 16, 100).is_err());
        assert!(check_indirect_call(64, 2, 1, 16, 16, 100).is_err());
        assert!(check_indirect_call(64, 0, 2, 8, 16, 100).is_err());
        assert!(check_indirect_call(64, 0, 101, 16, 16, 100).is_err());
        assert!(check_indirect_call(64, u64::MAX - 3, 1, 16, 16, 100).is_err());
        assert!(check_indirect_call(0, 0, 0, 0, 16, 100).is_ok());
    }

    #[test]
    fn buffer_roundtrip_and_record_error_index() {
        let l = lim();
        let recs = vec![
            DrawIndirect {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            DrawIndirect {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 3000,
                first_instance: 0,
            },
        ];
        let b = encode_draw_records(&recs);
        assert_eq!(parse_draw_records(&b, 0, 2, 16).unwrap(), recs);
        match validate_draw_buffer(&b, 0, 2, 16, &l) {
            Err(IndirectViolation::Record { index: 1, .. }) => {}
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn fuzz_never_panics() {
        // Deterministic pseudo-random inputs: parsing and validation must never panic.
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let l = lim();
        for _ in 0..20_000 {
            let len = (next() % 200) as usize;
            let bytes: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            let off = next() % 256;
            let count = (next() % 20) as u32;
            let stride = (next() % 40) as u32;
            let _ = validate_draw_buffer(&bytes, off, count, stride, &l);
            let _ = check_indirect_call(next(), next(), next() as u32, next() as u32, 16, u32::MAX);
        }
    }
}
