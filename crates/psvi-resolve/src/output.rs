//! The resolve stage's output contract: one [`ResolvedOp`] per draw/dispatch, plain serde data.
//!
//! Per op: the stages (program key, module id, specialization, the binding snapshot: V#/T#/S#
//! with guest ranges and access kinds, flattened SRT words, push-data window, user data, image
//! heap uses), the op's READ/WRITE access set over guest memory, and the guest ranges the op
//! needs resident (uploads). [`to_plan_input`] adapts a sequence of ops to `psvi-plan`'s input
//! model (feature `plan`).

use psvi_shader::Access;
use serde::{Deserialize, Serialize};

/// A guest byte range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GuestRange {
    pub address: u64,
    pub bytes: u64,
}

/// How an op uses a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Usage {
    /// Buffer through a V# (storage / formatted / uniform-like reads).
    Buffer,
    /// Sampled or storage image through a T#.
    Image,
    /// Vertex fetch buffer.
    Vertex,
    /// Index buffer.
    Index,
    /// Indirect draw/dispatch arguments.
    IndirectArgs,
    /// Colour render target.
    ColorTarget,
    /// Depth/stencil target.
    DepthTarget,
}

/// One access of an op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GuestAccess {
    pub range: GuestRange,
    pub read: bool,
    pub write: bool,
    pub usage: Usage,
    /// Slot of the stage that binds it (0 VS/mesh/CS, 3 PS; 0xff = fixed function).
    pub slot: u8,
    /// No GPU op wrote any byte of the range since the CPU last wrote it, and this access only
    /// reads it (host-written, GPU-read data: per-frame constants, flattened SRT sources,
    /// streamed textures).
    pub host_only: bool,
    /// For images: (mip base, mip count, array base, array count) from the descriptor.
    pub image: Option<[u16; 4]>,
}

/// A bound buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferBinding {
    pub vsharp: [u32; 4],
    pub range: GuestRange,
    pub access: Access,
}

/// A bound image (T#, with the descriptor's dword count: 4 = 128-bit resource).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageBinding {
    pub tsharp: [u32; 8],
    pub dword_count: u32,
    pub address: u64,
    pub access: Access,
}

/// One image-heap acquisition of a walk: the table, its slot count and the kinds (one
/// representative T# per kind) the module was specialized with. The slots it can select are
/// every non-null probe of the table's view: the GPU computes the index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeapUse {
    pub table: GuestRange,
    pub slot_count: u32,
    pub kinds: Vec<[u32; 8]>,
}

/// Device-address (page-table) use of a stage's module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PageTableUse {
    None,
    ReadOnly,
    ReadWrite,
    /// The module is not compiled yet (live translation): treat as read and write.
    Unknown,
}

/// One resolved stage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageBinding {
    pub slot: u8,
    pub stage: u32,
    pub code_addr: u64,
    pub program_key_hash: u64,
    /// `None`: no compiled module matches (the compile service must build one).
    pub module_id: Option<u64>,
    /// Serialized ResourceSpecialization (module selection).
    pub specialization: Vec<u8>,
    pub user_data: Vec<u32>,
    pub push_window: (u32, u32),
    pub buffers: Vec<BufferBinding>,
    pub images: Vec<ImageBinding>,
    pub samplers: Vec<[u32; 4]>,
    pub flat_srt: Vec<u32>,
    pub heap: Vec<HeapUse>,
    pub vertex_resources: Vec<[u32; 4]>,
    pub workgroup_counts: Option<[u32; 3]>,
    pub indirect_args: u64,
    pub page_table: PageTableUse,
    /// Call programs: the linked callee code's link id (0 = no calls).
    pub call_link: u64,
}

/// What kind of op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpClass {
    Draw { indirect: bool },
    Dispatch { indirect: bool },
}

/// Why an op is not fully resolved (safe-lane reason).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Unresolved {
    Derive(String),
    NoProgram { stage: u32, code_hash: u64 },
    WalkFailed { slot: u8, reason: String },
}

/// One resolved draw/dispatch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedOp {
    /// Index of the op in publish order (all queues).
    pub index: u32,
    pub queue: u32,
    pub packet: u64,
    pub class: OpClass,
    pub stages: Vec<StageBinding>,
    pub accesses: Vec<GuestAccess>,
    /// Guest ranges the op reads that must be resident on the GPU before it runs (host-written
    /// data; GPU-written ranges are already there).
    pub uploads: Vec<GuestRange>,
    pub unresolved: Vec<Unresolved>,
}

/// Image extent of a T# for access sets: (address, conservative bytes, [mip base, count, layer
/// base, count]). Bytes = sum of mip sizes over all layers at the descriptor's format size (an
/// upper bound of tiled layouts is the cache's business; this is for overlap tests).
pub fn image_extent(t: &[u32; 8], dword_count: u32) -> (u64, u64, [u16; 4]) {
    let d = psvi_desc::texture::TextureDescriptor::decode(t, dword_count);
    let bpe = d
        .format
        .info()
        .map_or(4, |i| u64::from(i.element_bytes.max(1)));
    let (w, h) = (u64::from(d.width.max(1)), u64::from(d.height.max(1)));
    let layers = u64::from(d.depth) + 1;
    let mut bytes = 0u64;
    for m in 0..=u32::from(d.last_level).min(15) {
        bytes += (w >> m).max(1) * (h >> m).max(1) * bpe;
    }
    let mips = [
        u16::from(d.base_level),
        u16::from(d.last_level.saturating_sub(d.base_level)) + 1,
        d.base_array,
        (d.depth.saturating_sub(d.base_array)) + 1,
    ];
    (d.base, bytes.saturating_mul(layers).min(1 << 34), mips)
}

#[cfg(feature = "plan")]
pub mod plan_adapter {
    //! `psvi-plan` input from resolved ops.
    //!
    //! Resource identity: guest memory is one buffer resource (id 0) addressed by guest byte
    //! offset (buffer ranges are exact); images are interned by (address, format, extent) of
    //! their T#; render targets by base address. Ids are never retired here: tying ids to cache
    //! entries (and emitting Retire on eviction) needs `psvi-cache` (requested from its owner).
    use super::*;
    use psvi_plan::model::{
        self as pm, Access as PAccess, AccessKind, ImageRange, OpKind, PlanInput, Range,
    };
    use std::collections::HashMap;

    /// Interns image identities across calls (keep one per stream).
    #[derive(Default)]
    pub struct Ids {
        images: HashMap<(u64, u32, u32), pm::ResourceId>,
        next: pm::ResourceId,
    }

    impl Ids {
        fn image(&mut self, address: u64, a: u32, b: u32) -> pm::ResourceId {
            let n = &mut self.next;
            *self.images.entry((address, a, b)).or_insert_with(|| {
                *n += 1;
                *n
            })
        }
    }

    fn kind(read: bool, write: bool) -> AccessKind {
        match (read, write) {
            (true, true) => AccessKind::ReadWrite,
            (false, true) => AccessKind::Write,
            _ => AccessKind::Read,
        }
    }

    fn shader_mask(slot: u8, compute: bool) -> u8 {
        if compute {
            pm::shader::COMPUTE
        } else if slot == 3 {
            pm::shader::FRAGMENT
        } else {
            pm::shader::PRE_RASTER
        }
    }

    /// Appends `ops` to `out`. Draw targets are passed by the caller per op (the record stage's
    /// target set; `None` = no attachments known, an empty set is used).
    pub fn to_plan_input(
        ops: &[ResolvedOp],
        targets: &[Option<pm::TargetSet>],
        ids: &mut Ids,
        out: &mut PlanInput,
    ) {
        for (k, op) in ops.iter().enumerate() {
            let compute = matches!(op.class, OpClass::Dispatch { .. });
            let mut acc: Vec<PAccess> = Vec::with_capacity(op.accesses.len() + 2);
            for a in &op.accesses {
                let usage = match a.usage {
                    Usage::Buffer => {
                        if a.write {
                            pm::Usage::Storage
                        } else {
                            pm::Usage::Uniform
                        }
                    }
                    Usage::Image => {
                        if a.write {
                            pm::Usage::Storage
                        } else {
                            pm::Usage::Sampled
                        }
                    }
                    Usage::Vertex => pm::Usage::Vertex,
                    Usage::Index => pm::Usage::Index,
                    Usage::IndirectArgs => pm::Usage::Indirect,
                    Usage::ColorTarget | Usage::DepthTarget => continue, // attachments: target set
                };
                let (res, range) = match (a.usage, a.image) {
                    (Usage::Image, Some(m)) => (
                        ids.image(
                            a.range.address,
                            (a.range.bytes >> 32) as u32,
                            a.range.bytes as u32,
                        ),
                        Range::Image(ImageRange {
                            aspects: pm::aspect::COLOR,
                            mip_base: m[0] as u8,
                            mip_count: m[1].clamp(1, 16) as u8,
                            layer_base: m[2],
                            layer_count: m[3].max(1),
                        }),
                    ),
                    _ => (
                        0,
                        Range::Buffer {
                            offset: a.range.address,
                            len: a.range.bytes,
                        },
                    ),
                };
                acc.push(PAccess {
                    res,
                    range,
                    kind: kind(a.read, a.write),
                    usage,
                    shader: if matches!(a.usage, Usage::Buffer | Usage::Image) {
                        shader_mask(a.slot, compute)
                    } else {
                        0
                    },
                    flags: if a.host_only {
                        pm::access_flags::CPU_ONLY
                    } else {
                        0
                    },
                });
            }
            for s in &op.stages {
                if !s.heap.is_empty() {
                    acc.push(PAccess {
                        res: 0,
                        range: Range::ImageHeap,
                        kind: AccessKind::Read,
                        usage: pm::Usage::Sampled,
                        shader: shader_mask(s.slot, compute),
                        flags: 0,
                    });
                }
                match s.page_table {
                    PageTableUse::None => {}
                    PageTableUse::ReadOnly => acc.push(PAccess {
                        res: 0,
                        range: Range::Memory,
                        kind: AccessKind::Read,
                        usage: pm::Usage::Storage,
                        shader: shader_mask(s.slot, compute),
                        flags: 0,
                    }),
                    PageTableUse::ReadWrite | PageTableUse::Unknown => acc.push(PAccess {
                        res: 0,
                        range: Range::Memory,
                        kind: AccessKind::ReadWrite,
                        usage: pm::Usage::Storage,
                        shader: shader_mask(s.slot, compute),
                        flags: 0,
                    }),
                }
            }
            let kind = match op.class {
                OpClass::Dispatch { indirect } => OpKind::Dispatch { indirect },
                OpClass::Draw { .. } => {
                    let t = targets.get(k).copied().flatten().unwrap_or_default();
                    out.targets.push(t);
                    OpKind::Draw {
                        target: out.targets.len() as u32 - 1,
                        depth: if t.depth.is_some() {
                            pm::DepthUse::ReadWrite
                        } else {
                            pm::DepthUse::None
                        },
                    }
                }
            };
            let safe = (!op.unresolved.is_empty()).then_some(pm::SafeReason::UnknownAccess);
            out.push(kind, 0, safe, &acc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_extent_is_bounded() {
        let (a, b, m) = image_extent(&[0x100, 0, 0, 0, 0, 0, 0, 0], 8);
        assert_eq!(a, 0x10000);
        assert!(b > 0 && b <= 1 << 34);
        assert!(m[1] >= 1 && m[3] >= 1);
    }
}
