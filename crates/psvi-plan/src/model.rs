//! Input model of the PLAN stage and the access semantics shared by the planner, the reference
//! planner and the checker.
//!
//! The input is a self-contained description of resolved operations in publish order. Each op
//! carries its access set: (resource, sub-range, read/write, usage class). The stage, access and
//! layout vocabulary is abstract but Vulkan-shaped, so the record stage can map it 1:1 to
//! `VkPipelineStageFlags2`, `VkAccessFlags2` and `VkImageLayout`.

// The data types are the contract in `psvi-ir` (REVIEW-1 B1); this module re-exports them and
// keeps the shared access semantics.
pub use psvi_ir::plan::input::*;

/// Stage and access bits of one access, given the op that performs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sem {
    pub stage: u16,
    pub access: u16,
    pub read: bool,
    pub write: bool,
}

fn shader_stages(op: &OpKind, mask: u8) -> Option<u16> {
    match op {
        OpKind::Draw { .. } => {
            let m = if mask & (shader::PRE_RASTER | shader::FRAGMENT) == 0 {
                shader::PRE_RASTER | shader::FRAGMENT
            } else {
                mask
            };
            let mut s = 0;
            if m & shader::PRE_RASTER != 0 {
                s |= stage::PRE_RASTER;
            }
            if m & shader::FRAGMENT != 0 {
                s |= stage::FRAGMENT;
            }
            Some(s)
        }
        OpKind::Dispatch { .. } => Some(stage::COMPUTE),
        _ => None,
    }
}

/// The stage/access semantics of an access, or `None` when the access is malformed for its
/// op (such ops go to the safe lane with `InvalidAccess`). This is the specification shared by
/// planner, reference and checker.
#[inline]
pub fn access_sem(op: &OpKind, a: &Access) -> Option<Sem> {
    let (r, w) = (a.kind.reads(), a.kind.writes());
    let read_only = |stage: u16, acc: u16| {
        if w {
            None
        } else {
            Some(Sem {
                stage,
                access: acc,
                read: true,
                write: false,
            })
        }
    };
    // Range validity per usage.
    let range_ok = match a.range {
        Range::Buffer { len, .. } => len > 0 && !matches!(a.usage, Usage::Sampled | Usage::Present),
        Range::Image(ir) => {
            ir.is_valid()
                && !matches!(
                    a.usage,
                    Usage::Vertex | Usage::Index | Usage::Indirect | Usage::Uniform
                )
        }
        Range::Memory => matches!(
            a.usage,
            Usage::Storage | Usage::Uniform | Usage::Indirect | Usage::Vertex | Usage::Index
        ),
        Range::ImageHeap => a.usage == Usage::Sampled,
    };
    if !range_ok {
        return None;
    }
    let is_draw = matches!(op, OpKind::Draw { .. });
    let is_shader_op = matches!(op, OpKind::Draw { .. } | OpKind::Dispatch { .. });
    match a.usage {
        Usage::Vertex if is_draw => read_only(stage::VERTEX_INPUT, access::VERTEX_READ),
        Usage::Index if is_draw => read_only(stage::VERTEX_INPUT, access::INDEX_READ),
        Usage::Indirect if is_shader_op => read_only(stage::DRAW_INDIRECT, access::INDIRECT_READ),
        Usage::Uniform if is_shader_op => {
            read_only(shader_stages(op, a.shader)?, access::UNIFORM_READ)
        }
        Usage::Sampled if is_shader_op => {
            read_only(shader_stages(op, a.shader)?, access::SAMPLED_READ)
        }
        Usage::Storage if is_shader_op => {
            let mut acc = 0;
            if r {
                acc |= access::STORAGE_READ;
            }
            if w {
                acc |= access::STORAGE_WRITE;
            }
            Some(Sem {
                stage: shader_stages(op, a.shader)?,
                access: acc,
                read: r,
                write: w,
            })
        }
        Usage::TransferSrc if matches!(op, OpKind::Copy | OpKind::Present) => {
            read_only(stage::TRANSFER, access::TRANSFER_READ)
        }
        Usage::TransferDst if matches!(op, OpKind::Copy | OpKind::Clear { .. }) => {
            if a.kind != AccessKind::Write {
                None
            } else {
                Some(Sem {
                    stage: stage::TRANSFER,
                    access: access::TRANSFER_WRITE,
                    read: false,
                    write: true,
                })
            }
        }
        Usage::Present if matches!(op, OpKind::Present) => {
            read_only(stage::PRESENT, access::PRESENT_READ)
        }
        _ => None,
    }
}

/// The layout the planner chooses for an image access of this usage.
pub fn preferred_layout(usage: Usage, aspects: u8) -> Layout {
    match usage {
        Usage::Sampled => {
            if aspects & aspect::COLOR != 0 {
                Layout::ShaderReadOnly
            } else {
                Layout::DepthReadOnly
            }
        }
        Usage::Storage => Layout::General,
        Usage::TransferSrc => Layout::TransferSrc,
        Usage::TransferDst => Layout::TransferDst,
        Usage::Present => Layout::Present,
        _ => Layout::General,
    }
}

/// Whether an image access of `usage` is legal in `layout`. `feedback`: the op is allowed an
/// attachment feedback loop.
pub fn layout_ok(usage: Usage, aspects: u8, layout: Layout, feedback: bool) -> bool {
    match (usage, layout) {
        (Usage::Present, l) => l == Layout::Present,
        (_, Layout::General) => true,
        (Usage::Sampled | Usage::Storage, Layout::FeedbackLoop) => feedback,
        (Usage::Sampled, Layout::ShaderReadOnly) => aspects & aspect::COLOR != 0,
        (Usage::Sampled, Layout::DepthReadOnly) => aspects & aspect::COLOR == 0,
        (Usage::TransferSrc, Layout::TransferSrc) => true,
        (Usage::TransferDst, Layout::TransferDst) => true,
        _ => false,
    }
}

/// Attachment role inside a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachRole {
    Color,
    DepthRw,
    DepthRo,
    Resolve,
}

/// Stage/access of draw-time attachment use.
pub fn attach_sem(role: AttachRole) -> Sem {
    match role {
        AttachRole::Color => Sem {
            stage: stage::COLOR_OUTPUT,
            access: access::COLOR_READ | access::COLOR_WRITE,
            read: true,
            write: true,
        },
        AttachRole::DepthRw => Sem {
            stage: stage::EARLY_TESTS | stage::LATE_TESTS,
            access: access::DS_READ | access::DS_WRITE,
            read: true,
            write: true,
        },
        AttachRole::DepthRo => Sem {
            stage: stage::EARLY_TESTS | stage::LATE_TESTS,
            access: access::DS_READ,
            read: true,
            write: false,
        },
        AttachRole::Resolve => Sem {
            stage: stage::COLOR_OUTPUT,
            access: access::COLOR_WRITE,
            read: false,
            write: true,
        },
    }
}

/// Whether an attachment layout is legal for the role.
pub fn attach_layout_ok(role: AttachRole, layout: Layout) -> bool {
    match role {
        AttachRole::Color => matches!(
            layout,
            Layout::ColorAttachment | Layout::General | Layout::FeedbackLoop
        ),
        AttachRole::Resolve => matches!(
            layout,
            Layout::ColorAttachment
                | Layout::DepthAttachment
                | Layout::General
                | Layout::FeedbackLoop
        ),
        AttachRole::DepthRw => matches!(
            layout,
            Layout::DepthAttachment | Layout::General | Layout::FeedbackLoop
        ),
        AttachRole::DepthRo => matches!(
            layout,
            Layout::DepthAttachment
                | Layout::DepthReadOnly
                | Layout::General
                | Layout::FeedbackLoop
        ),
    }
}

/// Whether a layout allows sampled reads (for the image-heap wildcard).
pub fn sampleable(layout: Layout, aspect_bit: u8) -> bool {
    layout_ok(Usage::Sampled, aspect_bit, layout, false)
}

/// Tracking plane of an image subresource: one per (aspect, mip); layers are the interval
/// inside a plane. Buffers use plane 0 with byte offsets.
pub fn plane(aspect_index: u8, mip: u8) -> u8 {
    aspect_index * MAX_MIPS + mip
}

/// Aspect bit to index (COLOR 0, DEPTH 1, STENCIL 2).
pub fn aspect_index(bit: u8) -> u8 {
    match bit {
        aspect::COLOR => 0,
        aspect::DEPTH => 1,
        _ => 2,
    }
}

/// Iterate the single aspect bits of a mask.
pub fn aspect_bits(mask: u8) -> impl Iterator<Item = u8> {
    [aspect::COLOR, aspect::DEPTH, aspect::STENCIL]
        .into_iter()
        .filter(move |b| mask & b != 0)
}

/// Iterate the stage bits of a mask as indices.
pub fn stage_indices(mask: u16) -> BitIter {
    BitIter(mask & stage::ALL)
}

/// Iterator over the set bit positions of a mask.
#[derive(Clone, Copy, Debug)]
pub struct BitIter(u16);

impl Iterator for BitIter {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let i = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(i)
    }
}
