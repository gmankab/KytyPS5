//! The plan's abstract stage/access/layout vocabulary mapped 1:1 to synchronization2 flags and
//! image layouts (psvi-plan model.rs says the mapping is meant to be direct).

use ash::vk;
use psvi_ir::plan::input::{Layout, Usage, access, aspect, stage};
use psvi_ir::plan::output::{ImageBarrier, MemBarrier};

/// The layout an image access of `usage` prefers (the planner's `preferred_layout`, psvi-plan
/// model.rs; kept equal by the test `preferred_layout_matches_the_planner`).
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

/// `stage::*` -> `VkPipelineStageFlags2`.
pub fn stages(s: u16) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as S;
    if s & stage::ALL == stage::ALL {
        return S::ALL_COMMANDS;
    }
    let mut o = S::NONE;
    if s & stage::DRAW_INDIRECT != 0 {
        o |= S::DRAW_INDIRECT;
    }
    if s & stage::VERTEX_INPUT != 0 {
        o |= S::VERTEX_INPUT;
    }
    if s & stage::PRE_RASTER != 0 {
        o |= S::PRE_RASTERIZATION_SHADERS;
    }
    if s & stage::FRAGMENT != 0 {
        o |= S::FRAGMENT_SHADER;
    }
    if s & stage::EARLY_TESTS != 0 {
        o |= S::EARLY_FRAGMENT_TESTS;
    }
    if s & stage::LATE_TESTS != 0 {
        o |= S::LATE_FRAGMENT_TESTS;
    }
    if s & stage::COLOR_OUTPUT != 0 {
        o |= S::COLOR_ATTACHMENT_OUTPUT;
    }
    if s & stage::COMPUTE != 0 {
        o |= S::COMPUTE_SHADER;
    }
    if s & stage::TRANSFER != 0 {
        o |= S::ALL_TRANSFER;
    }
    if s & stage::PRESENT != 0 {
        o |= S::BOTTOM_OF_PIPE;
    }
    o
}

/// `access::*` -> `VkAccessFlags2`. Uniform reads also name storage reads: the translated
/// shaders bind every buffer as a storage buffer (psvi-pipeline layout.rs `descriptor_class`).
pub fn accesses(a: u16) -> vk::AccessFlags2 {
    use vk::AccessFlags2 as A;
    if a & access::ALL == access::ALL {
        return A::MEMORY_READ | A::MEMORY_WRITE;
    }
    let table: [(u16, vk::AccessFlags2); 13] = [
        (access::INDIRECT_READ, A::INDIRECT_COMMAND_READ),
        (access::INDEX_READ, A::INDEX_READ),
        (access::VERTEX_READ, A::VERTEX_ATTRIBUTE_READ),
        (
            access::UNIFORM_READ,
            A::from_raw(A::UNIFORM_READ.as_raw() | A::SHADER_STORAGE_READ.as_raw()),
        ),
        (access::SAMPLED_READ, A::SHADER_SAMPLED_READ),
        (access::STORAGE_READ, A::SHADER_STORAGE_READ),
        (access::STORAGE_WRITE, A::SHADER_STORAGE_WRITE),
        (access::COLOR_READ, A::COLOR_ATTACHMENT_READ),
        (access::COLOR_WRITE, A::COLOR_ATTACHMENT_WRITE),
        (access::DS_READ, A::DEPTH_STENCIL_ATTACHMENT_READ),
        (access::DS_WRITE, A::DEPTH_STENCIL_ATTACHMENT_WRITE),
        (access::TRANSFER_READ, A::TRANSFER_READ),
        (access::TRANSFER_WRITE, A::TRANSFER_WRITE),
    ];
    let mut o = A::NONE;
    for (bit, f) in table {
        if a & bit != 0 {
            o |= f;
        }
    }
    o
}

/// Device facts that change the layout mapping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayoutCaps {
    /// `VK_EXT_attachment_feedback_loop_layout` enabled: `FeedbackLoop` maps to its layout;
    /// otherwise to `GENERAL` (legal for every use, the conservative choice).
    pub feedback_loop_layout: bool,
    /// `VK_KHR_swapchain` enabled: `Present` maps to `PRESENT_SRC_KHR`, else `GENERAL`.
    pub present: bool,
    /// `separateDepthStencilLayouts` enabled: the plan's per-plane barriers of a depth/stencil
    /// image transition only their plane (the planes may be in different layouts, e.g. after
    /// a copy of one plane). Without it both planes transition together.
    pub separate_depth_stencil: bool,
}

/// `Layout` -> `VkImageLayout`. Depth layouts are the combined depth/stencil ones, valid for
/// depth-only, stencil-only and combined formats without `separateDepthStencilLayouts`.
pub fn layout(l: Layout, caps: LayoutCaps) -> vk::ImageLayout {
    use vk::ImageLayout as L;
    match l {
        Layout::Undefined => L::UNDEFINED,
        Layout::General => L::GENERAL,
        Layout::ColorAttachment => L::COLOR_ATTACHMENT_OPTIMAL,
        Layout::DepthAttachment => L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        Layout::DepthReadOnly => L::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        Layout::ShaderReadOnly => L::SHADER_READ_ONLY_OPTIMAL,
        Layout::TransferSrc => L::TRANSFER_SRC_OPTIMAL,
        Layout::TransferDst => L::TRANSFER_DST_OPTIMAL,
        Layout::Present => {
            if caps.present {
                L::PRESENT_SRC_KHR
            } else {
                L::GENERAL
            }
        }
        Layout::FeedbackLoop => {
            if caps.feedback_loop_layout {
                L::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
            } else {
                L::GENERAL
            }
        }
    }
}

pub fn memory_barrier(m: &MemBarrier) -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(stages(m.src_stage))
        .src_access_mask(accesses(m.src_access))
        .dst_stage_mask(stages(m.dst_stage))
        .dst_access_mask(accesses(m.dst_access))
}

/// One plan image barrier on `image`. `image_aspects` are the format's aspects: a depth/stencil
/// image transitions both aspects together (combined layouts, see [`layout`]).
pub fn image_barrier(
    b: &ImageBarrier,
    image: vk::Image,
    image_aspects: u8,
    caps: LayoutCaps,
) -> vk::ImageMemoryBarrier2<'static> {
    let mut aspect = b.aspect as u32;
    if aspect & 1 == 0 {
        aspect = if caps.separate_depth_stencil && aspect & u32::from(image_aspects) & 6 != 0 {
            aspect & u32::from(image_aspects) & 6
        } else {
            u32::from(image_aspects) & 6
        };
    }
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(stages(b.src_stage))
        .src_access_mask(accesses(b.src_access))
        .dst_stage_mask(stages(b.dst_stage))
        .dst_access_mask(accesses(b.dst_access))
        .old_layout(layout(b.old, caps))
        .new_layout(layout(b.new, caps))
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::from_raw(aspect),
            base_mip_level: u32::from(b.mip_base),
            level_count: u32::from(b.mip_count),
            base_array_layer: u32::from(b.layer_base),
            layer_count: u32::from(b.layer_count),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_masks_map_to_all() {
        assert_eq!(stages(stage::ALL), vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(
            accesses(access::ALL),
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
        );
        assert_eq!(
            stages(stage::COMPUTE),
            vk::PipelineStageFlags2::COMPUTE_SHADER
        );
        assert!(accesses(access::UNIFORM_READ).contains(vk::AccessFlags2::SHADER_STORAGE_READ));
        assert_eq!(
            layout(Layout::FeedbackLoop, LayoutCaps::default()),
            vk::ImageLayout::GENERAL
        );
    }
}
