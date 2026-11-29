//! Graphics pipeline key inputs from the resolve contract (`psvi_ir::resolved::DrawState` with
//! the tables of its segment) and the resolved module ids. The one place that maps the contract
//! to [`crate::key::GraphicsKeyInputs`]; the shared rendering path (psvi-backend) and the
//! offline harness both build keys through it.
#![forbid(unsafe_code)]

use psvi_ir::resolved::{DrawState, ResolvedSegment};

use crate::key::{
    ColorTargetInput, DepthTargetInput, GraphicsKeyInputs, GraphicsPipelineKey, KeyBuildError,
    VertexBufferInput, VertexResourceInput,
};

/// The key inputs of a resolved draw (`stage_ids[0]` vertex/mesh, `[3]` pixel).
#[must_use]
pub fn key_inputs(seg: &ResolvedSegment, st: &DrawState, stage_ids: [u64; 4]) -> GraphicsKeyInputs {
    GraphicsKeyInputs {
        stage_ids,
        mesh: st.mesh,
        tessellation: st.tessellation,
        input_control_points: st.input_control_points,
        colors: st
            .colors
            .get(&seg.color_states)
            .iter()
            .map(|c| ColorTargetInput {
                slot: c.slot,
                view_format: c.view_format,
                samples: c.samples,
                write_mask: c.write_mask,
                blend_enable: c.blend_enable,
                color_srcblend: c.color_srcblend,
                color_comb_fcn: c.color_comb_fcn,
                color_destblend: c.color_destblend,
                separate_alpha_blend: c.separate_alpha_blend,
                alpha_srcblend: c.alpha_srcblend,
                alpha_comb_fcn: c.alpha_comb_fcn,
                alpha_destblend: c.alpha_destblend,
            })
            .collect(),
        depth: st.depth.map(|d| DepthTargetInput {
            view_format: d.view_format,
            has_depth_aspect: d.has_depth_aspect,
            has_stencil_aspect: d.has_stencil_aspect,
            samples: d.samples,
        }),
        msaa_samples: st.msaa_samples,
        negative_one_to_one: st.negative_one_to_one,
        depth_clip_enable: st.depth_clip_enable,
        topology: st.topology,
        primitive_restart_enable: st.primitive_restart_enable,
        ps_active: st.ps_active,
        ps_sample_shading: st.ps_sample_shading,
        alpha_to_mask: st.alpha_to_mask,
        provoking_vtx_last: st.provoking_vtx_last,
        polygon_mode: st.polygon_mode,
        vertex_buffers: st
            .vertex_buffers
            .get(&seg.vertex_buffers)
            .iter()
            .map(|b| VertexBufferInput {
                address: b.address,
                stride: b.stride,
                instance: b.instance,
            })
            .collect(),
        vertex_resources: st
            .vertex_resources
            .get(&seg.vertex_state)
            .iter()
            .map(|r| VertexResourceInput {
                address: r.address,
                buffer_index: r.buffer_index,
                format: r.format,
            })
            .collect(),
    }
}

/// The key of a resolved draw.
pub fn key(
    seg: &ResolvedSegment,
    st: &DrawState,
    stage_ids: [u64; 4],
) -> Result<GraphicsPipelineKey, KeyBuildError> {
    key_inputs(seg, st, stage_ids).build()
}
