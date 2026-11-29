//! Resolve's contract output (`psvi_ir::resolved`) for a draw: the graphics pipeline key from
//! `DrawState` (`psvi_resolve::draw_state::key_inputs`) and the dynamic state from
//! `DynamicState`, in psvi-record's terms. The one adapter from the contract to this harness;
//! no register decoding happens here.

use psvi_ir::resolved::{DrawState, DynamicState, ResolvedSegment, ShaderWork, StencilFaceState};
use psvi_pipeline::key::GraphicsPipelineKey;
use psvi_record::input::{DrawState as RecState, Rect, StencilFace, Viewport};

/// The (only) shader-work op of a one-op contract segment.
pub fn work(seg: &ResolvedSegment) -> Option<&ShaderWork> {
    seg.ops.iter().find_map(|o| o.kind.shader_work())
}

/// The draw state of a one-op contract segment.
pub fn draw_state(seg: &ResolvedSegment) -> Option<&DrawState> {
    work(seg).and_then(|w| w.state.as_ref())
}

/// The pipeline key of the draw, built from its draw state and the resolved module ids
/// (`stage_ids[0]` vertex/mesh, `[3]` pixel).
pub fn key(
    seg: &ResolvedSegment,
    st: &DrawState,
    stage_ids: [u64; 4],
) -> Result<GraphicsPipelineKey, String> {
    psvi_resolve::draw_state::key_inputs(seg, st, stage_ids)
        .build()
        .map_err(|e| format!("{e:?}"))
}

/// The dynamic state of a draw in psvi-record's terms.
pub struct Dynamic {
    pub state: RecState,
    pub viewports: Vec<Viewport>,
    pub scissors: Vec<Rect>,
    /// Push dword 31 (object id) when the program reads it.
    pub object_id: Option<u32>,
    /// User clip planes pushed from dword 5 (raw float words).
    pub clip_planes: Vec<u32>,
}

fn face(f: &StencilFaceState) -> StencilFace {
    StencilFace {
        fail_op: f.fail_op,
        pass_op: f.pass_op,
        depth_fail_op: f.depth_fail_op,
        compare_op: f.compare_op,
        compare_mask: u32::from(f.compare_mask),
        write_mask: u32::from(f.write_mask),
        reference: u32::from(f.reference),
    }
}

/// Converts the contract's dynamic state (floats as bit patterns) to record's.
pub fn dynamic(seg: &ResolvedSegment, d: &DynamicState) -> Dynamic {
    let fl = f32::from_bits;
    let mut viewports = Vec::new();
    let mut scissors = Vec::new();
    for v in d.viewports.get(&seg.viewports) {
        viewports.push(Viewport {
            x: fl(v.viewport[0]),
            y: fl(v.viewport[1]),
            width: fl(v.viewport[2]),
            height: fl(v.viewport[3]),
            min_depth: fl(v.viewport[4]),
            max_depth: fl(v.viewport[5]),
        });
        scissors.push(Rect {
            x: v.scissor_offset[0],
            y: v.scissor_offset[1],
            width: v.scissor_extent[0],
            height: v.scissor_extent[1],
        });
    }
    let state = RecState {
        cull_mode: d.cull_mode,
        front_face: d.front_face,
        depth_test: d.depth_test,
        depth_write: d.depth_write,
        depth_compare: d.depth_compare,
        depth_bias_enable: d.depth_bias_enable,
        depth_bias: d.depth_bias.map(fl),
        depth_bounds_enable: d.depth_bounds_test,
        depth_bounds: if d.depth_bounds_test {
            d.depth_bounds.map(fl)
        } else {
            [0.0, 1.0]
        },
        stencil_enable: d.stencil_test,
        stencil_front: face(&d.stencil_front),
        stencil_back: face(&d.stencil_back),
        blend_constants: d.blend_constants.map(fl),
        line_width: fl(d.line_width),
        ..RecState::default()
    };
    Dynamic {
        state,
        viewports,
        scissors,
        object_id: d.object_id,
        clip_planes: d.clip_planes.get(&seg.words).to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_ir::Span32;
    use psvi_ir::resolved::ViewportState;

    #[test]
    fn dynamic_state_converts_bits_and_viewports() {
        let mut seg = ResolvedSegment::default();
        for i in 0..2 {
            seg.viewports.push(ViewportState {
                viewport: [0.0f32, 0.0, 100.0 + i as f32, 50.0, 0.0, 1.0].map(f32::to_bits),
                scissor_offset: [1, 2],
                scissor_extent: [3, 4],
            });
        }
        seg.words.extend([1.5f32.to_bits(), 7, 8, 9]);
        let d = DynamicState {
            viewports: Span32::new(0, 2),
            depth_test: true,
            depth_compare: 3,
            blend_constants: [0.25f32.to_bits(); 4],
            line_width: 1.0f32.to_bits(),
            object_id: Some(5),
            clip_planes: Span32::new(0, 4),
            ..Default::default()
        };
        let r = dynamic(&seg, &d);
        assert_eq!(r.viewports.len(), 2);
        assert_eq!(r.viewports[1].width, 101.0);
        assert_eq!(
            r.scissors[0],
            Rect {
                x: 1,
                y: 2,
                width: 3,
                height: 4
            }
        );
        assert!(r.state.depth_test);
        assert_eq!(r.state.depth_compare, 3);
        assert_eq!(r.state.depth_bounds, [0.0, 1.0]);
        assert_eq!(r.state.blend_constants, [0.25; 4]);
        assert_eq!(r.object_id, Some(5));
        assert_eq!(r.clip_planes.len(), 4);
    }
}
