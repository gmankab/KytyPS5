//! The resolve contract's dynamic state (`psvi_ir::resolved::DynamicState`, floats as bit
//! patterns) in record's terms. Moved from the offline harness (psvi-firstpix `contract`).

use psvi_ir::resolved::{DynamicState, ResolvedSegment, StencilFaceState};

use crate::input::{DrawState, Rect, StencilFace, Viewport};

/// The dynamic state of a draw.
#[derive(Clone, Debug, Default)]
pub struct Dynamic {
    pub state: DrawState,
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

/// Converts the contract's dynamic state (tables of `seg`).
#[must_use]
pub fn dynamic(seg: &ResolvedSegment, d: &DynamicState) -> Dynamic {
    let fl = f32::from_bits;
    let vps = d.viewports.get(&seg.viewports);
    let mut viewports = Vec::with_capacity(vps.len());
    let mut scissors = Vec::with_capacity(vps.len());
    for v in vps {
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
    let state = DrawState {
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
        ..DrawState::default()
    };
    Dynamic {
        state,
        viewports,
        scissors,
        object_id: d.object_id,
        clip_planes: d.clip_planes.get(&seg.words).to_vec(),
    }
}
