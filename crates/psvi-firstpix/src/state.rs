//! Dynamic state of a draw from the scan's register snapshot, following the reference's
//! `UpdateGraphicsDynamicState` (renderDraw.cpp:320-435). Register offsets are context-register
//! indices of the public AMD gfx10 headers.
//!
//! ORACLE-ASSISTED: the scissor (the reference intersects screen, window, generic and viewport
//! scissors, `calc_final_scissor`) is taken from the oracle record. Stencil and depth bias are not
//! decoded yet: a draw that enables them is reported.

use psvi_record::input::{DrawState, Rect, Viewport};
use psvi_resolve::regs::RegFile;

const DB_DEPTH_BOUNDS_MIN: u32 = 0x008;
const DB_DEPTH_BOUNDS_MAX: u32 = 0x009;
const CB_BLEND_RED: u32 = 0x105;
const PA_CL_VPORT_XSCALE: u32 = 0x10F;
const DB_DEPTH_CONTROL: u32 = 0x200;
const PA_CL_CLIP_CNTL: u32 = 0x204;
const PA_SU_SC_MODE_CNTL: u32 = 0x205;

/// The decoded state plus what the decode could not do.
pub struct Decoded {
    pub state: DrawState,
    pub viewport: Viewport,
    pub scissor: Rect,
    pub notes: Vec<String>,
}

fn f(r: &RegFile, off: u32) -> f32 {
    f32::from_bits(r.cx(off))
}

/// Decodes the draw state. `has_depth`: the pass has a depth attachment; `rect_list`: no culling.
pub fn decode(r: &RegFile, oracle: &psvi_oracle::OpRecord, has_depth: bool, rect_list: bool) -> Decoded {
    let mut notes = Vec::new();
    let clip = r.cx(PA_CL_CLIP_CNTL);
    let dx_clip = clip & (1 << 19) != 0;
    let clip_disable = clip & (1 << 16) != 0;
    let (xs, xo, ys, yo, zs, zo) = (
        f(r, PA_CL_VPORT_XSCALE),
        f(r, PA_CL_VPORT_XSCALE + 1),
        f(r, PA_CL_VPORT_XSCALE + 2),
        f(r, PA_CL_VPORT_XSCALE + 3),
        f(r, PA_CL_VPORT_XSCALE + 4),
        f(r, PA_CL_VPORT_XSCALE + 5),
    );
    let mut viewport = if clip_disable {
        notes.push("clip_disable viewport (16384^2)".into());
        Viewport { x: 0.0, y: 0.0, width: 16384.0, height: 16384.0, min_depth: 0.0, max_depth: 1.0 }
    } else {
        Viewport { x: xo - xs, y: yo - ys, width: xs * 2.0, height: ys * 2.0, min_depth: 0.0, max_depth: 0.0 }
    };
    viewport.min_depth = zo - if dx_clip { 0.0 } else { zs };
    viewport.max_depth = zs + zo;
    let ov = oracle.viewport;
    if !clip_disable && (ov[0] != viewport.x || ov[1] != viewport.y || ov[2] != viewport.width || ov[3] != viewport.height) {
        notes.push(format!("viewport decode {viewport:?} differs from oracle {ov:?}"));
    }
    let (sx, sy, sw, sh) = oracle.scissor;
    let scissor = Rect { x: sx, y: sy, width: sw, height: sh };

    let dc = r.cx(DB_DEPTH_CONTROL);
    let mode = r.cx(PA_SU_SC_MODE_CNTL);
    let mut st = DrawState::default();
    if has_depth {
        st.depth_test = dc & 2 != 0;
        st.depth_write = dc & 4 != 0;
        st.depth_compare = ((dc >> 4) & 7) as u8;
        st.depth_bounds_enable = dc & 8 != 0;
        st.depth_bounds = [f(r, DB_DEPTH_BOUNDS_MIN), f(r, DB_DEPTH_BOUNDS_MAX)];
        if dc & 1 != 0 {
            notes.push("stencil enabled: not decoded yet (stencil off)".into());
        }
    }
    if !rect_list {
        st.cull_mode = (mode & 1) as u8 | ((mode & 2) as u8);
    }
    st.front_face = if mode & 4 != 0 { 1 } else { 0 };
    let bias_front = mode & (1 << 11) != 0 && mode & 1 == 0;
    let bias_back = mode & (1 << 12) != 0 && mode & 2 == 0;
    if has_depth && (bias_front || bias_back) {
        notes.push("depth bias enabled: not decoded yet (bias off)".into());
    }
    st.blend_constants = [f(r, CB_BLEND_RED), f(r, CB_BLEND_RED + 1), f(r, CB_BLEND_RED + 2), f(r, CB_BLEND_RED + 3)];
    Decoded { state: st, viewport, scissor, notes }
}
