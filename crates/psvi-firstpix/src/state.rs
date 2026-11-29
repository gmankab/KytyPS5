//! Dynamic state of a draw from the scan's register snapshot, following the reference's
//! `UpdateGraphicsDynamicState` (renderDraw.cpp:320-435), `calc_final_scissor` (debug.cpp:612),
//! the depth/stencil part of the depth target setup (depthRenderTarget.cpp:300-339,
//! `ConvertStencilState`, `ConvertStencilOp`) and `ConvertPolygonOffsetConstantFactor`.
//! Register offsets and fields are context-register indices of the public AMD gfx10 headers.
//!
//! The oracle record is used only as a cross-check (viewport and scissor mismatches are
//! counted and reported), never as an input.

use ash::vk;
use psvi_record::input::{DrawState, Rect, StencilFace, Viewport};
use psvi_resolve::regs::RegFile;

const DB_RENDER_CONTROL: u32 = 0x000;
const DB_DEPTH_VIEW: u32 = 0x002;
const DB_DEPTH_BOUNDS_MIN: u32 = 0x008;
const DB_DEPTH_BOUNDS_MAX: u32 = 0x009;
const PA_SC_SCREEN_SCISSOR_TL: u32 = 0x00C;
const PA_SC_SCREEN_SCISSOR_BR: u32 = 0x00D;
const PA_SC_WINDOW_OFFSET: u32 = 0x080;
const PA_SC_WINDOW_SCISSOR_TL: u32 = 0x081;
const PA_SC_CLIPRECT_RULE: u32 = 0x083;
const PA_SC_CLIPRECT_0_TL: u32 = 0x084;
const PA_SC_GENERIC_SCISSOR_TL: u32 = 0x090;
const PA_SC_VPORT_SCISSOR_0_TL: u32 = 0x094;
const CB_BLEND_RED: u32 = 0x105;
const DB_STENCIL_CONTROL: u32 = 0x10B;
const DB_STENCILREFMASK: u32 = 0x10C;
const DB_STENCILREFMASK_BF: u32 = 0x10D;
const PA_CL_VPORT_XSCALE: u32 = 0x10F;
const DB_DEPTH_CONTROL: u32 = 0x200;
const PA_CL_CLIP_CNTL: u32 = 0x204;
const PA_SU_SC_MODE_CNTL: u32 = 0x205;
const PA_SC_MODE_CNTL_0: u32 = 0x292;
const PA_SU_POLY_OFFSET_DB_FMT_CNTL: u32 = 0x2DE;
const PA_SU_POLY_OFFSET_CLAMP: u32 = 0x2DF;
const PA_SU_POLY_OFFSET_FRONT_SCALE: u32 = 0x2E0;

/// The depth/stencil attachment of the draw's pass, as the decode needs it.
#[derive(Clone, Copy, Debug, Default)]
pub struct DepthTarget {
    pub has_depth: bool,
    pub has_stencil: bool,
    /// Host format of the depth attachment (bias conversion).
    pub format: vk::Format,
}

/// The decoded state plus what the decode could not do.
pub struct Decoded {
    pub state: DrawState,
    pub viewport: Viewport,
    pub scissor: Rect,
    pub notes: Vec<String>,
    /// The decoded scissor differs from the oracle's record (cross-check only).
    pub scissor_mismatch: bool,
}

fn f(r: &RegFile, off: u32) -> f32 {
    f32::from_bits(r.cx(off))
}

/// Scissor rectangle in (left, top, right, bottom), as the reference's `ScissorRect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sc {
    pub l: i32,
    pub t: i32,
    pub r: i32,
    pub b: i32,
}

impl Sc {
    fn offset(self, x: i32, y: i32) -> Sc {
        Sc {
            l: self.l + x,
            t: self.t + y,
            r: self.r + x,
            b: self.b + y,
        }
    }
    fn intersect(self, o: Sc) -> Sc {
        Sc {
            l: self.l.max(o.l),
            t: self.t.max(o.t),
            r: self.r.min(o.r),
            b: self.b.min(o.b),
        }
    }
    fn clamp(self, w: u32, h: u32) -> Sc {
        let (w, h) = (w.min(16384) as i32, h.min(16384) as i32);
        let mut s = Sc {
            l: self.l.clamp(0, w),
            r: self.r.clamp(0, w),
            t: self.t.clamp(0, h),
            b: self.b.clamp(0, h),
        };
        if !(s.r > s.l && s.b > s.t) {
            s.r = s.l;
            s.b = s.t;
        }
        s
    }
}

/// 15-bit coordinate pair of a TL/BR scissor register (the reference's `ParseScissorCoord15`).
fn xy15(v: u32) -> (i32, i32) {
    ((v & 0x7fff) as i32, ((v >> 16) & 0x7fff) as i32)
}

/// 16-bit signed coordinate pair (screen scissor, window offset).
fn xy16(v: u32) -> (i32, i32) {
    (
        i32::from(v as u16 as i16),
        i32::from((v >> 16) as u16 as i16),
    )
}

/// A TL/BR register pair; bit 31 of TL is WINDOW_OFFSET_DISABLE.
///
/// Reset defaults: the scan's register file starts at zero, the reference's context at its
/// reset values (hardwareContext.h: every BR 16384x16384, clip rule 0xffff). A BR register that
/// reads exactly 0 was never written in the capture (no title draws with an empty scissor), so
/// it stands for the reset value. Request to psvi-scan: seed the register file with these
/// reset values so this rule can go.
fn rect15(r: &RegFile, tl: u32) -> (Sc, bool) {
    let (l, t) = xy15(r.cx(tl));
    let br = r.cx(tl + 1);
    let (rr, b) = if br == 0 { (16384, 16384) } else { xy15(br) };
    (Sc { l, t, r: rr, b }, r.cx(tl) & 0x8000_0000 == 0)
}

/// Clip-rule -> intersection mask (the reference's `MakeScissorIntersectionRules`): rule
/// `candidate` is "inside every rectangle of the mask".
fn clip_rule_mask(rule: u16) -> Option<u8> {
    (0..16u32)
        .find(|&cand| {
            let mut bits = 0u16;
            for comb in 0..16u32 {
                if comb & cand == cand {
                    bits |= 1 << comb;
                }
            }
            bits == rule
        })
        .map(|c| c as u8)
}

/// `calc_final_scissor` for viewport `index`, clamped to the framebuffer extent.
pub fn final_scissor(r: &RegFile, extent: (u32, u32), index: u32, notes: &mut Vec<String>) -> Sc {
    let (l, t) = xy16(r.cx(PA_SC_SCREEN_SCISSOR_TL));
    let (rr, b) = match r.cx(PA_SC_SCREEN_SCISSOR_BR) {
        0 => (16384, 16384),
        v => xy16(v),
    };
    let mut fin = Sc { l, t, r: rr, b };
    let (wx, wy) = xy16(r.cx(PA_SC_WINDOW_OFFSET));
    let mut inter = |s: Sc, wo: bool| {
        let s = if wo { s.offset(wx, wy) } else { s };
        fin = fin.intersect(s);
    };
    let (w, wo) = rect15(r, PA_SC_WINDOW_SCISSOR_TL);
    inter(w, wo);
    let (g, go) = rect15(r, PA_SC_GENERIC_SCISSOR_TL);
    inter(g, go);
    if r.cx(PA_SC_MODE_CNTL_0) & 2 != 0 {
        let (v, vo) = rect15(r, PA_SC_VPORT_SCISSOR_0_TL + 2 * index.min(15));
        inter(v, vo);
    }
    // Raw 0 = never written = reset value 0xffff (see `rect15`).
    let rule = match (r.cx(PA_SC_CLIPRECT_RULE) & 0xffff) as u16 {
        0 => 0xffff,
        v => v,
    };
    if rule == 0 {
        fin = Sc {
            l: 0,
            t: 0,
            r: 0,
            b: 0,
        };
    } else if rule != 0xffff {
        match clip_rule_mask(rule) {
            Some(m) => {
                for i in 0..4 {
                    if m & (1 << i) != 0 {
                        let (c, co) = rect15(r, PA_SC_CLIPRECT_0_TL + 2 * i);
                        inter(c, co);
                    }
                }
            }
            None => notes.push(format!(
                "unsupported clip-rect rule {rule:#06x}: scissor unchanged"
            )),
        }
    }
    fin.clamp(extent.0, extent.1)
}

/// `ConvertStencilOp`: guest op -> raw `VkStencilOp`, `None` when unsupported.
fn stencil_op(v: u32, write_mask: u32, op_value: u32) -> Option<vk::StencilOp> {
    use vk::StencilOp as S;
    if write_mask == 0 {
        return Some(S::KEEP);
    }
    Some(match v {
        0 => S::KEEP,
        1 => S::ZERO,
        3 => S::REPLACE,
        4 => {
            if op_value & write_mask == 0 {
                S::ZERO
            } else {
                S::REPLACE
            }
        }
        5 => S::INCREMENT_AND_CLAMP,
        6 => S::DECREMENT_AND_CLAMP,
        7 => S::INVERT,
        8 => S::INCREMENT_AND_WRAP,
        9 => S::DECREMENT_AND_WRAP,
        0xc if write_mask & op_value == 0 => S::KEEP,
        0xc if write_mask & !op_value == 0 => S::INVERT,
        _ => return None,
    })
}

/// `ConvertStencilState`. `ops` = (fail, zpass, zfail) guest ops.
fn stencil_face(
    compare: u32,
    ops: [u32; 3],
    op_value: u32,
    compare_mask: u32,
    write_mask: u32,
    test_value: u32,
) -> Result<StencilFace, String> {
    let mut reference = test_value;
    let mut required = compare_mask;
    if compare == 7 || compare == 0 {
        required = 0;
    }
    let mut conv = [vk::StencilOp::KEEP; 3];
    for i in 0..3 {
        conv[i] = stencil_op(ops[i], write_mask, op_value).ok_or_else(|| {
            format!(
                "unsupported stencil op {:#x} (write mask {write_mask:#x}, op value {op_value:#x})",
                ops[i]
            )
        })?;
        if conv[i] != vk::StencilOp::REPLACE {
            continue;
        }
        let replacement = if ops[i] == 4 { op_value } else { test_value };
        if (reference ^ replacement) & required & write_mask != 0 {
            return Err(format!(
                "unsupported stencil replacement (compare {compare}, masks {compare_mask:#x}/{write_mask:#x}, op value {op_value:#x}, test {test_value:#x})"
            ));
        }
        reference = (reference & !write_mask) | (replacement & write_mask);
        required |= write_mask;
    }
    Ok(StencilFace {
        fail_op: conv[0].as_raw() as u8,
        pass_op: conv[1].as_raw() as u8,
        depth_fail_op: conv[2].as_raw() as u8,
        compare_op: compare as u8,
        compare_mask,
        write_mask,
        reference,
    })
}

/// `ConvertPolygonOffsetConstantFactor`.
fn bias_constant(guest: f32, fmt_cntl: u32, host: vk::Format) -> f32 {
    if fmt_cntl & 0x100 != 0 {
        return guest;
    }
    let bits = match host {
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => 16,
        vk::Format::D24_UNORM_S8_UINT => 24,
        _ => return guest,
    };
    let neg = i32::from(fmt_cntl as u8 as i8);
    guest * 2f32.powi(bits + neg)
}

/// Decodes the draw state. `extent`: the framebuffer (render area) size; `rect_list`: no
/// culling. `oracle`: cross-check only.
pub fn decode(
    r: &RegFile,
    oracle: Option<&psvi_oracle::OpRecord>,
    depth: DepthTarget,
    extent: (u32, u32),
    rect_list: bool,
) -> Decoded {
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
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 16384.0,
            height: 16384.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }
    } else {
        Viewport {
            x: xo - xs,
            y: yo - ys,
            width: xs * 2.0,
            height: ys * 2.0,
            min_depth: 0.0,
            max_depth: 0.0,
        }
    };
    viewport.min_depth = zo - if dx_clip { 0.0 } else { zs };
    viewport.max_depth = zs + zo;
    let sc = final_scissor(r, extent, 0, &mut notes);
    let mut scissor = Rect {
        x: sc.l,
        y: sc.t,
        width: (sc.r - sc.l) as u32,
        height: (sc.b - sc.t) as u32,
    };
    if viewport.width == 0.0 {
        viewport.width = 1.0;
        scissor.width = 0;
        scissor.height = 0;
    }
    let mut scissor_mismatch = false;
    if let Some(o) = oracle {
        let ov = o.viewport;
        if !clip_disable
            && (ov[0] != viewport.x
                || ov[1] != viewport.y
                || ov[2] != viewport.width
                || ov[3] != viewport.height)
        {
            notes.push(format!(
                "viewport decode {viewport:?} differs from oracle {ov:?}"
            ));
        }
        let (sx, sy, sw, sh) = o.scissor;
        if (sx, sy, sw, sh) != (scissor.x, scissor.y, scissor.width, scissor.height) {
            scissor_mismatch = true;
            notes.push(format!(
                "scissor decode {scissor:?} differs from oracle {:?}",
                o.scissor
            ));
        }
        if o.viewport_count > 1 {
            notes.push(format!(
                "oracle used {} viewports (indexed viewports): only viewport 0 decoded",
                o.viewport_count
            ));
        }
    }

    let dc = r.cx(DB_DEPTH_CONTROL);
    let rc = r.cx(DB_RENDER_CONTROL);
    let view = r.cx(DB_DEPTH_VIEW);
    let mode = r.cx(PA_SU_SC_MODE_CNTL);
    let mut st = DrawState::default();
    if depth.has_depth {
        let depth_clear = rc & 1 != 0;
        st.depth_test = dc & 2 != 0;
        st.depth_write = st.depth_test && dc & 4 != 0 && view & (1 << 24) == 0 && !depth_clear;
        st.depth_compare = ((dc >> 4) & 7) as u8;
        st.depth_bounds_enable = dc & 8 != 0;
        st.depth_bounds = [f(r, DB_DEPTH_BOUNDS_MIN), f(r, DB_DEPTH_BOUNDS_MAX)];
    }
    if depth.has_stencil && dc & 1 != 0 {
        let sc = r.cx(DB_STENCIL_CONTROL);
        let (m, mb) = (r.cx(DB_STENCILREFMASK), r.cx(DB_STENCILREFMASK_BF));
        let disabled = rc & 2 != 0 || view & (1 << 25) != 0;
        let fw = if disabled { 0 } else { (m >> 16) & 0xff };
        let bw = if disabled { 0 } else { (mb >> 16) & 0xff };
        let func = (dc >> 8) & 7;
        let func_bf = (dc >> 20) & 7;
        let front = stencil_face(
            func,
            [sc & 0xf, (sc >> 4) & 0xf, (sc >> 8) & 0xf],
            (m >> 24) & 0xff,
            (m >> 8) & 0xff,
            fw,
            m & 0xff,
        );
        let back = if dc & (1 << 7) != 0 {
            stencil_face(
                func_bf,
                [(sc >> 12) & 0xf, (sc >> 16) & 0xf, (sc >> 20) & 0xf],
                (mb >> 24) & 0xff,
                (mb >> 8) & 0xff,
                bw,
                mb & 0xff,
            )
        } else {
            front.clone()
        };
        match (front, back) {
            (Ok(fr), Ok(bk)) => {
                st.stencil_enable = true;
                st.stencil_front = fr;
                st.stencil_back = bk;
            }
            (Err(e), _) | (_, Err(e)) => {
                notes.push(format!("stencil not representable, test off: {e}"))
            }
        }
    }
    let cull_front = mode & 1 != 0;
    let cull_back = mode & 2 != 0;
    if !rect_list {
        st.cull_mode = u8::from(cull_front) | (u8::from(cull_back) << 1);
    }
    st.front_face = u8::from(mode & 4 != 0);
    let use_front = mode & (1 << 11) != 0 && !cull_front;
    let use_back = mode & (1 << 12) != 0 && !cull_back;
    st.depth_bias_enable = use_front || use_back;
    if st.depth_bias_enable {
        let base = PA_SU_POLY_OFFSET_FRONT_SCALE + if use_front { 0 } else { 2 };
        let scale = f(r, base);
        let offset = f(r, base + 1);
        let constant = bias_constant(offset, r.cx(PA_SU_POLY_OFFSET_DB_FMT_CNTL), depth.format);
        st.depth_bias = [constant, f(r, PA_SU_POLY_OFFSET_CLAMP), scale / 16.0];
    }
    st.blend_constants = [
        f(r, CB_BLEND_RED),
        f(r, CB_BLEND_RED + 1),
        f(r, CB_BLEND_RED + 2),
        f(r, CB_BLEND_RED + 3),
    ];
    Decoded {
        state: st,
        viewport,
        scissor,
        notes,
        scissor_mismatch,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regs(set: &[(u32, u32)]) -> RegFile {
        let mut r = RegFile {
            cx: vec![0; 0x400],
            ..Default::default()
        };
        for &(o, v) in set {
            r.cx[o as usize] = v;
        }
        r
    }

    #[test]
    fn scissor_intersects_screen_window_generic_and_window_offset() {
        let r = regs(&[
            (PA_SC_SCREEN_SCISSOR_TL, 0),
            (PA_SC_SCREEN_SCISSOR_BR, (1440 << 16) | 2560),
            (PA_SC_WINDOW_OFFSET, (10 << 16) | 20),
            (PA_SC_WINDOW_SCISSOR_TL, 0x8000_0000),
            (PA_SC_WINDOW_SCISSOR_TL + 1, (1000 << 16) | 2000),
            // Generic scissor with the window offset applied: (5,5)-(105,55) -> (25,15)-(125,65).
            (PA_SC_GENERIC_SCISSOR_TL, (5 << 16) | 5),
            (PA_SC_GENERIC_SCISSOR_TL + 1, (55 << 16) | 105),
            (PA_SC_CLIPRECT_RULE, 0xffff),
        ]);
        let s = final_scissor(&r, (2560, 1440), 0, &mut Vec::new());
        assert_eq!(
            s,
            Sc {
                l: 25,
                t: 15,
                r: 125,
                b: 65
            }
        );
        // Never-written window scissor BR / clip rule (raw 0) stand for the reset values.
        let mut r0 = r.clone();
        r0.cx[PA_SC_CLIPRECT_RULE as usize] = 0;
        r0.cx[PA_SC_WINDOW_SCISSOR_TL as usize + 1] = 0;
        assert_eq!(
            final_scissor(&r0, (2560, 1440), 0, &mut Vec::new()),
            Sc {
                l: 25,
                t: 15,
                r: 125,
                b: 65
            }
        );
        // Clamp to the extent, and empty rectangles collapse.
        assert_eq!(
            final_scissor(&r, (100, 40), 0, &mut Vec::new()),
            Sc {
                l: 25,
                t: 15,
                r: 100,
                b: 40
            }
        );
    }

    #[test]
    fn clip_rule_masks() {
        assert_eq!(clip_rule_mask(0xffff), Some(0));
        assert_eq!(clip_rule_mask(0xaaaa), Some(1));
        assert_eq!(clip_rule_mask(0x1234), None);
    }

    #[test]
    fn stencil_replace_and_bias() {
        // Always pass, zpass = replace-test, write mask 0xff, reference 0x80.
        let f = stencil_face(7, [0, 3, 0], 0, 0xff, 0xff, 0x80).unwrap();
        assert_eq!(f.pass_op, vk::StencilOp::REPLACE.as_raw() as u8);
        assert_eq!(f.reference, 0x80);
        // Write mask 0: everything keeps.
        let k = stencil_face(3, [1, 3, 5], 0, 0xff, 0, 1).unwrap();
        assert_eq!((k.fail_op, k.pass_op, k.depth_fail_op), (0, 0, 0));
        // Unorm 24-bit bias: 2^(24-24) = 1.
        assert_eq!(
            bias_constant(3.0, (-24i8) as u8 as u32, vk::Format::D24_UNORM_S8_UINT),
            3.0
        );
        assert_eq!(
            bias_constant(3.0, 0x100, vk::Format::D24_UNORM_S8_UINT),
            3.0
        );
    }
}
