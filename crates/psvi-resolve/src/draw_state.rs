//! The draw state of a draw (`psvi_ir::resolved::DrawState`): every input of the graphics
//! pipeline key except the module ids, and the record stage's dynamic state.
//!
//! Reference (behaviour, re-implemented): `PipelineCache::GetGraphicsPipeline` (key fill:
//! attachments, write masks, blend with the mapping check and the pixel stage's alpha-blend
//! source, raster state, vertex input), `RenderExecutor::ResolveRenderColorTarget` /
//! `ResolveRenderDepthTarget` / `MakeDepthTargetDesc` (which targets are attachments, their view
//! formats and sample counts), `PrepareDrawRenderState` (attachments whose sample count differs
//! from the raster are dropped), `GetDrawTopology`, `ResolvePrimitiveRestart`,
//! `ResolvePolygonMode`, `ShaderDetectBuffers` (vertex buffers from the fetch descriptors),
//! `UpdateGraphicsDynamicState` (viewports, `calc_final_scissor`, depth/stencil, bias, blend
//! constants) and the draw push dwords (object id, user clip planes).
//!
//! Inputs: the register file, the scan's draw record, the derivation's [`DrawFacts`] (export
//! masks, alpha-blend source, sample shading, vertex fetch descriptors read from guest memory)
//! and two facts of the compiled modules (the pixel module's MRT outputs, the vertex module's
//! viewport-index output). Register offsets: context / user-config indices of the public AMD
//! gfx10 headers; field layouts as the reference's register decoders read them.

use crate::derive::DrawFacts;
use crate::regs::RegFile;
use psvi_desc::format::BufferFormat;
use psvi_desc::target::{ColorTarget, DepthTarget};
use psvi_ir::resolved::{
    ColorKeyState, DepthKeyState, DrawState, DynamicState, ResolvedSegment, StencilFaceState,
    VertexBufferState, VertexResourceState, ViewportState,
};
use psvi_ir::{DrawKind, DrawRecord, Span32};

mod reg {
    // Context.
    pub const DB_RENDER_CONTROL: u32 = 0x000;
    pub const DB_DEPTH_VIEW: u32 = 0x002;
    pub const DB_DEPTH_BOUNDS_MIN: u32 = 0x008;
    pub const DB_DEPTH_BOUNDS_MAX: u32 = 0x009;
    pub const DB_Z_INFO: u32 = 0x010;
    pub const PA_SC_SCREEN_SCISSOR_TL: u32 = 0x00C;
    pub const PA_SC_SCREEN_SCISSOR_BR: u32 = 0x00D;
    pub const PA_SC_WINDOW_OFFSET: u32 = 0x080;
    pub const PA_SC_WINDOW_SCISSOR_TL: u32 = 0x081;
    pub const PA_SC_CLIPRECT_RULE: u32 = 0x083;
    pub const PA_SC_CLIPRECT_0_TL: u32 = 0x084;
    pub const CB_TARGET_MASK: u32 = 0x08E;
    pub const PA_SC_GENERIC_SCISSOR_TL: u32 = 0x090;
    pub const PA_SC_VPORT_SCISSOR_0_TL: u32 = 0x094;
    pub const VGT_MULTI_PRIM_IB_RESET_INDX: u32 = 0x103;
    pub const CB_BLEND_RED: u32 = 0x105;
    pub const DB_STENCIL_CONTROL: u32 = 0x10B;
    pub const DB_STENCILREFMASK: u32 = 0x10C;
    pub const DB_STENCILREFMASK_BF: u32 = 0x10D;
    pub const PA_CL_VPORT_XSCALE: u32 = 0x10F;
    pub const PA_CL_UCP_0_X: u32 = 0x16F;
    pub const CB_BLEND0_CONTROL: u32 = 0x1E0;
    pub const DB_DEPTH_CONTROL: u32 = 0x200;
    pub const PA_CL_CLIP_CNTL: u32 = 0x204;
    pub const PA_SU_SC_MODE_CNTL: u32 = 0x205;
    pub const PA_SC_MODE_CNTL_0: u32 = 0x292;
    pub const PA_SU_POLY_OFFSET_DB_FMT_CNTL: u32 = 0x2DE;
    pub const PA_SU_POLY_OFFSET_CLAMP: u32 = 0x2DF;
    pub const PA_SU_POLY_OFFSET_FRONT_SCALE: u32 = 0x2E0;
    pub const PA_SC_AA_CONFIG: u32 = 0x2F8;
    // User config.
    pub const VGT_PRIMITIVE_TYPE: u32 = 0x242;
    pub const VGT_OBJECT_ID: u32 = 0x248;
    pub const GE_MULTI_PRIM_IB_RESET_EN: u32 = 0x24B;
}

/// `VkPrimitiveTopology` / `VkPolygonMode` / `VkFormat` / `VkStencilOp` numbers used here.
mod vk {
    pub const POINT_LIST: i32 = 0;
    pub const LINE_LIST: i32 = 1;
    pub const LINE_STRIP: i32 = 2;
    pub const TRIANGLE_LIST: i32 = 3;
    pub const TRIANGLE_STRIP: i32 = 4;
    pub const TRIANGLE_FAN: i32 = 5;
    pub const PATCH_LIST: i32 = 10;
    pub const POLYGON_FILL: i32 = 0;
    pub const POLYGON_LINE: i32 = 1;
    pub const POLYGON_POINT: i32 = 2;
    pub const FORMAT_D16_UNORM: i32 = 124;
    pub const FORMAT_D16_UNORM_S8_UINT: i32 = 128;
    pub const FORMAT_D24_UNORM_S8_UINT: i32 = 129;
    pub const STENCIL_KEEP: u8 = 0;
    pub const STENCIL_ZERO: u8 = 1;
    pub const STENCIL_REPLACE: u8 = 2;
    pub const STENCIL_INC_CLAMP: u8 = 3;
    pub const STENCIL_DEC_CLAMP: u8 = 4;
    pub const STENCIL_INVERT: u8 = 5;
    pub const STENCIL_INC_WRAP: u8 = 6;
    pub const STENCIL_DEC_WRAP: u8 = 7;
}

/// Facts of the draw's compiled modules the state needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModuleOutputs {
    /// The pixel module's MRT / object-id output locations (`None`: unknown, the export mask
    /// stands in).
    pub pixel_mrt: Option<u32>,
    /// The last vertex module writes a viewport index.
    pub viewport_index: bool,
}

/// Why the state is not what the reference would use (the draw keeps a state, flagged).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateNote {
    /// A depth target that only expands HTile is bound by the reference only when a fast clear
    /// is pending (GPU-side clear state, not known here): taken as unbound.
    HtileExpandOnly,
    /// Stencil state the reference rejects (it exits): stencil test left off.
    Stencil,
    /// A custom primitive-restart index (the reference scans the indices): restart left off.
    CustomRestartIndex,
}

fn mask_slot(mask: u32, slot: usize) -> u32 {
    (mask >> (slot * 4)) & 0xf
}

/// `ColorComponentMapping::ApplyMask`.
pub fn apply_mask(mapping: u8, logical: u32) -> u32 {
    let mut m = 0;
    for c in 0..4 {
        let src = (u32::from(mapping) >> (c * 2)) & 3;
        m |= ((logical >> src) & 1) << c;
    }
    m
}

/// `render_sample_count`: encoded log2 count -> samples (0 = unsupported).
fn sample_count(log2: u32) -> u32 {
    if log2 <= 3 { 1 << log2 } else { 0 }
}

/// `ClassifyBlendMapping` result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMapping {
    Direct,
    SourceAlpha,
    SourceAlphaOne,
    SourceAlphaZero,
    Unsupported,
}

/// Fields of a CB_BLENDn_CONTROL word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Blend {
    pub color_src: u32,
    pub color_fcn: u32,
    pub color_dst: u32,
    pub alpha_src: u32,
    pub alpha_fcn: u32,
    pub alpha_dst: u32,
    pub separate: bool,
    pub enable: bool,
}

impl Blend {
    pub fn decode(v: u32) -> Self {
        Self {
            color_src: v & 0x1f,
            color_fcn: (v >> 5) & 7,
            color_dst: (v >> 8) & 0x1f,
            alpha_src: (v >> 16) & 0x1f,
            alpha_fcn: (v >> 21) & 7,
            alpha_dst: (v >> 24) & 0x1f,
            separate: (v >> 29) & 1 != 0,
            enable: (v >> 30) & 1 != 0,
        }
    }
}

const SRC_ALPHA: u32 = 0x04;
const ONE_MINUS_SRC_ALPHA: u32 = 0x05;
const SRC1_COLOR: u32 = 0x0f;
const SRC1_ALPHA: u32 = 0x11;
const ONE_MINUS_SRC1_ALPHA: u32 = 0x12;

fn dual_source(f: u32) -> bool {
    (0x0f..=0x12).contains(&f)
}

/// `ClassifyBlendMapping(blend, mapping)`.
pub fn classify_blend(b: &Blend, mapping: u8) -> BlendMapping {
    let constant = |x: u32| x == 0x0d || x == 0x0e;
    if mapping != 0xe4 && (constant(b.color_src) || constant(b.color_dst)) {
        return BlendMapping::Unsupported;
    }
    if (mapping >> 6) & 3 == 3 {
        return BlendMapping::Direct;
    }
    if b.separate
        && b.color_src == SRC_ALPHA
        && b.color_dst == ONE_MINUS_SRC_ALPHA
        && b.alpha_dst == b.color_dst
        && b.color_fcn == 0
        && b.alpha_fcn == b.color_fcn
    {
        match b.alpha_src {
            0 => return BlendMapping::SourceAlphaZero,
            1 => return BlendMapping::SourceAlphaOne,
            _ => {}
        }
    }
    if b.separate
        && (b.alpha_src != b.color_src || b.alpha_dst != b.color_dst || b.alpha_fcn != b.color_fcn)
    {
        return BlendMapping::Unsupported;
    }
    let mut support = BlendMapping::Direct;
    for x in [b.color_src, b.color_dst] {
        if dual_source(x) {
            return BlendMapping::Unsupported;
        }
        match x {
            SRC_ALPHA | ONE_MINUS_SRC_ALPHA => support = BlendMapping::SourceAlpha,
            6 | 7 | 0x0a => return BlendMapping::Unsupported,
            _ => {}
        }
    }
    support
}

fn remap_source_alpha(f: u32) -> u32 {
    match f {
        SRC_ALPHA => SRC1_ALPHA,
        ONE_MINUS_SRC_ALPHA => ONE_MINUS_SRC1_ALPHA,
        x => x,
    }
}

/// `GetDrawTopology` (`None`: the reference skips the draw).
pub fn topology(prim_type: u32) -> Option<i32> {
    Some(match prim_type {
        1 => vk::POINT_LIST,
        2 => vk::LINE_LIST,
        3 => vk::LINE_STRIP,
        4 => vk::TRIANGLE_LIST,
        5 | 21 | 19 => vk::TRIANGLE_FAN,
        6 => vk::TRIANGLE_STRIP,
        7 | 17 => vk::PATCH_LIST,
        _ => return None,
    })
}

fn is_rect_list(prim_type: u32) -> bool {
    prim_type == 7 || prim_type == 17
}

/// `ResolvePolygonMode(mode, cull_front, cull_back)` (`None`: the reference exits).
pub fn polygon_mode(mode: u32, cull_front: bool, cull_back: bool) -> Option<i32> {
    let poly = (mode >> 3) & 3;
    if poly == 0 || (cull_front && cull_back) {
        return Some(vk::POLYGON_FILL);
    }
    if poly != 1 {
        return None;
    }
    let front = (mode >> 5) & 7;
    let back = (mode >> 8) & 7;
    if !cull_front && !cull_back && front != back {
        return None;
    }
    match if cull_front { back } else { front } {
        0 => Some(vk::POLYGON_POINT),
        1 => Some(vk::POLYGON_LINE),
        2 => Some(vk::POLYGON_FILL),
        _ => None,
    }
}

fn indexed(d: &DrawRecord) -> bool {
    matches!(
        d.kind,
        DrawKind::Index { .. } | DrawKind::IndexOffset { .. } | DrawKind::IndexIndirect { .. }
    )
}

/// `ResolvePrimitiveRestart` for an indexed draw (non-indexed draws never restart).
fn primitive_restart(f: &RegFile, d: &DrawRecord, notes: &mut Vec<StateNote>) -> bool {
    if !indexed(d) {
        return false;
    }
    let control = f.uc(reg::GE_MULTI_PRIM_IB_RESET_EN);
    if control & 1 == 0 {
        return false;
    }
    if !matches!(f.uc(reg::VGT_PRIMITIVE_TYPE) & 0x3f, 3 | 5 | 6) {
        return false;
    }
    let element = match d.index_type & 3 {
        1 => 4u32,
        2 => 1,
        _ => 2,
    };
    let mask = u32::MAX >> ((4 - element) * 8);
    let reset = f.cx(reg::VGT_MULTI_PRIM_IB_RESET_INDX);
    if control & 2 != 0 && reset & !mask != 0 {
        return false;
    }
    if reset & mask == mask {
        return true;
    }
    // The reference keeps restart off unless the custom index occurs in the indices (then it
    // exits); the indices are not read here.
    notes.push(StateNote::CustomRestartIndex);
    false
}

/// The depth attachment as the key and the dynamic state see it.
#[derive(Clone, Copy, Debug, Default)]
struct DepthBound {
    key: DepthKeyState,
    extent: (u32, u32),
    has_depth: bool,
    has_stencil: bool,
}

/// `ResolveRenderDepthTarget` / `MakeDepthTargetDesc`: the bound depth target, if any.
/// `z16_s8`: the host's format for Z16 with S8 (`HostConfig::z16_stencil_format`).
fn depth_target(
    f: &RegFile,
    z16_s8: ash::vk::Format,
    notes: &mut Vec<StateNote>,
) -> Option<DepthBound> {
    let d = DepthTarget::decode(&f.cx);
    let rc = f.cx(reg::DB_RENDER_CONTROL);
    let dc = f.cx(reg::DB_DEPTH_CONTROL);
    let has_depth = d.z_format != 0;
    let has_stencil = d.stencil_format != 0;
    let (depth_clear, stencil_clear) = (rc & 1 != 0, rc & 2 != 0);
    let (copy_depth, copy_stencil) = (rc & 4 != 0, rc & 8 != 0);
    let depth_compress_disable = rc & 0x40 != 0;
    let tested = has_depth && (dc & 2 != 0 || dc & 8 != 0 || depth_clear || copy_depth);
    let stencil = has_stencil && (dc & 1 != 0 || stencil_clear || copy_stencil);
    let expand_only = has_depth && !tested && !stencil && depth_compress_disable && d.htile_enable;
    if expand_only {
        notes.push(StateNote::HtileExpandOnly);
        return None;
    }
    if !tested && !stencil {
        return None;
    }
    let samples = sample_count(u32::from(d.num_samples_log2));
    let mip = u32::from(d.mip_level);
    let w = (d.width >> mip).max(1);
    let h = (d.height >> mip).max(1);
    let view_format = d.host_format(z16_s8).as_raw();
    // `ImageAspectMask(format)`: the aspects of the host format.
    let (fd, fs) = match view_format {
        124 | 126 => (true, false), // D16, D32
        127 => (false, true),       // S8
        128..=130 => (true, true),  // D16S8, D24S8, D32S8
        _ => (has_depth, has_stencil),
    };
    Some(DepthBound {
        key: DepthKeyState {
            view_format,
            has_depth_aspect: fd,
            has_stencil_aspect: fs,
            samples,
        },
        extent: (w, h),
        has_depth,
        has_stencil,
    })
}

/// Builds the draw state into `out` (colour key states, vertex tables, viewports, clip-plane
/// words are appended to its tables). `host`: the device facts the state depends on (viewport
/// limits, the Z16-with-stencil format). `notes`: approximations made.
pub fn draw_state(
    f: &RegFile,
    d: &DrawRecord,
    facts: &DrawFacts,
    modules: ModuleOutputs,
    host: &crate::derive::HostConfig,
    out: &mut ResolvedSegment,
    notes: &mut Vec<StateNote>,
) -> DrawState {
    let prim = f.uc(reg::VGT_PRIMITIVE_TYPE) & 0x3f;
    let rect = is_rect_list(prim);
    let mode = f.cx(reg::PA_SU_SC_MODE_CNTL);
    let clip = f.cx(reg::PA_CL_CLIP_CNTL);
    let target_mask = f.cx(reg::CB_TARGET_MASK);
    let raster = sample_count(f.cx(reg::PA_SC_AA_CONFIG) & 7);

    // ---- attachments (ResolveRenderColorTarget over state.mrt_mask, then the depth) ----
    let mrt = if facts.pixel_active {
        modules.pixel_mrt.unwrap_or(facts.color_output_mask) & facts.color_output_mask
    } else {
        0
    };
    struct Col {
        key: ColorKeyState,
        extent: (u32, u32),
    }
    let mut cols: Vec<Col> = Vec::with_capacity(8);
    for slot in 0..8usize {
        if mrt & (1 << slot) == 0 {
            continue;
        }
        let Some(t) = ColorTarget::decode(&f.cx, slot) else {
            continue;
        };
        let mask = mask_slot(target_mask, slot);
        if t.base == 0 || mask == 0 {
            continue;
        }
        let fmt = t.format(host.r4g4b4a4_render_targets);
        let mapping = fmt.map_or(0xe4, |(h, _)| h.host_to_storage.0);
        let mut write_mask = apply_mask(mapping, mask);
        if fmt.is_some_and(|(_, g)| g == BufferFormat::F11_11_10_UNORM) {
            write_mask = 1;
        }
        let bc = Blend::decode(f.cx(reg::CB_BLEND0_CONTROL + slot as u32));
        let alpha_source = if slot == 0 && facts.pixel_active {
            facts.alpha_blend_source
        } else {
            0
        };
        let mut enable = bc.enable && !t.blend_bypass;
        if enable && alpha_source == 0 && classify_blend(&bc, mapping) != BlendMapping::Direct {
            enable = false;
        }
        let mut key = ColorKeyState {
            slot: slot as u32,
            view_format: fmt.map_or(0, |(h, _)| h.format.as_raw()),
            samples: sample_count(u32::from(t.num_fragments_log2)),
            write_mask,
            blend_enable: enable,
            ..Default::default()
        };
        if enable {
            let mut b = bc;
            match alpha_source {
                1 => {
                    b.color_src = remap_source_alpha(b.color_src);
                    b.color_dst = remap_source_alpha(b.color_dst);
                    b.separate = false;
                }
                2 | 3 => {
                    b.color_src = SRC1_COLOR;
                    b.color_dst = ONE_MINUS_SRC1_ALPHA;
                    b.separate = false;
                }
                _ => {}
            }
            key.color_srcblend = b.color_src as u8;
            key.color_comb_fcn = b.color_fcn as u8;
            key.color_destblend = b.color_dst as u8;
            key.separate_alpha_blend = b.separate;
            if b.separate {
                key.alpha_srcblend = b.alpha_src as u8;
                key.alpha_comb_fcn = b.alpha_fcn as u8;
                key.alpha_destblend = b.alpha_dst as u8;
            }
        }
        let mip = t.mip_level;
        cols.push(Col {
            key,
            extent: (((t.width) >> mip).max(1), ((t.height) >> mip).max(1)),
        });
    }
    let mut depth = depth_target(f, host.z16_stencil_format, notes);
    // Attachments whose sample count differs from the pass's are dropped (PrepareDrawRenderState).
    let pass_samples = depth.map_or_else(
        || cols.first().map_or(0, |c| c.key.samples),
        |d| d.key.samples,
    );
    if cols.iter().any(|c| c.key.samples != pass_samples) {
        cols.retain(|c| c.key.samples == raster);
        if depth.is_some_and(|d| d.key.samples != raster) {
            depth = None;
        }
    }

    // ---- key state ----
    let colors_before = out.color_states.len();
    out.color_states.extend(cols.iter().map(|c| c.key));
    let colors = Span32::since(&out.color_states, colors_before);
    let cull_front = mode & 1 != 0;
    let cull_back = mode & 2 != 0;
    let mut st = DrawState {
        mesh: facts.mesh,
        tessellation: false,
        input_control_points: 0,
        colors,
        depth: depth.map(|d| d.key),
        msaa_samples: raster,
        negative_one_to_one: clip & (1 << 19) == 0,
        depth_clip_enable: clip & (1 << 26) == 0 && clip & (1 << 27) == 0,
        topology: topology(prim).unwrap_or(vk::POINT_LIST),
        primitive_restart_enable: primitive_restart(f, d, notes),
        ps_active: facts.pixel_active,
        ps_sample_shading: facts.ps_sample_shading,
        alpha_to_mask: facts.alpha_to_mask,
        provoking_vtx_last: mode & (1 << 19) != 0,
        polygon_mode: polygon_mode(mode, !rect && cull_front, !rect && cull_back)
            .unwrap_or(vk::POLYGON_FILL),
        mesh_launch: facts.mesh_launch,
        user_clip_planes: facts.user_clip_planes,
        ..Default::default()
    };

    // ---- vertex input (ShaderDetectBuffers) ----
    if !facts.mesh {
        let vb_before = out.vertex_buffers.len();
        let vr_before = out.vertex_state.len();
        // (address, stride, records, fetch index)
        let mut bufs: Vec<(u64, u32, u32, u32)> = Vec::new();
        for (r, fetch) in &facts.vertex {
            let base = (u64::from(r[0]) | (u64::from(r[1]) << 32)) & 0xffff_ffff_ffff;
            let stride = (r[1] >> 16) & 0x3fff;
            let records = r[2];
            let mut bi = bufs.len();
            for (i, b) in bufs.iter_mut().enumerate() {
                if b.1 == stride && b.3 == *fetch {
                    let lo = base.min(b.0);
                    if base - lo < u64::from(stride) && b.0 - lo < u64::from(stride) {
                        b.0 = lo;
                        bi = i;
                        break;
                    }
                }
            }
            if bi == bufs.len() {
                bufs.push((base, stride, records, *fetch));
            }
            out.vertex_state.push(VertexResourceState {
                address: base,
                buffer_index: bi as u32,
                format: ((r[3] >> 12) & 0x7f) as u8,
            });
        }
        out.vertex_buffers
            .extend(bufs.iter().map(|b| VertexBufferState {
                address: b.0,
                stride: b.1,
                instance: b.3 != 0,
            }));
        st.vertex_buffers = Span32::since(&out.vertex_buffers, vb_before);
        st.vertex_resources = Span32::since(&out.vertex_state, vr_before);
    }

    // ---- dynamic state ----
    let extent = if cols.is_empty() && depth.is_none() {
        (host.max_framebuffer_extent[0], host.max_framebuffer_extent[1])
    } else {
        let mut e = (u32::MAX, u32::MAX);
        for c in &cols {
            e = (e.0.min(c.extent.0), e.1.min(c.extent.1));
        }
        if let Some(d) = depth {
            e = (e.0.min(d.extent.0), e.1.min(d.extent.1));
        }
        e
    };
    st.dynamic = dynamic_state(
        f,
        depth,
        extent,
        rect,
        facts,
        modules,
        host.max_viewport_dimensions,
        out,
        notes,
    );
    st
}

/// The pipeline-key inputs of a resolved draw: its [`DrawState`] (tables of `seg`) and the
/// module ids of its stages (`stage_ids[0]` vertex/mesh, `[3]` pixel).
pub fn key_inputs(
    seg: &ResolvedSegment,
    st: &DrawState,
    stage_ids: [u64; 4],
) -> psvi_pipeline::key::GraphicsKeyInputs {
    use psvi_pipeline::key as k;
    k::GraphicsKeyInputs {
        stage_ids,
        mesh: st.mesh,
        tessellation: st.tessellation,
        input_control_points: st.input_control_points,
        colors: st
            .colors
            .get(&seg.color_states)
            .iter()
            .map(|c| k::ColorTargetInput {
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
        depth: st.depth.map(|d| k::DepthTargetInput {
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
            .map(|b| k::VertexBufferInput {
                address: b.address,
                stride: b.stride,
                instance: b.instance,
            })
            .collect(),
        vertex_resources: st
            .vertex_resources
            .get(&seg.vertex_state)
            .iter()
            .map(|r| k::VertexResourceInput {
                address: r.address,
                buffer_index: r.buffer_index,
                format: r.format,
            })
            .collect(),
    }
}

/// Names of the fields in which two graphics pipeline keys differ.
pub fn key_diff(
    a: &psvi_pipeline::key::GraphicsPipelineKey,
    b: &psvi_pipeline::key::GraphicsPipelineKey,
) -> Vec<String> {
    let mut d = Vec::new();
    let mut f = |name: String, differ: bool| {
        if differ {
            d.push(name);
        }
    };
    f("stage_ids[vertex]".into(), a.stage_ids[0] != b.stage_ids[0]);
    f(
        "stage_ids[1..3]".into(),
        a.stage_ids[1..3] != b.stage_ids[1..3],
    );
    f("stage_ids[pixel]".into(), a.stage_ids[3] != b.stage_ids[3]);
    let (ra, rb) = (&a.rendering, &b.rendering);
    f("color_count".into(), ra.color_count != rb.color_count);
    for i in 0..8 {
        f(
            format!("color_formats[{i}]"),
            ra.color_formats[i] != rb.color_formats[i],
        );
    }
    f("depth_format".into(), ra.depth_format != rb.depth_format);
    f(
        "stencil_format".into(),
        ra.stencil_format != rb.stencil_format,
    );
    let (va, vb) = (&a.vertex_input, &b.vertex_input);
    f(
        "vertex.binding_count".into(),
        va.binding_count != vb.binding_count,
    );
    f(
        "vertex.attribute_count".into(),
        va.attribute_count != vb.attribute_count,
    );
    f("vertex.bindings".into(), va.bindings != vb.bindings);
    f("vertex.attributes".into(), va.attributes != vb.attributes);
    let (sa, sb) = (&a.static_params, &b.static_params);
    f(
        "negative_one_to_one".into(),
        sa.negative_one_to_one != sb.negative_one_to_one,
    );
    f(
        "depth_clip_enable".into(),
        sa.depth_clip_enable != sb.depth_clip_enable,
    );
    f("topology".into(), sa.topology != sb.topology);
    f(
        "patch_control_points".into(),
        sa.patch_control_points != sb.patch_control_points,
    );
    f(
        "primitive_restart".into(),
        sa.primitive_restart_enable != sb.primitive_restart_enable,
    );
    f("samples".into(), sa.samples != sb.samples);
    f(
        "sample_shading".into(),
        sa.sample_shading_enable != sb.sample_shading_enable,
    );
    f(
        "alpha_to_coverage".into(),
        sa.alpha_to_coverage_enable != sb.alpha_to_coverage_enable,
    );
    f(
        "provoking_vtx_last".into(),
        sa.provoking_vtx_last != sb.provoking_vtx_last,
    );
    f("polygon_mode".into(), sa.polygon_mode != sb.polygon_mode);
    for i in 0..8 {
        f(
            format!("color_mask[{i}]"),
            sa.color_mask[i] != sb.color_mask[i],
        );
        f(
            format!("blend_enable[{i}]"),
            sa.blend_enable[i] != sb.blend_enable[i],
        );
        let blend = sa.color_srcblend[i] != sb.color_srcblend[i]
            || sa.color_comb_fcn[i] != sb.color_comb_fcn[i]
            || sa.color_destblend[i] != sb.color_destblend[i]
            || sa.separate_alpha_blend[i] != sb.separate_alpha_blend[i]
            || sa.alpha_srcblend[i] != sb.alpha_srcblend[i]
            || sa.alpha_comb_fcn[i] != sb.alpha_comb_fcn[i]
            || sa.alpha_destblend[i] != sb.alpha_destblend[i];
        f(format!("blend_factors[{i}]"), blend);
    }
    d
}

fn fl(f: &RegFile, off: u32) -> f32 {
    f32::from_bits(f.cx(off))
}

/// Scissor rectangle (left, top, right, bottom), the reference's `ScissorRect`.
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

fn xy15(v: u32) -> (i32, i32) {
    ((v & 0x7fff) as i32, ((v >> 16) & 0x7fff) as i32)
}

fn xy16(v: u32) -> (i32, i32) {
    (
        i32::from(v as u16 as i16),
        i32::from((v >> 16) as u16 as i16),
    )
}

/// A TL/BR pair; bit 31 of TL disables the window offset. A BR that reads exactly 0 was never
/// written (the scan's file starts at zero, the reference's at the reset value 16384x16384).
fn rect15(f: &RegFile, tl: u32) -> (Sc, bool) {
    let (l, t) = xy15(f.cx(tl));
    let br = f.cx(tl + 1);
    let (r, b) = if br == 0 { (16384, 16384) } else { xy15(br) };
    (Sc { l, t, r, b }, f.cx(tl) & 0x8000_0000 == 0)
}

/// `MakeScissorIntersectionRules`: the rectangle mask whose "inside all" rule equals `rule`.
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

/// `calc_final_scissor` for viewport `index`, clamped to the render area. Unsupported clip
/// rules leave the scissor as the other rectangles give it.
pub fn final_scissor(f: &RegFile, extent: (u32, u32), index: u32) -> Sc {
    let (l, t) = xy16(f.cx(reg::PA_SC_SCREEN_SCISSOR_TL));
    let (r, b) = match f.cx(reg::PA_SC_SCREEN_SCISSOR_BR) {
        0 => (16384, 16384),
        v => xy16(v),
    };
    let mut fin = Sc { l, t, r, b };
    let (wx, wy) = xy16(f.cx(reg::PA_SC_WINDOW_OFFSET));
    let mut inter = |s: Sc, wo: bool| {
        fin = fin.intersect(if wo { s.offset(wx, wy) } else { s });
    };
    let (w, wo) = rect15(f, reg::PA_SC_WINDOW_SCISSOR_TL);
    inter(w, wo);
    let (g, go) = rect15(f, reg::PA_SC_GENERIC_SCISSOR_TL);
    inter(g, go);
    if f.cx(reg::PA_SC_MODE_CNTL_0) & 2 != 0 {
        let (v, vo) = rect15(f, reg::PA_SC_VPORT_SCISSOR_0_TL + 2 * index.min(15));
        inter(v, vo);
    }
    let rule = match (f.cx(reg::PA_SC_CLIPRECT_RULE) & 0xffff) as u16 {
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
    } else if rule != 0xffff
        && let Some(m) = clip_rule_mask(rule)
    {
        for i in 0..4 {
            if m & (1 << i) != 0 {
                let (c, co) = rect15(f, reg::PA_SC_CLIPRECT_0_TL + 2 * i);
                inter(c, co);
            }
        }
    }
    fin.clamp(extent.0, extent.1)
}

/// `ConvertStencilOp` (`None`: the reference exits).
fn stencil_op(v: u32, write_mask: u32, op_value: u32) -> Option<u8> {
    if write_mask == 0 {
        return Some(vk::STENCIL_KEEP);
    }
    Some(match v {
        0 => vk::STENCIL_KEEP,
        1 => vk::STENCIL_ZERO,
        3 => vk::STENCIL_REPLACE,
        4 => {
            if op_value & write_mask == 0 {
                vk::STENCIL_ZERO
            } else {
                vk::STENCIL_REPLACE
            }
        }
        5 => vk::STENCIL_INC_CLAMP,
        6 => vk::STENCIL_DEC_CLAMP,
        7 => vk::STENCIL_INVERT,
        8 => vk::STENCIL_INC_WRAP,
        9 => vk::STENCIL_DEC_WRAP,
        0xc if write_mask & op_value == 0 => vk::STENCIL_KEEP,
        0xc if write_mask & !op_value == 0 => vk::STENCIL_INVERT,
        _ => return None,
    })
}

/// `ConvertStencilState`. `ops` = guest (fail, zpass, zfail).
fn stencil_face(
    compare: u32,
    ops: [u32; 3],
    op_value: u32,
    compare_mask: u32,
    write_mask: u32,
    test_value: u32,
) -> Option<StencilFaceState> {
    let mut reference = test_value;
    let mut required = if compare == 7 || compare == 0 {
        0
    } else {
        compare_mask
    };
    let mut conv = [vk::STENCIL_KEEP; 3];
    for i in 0..3 {
        conv[i] = stencil_op(ops[i], write_mask, op_value)?;
        if conv[i] != vk::STENCIL_REPLACE {
            continue;
        }
        let replacement = if ops[i] == 4 { op_value } else { test_value };
        if (reference ^ replacement) & required & write_mask != 0 {
            return None;
        }
        reference = (reference & !write_mask) | (replacement & write_mask);
        required |= write_mask;
    }
    Some(StencilFaceState {
        fail_op: conv[0],
        pass_op: conv[1],
        depth_fail_op: conv[2],
        compare_op: compare as u8,
        compare_mask: compare_mask as u8,
        write_mask: write_mask as u8,
        reference: reference as u8,
    })
}

/// `ConvertPolygonOffsetConstantFactor`.
fn bias_constant(guest: f32, fmt_cntl: u32, view_format: i32) -> f32 {
    if fmt_cntl & 0x100 != 0 {
        return guest;
    }
    let bits = match view_format {
        vk::FORMAT_D16_UNORM | vk::FORMAT_D16_UNORM_S8_UINT => 16,
        vk::FORMAT_D24_UNORM_S8_UINT => 24,
        _ => return guest,
    };
    let neg = i32::from(fmt_cntl as u8 as i8);
    guest * 2f32.powi(bits + neg)
}

#[allow(clippy::too_many_arguments)]
fn dynamic_state(
    f: &RegFile,
    depth: Option<DepthBound>,
    extent: (u32, u32),
    rect: bool,
    facts: &DrawFacts,
    modules: ModuleOutputs,
    max_viewport: [u32; 2],
    out: &mut ResolvedSegment,
    notes: &mut Vec<StateNote>,
) -> DynamicState {
    let clip = f.cx(reg::PA_CL_CLIP_CNTL);
    let dx_clip = clip & (1 << 19) != 0;
    let clip_disable = clip & (1 << 16) != 0;
    let count = if modules.viewport_index { 16 } else { 1 };
    let vp_before = out.viewports.len();
    for i in 0..count {
        let base = reg::PA_CL_VPORT_XSCALE + 6 * i;
        let (xs, xo, ys, yo, zs, zo) = (
            fl(f, base),
            fl(f, base + 1),
            fl(f, base + 2),
            fl(f, base + 3),
            fl(f, base + 4),
            fl(f, base + 5),
        );
        let (x, y, mut w, h) = if clip_disable {
            (
                0.0,
                0.0,
                max_viewport[0].min(16384) as f32,
                max_viewport[1].min(16384) as f32,
            )
        } else {
            (xo - xs, yo - ys, xs * 2.0, ys * 2.0)
        };
        let min_depth = zo - if dx_clip { 0.0 } else { zs };
        let max_depth = zs + zo;
        let s = final_scissor(f, extent, i);
        let mut scissor_extent = [(s.r - s.l) as u32, (s.b - s.t) as u32];
        if w == 0.0 {
            w = 1.0;
            scissor_extent = [0, 0];
        }
        out.viewports.push(ViewportState {
            viewport: [
                x.to_bits(),
                y.to_bits(),
                w.to_bits(),
                h.to_bits(),
                min_depth.to_bits(),
                max_depth.to_bits(),
            ],
            scissor_offset: [s.l, s.t],
            scissor_extent,
        });
    }
    let mut ds = DynamicState {
        viewports: Span32::since(&out.viewports, vp_before),
        line_width: 1.0f32.to_bits(),
        depth_compare: 0,
        ..Default::default()
    };
    ds.blend_constants = [0, 1, 2, 3].map(|i| f.cx(reg::CB_BLEND_RED + i));
    let dc = f.cx(reg::DB_DEPTH_CONTROL);
    let rc = f.cx(reg::DB_RENDER_CONTROL);
    let view = f.cx(reg::DB_DEPTH_VIEW);
    if let Some(d) = depth {
        if d.has_depth {
            let depth_clear = rc & 1 != 0;
            ds.depth_test = dc & 2 != 0;
            ds.depth_write = ds.depth_test && dc & 4 != 0 && view & (1 << 24) == 0 && !depth_clear;
            ds.depth_bounds_test = dc & 8 != 0;
            if ds.depth_bounds_test {
                ds.depth_bounds = [
                    f.cx(reg::DB_DEPTH_BOUNDS_MIN),
                    f.cx(reg::DB_DEPTH_BOUNDS_MAX),
                ];
            }
        }
        // The compare op is taken whether or not the test is on (`depth_compare_op = zfunc`).
        ds.depth_compare = ((dc >> 4) & 7) as u8;
        if d.has_stencil && dc & 1 != 0 {
            let sc = f.cx(reg::DB_STENCIL_CONTROL);
            let (m, mb) = (
                f.cx(reg::DB_STENCILREFMASK),
                f.cx(reg::DB_STENCILREFMASK_BF),
            );
            let disabled = rc & 2 != 0 || view & (1 << 25) != 0;
            let fw = if disabled { 0 } else { (m >> 16) & 0xff };
            let bw = if disabled { 0 } else { (mb >> 16) & 0xff };
            let front = stencil_face(
                (dc >> 8) & 7,
                [sc & 0xf, (sc >> 4) & 0xf, (sc >> 8) & 0xf],
                (m >> 24) & 0xff,
                (m >> 8) & 0xff,
                fw,
                m & 0xff,
            );
            let back = if dc & (1 << 7) != 0 {
                stencil_face(
                    (dc >> 20) & 7,
                    [(sc >> 12) & 0xf, (sc >> 16) & 0xf, (sc >> 20) & 0xf],
                    (mb >> 24) & 0xff,
                    (mb >> 8) & 0xff,
                    bw,
                    mb & 0xff,
                )
            } else {
                front
            };
            match (front, back) {
                (Some(fr), Some(bk)) => {
                    ds.stencil_test = true;
                    ds.stencil_front = fr;
                    ds.stencil_back = bk;
                }
                _ => notes.push(StateNote::Stencil),
            }
        }
    } else {
        ds.depth_compare = 0;
    }
    let _ = f.cx(reg::DB_Z_INFO);
    let mode = f.cx(reg::PA_SU_SC_MODE_CNTL);
    let cull_front = mode & 1 != 0;
    let cull_back = mode & 2 != 0;
    if !rect {
        ds.cull_mode = u8::from(cull_front) | (u8::from(cull_back) << 1);
    }
    ds.front_face = u8::from(mode & 4 != 0);
    let use_front = mode & (1 << 11) != 0 && !cull_front;
    let use_back = mode & (1 << 12) != 0 && !cull_back;
    ds.depth_bias_enable = use_front || use_back;
    if ds.depth_bias_enable {
        let base = reg::PA_SU_POLY_OFFSET_FRONT_SCALE + if use_front { 0 } else { 2 };
        let constant = bias_constant(
            fl(f, base + 1),
            f.cx(reg::PA_SU_POLY_OFFSET_DB_FMT_CNTL),
            depth.map_or(0, |d| d.key.view_format),
        );
        ds.depth_bias = [
            constant.to_bits(),
            f.cx(reg::PA_SU_POLY_OFFSET_CLAMP),
            (fl(f, base) / 16.0).to_bits(),
        ];
    }
    if facts.object_primitive_id {
        ds.object_id = Some(f.uc(reg::VGT_OBJECT_ID));
    }
    if facts.user_clip_planes != 0 {
        let n = (32 - facts.user_clip_planes.leading_zeros()) * 4;
        let before = out.words.len();
        out.words
            .extend((0..n).map(|i| f.cx(reg::PA_CL_UCP_0_X + i)));
        ds.clip_planes = Span32::since(&out.words, before);
    }
    ds
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regs(set: &[(u32, u32)]) -> RegFile {
        let mut r = RegFile::default();
        for &(o, v) in set {
            r.cx[o as usize] = v;
        }
        r
    }

    #[test]
    fn masks_and_mappings() {
        assert_eq!(apply_mask(0xe4, 0b1011), 0b1011);
        // BGRA storage of an RGBA export: physical 0 <- logical 2.
        assert_eq!(apply_mask(0xc6, 0b0001), 0b0100);
        let b = Blend::decode(4 | (5 << 8) | (1 << 30));
        assert_eq!(classify_blend(&b, 0xe4), BlendMapping::Direct);
        assert_eq!(classify_blend(&b, 0x24), BlendMapping::SourceAlpha);
    }

    #[test]
    fn polygon_modes_and_topology() {
        assert_eq!(polygon_mode(0, false, false), Some(vk::POLYGON_FILL));
        assert_eq!(
            polygon_mode(8 | (1 << 5) | (1 << 8), false, false),
            Some(vk::POLYGON_LINE)
        );
        assert_eq!(polygon_mode(8 | (1 << 5) | (2 << 8), false, false), None);
        assert_eq!(
            polygon_mode(8 | (1 << 5) | (2 << 8), true, false),
            Some(vk::POLYGON_FILL)
        );
        assert_eq!(topology(7), Some(vk::PATCH_LIST));
        assert_eq!(topology(0), None);
    }

    #[test]
    fn scissor_and_stencil() {
        let r = regs(&[
            (reg::PA_SC_SCREEN_SCISSOR_BR, (1440 << 16) | 2560),
            (reg::PA_SC_WINDOW_OFFSET, (10 << 16) | 20),
            (reg::PA_SC_WINDOW_SCISSOR_TL, 0x8000_0000),
            (reg::PA_SC_WINDOW_SCISSOR_TL + 1, (1000 << 16) | 2000),
            (reg::PA_SC_GENERIC_SCISSOR_TL, (5 << 16) | 5),
            (reg::PA_SC_GENERIC_SCISSOR_TL + 1, (55 << 16) | 105),
            (reg::PA_SC_CLIPRECT_RULE, 0xffff),
        ]);
        assert_eq!(
            final_scissor(&r, (2560, 1440), 0),
            Sc {
                l: 25,
                t: 15,
                r: 125,
                b: 65
            }
        );
        assert_eq!(clip_rule_mask(0xaaaa), Some(1));
        let s = stencil_face(7, [0, 3, 0], 0, 0xff, 0xff, 0x80).unwrap();
        assert_eq!((s.pass_op, s.reference), (vk::STENCIL_REPLACE, 0x80));
        assert_eq!(bias_constant(3.0, (-24i8) as u8 as u32, 129), 3.0);
    }

    #[test]
    fn no_attachments_without_pixel_stage() {
        let r = RegFile::default();
        let d = DrawRecord {
            packet: 0,
            kind: DrawKind::IndexAuto { vertex_count: 3 },
            initiator: 0,
            snapshot: Default::default(),
            user_data: Default::default(),
            instances: 1,
            index_type: 0,
            index_base: 0,
            index_buffer_size: 0,
            color_slots: 0,
        };
        let mut out = ResolvedSegment::default();
        let mut notes = Vec::new();
        let st = draw_state(
            &r,
            &d,
            &DrawFacts::default(),
            ModuleOutputs::default(),
            &crate::derive::HostConfig::default(),
            &mut out,
            &mut notes,
        );
        assert_eq!(st.colors.len, 0);
        assert!(st.depth.is_none());
        assert_eq!(st.msaa_samples, 1);
        assert_eq!(out.viewports.len(), 1);
    }

    #[test]
    fn z16_stencil_target_takes_the_host_format() {
        use ash::vk::Format as F;
        // DB_Z_INFO (0x10) Z16, DB_STENCIL_INFO (0x11) S8, depth test on.
        let r = regs(&[(0x10, 1), (0x11, 1), (reg::DB_DEPTH_CONTROL, 2)]);
        for (host, aspects) in [
            (F::D16_UNORM_S8_UINT, (true, true)),
            (F::D24_UNORM_S8_UINT, (true, true)),
        ] {
            let d = depth_target(&r, host, &mut Vec::new()).unwrap();
            assert_eq!(d.key.view_format, host.as_raw());
            assert_eq!((d.key.has_depth_aspect, d.key.has_stencil_aspect), aspects);
        }
        // Without stencil: D16 whatever the host takes for Z16 with S8.
        let r = regs(&[(0x10, 1), (reg::DB_DEPTH_CONTROL, 2)]);
        let d = depth_target(&r, F::D24_UNORM_S8_UINT, &mut Vec::new()).unwrap();
        assert_eq!(d.key.view_format, F::D16_UNORM.as_raw());
    }
}
