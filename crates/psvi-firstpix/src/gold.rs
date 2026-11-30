//! Golden data of the trace: the pass, its target images (expected result) and the start state
//! of each target (the one adapter to psvi-trace's gold index).

use psvi_trace::Trace;
use psvi_trace::gold::{
    Aspect, DataStatus, GoldenPass, GoldenTarget, ImageQuery, PassKind, Role, TexelLayout,
};

/// Where a start image came from.
#[derive(Clone, Debug)]
pub enum StartSource {
    /// The same target's image at the end of an earlier golden pass.
    Pass(u32),
    /// The GPU-state image at the frame start.
    GpuState { address: u64 },
    /// Nothing known: the contents are undefined (cleared to zero).
    Undefined,
}

/// Texel data of a target in host format, tightly packed.
pub struct Texels<'t> {
    pub format: u32,
    pub layout: TexelLayout,
    pub bytes: &'t [u8],
}

pub fn pass(trace: &Trace, n: u32) -> Option<&GoldenPass> {
    trace
        .gold()
        .passes()
        .iter()
        .find(|p| p.pass == n && p.kind == PassKind::Pass)
}

/// The targets of a pass that can be compared (readable, not the display).
pub fn targets(p: &GoldenPass) -> Vec<GoldenTarget> {
    p.targets
        .iter()
        .filter(|t| t.status == DataStatus::Ok && t.role != Role::Display && t.data.is_some())
        .copied()
        .collect()
}

pub fn expected<'t>(trace: &'t Trace, t: &GoldenTarget) -> Option<Texels<'t>> {
    Some(Texels {
        format: t.format,
        layout: t.layout,
        bytes: trace.golden_bytes(&t.data)?,
    })
}

fn same_target(a: &GoldenTarget, b: &GoldenTarget) -> bool {
    a.role == b.role
        && a.aspect == b.aspect
        && a.guest_address == b.guest_address
        && a.format == b.format
        && a.layout.width == b.layout.width
        && a.layout.height == b.layout.height
        && a.layout.level == b.layout.level
        && a.layout.base_layer == b.layout.base_layer
}

/// The contents of `t` at the start of pass `n`: the latest earlier golden image of the same
/// target, else the GPU-state image at the frame start with the same address, format and size.
///
/// `frame_mode`: only the frame-start GPU state counts (no golden pass images).
pub fn start<'t>(
    trace: &'t Trace,
    n: u32,
    t: &GoldenTarget,
    frame_mode: bool,
) -> (StartSource, Option<Texels<'t>>) {
    let passes = trace.gold().passes();
    for p in passes
        .iter()
        .rev()
        .filter(|p| p.pass < n && p.kind == PassKind::Pass && !frame_mode)
    {
        if let Some(e) = p
            .targets
            .iter()
            .find(|e| same_target(e, t) && e.status == DataStatus::Ok && e.data.is_some())
            && let Some(bytes) = trace.golden_bytes(&e.data)
        {
            return (
                StartSource::Pass(p.pass),
                Some(Texels {
                    format: e.format,
                    layout: e.layout,
                    bytes,
                }),
            );
        }
    }
    let addr = if t.aspect == Aspect::Stencil && t.stencil_address != 0 {
        t.stencil_address
    } else {
        t.guest_address
    };
    let q = ImageQuery {
        width: Some(t.layout.width),
        height: Some(t.layout.height),
        ..Default::default()
    };
    for m in trace.gold().lookup(t.guest_address, &q) {
        if !m.mismatches.is_empty() {
            continue;
        }
        let img = &trace.gold().gpu_images()[m.index];
        if img.backing.format != t.format {
            continue;
        }
        if let Some(s) = img.subresource(t.aspect, t.layout.level, t.layout.base_layer)
            && s.status == DataStatus::Ok
            && s.layout.width == t.layout.width
            && s.layout.height == t.layout.height
            && let Some(all) = trace.gpu_state_bytes(&s.data)
        {
            // One layer of a subresource record spanning several: the layers are stored one
            // after the other, each `bytes / layers` long.
            let layers = s.layout.layers.max(1) as usize;
            let k = (t.layout.base_layer - s.layout.base_layer) as usize;
            let per = all.len() / layers;
            let (bytes, layout) = if layers > 1 && per > 0 {
                let mut l = s.layout;
                l.base_layer = t.layout.base_layer;
                l.layers = 1;
                (&all[k * per..(k + 1) * per], l)
            } else {
                (all, s.layout)
            };
            return (
                StartSource::GpuState { address: addr },
                Some(Texels {
                    format: img.backing.format,
                    layout,
                    bytes,
                }),
            );
        }
    }
    (StartSource::Undefined, None)
}
