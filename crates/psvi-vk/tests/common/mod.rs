//! Shared test harness: lavapipe-only contexts with validation, CPU golden rasteriser.
#![allow(dead_code)]

use psvi_vk::{Context, ContextConfig, DevicePolicy};

pub const LAVAPIPE_ICD: &str = "/usr/share/vulkan/icd.d/lvp_icd.json";

/// A context on lavapipe with validation enabled, or `None` (skip) when the process was not
/// started with `VK_DRIVER_FILES` pointing at the lavapipe ICD. Tests never create an instance
/// without it, so the real GPU driver is never even loaded.
pub fn gpu_context(test: &str) -> Option<Context> {
    let icd = std::env::var("VK_DRIVER_FILES").unwrap_or_default();
    if !icd.contains("lvp_icd") {
        eprintln!(
            "SKIP {test}: set VK_DRIVER_FILES={LAVAPIPE_ICD} to run GPU tests (lavapipe only)"
        );
        return None;
    }
    assert!(
        std::env::var("PSVI_ALLOW_REAL_GPU").is_err(),
        "tests must never run with PSVI_ALLOW_REAL_GPU"
    );
    let ctx = Context::new(&ContextConfig {
        app_name: format!("psvi-vk-test-{test}"),
        policy: DevicePolicy::CpuOnly,
        validation: true,
        print_validation: true,
        sync_validation: true,
    })
    .expect("context on lavapipe");
    assert!(ctx.caps().is_cpu, "selected device must be a CPU device");
    Some(ctx)
}

/// Fails the test if validation reported any error.
pub fn assert_clean(ctx: &Context) {
    let v = ctx.validation();
    assert_eq!(v.error_count(), 0, "validation errors: {:#?}", v.messages());
}

/// SPIR-V of a test shader compiled by build.rs; `None` if glslc was not available.
pub fn spirv(bytes: &'static [u8], test: &str) -> Option<&'static [u8]> {
    if bytes.is_empty() {
        eprintln!("SKIP {test}: test shaders not compiled (glslc missing)");
        None
    } else {
        Some(bytes)
    }
}

#[macro_export]
macro_rules! shader {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")) as &'static [u8]
    };
}

/// A triangle in integer pixel coordinates.
pub type Tri = [(i32, i32); 3];

/// Twice the edge function at the centre of pixel (px, py): sign tells the side, 0 = on the edge.
fn edge2(a: (i32, i32), b: (i32, i32), px: i32, py: i32) -> i64 {
    // Centre = (px + 0.5, py + 0.5); doubled: (2px + 1, 2py + 1); vertices doubled too.
    let (ax, ay, bx, by) = (
        2 * a.0 as i64,
        2 * a.1 as i64,
        2 * b.0 as i64,
        2 * b.1 as i64,
    );
    let (cx, cy) = (2 * px as i64 + 1, 2 * py as i64 + 1);
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

/// Whether the triangle is non-degenerate and no pixel centre lies exactly on an edge (so the
/// result does not depend on the fill rule).
pub fn unambiguous(t: &Tri, w: i32, h: i32) -> bool {
    let (a, b, c) = (t[0], t[1], t[2]);
    let area =
        ((b.0 - a.0) as i64) * ((c.1 - a.1) as i64) - ((b.1 - a.1) as i64) * ((c.0 - a.0) as i64);
    if area == 0 {
        return false;
    }
    for py in 0..h {
        for px in 0..w {
            for k in 0..3 {
                if edge2(t[k], t[(k + 1) % 3], px, py) == 0 {
                    return false;
                }
            }
        }
    }
    true
}

/// Coverage of pixel centres (either winding).
pub fn covers(t: &Tri, px: i32, py: i32) -> bool {
    let e: [i64; 3] = std::array::from_fn(|k| edge2(t[k], t[(k + 1) % 3], px, py));
    (e[0] > 0 && e[1] > 0 && e[2] > 0) || (e[0] < 0 && e[1] < 0 && e[2] < 0)
}

/// Paints triangles in order over a clear colour; RGBA8 output.
pub fn golden(w: u32, h: u32, clear: [u8; 4], tris: &[(Tri, [u8; 4])]) -> Vec<u8> {
    let mut img = vec![0u8; (w * h * 4) as usize];
    for py in 0..h as i32 {
        for px in 0..w as i32 {
            let mut c = clear;
            for (t, col) in tris {
                if covers(t, px, py) {
                    c = *col;
                }
            }
            let o = ((py as u32 * w + px as u32) * 4) as usize;
            img[o..o + 4].copy_from_slice(&c);
        }
    }
    img
}

/// NDC positions (x, y) of a pixel-space triangle for a w x h viewport, as little-endian f32 bytes.
pub fn tri_ndc_bytes(t: &Tri, w: u32, h: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(24);
    for &(x, y) in t {
        let nx = x as f32 * 2.0 / w as f32 - 1.0;
        let ny = y as f32 * 2.0 / h as f32 - 1.0;
        v.extend_from_slice(&nx.to_le_bytes());
        v.extend_from_slice(&ny.to_le_bytes());
    }
    v
}

/// Deterministic generator of unambiguous triangles.
pub fn gen_tris(n: usize, w: i32, h: i32, seed: u64) -> Vec<Tri> {
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut out = Vec::new();
    while out.len() < n {
        let t: Tri = std::array::from_fn(|_| {
            (
                (next() % (w as u64 + 1)) as i32,
                (next() % (h as u64 + 1)) as i32,
            )
        });
        if unambiguous(&t, w, h) {
            out.push(t);
        }
    }
    out
}

pub fn pack_color(c: [u8; 4]) -> u32 {
    u32::from_le_bytes(c)
}
