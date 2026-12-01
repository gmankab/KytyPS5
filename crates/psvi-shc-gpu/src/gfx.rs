//! Pixel-module differential draws (shc-gpu-pixel-diff): a reference pixel module and the Rust
//! module of the same recipe, each drawn into the same offscreen targets on identical synthetic
//! inputs, the images compared byte for byte.
//!
//! The vertex stage is synthetic, not the title's: the stored vertex modules fetch their
//! positions from buffers, and the deterministic buffer contents ([`crate::data`], small integers)
//! read as floats put every vertex at the origin, so nothing would be drawn. [`vertex_glsl`] writes
//! a full-screen triangle whose outputs match the pixel module's located inputs (same location,
//! component, type and interpolation) and carry a different gradient per input, so every
//! covered pixel gets distinct inputs. Every colour output is drawn into an RGBA32F target
//! (no clamping or rounding by the attachment format: the comparison sees the shader's values).
//!
//! This module is the CPU part (GLSL text, target formats, the comparison); the device part is
//! [`crate::run::Gpu::draw`].

use crate::reflect::{Interface, Reflection, Scalar};

/// Extent of the offscreen targets.
pub const EXTENT: (u32, u32) = (64, 64);
/// Clear value of every target (RGBA32F): a value no shader output is likely to produce, so the
/// covered-pixel count shows whether the draw reached the target.
pub const CLEAR: [f32; 4] = [-1234.5, 2345.25, -3456.125, 4567.0];
/// Bytes per pixel of the targets.
pub const BPP: usize = 16;

/// The GLSL vertex shader for a pixel module's located inputs, or why there is none.
pub fn vertex_glsl(inputs: &[Interface]) -> Result<String, String> {
    let mut decl = String::new();
    let mut body = String::new();
    for (k, i) in inputs.iter().enumerate() {
        if i.per_vertex {
            return Err(format!("location {}: per-vertex input (barycentric) not driven", i.location));
        }
        if i.array != 0 {
            return Err(format!("location {}: array input not driven", i.location));
        }
        let (base, width) = match i.scalar {
            Scalar::Float(w) => ("float", w),
            Scalar::Int(w) => ("int", w),
            Scalar::Uint(w) => ("uint", w),
        };
        if width != 32 {
            return Err(format!("location {}: {width}-bit input not driven", i.location));
        }
        let ty = match (base, i.comps) {
            (b, 1) => b.to_string(),
            ("float", n) => format!("vec{n}"),
            ("int", n) => format!("ivec{n}"),
            (_, n) => format!("uvec{n}"),
        };
        // Integers are always flat; floats keep the pixel module's interpolation.
        let mut quals = Vec::new();
        if i.flat || base != "float" {
            quals.push("flat");
        } else if i.no_perspective {
            quals.push("noperspective");
        }
        if i.centroid {
            quals.push("centroid");
        }
        if i.sample {
            quals.push("sample");
        }
        let name = format!("o{k}");
        let q: String = quals.iter().map(|q| format!("{q} ")).collect();
        decl.push_str(&format!("layout(location = {}, component = {}) {q}out {ty} {name};\n", i.location, i.component));
        // A gradient per input: x, y and two constants that differ by location and component.
        let seed = i.location * 4 + i.component;
        let parts = [
            "p.x".to_string(),
            "p.y".to_string(),
            format!("{:.4}", 0.125 + seed as f32 * 0.0625),
            format!("{:.4}", 1.0 - seed as f32 * 0.03125),
        ];
        let value = if base == "float" {
            let v: Vec<&str> = parts.iter().take(i.comps as usize).map(String::as_str).collect();
            format!("{ty}({})", v.join(", "))
        } else {
            // Small integers that differ by vertex and input (no trip counts from large values).
            let v: Vec<String> = (0..i.comps).map(|c| format!("int(gl_VertexIndex) + {}", seed + c)).collect();
            format!("{ty}({})", v.join(", "))
        };
        body.push_str(&format!("    {name} = {value};\n"));
    }
    Ok(format!(
        "#version 450\n{decl}void main() {{\n    \
         vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));\n    \
         gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n{body}}}\n"
    ))
}

/// Colour attachments for a pixel module's outputs: one RGBA32F target per location up to the
/// highest (locations without an output keep the clear value), or why the module is not drawn.
pub fn target_count(r: &Reflection) -> Result<u32, String> {
    if r.unreadable_io != 0 {
        return Err(format!("{} stage inputs/outputs of an unread type", r.unreadable_io));
    }
    let mut n = 0;
    for o in &r.outputs {
        match o.scalar {
            Scalar::Float(32) => {}
            s => return Err(format!("output location {}: {s:?} (RGBA32F targets only)", o.location)),
        }
        if o.array != 0 {
            return Err(format!("output location {}: array output", o.location));
        }
        n = n.max(o.location + 1);
    }
    if n == 0 {
        return Err("no colour output".into());
    }
    if n > 8 {
        return Err(format!("{n} colour attachments"));
    }
    Ok(n)
}

/// The interface the Rust module must share with the reference to be drawn in its place.
pub fn interface_mismatch(reference: &Reflection, ours: &Reflection) -> Option<String> {
    if reference.inputs != ours.inputs {
        return Some(format!("inputs differ: reference {:?} vs rust {:?}", reference.inputs, ours.inputs));
    }
    if reference.outputs != ours.outputs {
        return Some(format!("outputs differ: reference {:?} vs rust {:?}", reference.outputs, ours.outputs));
    }
    None
}

/// The result of one differential draw.
#[derive(Clone, Debug, PartialEq)]
pub enum DrawOutcome {
    /// Every target byte-equal; `covered` pixels (of `pixels`) changed from the clear value in at
    /// least one target.
    Equal {
        covered: u64,
        pixels: u64,
    },
    /// Nothing drawn by either module: the comparison says nothing.
    NothingDrawn,
    /// First differing pixel (target, x, y) with both RGBA values, the differing pixel count, and
    /// the largest component difference over all of them, absolute and relative to the
    /// reference (`max(|ref|, 1e-6)`); a NaN on one side only counts as infinite.
    Different {
        target: usize,
        x: u32,
        y: u32,
        reference: [f32; 4],
        rust: [f32; 4],
        pixels_differing: u64,
        max_abs: f32,
        max_rel: f32,
    },
    NondeterministicRef {
        target: usize,
        x: u32,
        y: u32,
    },
    NondeterministicRust {
        target: usize,
        x: u32,
        y: u32,
    },
}

impl std::fmt::Display for DrawOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Equal { covered, pixels } => write!(f, "equal\tcovered {covered} of {pixels} pixels"),
            Self::NothingDrawn => write!(f, "nothing-drawn\tno pixel left the clear value"),
            Self::Different { target, x, y, reference, rust, pixels_differing, max_abs, max_rel } => write!(
                f,
                "different\ttarget {target} first at ({x},{y}) reference {reference:?} rust {rust:?}; {pixels_differing} pixels differ, max abs {max_abs:e} max rel {max_rel:e}"
            ),
            Self::NondeterministicRef { target, x, y } => {
                write!(f, "nondeterministic-reference\ttarget {target} at ({x},{y})")
            }
            Self::NondeterministicRust { target, x, y } => {
                write!(f, "nondeterministic-rust\ttarget {target} at ({x},{y})")
            }
        }
    }
}

/// Absolute and relative difference of two components (a NaN on one side only: infinite).
fn component_diff(r: f32, o: f32) -> (f32, f32) {
    if r.to_bits() == o.to_bits() || (r.is_nan() && o.is_nan()) {
        return (0.0, 0.0);
    }
    let abs = (r - o).abs();
    if abs.is_nan() {
        return (f32::INFINITY, f32::INFINITY);
    }
    (abs, abs / r.abs().max(1e-6))
}

fn pixel(img: &[u8], i: usize) -> [f32; 4] {
    let mut v = [0f32; 4];
    for (c, x) in v.iter_mut().enumerate() {
        let o = i * BPP + c * 4;
        *x = img.get(o..o + 4).map_or(f32::NAN, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    v
}

fn first_pixel_diff(a: &[Vec<u8>], b: &[Vec<u8>], width: u32) -> Option<(usize, u32, u32, usize)> {
    for (t, (x, y)) in a.iter().zip(b).enumerate() {
        if x.len() != y.len() {
            return Some((t, 0, 0, 0));
        }
        if let Some(p) = x.chunks(BPP).zip(y.chunks(BPP)).position(|(p, q)| p != q) {
            return Some((t, p as u32 % width, p as u32 / width, p));
        }
    }
    None
}

/// Compares the targets of two reference draws and two Rust draws (each a list of RGBA32F
/// images of `width` pixels per row): determinism of each module first, then reference vs Rust.
#[must_use]
pub fn compare(r1: &[Vec<u8>], r2: &[Vec<u8>], o1: &[Vec<u8>], o2: &[Vec<u8>], width: u32) -> DrawOutcome {
    if let Some((target, x, y, _)) = first_pixel_diff(r1, r2, width) {
        return DrawOutcome::NondeterministicRef { target, x, y };
    }
    if let Some((target, x, y, _)) = first_pixel_diff(o1, o2, width) {
        return DrawOutcome::NondeterministicRust { target, x, y };
    }
    let clear: Vec<u8> = CLEAR.iter().flat_map(|f| f.to_le_bytes()).collect();
    let pixels = r1.first().map_or(0, |t| (t.len() / BPP) as u64);
    if let Some((target, x, y, i)) = first_pixel_diff(r1, o1, width) {
        let (mut pixels_differing, mut max_abs, mut max_rel) = (0u64, 0f32, 0f32);
        for (p, q) in r1.iter().zip(o1) {
            for k in 0..p.len().min(q.len()) / BPP {
                if p[k * BPP..(k + 1) * BPP] != q[k * BPP..(k + 1) * BPP] {
                    pixels_differing += 1;
                    for (r, o) in pixel(p, k).into_iter().zip(pixel(q, k)) {
                        let (a, rel) = component_diff(r, o);
                        max_abs = max_abs.max(a);
                        max_rel = max_rel.max(rel);
                    }
                }
            }
        }
        return DrawOutcome::Different {
            target,
            x,
            y,
            reference: pixel(&r1[target], i),
            rust: pixel(&o1[target], i),
            pixels_differing,
            max_abs,
            max_rel,
        };
    }
    let covered = (0..pixels as usize)
        .filter(|&i| r1.iter().any(|t| t.get(i * BPP..(i + 1) * BPP).is_some_and(|p| p != clear.as_slice())))
        .count() as u64;
    if covered == 0 {
        return DrawOutcome::NothingDrawn;
    }
    DrawOutcome::Equal { covered, pixels }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn io(location: u32, component: u32, scalar: Scalar, comps: u32) -> Interface {
        Interface {
            location,
            component,
            scalar,
            comps,
            array: 0,
            flat: false,
            no_perspective: false,
            centroid: false,
            sample: false,
            per_vertex: false,
        }
    }

    #[test]
    fn vertex_shader_matches_the_inputs() {
        let g = vertex_glsl(&[
            io(0, 0, Scalar::Float(32), 4),
            Interface { no_perspective: true, ..io(1, 0, Scalar::Float(32), 2) },
            io(1, 2, Scalar::Uint(32), 1),
        ])
        .unwrap();
        assert!(g.contains("layout(location = 0, component = 0) out vec4 o0;"), "{g}");
        assert!(g.contains("layout(location = 1, component = 0) noperspective out vec2 o1;"), "{g}");
        // Integers are flat whatever the module says.
        assert!(g.contains("layout(location = 1, component = 2) flat out uint o2;"), "{g}");
        assert!(g.contains("o0 = vec4(p.x, p.y, 0.1250, 1.0000);"), "{g}");
        assert!(g.contains("o1 = vec2(p.x, p.y);"), "{g}");
        assert!(g.contains("o2 = uint(int(gl_VertexIndex) + 6);"), "{g}");
        assert!(g.contains("gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);"));
    }

    #[test]
    fn inputs_that_are_not_driven() {
        assert!(vertex_glsl(&[Interface { per_vertex: true, ..io(0, 0, Scalar::Float(32), 1) }]).is_err());
        assert!(vertex_glsl(&[Interface { array: 2, ..io(0, 0, Scalar::Float(32), 1) }]).is_err());
        assert!(vertex_glsl(&[io(0, 0, Scalar::Float(16), 2)]).is_err());
        assert!(vertex_glsl(&[]).unwrap().contains("void main()"));
    }

    #[test]
    fn targets_from_outputs() {
        let mut r = Reflection {
            outputs: vec![io(0, 0, Scalar::Float(32), 4), io(2, 0, Scalar::Float(32), 2)],
            ..Default::default()
        };
        assert_eq!(target_count(&r), Ok(3));
        r.outputs.push(io(3, 0, Scalar::Uint(32), 1));
        assert!(target_count(&r).is_err());
        assert!(target_count(&Reflection::default()).is_err());
    }

    fn image(px: &[[f32; 4]]) -> Vec<u8> {
        px.iter().flat_map(|p| p.iter().flat_map(|f| f.to_le_bytes())).collect()
    }

    #[test]
    fn component_differences() {
        assert_eq!(component_diff(1.0, 1.0), (0.0, 0.0));
        assert_eq!(component_diff(f32::NAN, f32::NAN), (0.0, 0.0));
        assert_eq!(component_diff(2.0, 2.5), (0.5, 0.25));
        // A zero reference: relative to 1e-6.
        let (a, r) = component_diff(0.0, 1e-6);
        assert_eq!(a, 1e-6);
        assert!((r - 1.0).abs() < 1e-6);
        assert_eq!(component_diff(1.0, f32::NAN), (f32::INFINITY, f32::INFINITY));
    }

    #[test]
    fn comparison_outcomes() {
        let a = vec![image(&[CLEAR, [1.0, 2.0, 3.0, 4.0], CLEAR, CLEAR])];
        let b = vec![image(&[CLEAR, [1.0, 2.0, 3.5, 4.0], CLEAR, [0.0; 4]])];
        let blank = vec![image(&[CLEAR; 4])];
        assert_eq!(compare(&a, &a, &a, &a, 2), DrawOutcome::Equal { covered: 1, pixels: 4 });
        assert_eq!(compare(&blank, &blank, &blank, &blank, 2), DrawOutcome::NothingDrawn);
        assert_eq!(
            compare(&a, &a, &b, &b, 2),
            DrawOutcome::Different {
                target: 0,
                x: 1,
                y: 0,
                reference: [1.0, 2.0, 3.0, 4.0],
                rust: [1.0, 2.0, 3.5, 4.0],
                pixels_differing: 2,
                // pixel 3: clear value vs 0.0 (the largest gap); pixel 1: 3.0 vs 3.5.
                max_abs: 4567.0,
                max_rel: 1.0,
            }
        );
        let n = vec![image(&[[f32::NAN, 0.0, 0.0, 1.0]])];
        let z = vec![image(&[[0.0, 0.0, 0.0, 1.0]])];
        match compare(&n, &n, &z, &z, 1) {
            DrawOutcome::Different { max_abs, max_rel, .. } => {
                assert!(max_abs.is_infinite() && max_rel.is_infinite());
            }
            o => panic!("{o:?}"),
        }
        assert_eq!(compare(&a, &b, &a, &a, 2), DrawOutcome::NondeterministicRef { target: 0, x: 1, y: 0 });
        assert_eq!(compare(&a, &a, &a, &b, 2), DrawOutcome::NondeterministicRust { target: 0, x: 1, y: 0 });
    }
}
