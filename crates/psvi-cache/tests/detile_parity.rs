//! Parity of the Rust CPU detiler with the reference emulator's GPU detiling shaders (run on
//! lavapipe): same random tiled bytes in, byte-identical linear bytes out, for every mode,
//! element size, texel footprint and dimension class; and the same for the tiling direction.

mod common;

use common::*;
use psvi_cache::gpu_detile::GpuDetiler;
use psvi_detile::*;
use std::time::Instant;

const CLASSES: &[(&str, bool, u32, u32, u32, u32, u32)] = &[
    ("2d-odd", false, 37, 19, 1, 1, 1),
    ("2d-mips", false, 300, 170, 1, 9, 1),
    ("2d-pow2-mips", false, 256, 256, 1, 9, 1),
    ("2d-array", false, 64, 48, 1, 4, 5),
    ("cube", false, 32, 32, 1, 6, 6),
    ("3d", true, 40, 24, 9, 4, 1),
    ("3d-pow2", true, 32, 32, 32, 6, 1),
];

#[test]
fn cpu_matches_reference_shaders() {
    let Some(ctx) = gpu_context("detile_parity") else {
        return;
    };
    if !psvi_cache::gpu_detile::shaders_available() {
        eprintln!("SKIP: shaders not compiled");
        return;
    }
    let gpu = GpuDetiler::new(&ctx).unwrap();
    let cpu = CpuDetiler::default();
    let mut rng = Rng(11);
    let mut failures = Vec::new();
    let mut matrix: std::collections::BTreeMap<String, (u32, u32)> = Default::default();
    for mode in Mode::ALL {
        if mode == Mode::Linear {
            continue;
        }
        for bpe in [1u32, 2, 4, 8, 16] {
            for texel in [1u32, 4] {
                if texel == 4 && !(bpe == 8 || bpe == 16) {
                    continue;
                }
                for &(name, volume, w, h, d, levels, layers) in CLASSES {
                    let desc = SurfaceDesc {
                        element_bytes: bpe,
                        texel_dim: texel,
                        mode,
                        volume,
                        width: w,
                        height: h,
                        depth: d,
                        levels,
                        layers,
                        samples: 1,
                    };
                    let Ok(layout) = surface_layout(&desc) else {
                        continue;
                    };
                    let lin = layout.linear().size as usize;
                    let mut tiled = vec![0u8; layout.total_size as usize];
                    rng.fill(&mut tiled);
                    let mut a = vec![0u8; lin];
                    let mut b = vec![0u8; lin];
                    cpu.detile(&layout, &tiled, &mut a).unwrap();
                    gpu.detile(&layout, &tiled, &mut b).unwrap();
                    let mut ok = a == b;
                    // Tiling direction: CPU tile vs shader tile of the same linear data.
                    let mut ta = tiled.clone();
                    let mut tb = tiled.clone();
                    cpu.tile(&layout, &a, &mut ta).unwrap();
                    gpu.tile(&layout, &a, &mut tb).unwrap();
                    ok &= ta == tb;
                    let key = format!("{mode:?} bpe{bpe}{}", if texel == 4 { " BC" } else { "" });
                    let e = matrix.entry(key).or_default();
                    if ok {
                        e.0 += 1;
                    } else {
                        e.1 += 1;
                        let first = a.iter().zip(&b).position(|(x, y)| x != y);
                        failures.push(format!("{mode:?} bpe {bpe} texel {texel} {name}: first linear diff at {first:?}"));
                    }
                }
            }
        }
    }
    eprintln!("parity matrix (mode x element class: classes passed / failed):");
    for (k, (p, f)) in &matrix {
        eprintln!("  {k:<28} {p} pass {f} fail");
    }
    // Relative timing, lavapipe (CPU) vs Rust CPU, one 2048x2048 32-bit Standard64KB surface.
    let layout = surface_layout(&SurfaceDesc::new_2d(
        4,
        1,
        Mode::Standard64KB,
        2048,
        2048,
        1,
        1,
    ))
    .unwrap();
    let mut tiled = vec![0u8; layout.total_size as usize];
    rng.fill(&mut tiled);
    let mut out = vec![0u8; layout.linear().size as usize];
    let t = Instant::now();
    for _ in 0..3 {
        cpu.detile(&layout, &tiled, &mut out).unwrap();
    }
    let cpu_ms = t.elapsed().as_secs_f64() * 1000.0 / 3.0;
    let t1 = CpuDetiler { threads: 1 };
    let t = Instant::now();
    t1.detile(&layout, &tiled, &mut out).unwrap();
    let cpu1_ms = t.elapsed().as_secs_f64() * 1000.0;
    gpu.detile(&layout, &tiled, &mut out).unwrap();
    let t = Instant::now();
    gpu.detile(&layout, &tiled, &mut out).unwrap();
    let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "timing 4 MP 32-bit Standard64KB: CPU {:.2} ms ({} threads), CPU 1 thread {:.2} ms, shaders on lavapipe {:.2} ms (incl. buffer setup, submit, wait)",
        cpu_ms, cpu.threads, cpu1_ms, gpu_ms
    );
    drop(gpu);
    assert_clean(&ctx);
    assert!(
        failures.is_empty(),
        "parity failures:\n{}",
        failures.join("\n")
    );
}
