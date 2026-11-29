//! Generic offline corpus sweep over a KytyPS5 `.recipes` file.
//!
//! GPL-2.0-only. Reads ZSTD-framed `RecipeRecord::Code` entries directly in pure Rust, decodes,
//! translates, plans, and emits SPIR-V (v0 and v1) for every guest shader program, and prints a
//! [`psvi_shc::CoverageReport`] plus top failure reasons.
//!
//! Usage: `cargo run --release -p psvi-shc --example corpus_sweep -- <path/to/file.recipes>`

#![forbid(unsafe_code)]

use psvi_shc::decode::decode_program;
use psvi_shc::ir::{ComputeMeta, LayoutVersion, SafeReason, Stage};
use psvi_shc::plan::{GuestRead, WalkScratch};
use psvi_shc::spirv::verify_spirv_structure;
use psvi_shc::{CoverageReport, Error, ShaderCompiler, TranslateInput};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;
use xxhash_rust::xxh3::xxh3_64;

struct ZeroGuestMem;
impl GuestRead for ZeroGuestMem {
    fn read_dwords(&self, _address: u64, out: &mut [u32]) -> bool {
        out.fill(0);
        true
    }
}

const RECIPE_MAGIC: u64 = 0x3150_4352_5954_4b59; // "YKTYRCP1"

fn read_u8(buf: &[u8], off: &mut usize) -> Option<u8> {
    let v = *buf.get(*off)?;
    *off += 1;
    Some(v)
}

fn read_u32(buf: &[u8], off: &mut usize) -> Option<u32> {
    let b = buf.get(*off..*off + 4)?;
    *off += 4;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_u64(buf: &[u8], off: &mut usize) -> Option<u64> {
    let b = buf.get(*off..*off + 8)?;
    *off += 8;
    Some(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn read_u32_vec(buf: &[u8], off: &mut usize) -> Option<Vec<u32>> {
    let count = read_u32(buf, off)? as usize;
    let byte_len = count.checked_mul(4)?;
    let slice = buf.get(*off..*off + byte_len)?;
    *off += byte_len;
    let mut out = Vec::with_capacity(count);
    for c in slice.chunks_exact(4) {
        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Some(out)
}

fn map_stage(raw: u32) -> Stage {
    // KytyPS5 ShaderType enum: 0=Unknown, 1=Vertex, 2=Pixel, 3=Compute, 4=Geometry, 5=Hull, 6=Domain
    match raw {
        1 => Stage::Vertex,
        2 => Stage::Pixel,
        3 => Stage::Compute,
        _ => Stage::Compute,
    }
}

fn main() {
    let Some(path) = env::args().nth(1) else {
        eprintln!("Usage: corpus_sweep <path/to/file.recipes>");
        process::exit(2);
    };
    let bytes = fs::read(&path).unwrap_or_else(|e| {
        eprintln!("failed to read {path}: {e}");
        process::exit(1);
    });
    if bytes.len() < 8 {
        eprintln!("file too short");
        process::exit(1);
    }
    let mut off = 0usize;
    let magic = read_u64(&bytes, &mut off).unwrap();
    if magic != RECIPE_MAGIC {
        eprintln!("unexpected magic {magic:#018x} (expected {RECIPE_MAGIC:#018x})");
        process::exit(1);
    }

    let comp_v0 = ShaderCompiler::with_layout(LayoutVersion::V0);
    let comp_v1 = ShaderCompiler::with_layout(LayoutVersion::V1);
    let gpu_ctx = if env::var("PSVI_ALLOW_REAL_GPU").ok().as_deref() == Some("1") {
        psvi_vk::Context::new(&psvi_vk::ContextConfig {
            app_name: "psvi-shc-corpus-sweep".into(),
            policy: psvi_vk::DevicePolicy::RealGpuIfAllowed,
            validation: false,
            print_validation: false,
            sync_validation: false,
        })
        .ok()
    } else {
        None
    };
    let mut report = CoverageReport::default();
    let mut decoded_ok = 0usize;
    let mut v1_ok = 0usize;
    let mut gpu_mod_ok = 0usize;
    let mut gpu_mod_err = 0usize;
    let mut total_rust_spirv_words = 0usize;
    let mut total_rust_v1_words = 0usize;
    let mut sample_plans = Vec::new();
    let t_start = Instant::now();
    let mut frames_total = 0usize;
    let mut code_records = 0usize;
    let mut variant_records = 0usize;
    let mut pipeline_records = 0usize;
    let mut decode_errors: BTreeMap<String, usize> = BTreeMap::new();

    while off + 16 <= bytes.len() {
        let compressed_size = read_u32(&bytes, &mut off).unwrap() as usize;
        let raw_size = read_u32(&bytes, &mut off).unwrap() as usize;
        let checksum = read_u64(&bytes, &mut off).unwrap();
        if off + compressed_size > bytes.len() {
            break;
        }
        let compressed = &bytes[off..off + compressed_size];
        off += compressed_size;
        if xxh3_64(compressed) != checksum {
            eprintln!("frame {frames_total}: checksum mismatch, stopping");
            break;
        }
        let raw = match zstd::bulk::decompress(compressed, raw_size) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("frame {frames_total}: zstd error: {e}");
                break;
            }
        };
        frames_total += 1;

        let mut roff = 0usize;
        let Some(rec_type) = read_u8(&raw, &mut roff) else {
            continue;
        };
        match rec_type {
            0 => {
                code_records += 1;
                let Some(stage_raw) = read_u32(&raw, &mut roff) else {
                    continue;
                };
                let Some(hash) = read_u64(&raw, &mut roff) else {
                    continue;
                };
                let Some(code) = read_u32_vec(&raw, &mut roff) else {
                    continue;
                };
                let stage = map_stage(stage_raw);
                match decode_program(&code) {
                    Ok(_) => decoded_ok += 1,
                    Err(e) => {
                        *decode_errors.entry(e.to_string()).or_insert(0) += 1;
                    }
                }
                let input = TranslateInput {
                    stage,
                    code: &code,
                    user_data_base: 0,
                    user_data_count: 16,
                    wave_size: 64,
                    shader_hash: hash,
                    compute: ComputeMeta::default(),
                };
                match comp_v0.compile(&input) {
                    Ok((prog, m0)) => {
                        if let Err(e) = verify_spirv_structure(&m0.spirv) {
                            report.record_fallback(&SafeReason::SpirvEmit(e));
                        } else {
                            report.record_success(
                                prog.ir().guest_instruction_count,
                                m0.spirv_instruction_count,
                            );
                            total_rust_spirv_words += m0.spirv.len();
                            if sample_plans.len() < 128 && prog.plan().buffer_count() > 0 {
                                sample_plans.push(prog.plan().clone());
                            }
                            if let Some(ctx) = &gpu_ctx {
                                let spv_bytes: Vec<u8> =
                                    m0.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                                match psvi_vk::ShaderModule::new(ctx, "corpus", &spv_bytes) {
                                    Ok(_) => gpu_mod_ok += 1,
                                    Err(e) => {
                                        gpu_mod_err += 1;
                                        eprintln!("vkCreateShaderModule failed for {hash:#018x}: {e}");
                                    }
                                }
                            }
                        }
                        if let Ok((_, m1)) = comp_v1.compile(&input) {
                            if verify_spirv_structure(&m1.spirv).is_ok() {
                                v1_ok += 1;
                                total_rust_v1_words += m1.spirv.len();
                            }
                        }
                    }
                    Err(Error::SafeFallback(reason)) => {
                        report.record_fallback(&reason);
                    }
                    Err(e) => {
                        report.record_fallback(&SafeReason::SpirvEmit(e.to_string()));
                    }
                }
            }
            1 => variant_records += 1,
            2 => pipeline_records += 1,
            _ => {}
        }
    }

    let elapsed = t_start.elapsed();
    println!("=== psvi-shc corpus sweep ({:.2} s) ===", elapsed.as_secs_f64());
    println!(
        "Frames: {frames_total} (code={code_records}, variant={variant_records}, pipeline={pipeline_records})"
    );
    println!("Decoded OK:   {decoded_ok} / {code_records}");
    println!(
        "Compiled v0:  {} / {} ({:.1}%)",
        report.compiled_rust,
        report.total,
        if report.total == 0 {
            0.0
        } else {
            100.0 * report.compiled_rust as f64 / report.total as f64
        }
    );
    println!("Compiled v1:  {v1_ok} / {code_records}");
    println!(
        "Rust SPIR-V:  v0={:.2} MB ({total_rust_spirv_words} words), v1={:.2} MB ({total_rust_v1_words} words)",
        (total_rust_spirv_words * 4) as f64 / (1024.0 * 1024.0),
        (total_rust_v1_words * 4) as f64 / (1024.0 * 1024.0),
    );
    let shaders_path = Path::new(&path).with_extension("shaders");
    if let Ok(meta) = fs::metadata(&shaders_path) {
        println!(
            "Sibling C++ .shaders store: {:.2} MB on disk (compressed)",
            meta.len() as f64 / (1024.0 * 1024.0)
        );
    }
    if !sample_plans.is_empty() {
        let mut scratch = WalkScratch::new();
        let ud = [0u32; 32];
        let mem = ZeroGuestMem;
        let walks = 100_000usize;
        let t_walk = Instant::now();
        for i in 0..walks {
            let p = &sample_plans[i % sample_plans.len()];
            let _ = p.walk(&ud, Some(&mem), &mut scratch);
        }
        let walk_ns = t_walk.elapsed().as_nanos() as f64 / walks as f64;
        println!(
            "Walker bench: {:.3} us/draw ({:.0} ns/draw over {walks} walks across {} real plans; reference baseline 7.9 us/draw)",
            walk_ns / 1000.0,
            walk_ns,
            sample_plans.len(),
        );
    }
    if let Some(ctx) = &gpu_ctx {
        println!(
            "Vulkan ShaderModule ({}): {gpu_mod_ok} ok, {gpu_mod_err} err",
            ctx.caps().device_name
        );
    }
    println!(
        "SPIR-V/guest ratio: {:.2}x (guest={}, spirv={})",
        report.instruction_ratio(),
        report.total_guest_instructions,
        report.total_spirv_instructions
    );
    if !decode_errors.is_empty() {
        println!("Decode errors:");
        for (k, v) in decode_errors.iter().take(10) {
            println!("  {v:4}x  {k}");
        }
    }
    if !report.failure_reasons.is_empty() {
        let mut grouped: BTreeMap<String, usize> = BTreeMap::new();
        for (k, &v) in &report.failure_reasons {
            let key = k.split(" at pc ").next().unwrap_or(k).to_string();
            *grouped.entry(key).or_insert(0) += v;
        }
        let mut ranked: Vec<(String, usize)> = grouped.into_iter().collect();
        ranked.sort_by_key(|a| std::cmp::Reverse(a.1));
        println!("Top compile fallback reasons ({} distinct):", ranked.len());
        for (k, v) in ranked.iter().take(30) {
            println!("  {v:4}x  {k}");
        }
    }
}
