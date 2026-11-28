//! Compiles the detiling compute shaders in `shaders/` (copied from KytyPS5, GPL-2.0) to SPIR-V
//! with `glslc` (override with `GLSLC`). Without `glslc` empty files are written; the GPU
//! detiler then reports itself unavailable and its tests skip.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let src = PathBuf::from("shaders");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".to_string());
    let names = [
        "gpu_tiler_standard256",
        "gpu_tiler_standard4",
        "gpu_tiler_standard4_3d",
        "gpu_tiler_standard64",
        "gpu_tiler_standard64_3d",
        "gpu_tiler_prt",
        "gpu_tiler_prt_3d",
        "gpu_tiler_render_target",
        "gpu_tiler_depth",
    ];
    for n in names {
        let p = src.join(format!("{n}.comp"));
        let dst = out.join(format!("{n}.spv"));
        let ok = Command::new(&glslc)
            .args(["--target-env=vulkan1.3", "-O", "-I"])
            .arg(&src)
            .arg(&p)
            .arg("-o")
            .arg(&dst)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            println!("cargo:warning=glslc failed or missing for {n}; GPU detiling disabled");
            let _ = std::fs::write(&dst, []);
        }
    }
}
